"""Multi-server MCP Agent Tool Router with BM25 discovery, retries, and failover.

Provides :class:`MCPAgentRouter`, the core orchestration engine combining:
- Multi-server namespaced tool & resource registry (``server.tool``)
- Okapi BM25 capability-based tool discovery (``discover_tools``)
- Argument sanitization, JSON Schema validation, and turn/session budget guardrails
- Per-tool token-bucket rate limiting and monotonic-clock circuit breakers
- Async and sync execution with timeout enforcement, exponential-backoff retries,
  and automatic fallback tool routing
- OpenTelemetry-compatible parent-child span tracing
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import math
import random
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mcp_orchestrator.protocol import ResourceSpec, ToolResult, ToolSpec
from mcp_orchestrator.resilience import (
    ArgumentSanitizer,
    BudgetExceededError,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerOpenError,
    CircuitState,
    GuardrailConfig,
    RateLimitExceededError,
    SecurityViolationError,
    TokenBucketConfig,
    TokenBucketRateLimiter,
    TurnBudgetTracker,
)
from mcp_orchestrator.schema import SchemaValidationError, validate_tool_arguments
from mcp_orchestrator.tracing import Span, SpanStatus, TraceCollector, TraceContext


class MCPToolNotFoundError(LookupError):
    """Raised when a requested tool does not exist in the registry."""


class MCPAmbiguousToolError(ValueError):
    """Raised when an unqualified tool name matches tools on multiple servers."""


class MCPResourceNotFoundError(LookupError):
    """Raised when a requested MCP resource URI is not registered."""


class MCPToolTimeoutError(TimeoutError):
    """Raised when a tool execution exceeds its configured timeout."""

    def __init__(self, tool_name: str, timeout_seconds: float) -> None:
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        super().__init__(f"Tool '{tool_name}' timed out after {timeout_seconds:.3f}s")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential-backoff retry policy for transient tool failures."""

    max_retries: int = 2
    base_delay_seconds: float = 0.05
    max_delay_seconds: float = 2.0
    backoff_multiplier: float = 2.0
    jitter_ratio: float = 0.0
    retryable_exceptions: tuple[type[BaseException], ...] = (
        TimeoutError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
        RuntimeError,
    )

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay_seconds < 0:
            raise ValueError("base_delay_seconds must be >= 0")
        if self.max_delay_seconds < 0:
            raise ValueError("max_delay_seconds must be >= 0")
        if self.backoff_multiplier < 1.0:
            raise ValueError("backoff_multiplier must be >= 1.0")
        if not 0.0 <= self.jitter_ratio <= 1.0:
            raise ValueError("jitter_ratio must be within [0.0, 1.0]")

    def compute_delay(self, attempt_index: int, rng: random.Random | None = None) -> float:
        """Compute backoff delay in seconds for a 0-based retry index."""
        raw = self.base_delay_seconds * (self.backoff_multiplier**attempt_index)
        capped = min(self.max_delay_seconds, raw)
        if self.jitter_ratio > 0 and capped > 0:
            r = rng.random() if rng is not None else random.random()
            jitter = capped * self.jitter_ratio * (2.0 * r - 1.0)
            return max(0.0, capped + jitter)
        return capped

    def is_retryable(self, exc: BaseException) -> bool:
        non_retryable = (
            SchemaValidationError,
            SecurityViolationError,
            BudgetExceededError,
            CircuitBreakerOpenError,
            RateLimitExceededError,
            MCPToolNotFoundError,
            MCPAmbiguousToolError,
        )
        if isinstance(exc, non_retryable):
            return False
        return isinstance(exc, self.retryable_exceptions)


@dataclass(frozen=True, slots=True)
class ToolMatch:
    """Ranked result returned by :meth:`MCPAgentRouter.discover_tools`."""

    spec: ToolSpec
    score: float
    matched_terms: tuple[str, ...]

    @property
    def qualified_name(self) -> str:
        return self.spec.qualified_name


_TOKEN_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "with",
    }
)


def _tokenize(text: str) -> list[str]:
    raw_tokens = _TOKEN_SPLIT_RE.findall(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        lower = tok.lower()
        if len(lower) > 1 and lower not in _STOPWORDS:
            tokens.append(lower)
    return tokens


def _extract_tool_document(spec: ToolSpec) -> list[str]:
    """Build a weighted token document from a ToolSpec's capabilities and schema."""
    tokens: list[str] = []
    # Higher weight for tool name, server, and explicit capability tags.
    name_tokens = _tokenize(spec.name)
    server_tokens = _tokenize(spec.server)
    tag_tokens = [tok for tag in spec.tags for tok in _tokenize(tag)]
    desc_tokens = _tokenize(spec.description)

    tokens.extend(name_tokens * 3)
    tokens.extend(server_tokens * 2)
    tokens.extend(tag_tokens * 3)
    tokens.extend(desc_tokens)

    props = spec.input_schema.get("properties", {})
    if isinstance(props, Mapping):
        for prop_name, prop_def in props.items():
            tokens.extend(_tokenize(str(prop_name)))
            if isinstance(prop_def, Mapping) and isinstance(prop_def.get("description"), str):
                tokens.extend(_tokenize(prop_def["description"]))
    return tokens


class BM25ToolIndex:
    """Okapi BM25 capability index for semantic/keyword MCP tool discovery."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: dict[str, tuple[ToolSpec, list[str], dict[str, int]]] = {}

    def rebuild(self, specs: Sequence[ToolSpec]) -> None:
        self._docs.clear()
        for spec in specs:
            tokens = _extract_tool_document(spec)
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self._docs[spec.qualified_name] = (spec, tokens, tf)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        server: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> list[ToolMatch]:
        if top_k < 1:
            return []
        query_terms = _tokenize(query)
        if not query_terms or not self._docs:
            return []

        required_tags = {t.lower() for t in tags} if tags else None

        candidates: list[tuple[ToolSpec, list[str], dict[str, int]]] = []
        for spec, tokens, tf in self._docs.values():
            if server is not None and spec.server != server:
                continue
            if required_tags is not None:
                spec_tags = {t.lower() for t in spec.tags}
                if not required_tags.issubset(spec_tags):
                    continue
            candidates.append((spec, tokens, tf))

        if not candidates:
            return []

        n_docs = len(candidates)
        avg_dl = sum(len(tokens) for _, tokens, _ in candidates) / n_docs or 1.0

        # Compute document frequency across candidate corpus
        unique_q_terms = list(dict.fromkeys(query_terms))
        df: dict[str, int] = {}
        for term in unique_q_terms:
            df[term] = sum(1 for _, _, tf in candidates if term in tf)

        results: list[ToolMatch] = []
        for spec, tokens, tf in candidates:
            dl = len(tokens)
            score = 0.0
            matched: list[str] = []

            for term in unique_q_terms:
                freq = tf.get(term, 0)
                if freq == 0:
                    # Lightweight prefix match fallback (e.g. "bill" -> "billing")
                    prefix_freq = sum(c for k, c in tf.items() if len(term) >= 3 and k.startswith(term))
                    if prefix_freq == 0:
                        continue
                    freq = prefix_freq
                    term_df = sum(1 for _, _, c_tf in candidates if any(k.startswith(term) for k in c_tf))
                    idf = math.log((n_docs - term_df + 0.5) / (term_df + 0.5) + 1.0)
                    bm25_component = idf * (
                        (freq * (self.k1 + 1.0)) / (freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl)))
                    )
                    score += bm25_component * 0.65
                    matched.append(term)
                    continue

                term_df = df[term]
                idf = math.log((n_docs - term_df + 0.5) / (term_df + 0.5) + 1.0)
                bm25_component = idf * (
                    (freq * (self.k1 + 1.0)) / (freq + self.k1 * (1.0 - self.b + self.b * (dl / avg_dl)))
                )
                score += bm25_component
                matched.append(term)

            if score > 0.0:
                results.append(ToolMatch(spec=spec, score=round(score, 6), matched_terms=tuple(matched)))

        results.sort(key=lambda m: (-m.score, m.qualified_name))
        return results[:top_k]


def _detect_call_style(handler: Callable[..., Any], spec: ToolSpec) -> str:
    """Determine whether a tool handler expects ``(arguments_dict,)``, ``(**arguments)``, or ``()``."""
    try:
        sig = inspect.signature(handler)
    except (TypeError, ValueError):
        return "dict"

    params = list(sig.parameters.values())
    if not params:
        return "none"

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
        return "kwargs"

    schema_props = set(spec.input_schema.get("properties", {}).keys())
    if len(params) == 1:
        only = params[0]
        if only.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            if only.name in {"arguments", "args", "params", "payload"} and only.name not in schema_props:
                return "dict"
            if only.name not in schema_props:
                return "dict"
            return "kwargs"

    return "kwargs"


@dataclass
class RegisteredTool:
    """Internal registry entry combining a ToolSpec, handler, and resilience controls."""

    spec: ToolSpec
    handler: Callable[..., Any]
    call_style: str
    is_async: bool
    circuit_breaker: CircuitBreaker
    rate_limiter: TokenBucketRateLimiter | None
    retry_policy: RetryPolicy


@dataclass
class RegisteredResource:
    """Internal registry entry for an MCP resource reader."""

    spec: ResourceSpec
    reader: Callable[[], Any]
    is_async: bool


class MCPAgentRouter:
    """Production multi-server MCP tool router with guardrails, failover, and tracing."""

    def __init__(
        self,
        *,
        default_timeout_seconds: float = 10.0,
        default_circuit_breaker: CircuitBreakerConfig | None = None,
        default_rate_limit: TokenBucketConfig | None = None,
        default_retry_policy: RetryPolicy | None = None,
        guardrails: GuardrailConfig | None = None,
        tracer: TraceCollector | None = None,
        clock: Callable[[], float] = time.monotonic,
        async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if default_timeout_seconds <= 0:
            raise ValueError("default_timeout_seconds must be > 0")
        self.default_timeout_seconds = default_timeout_seconds
        self.default_circuit_breaker = default_circuit_breaker or CircuitBreakerConfig()
        self.default_rate_limit = default_rate_limit
        self.default_retry_policy = default_retry_policy or RetryPolicy()
        self.guardrails = guardrails or GuardrailConfig()
        self.tracer = tracer or TraceCollector()
        self._clock = clock
        self._async_sleep = async_sleep
        self._rng = rng

        self.sanitizer = ArgumentSanitizer(
            block_prompt_injection=self.guardrails.block_prompt_injection,
            block_path_traversal=self.guardrails.block_path_traversal,
            strip_control_chars=self.guardrails.sanitize_arguments,
        )
        self.budget = TurnBudgetTracker(self.guardrails)
        self._tools: dict[str, RegisteredTool] = {}
        self._resources: dict[str, RegisteredResource] = {}
        self._index = BM25ToolIndex()
        self._index_dirty = False

    def register_tool(
        self,
        spec: ToolSpec,
        handler: Callable[..., Any],
        *,
        circuit_breaker_config: CircuitBreakerConfig | None = None,
        rate_limit_config: TokenBucketConfig | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> ToolSpec:
        """Register an async or sync tool handler under ``spec.qualified_name``."""
        if not callable(handler):
            raise TypeError("Tool handler must be callable")
        key = spec.qualified_name
        cb_cfg = circuit_breaker_config or self.default_circuit_breaker
        rl_cfg = rate_limit_config if rate_limit_config is not None else self.default_rate_limit
        rp = retry_policy or self.default_retry_policy

        entry = RegisteredTool(
            spec=spec,
            handler=handler,
            call_style=_detect_call_style(handler, spec),
            is_async=inspect.iscoroutinefunction(handler),
            circuit_breaker=CircuitBreaker(key, cb_cfg, clock=self._clock),
            rate_limiter=TokenBucketRateLimiter(key, rl_cfg, clock=self._clock)
            if rl_cfg is not None
            else None,
            retry_policy=rp,
        )
        self._tools[key] = entry
        self._index_dirty = True
        return spec

    def tool(
        self,
        *,
        name: str,
        description: str,
        server: str = "default",
        input_schema: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
        estimated_cost_usd: float = 0.0,
        timeout_seconds: float | None = None,
        fallback_tool: str | None = None,
        circuit_breaker_config: CircuitBreakerConfig | None = None,
        rate_limit_config: TokenBucketConfig | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator for registering an MCP tool with minimal boilerplate."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            spec = ToolSpec(
                name=name,
                server=server,
                description=description,
                input_schema=dict(input_schema)
                if input_schema is not None
                else {"type": "object", "properties": {}},
                tags=tuple(tags),
                estimated_cost_usd=estimated_cost_usd,
                timeout_seconds=timeout_seconds,
                fallback_tool=fallback_tool,
            )
            self.register_tool(
                spec,
                fn,
                circuit_breaker_config=circuit_breaker_config,
                rate_limit_config=rate_limit_config,
                retry_policy=retry_policy,
            )
            return fn

        return decorator

    def register_resource(self, spec: ResourceSpec, reader: Callable[[], Any]) -> ResourceSpec:
        """Register an MCP resource reader callable (sync or async) by URI."""
        if not callable(reader):
            raise TypeError("Resource reader must be callable")
        self._resources[spec.uri] = RegisteredResource(
            spec=spec,
            reader=reader,
            is_async=inspect.iscoroutinefunction(reader),
        )
        return spec

    def list_tools(self, server: str | None = None) -> list[ToolSpec]:
        specs = [
            entry.spec for entry in self._tools.values() if server is None or entry.spec.server == server
        ]
        specs.sort(key=lambda s: s.qualified_name)
        return specs

    def list_resources(self, server: str | None = None) -> list[ResourceSpec]:
        specs = [
            entry.spec for entry in self._resources.values() if server is None or entry.spec.server == server
        ]
        specs.sort(key=lambda s: s.uri)
        return specs

    def resolve_tool(self, name: str) -> RegisteredTool:
        """Resolve a qualified (``server.tool``) or unambiguous short tool name."""
        if name in self._tools:
            return self._tools[name]

        if "." not in name:
            matches = [entry for entry in self._tools.values() if entry.spec.name == name]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                names = ", ".join(sorted(m.spec.qualified_name for m in matches))
                raise MCPAmbiguousToolError(
                    f"Tool name '{name}' is ambiguous across servers ({names}); use qualified 'server.tool' format"
                )

        raise MCPToolNotFoundError(f"Tool '{name}' is not registered")

    def get_circuit_breaker(self, tool_name: str) -> CircuitBreaker:
        return self.resolve_tool(tool_name).circuit_breaker

    def discover_tools(
        self,
        query: str,
        *,
        top_k: int = 5,
        server: str | None = None,
        tags: Sequence[str] | None = None,
    ) -> list[ToolMatch]:
        """Rank registered tools by capability relevance using Okapi BM25."""
        if self._index_dirty:
            self._index.rebuild([entry.spec for entry in self._tools.values()])
            self._index_dirty = False
        return self._index.search(query, top_k=top_k, server=server, tags=tags)

    async def _invoke_handler(
        self,
        entry: RegisteredTool,
        arguments: dict[str, Any],
        timeout_seconds: float,
    ) -> Any:
        async def _call() -> Any:
            if entry.is_async:
                if entry.call_style == "none":
                    return await entry.handler()
                if entry.call_style == "dict":
                    return await entry.handler(arguments)
                return await entry.handler(**arguments)

            if entry.call_style == "none":
                return await asyncio.to_thread(entry.handler)
            if entry.call_style == "dict":
                return await asyncio.to_thread(entry.handler, arguments)
            return await asyncio.to_thread(entry.handler, **arguments)

        try:
            return await asyncio.wait_for(_call(), timeout=timeout_seconds)
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise MCPToolTimeoutError(entry.spec.qualified_name, timeout_seconds) from exc

    async def call_tool_async(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | Any = None,
        *,
        trace_context: TraceContext | Span | str | None = None,
        budget: TurnBudgetTracker | None = None,
        timeout_seconds: float | None = None,
        allow_fallback: bool = True,
        call_id: str | None = None,
    ) -> ToolResult:
        """Asynchronously execute an MCP tool with full validation, resilience, failover, and tracing."""
        return await self._call_tool_internal(
            tool_name=tool_name,
            arguments={} if arguments is None else arguments,
            trace_context=trace_context,
            budget=budget or self.budget,
            timeout_seconds=timeout_seconds,
            allow_fallback=allow_fallback,
            call_id=call_id or uuid.uuid4().hex[:16],
            visited=frozenset(),
            fallback_from=None,
        )

    async def _call_tool_internal(
        self,
        *,
        tool_name: str,
        arguments: Any,
        trace_context: TraceContext | Span | str | None,
        budget: TurnBudgetTracker,
        timeout_seconds: float | None,
        allow_fallback: bool,
        call_id: str,
        visited: frozenset[str],
        fallback_from: str | None,
    ) -> ToolResult:
        start_wall = self._clock()
        entry = self.resolve_tool(tool_name)
        qualified = entry.spec.qualified_name
        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else (entry.spec.timeout_seconds or self.default_timeout_seconds)
        )

        span_attrs: dict[str, Any] = {
            "mcp.tool.name": qualified,
            "mcp.server": entry.spec.server,
            "mcp.call_id": call_id,
            "mcp.estimated_cost_usd": entry.spec.estimated_cost_usd,
        }
        if fallback_from is not None:
            span_attrs["mcp.fallback_from"] = fallback_from

        with self.tracer.start_span(
            "mcp.tool.call",
            parent=trace_context,
            attributes=span_attrs,
            kind="CLIENT",
        ) as span:
            # 1. Payload size check + security sanitization
            payload_bytes = budget.check_payload_size(arguments)
            span.set_attribute("mcp.payload_bytes", payload_bytes)

            # 2. Schema validation (supports dict, Pydantic v2 model, or dataclass)
            validated_args = validate_tool_arguments(arguments, entry.spec.input_schema)
            if (
                self.guardrails.sanitize_arguments
                or self.guardrails.block_prompt_injection
                or self.guardrails.block_path_traversal
            ):
                validated_args = self.sanitizer.sanitize(validated_args)

            # 3. Budget & concurrency reservation
            budget.reserve_call(
                estimated_cost_usd=entry.spec.estimated_cost_usd,
                payload_bytes=payload_bytes,
                count_turn_call=(fallback_from is None),
            )

            failover_reason: str | None = None
            last_exc: BaseException | None = None

            try:
                # 4. Rate limiting
                if entry.rate_limiter is not None:
                    try:
                        entry.rate_limiter.acquire(1.0)
                    except RateLimitExceededError as rate_exc:
                        span.add_event("rate_limit.exceeded", {"retry_after_s": rate_exc.retry_after_seconds})
                        if (
                            allow_fallback
                            and entry.spec.fallback_tool
                            and entry.spec.fallback_tool not in visited
                        ):
                            failover_reason = "rate_limited"
                        else:
                            raise

                # 5. Circuit breaker check + retry loop
                if failover_reason is None:
                    attempts = 0
                    max_attempts = 1 + entry.retry_policy.max_retries

                    for attempt_idx in range(max_attempts):
                        try:
                            is_probe = entry.circuit_breaker.before_call()
                        except CircuitBreakerOpenError as cb_exc:
                            span.add_event(
                                "circuit_breaker.rejected",
                                {
                                    "state": cb_exc.state.value,
                                    "retry_after_s": round(cb_exc.retry_after_seconds, 3),
                                },
                            )
                            if (
                                allow_fallback
                                and entry.spec.fallback_tool
                                and entry.spec.fallback_tool not in visited
                            ):
                                failover_reason = "circuit_open"
                                break
                            raise

                        attempts += 1
                        try:
                            raw_result = await self._invoke_handler(entry, validated_args, effective_timeout)
                            entry.circuit_breaker.record_success(is_probe=is_probe)
                            latency_ms = max(0.0, (self._clock() - start_wall) * 1000.0)
                            span.set_attribute("mcp.attempts", attempts)
                            span.set_attribute("mcp.fallback_used", fallback_from is not None)
                            span.set_status(SpanStatus.OK)
                            return ToolResult.from_value(
                                call_id=call_id,
                                tool_name=qualified,
                                value=raw_result,
                                metadata={
                                    "server": entry.spec.server,
                                    "qualified_name": qualified,
                                    "attempts": attempts,
                                    "fallback_used": fallback_from is not None,
                                    "fallback_from": fallback_from,
                                    "latency_ms": round(latency_ms, 3),
                                    "cost_usd": entry.spec.estimated_cost_usd,
                                    "trace_id": span.trace_id,
                                    "span_id": span.span_id,
                                    "traceparent": span.traceparent,
                                },
                            )
                        except Exception as exc:
                            last_exc = exc
                            entry.circuit_breaker.record_failure(is_probe=is_probe)
                            span.add_event(
                                "tool.attempt_failed",
                                {
                                    "attempt": attempts,
                                    "error_type": type(exc).__name__,
                                    "error_message": str(exc),
                                    "circuit_state": entry.circuit_breaker.state.value,
                                },
                            )

                            # Stop retrying immediately if circuit just tripped OPEN or error is non-retryable.
                            if (
                                entry.circuit_breaker.state == CircuitState.OPEN
                                or not entry.retry_policy.is_retryable(exc)
                                or attempt_idx >= entry.retry_policy.max_retries
                            ):
                                break

                            delay = entry.retry_policy.compute_delay(attempt_idx, self._rng)
                            span.add_event(
                                "tool.retry_scheduled",
                                {"attempt": attempts + 1, "delay_s": round(delay, 4)},
                            )
                            if delay > 0:
                                await self._async_sleep(delay)

                    span.set_attribute("mcp.attempts", attempts)
                    if (
                        failover_reason is None
                        and allow_fallback
                        and entry.spec.fallback_tool
                        and entry.spec.fallback_tool not in visited
                    ):
                        failover_reason = type(last_exc).__name__ if last_exc is not None else "failed"
            finally:
                budget.release_slot()

            if failover_reason is not None:
                return await self._failover_to_fallback(
                    entry=entry,
                    arguments=validated_args,
                    parent_span=span,
                    budget=budget,
                    timeout_seconds=timeout_seconds,
                    call_id=call_id,
                    visited=visited | {qualified},
                    reason=failover_reason,
                )

            assert last_exc is not None
            raise last_exc

    async def _failover_to_fallback(
        self,
        *,
        entry: RegisteredTool,
        arguments: dict[str, Any],
        parent_span: Span,
        budget: TurnBudgetTracker,
        timeout_seconds: float | None,
        call_id: str,
        visited: frozenset[str],
        reason: str,
    ) -> ToolResult:
        fallback_name = entry.spec.fallback_tool
        assert fallback_name is not None
        parent_span.add_event(
            "tool.failover",
            {"from": entry.spec.qualified_name, "to": fallback_name, "reason": reason},
        )
        parent_span.set_attribute("mcp.fallback_used", True)
        parent_span.set_attribute("mcp.fallback_target", fallback_name)
        result = await self._call_tool_internal(
            tool_name=fallback_name,
            arguments=arguments,
            trace_context=parent_span,
            budget=budget,
            timeout_seconds=timeout_seconds,
            allow_fallback=True,
            call_id=call_id,
            visited=visited,
            fallback_from=entry.spec.qualified_name,
        )
        parent_span.set_status(SpanStatus.OK)
        return result

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | Any = None,
        *,
        trace_context: TraceContext | Span | str | None = None,
        budget: TurnBudgetTracker | None = None,
        timeout_seconds: float | None = None,
        allow_fallback: bool = True,
        call_id: str | None = None,
    ) -> ToolResult:
        """Synchronous wrapper around :meth:`call_tool_async`."""
        coro = self.call_tool_async(
            tool_name,
            arguments,
            trace_context=trace_context,
            budget=budget,
            timeout_seconds=timeout_seconds,
            allow_fallback=allow_fallback,
            call_id=call_id,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    async def read_resource_async(self, uri: str) -> tuple[ResourceSpec, str]:
        if uri not in self._resources:
            raise MCPResourceNotFoundError(f"MCP resource '{uri}' is not registered")
        entry = self._resources[uri]
        with self.tracer.start_span(
            "mcp.resource.read",
            attributes={"mcp.resource.uri": uri, "mcp.server": entry.spec.server},
            kind="CLIENT",
        ):
            raw = await entry.reader() if entry.is_async else await asyncio.to_thread(entry.reader)
            content = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            return entry.spec, content

    def read_resource(self, uri: str) -> tuple[ResourceSpec, str]:
        coro = self.read_resource_async(uri)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def health_snapshot(self) -> dict[str, Any]:
        """Return live per-tool circuit breakers, rate limiters, budget, and SLA telemetry."""
        return {
            "tools": {
                name: {
                    "server": entry.spec.server,
                    "fallback_tool": entry.spec.fallback_tool,
                    "circuit_breaker": entry.circuit_breaker.snapshot(),
                    "rate_limiter": entry.rate_limiter.snapshot() if entry.rate_limiter else None,
                }
                for name, entry in sorted(self._tools.items())
            },
            "budget": self.budget.snapshot(),
            "telemetry": self.tracer.summarize(span_name="mcp.tool.call").to_dict(),
        }
