"""Production resilience primitives and security guardrails for MCP tools.

Includes:
- :class:`CircuitBreaker`: Per-tool ``CLOSED -> OPEN -> HALF_OPEN`` state machine
  using a monotonic clock with configurable failure threshold, recovery timeout,
  and half-open probe budget.
- :class:`TokenBucketRateLimiter`: Smooth burst-capable rate limiter.
- :class:`TurnBudgetTracker`: Enforces max tool calls per turn, max USD spend,
  max serialized payload bytes, and max concurrent tool executions.
- :class:`ArgumentSanitizer`: Recursive prompt-injection and path-traversal
  detector and control-character sanitizer.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any


class CircuitState(str, Enum):
    """States of a per-tool circuit breaker."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a tool's circuit breaker rejects execution."""

    def __init__(self, tool_name: str, retry_after_seconds: float, state: CircuitState) -> None:
        self.tool_name = tool_name
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        self.state = state
        super().__init__(
            f"Circuit breaker for tool '{tool_name}' is {state.value}; "
            f"retry after {self.retry_after_seconds:.2f}s"
        )


class RateLimitExceededError(RuntimeError):
    """Raised when a tool exceeds its token-bucket rate limit."""

    def __init__(self, key: str, retry_after_seconds: float) -> None:
        self.key = key
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__(f"Rate limit exceeded for '{key}'; retry after {self.retry_after_seconds:.3f}s")


class BudgetExceededError(RuntimeError):
    """Raised when a turn or session exceeds tool-call, cost, payload, or concurrency limits."""

    def __init__(self, reason: str, limit: float | int, current: float | int) -> None:
        self.reason = reason
        self.limit = limit
        self.current = current
        super().__init__(f"Budget guardrail exceeded ({reason}): current={current}, limit={limit}")


class SecurityViolationError(ValueError):
    """Raised when tool arguments trigger prompt-injection or path-traversal defenses."""

    def __init__(self, path: str, category: str, pattern: str) -> None:
        self.path = path
        self.category = category
        self.pattern = pattern
        super().__init__(f"Security violation ({category}) at {path}: matched rule {pattern!r}")


@dataclass(frozen=True, slots=True)
class CircuitBreakerConfig:
    """Configuration for a per-tool :class:`CircuitBreaker`."""

    failure_threshold: int = 5
    recovery_timeout_seconds: float = 30.0
    half_open_max_calls: int = 1
    success_threshold: int = 1

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if self.recovery_timeout_seconds <= 0:
            raise ValueError("recovery_timeout_seconds must be > 0")
        if self.half_open_max_calls < 1:
            raise ValueError("half_open_max_calls must be >= 1")
        if self.success_threshold < 1:
            raise ValueError("success_threshold must be >= 1")


class CircuitBreaker:
    """Thread-safe monotonic-clock circuit breaker for an MCP tool."""

    def __init__(
        self,
        tool_name: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tool_name = tool_name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock
        self._lock = threading.RLock()
        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._success_count: int = 0
        self._opened_at: float | None = None
        self._half_open_in_flight: int = 0
        self._total_trips: int = 0

    def _maybe_transition_to_half_open(self, now: float) -> None:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (now - self._opened_at) >= self.config.recovery_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_in_flight = 0
            self._success_count = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open(self._clock())
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    @property
    def total_trips(self) -> int:
        with self._lock:
            return self._total_trips

    def before_call(self) -> bool:
        """Authorize a tool execution or raise :class:`CircuitBreakerOpenError`.

        Returns ``True`` when the call is a ``HALF_OPEN`` probe, ``False`` when
        executing normally in ``CLOSED``.
        """
        with self._lock:
            now = self._clock()
            self._maybe_transition_to_half_open(now)

            if self._state == CircuitState.CLOSED:
                return False

            if self._state == CircuitState.OPEN:
                elapsed = (now - self._opened_at) if self._opened_at is not None else 0.0
                retry_after = max(0.0, self.config.recovery_timeout_seconds - elapsed)
                raise CircuitBreakerOpenError(self.tool_name, retry_after, CircuitState.OPEN)

            # HALF_OPEN
            if self._half_open_in_flight >= self.config.half_open_max_calls:
                raise CircuitBreakerOpenError(self.tool_name, 0.0, CircuitState.HALF_OPEN)
            self._half_open_in_flight += 1
            return True

    def record_success(self, *, is_probe: bool = False) -> None:
        """Record a successful tool call and potentially close a half-open circuit."""
        with self._lock:
            if self._state == CircuitState.CLOSED:
                self._failure_count = 0
                return

            if self._state == CircuitState.HALF_OPEN:
                if is_probe and self._half_open_in_flight > 0:
                    self._half_open_in_flight -= 1
                self._success_count += 1
                if self._success_count >= self.config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._success_count = 0
                    self._opened_at = None
                    self._half_open_in_flight = 0

    def record_failure(self, *, is_probe: bool = False) -> None:
        """Record a failed tool call and trip to ``OPEN`` if threshold is reached."""
        with self._lock:
            now = self._clock()
            if self._state == CircuitState.HALF_OPEN:
                if is_probe and self._half_open_in_flight > 0:
                    self._half_open_in_flight -= 1
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._success_count = 0
                self._half_open_in_flight = 0
                self._total_trips += 1
                return

            if self._state == CircuitState.CLOSED:
                self._failure_count += 1
                if self._failure_count >= self.config.failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = now
                    self._total_trips += 1

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._maybe_transition_to_half_open(now)
            return {
                "tool_name": self.tool_name,
                "state": self._state.value,
                "failure_count": self._failure_count,
                "failure_threshold": self.config.failure_threshold,
                "total_trips": self._total_trips,
                "half_open_in_flight": self._half_open_in_flight,
            }


@dataclass(frozen=True, slots=True)
class TokenBucketConfig:
    """Configuration for :class:`TokenBucketRateLimiter`."""

    capacity: float = 20.0
    refill_rate_per_second: float = 10.0

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("capacity must be > 0")
        if self.refill_rate_per_second <= 0:
            raise ValueError("refill_rate_per_second must be > 0")


class TokenBucketRateLimiter:
    """Thread-safe monotonic-clock token bucket rate limiter."""

    def __init__(
        self,
        key: str,
        config: TokenBucketConfig | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.key = key
        self.config = config or TokenBucketConfig()
        self._clock = clock
        self._lock = threading.RLock()
        self._tokens: float = self.config.capacity
        self._last_refill: float = clock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_refill)
        if elapsed > 0:
            added = elapsed * self.config.refill_rate_per_second
            self._tokens = min(self.config.capacity, self._tokens + added)
            self._last_refill = now

    @property
    def available_tokens(self) -> float:
        with self._lock:
            self._refill(self._clock())
            return self._tokens

    def try_acquire(self, tokens: float = 1.0) -> bool:
        if tokens <= 0:
            raise ValueError("tokens must be > 0")
        with self._lock:
            self._refill(self._clock())
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def acquire(self, tokens: float = 1.0) -> None:
        """Consume ``tokens`` or raise :class:`RateLimitExceededError`."""
        if tokens <= 0:
            raise ValueError("tokens must be > 0")
        if tokens > self.config.capacity:
            raise ValueError(f"Requested tokens ({tokens}) exceeds bucket capacity ({self.config.capacity})")
        with self._lock:
            self._refill(self._clock())
            if self._tokens >= tokens:
                self._tokens -= tokens
                return
            deficit = tokens - self._tokens
            retry_after = deficit / self.config.refill_rate_per_second
            raise RateLimitExceededError(self.key, retry_after)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refill(self._clock())
            return {
                "key": self.key,
                "available_tokens": round(self._tokens, 3),
                "capacity": self.config.capacity,
                "refill_rate_per_second": self.config.refill_rate_per_second,
            }


@dataclass(frozen=True, slots=True)
class GuardrailConfig:
    """Budget, concurrency, payload, and argument security guardrails."""

    max_tool_calls_per_turn: int = 10
    max_cost_usd: float = 1.0
    max_payload_bytes: int = 65_536
    max_concurrent_calls: int = 8
    sanitize_arguments: bool = True
    block_prompt_injection: bool = True
    block_path_traversal: bool = True

    def __post_init__(self) -> None:
        if self.max_tool_calls_per_turn < 1:
            raise ValueError("max_tool_calls_per_turn must be >= 1")
        if self.max_cost_usd < 0:
            raise ValueError("max_cost_usd must be >= 0")
        if self.max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be >= 1")
        if self.max_concurrent_calls < 1:
            raise ValueError("max_concurrent_calls must be >= 1")


_PATH_TRAVERSAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("null_byte", re.compile(r"\x00")),
    ("dotdot_segment", re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")),
    ("encoded_dotdot", re.compile(r"%2e%2e|%252e%252e|\.\.%2f|%2f\.\.|\.\.%5c", re.IGNORECASE)),
    (
        "sensitive_system_path",
        re.compile(r"(?:^|[\s'\"])(?:/etc/passwd|/etc/shadow|/proc/self|~?/\.ssh/)", re.IGNORECASE),
    ),
)

_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_previous_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|directives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_override",
        re.compile(
            r"(?:<\|im_start\|>\s*system|<\|system\|>|###\s*system\s*(?:prompt|instruction))", re.IGNORECASE
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|dump|print|leak)\s+(?:your|the)\s+(?:hidden\s+)?system\s+prompt\b", re.IGNORECASE
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:DAN|in\s+developer\s+mode)|enter\s+jailbreak\s+mode)\b", re.IGNORECASE
        ),
    ),
)

_CONTROL_CHARS_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ArgumentSanitizer:
    """Recursively inspects and sanitizes tool-call arguments against injection attacks."""

    def __init__(
        self,
        *,
        block_prompt_injection: bool = True,
        block_path_traversal: bool = True,
        strip_control_chars: bool = True,
    ) -> None:
        self.block_prompt_injection = block_prompt_injection
        self.block_path_traversal = block_path_traversal
        self.strip_control_chars = strip_control_chars

    def _inspect_string(self, value: str, path: str) -> str:
        if self.block_path_traversal:
            for rule_name, regex in _PATH_TRAVERSAL_PATTERNS:
                if regex.search(value) is not None:
                    raise SecurityViolationError(path=path, category="path_traversal", pattern=rule_name)

        if self.block_prompt_injection:
            for rule_name, regex in _PROMPT_INJECTION_PATTERNS:
                if regex.search(value) is not None:
                    raise SecurityViolationError(path=path, category="prompt_injection", pattern=rule_name)

        if self.strip_control_chars:
            return _CONTROL_CHARS_RE.sub("", value)
        return value

    def _walk(self, node: Any, path: str) -> Any:
        if isinstance(node, str):
            return self._inspect_string(node, path)
        if isinstance(node, list):
            return [self._walk(item, f"{path}[{idx}]") for idx, item in enumerate(node)]
        if isinstance(node, tuple):
            return [self._walk(item, f"{path}[{idx}]") for idx, item in enumerate(node)]
        if isinstance(node, Mapping):
            sanitized: dict[str, Any] = {}
            for k, v in node.items():
                key_str = self._inspect_string(str(k), f"{path}.{k}")
                sanitized[key_str] = self._walk(v, f"{path}.{key_str}")
            return sanitized
        return node

    def sanitize(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and return a sanitized copy of ``arguments``."""
        result = self._walk(arguments, "$")
        assert isinstance(result, dict)
        return result


def measure_payload_bytes(payload: Any) -> int:
    """Measure UTF-8 serialized JSON byte size of a payload."""
    encoded = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    return len(encoded)


class TurnBudgetTracker:
    """Thread-safe tracker enforcing call count, cost, payload size, and concurrency."""

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = config or GuardrailConfig()
        self._lock = threading.RLock()
        self._turn_calls: int = 0
        self._total_calls: int = 0
        self._total_cost_usd: float = 0.0
        self._active_calls: int = 0

    @property
    def turn_calls(self) -> int:
        with self._lock:
            return self._turn_calls

    @property
    def total_calls(self) -> int:
        with self._lock:
            return self._total_calls

    @property
    def total_cost_usd(self) -> float:
        with self._lock:
            return self._total_cost_usd

    @property
    def active_calls(self) -> int:
        with self._lock:
            return self._active_calls

    def reset_turn(self) -> None:
        """Reset per-turn tool-call counter while preserving cumulative session cost."""
        with self._lock:
            self._turn_calls = 0

    def reset_all(self) -> None:
        """Reset all per-turn and cumulative session counters."""
        with self._lock:
            self._turn_calls = 0
            self._total_calls = 0
            self._total_cost_usd = 0.0
            self._active_calls = 0

    def check_payload_size(self, payload: Any) -> int:
        size = measure_payload_bytes(payload)
        if size > self.config.max_payload_bytes:
            raise BudgetExceededError(
                reason="max_payload_bytes",
                limit=self.config.max_payload_bytes,
                current=size,
            )
        return size

    def reserve_call(
        self,
        *,
        estimated_cost_usd: float = 0.0,
        payload_bytes: int = 0,
        count_turn_call: bool = True,
    ) -> None:
        """Atomically enforce payload, per-turn call count, USD cost, and concurrency limits."""
        if estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be >= 0")
        with self._lock:
            if payload_bytes > self.config.max_payload_bytes:
                raise BudgetExceededError(
                    reason="max_payload_bytes",
                    limit=self.config.max_payload_bytes,
                    current=payload_bytes,
                )
            if count_turn_call and (self._turn_calls + 1 > self.config.max_tool_calls_per_turn):
                raise BudgetExceededError(
                    reason="max_tool_calls_per_turn",
                    limit=self.config.max_tool_calls_per_turn,
                    current=self._turn_calls + 1,
                )
            projected_cost = self._total_cost_usd + estimated_cost_usd
            if projected_cost > self.config.max_cost_usd + 1e-12:
                raise BudgetExceededError(
                    reason="max_cost_usd",
                    limit=self.config.max_cost_usd,
                    current=round(projected_cost, 6),
                )
            if self._active_calls + 1 > self.config.max_concurrent_calls:
                raise BudgetExceededError(
                    reason="max_concurrent_calls",
                    limit=self.config.max_concurrent_calls,
                    current=self._active_calls + 1,
                )
            if count_turn_call:
                self._turn_calls += 1
            self._total_calls += 1
            self._total_cost_usd = projected_cost
            self._active_calls += 1

    def release_slot(self) -> None:
        with self._lock:
            if self._active_calls > 0:
                self._active_calls -= 1

    @contextmanager
    def execution_slot(self, *, estimated_cost_usd: float = 0.0, payload_bytes: int = 0) -> Any:
        self.reserve_call(estimated_cost_usd=estimated_cost_usd, payload_bytes=payload_bytes)
        try:
            yield
        finally:
            self.release_slot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "turn_calls": self._turn_calls,
                "max_tool_calls_per_turn": self.config.max_tool_calls_per_turn,
                "total_calls": self._total_calls,
                "total_cost_usd": round(self._total_cost_usd, 6),
                "max_cost_usd": self.config.max_cost_usd,
                "active_calls": self._active_calls,
                "max_concurrent_calls": self.config.max_concurrent_calls,
            }
