# MCP Agent Orchestrator SDK

[![CI](https://github.com/krishna-bairagi/mcp-agent-orchestrator-sdk/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/mcp-agent-orchestrator-sdk/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dependencies: Zero](https://img.shields.io/badge/dependencies-zero%20(stdlib)-brightgreen.svg)](pyproject.toml)

A lightweight, **zero-dependency**, async-ready Python SDK for orchestrating **Model Context Protocol (MCP)** tools across multi-agent systems safely in production.

Built for real-world LLM & LangGraph/agentic deployments where untrusted model-generated tool calls must pass strict **JSON Schema validation**, **prompt-injection & path-traversal sanitization**, **turn/cost/concurrency budgets**, **token-bucket rate limits**, **per-tool circuit breakers with automatic fallback routing**, **exponential-backoff retries**, and **OpenTelemetry (OTLP/W3C `traceparent`) observability** — without requiring external daemons or heavyweight runtime dependencies.

<p align="center">
  <img src="assets/demo.gif" alt="MCP Agent Orchestrator SDK 50-turn multi-agent simulation demo" width="900" />
</p>

## One-Command Try & Install

Run the 50-turn multi-agent simulation immediately with [`uvx`](https://docs.astral.sh/uv/) (zero clone required):

```bash
uvx --from git+https://github.com/krishna-bairagi/mcp-agent-orchestrator-sdk.git mcp-orchestrator
```

Or install directly via `pip`:

```bash
pip install git+https://github.com/krishna-bairagi/mcp-agent-orchestrator-sdk.git
mcp-orchestrator
```

---

## Architecture

```mermaid
flowchart LR
    Agent["Multi-Agent Runtime / LLM"] -->|"JSON-RPC 2.0 or SDK Call"| Handler["MCPProtocolHandler / MCPAgentRouter"]
    Agent -->|"discover_tools(query, top_k)"| BM25["BM25ToolIndex\n(Capability Discovery)"]

    subgraph Guardrails["Pre-Execution Guardrails (Fail-Fast)"]
        direction TB
        Payload["Payload Size Check\n(max_payload_bytes)"]
        Schema["Zero-Dep JSON Schema Validator\n(strict bool != int, nested paths)"]
        Sanitizer["ArgumentSanitizer\n(Path Traversal & Prompt Injection)"]
        Budget["TurnBudgetTracker\n(max_calls, max_cost_usd, concurrency)"]
        Payload --> Schema --> Sanitizer --> Budget
    end

    Handler --> Guardrails

    subgraph Resilience["Per-Tool Resilience Engine"]
        direction TB
        RateLimit["TokenBucketRateLimiter"]
        CB["CircuitBreaker\n(CLOSED -> OPEN -> HALF_OPEN)"]
        Retry["RetryPolicy + Timeout\n(Exponential Backoff)"]
        RateLimit --> CB --> Retry
    end

    Guardrails --> Resilience

    Retry -->|"Healthy / Recovered"| Primary["Primary MCP Tool\n(server.tool)"]
    CB -->|"OPEN / Probe Exhausted"| Fallback["Fallback MCP Tool\n(Cycle-Safe Failover)"]
    RateLimit -->|"Rate Limited"| Fallback
    Retry -->|"Retries Exhausted"| Fallback

    Handler -.->|"W3C traceparent + Parent/Child Spans"| OTel["TraceCollector\n(P50/P90/P99 + OTLP JSON Export)"]
```

---

## Key Capabilities

| Module | Responsibilities |
| --- | --- |
| [`mcp_orchestrator/protocol.py`](mcp_orchestrator/protocol.py) | Typed MCP JSON-RPC 2.0 messages (`JSONRPCRequest`, `JSONRPCResponse`, `JSONRPCError`, `ToolSpec`, `ToolCall`, `ToolResult`, `ResourceSpec`), canonical deterministic JSON serialization, and `MCPProtocolHandler` (`initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`). |
| [`mcp_orchestrator/schema.py`](mcp_orchestrator/schema.py) | Zero-dependency JSON Schema Draft 2020-12 validator (`validate_tool_arguments`) supporting union `type`s (strictly rejecting `bool` as `integer`/`number`), `required`, `properties`, `additionalProperties`, JSON-type-aware `enum`/`const`, numeric & string bounds, array constraints, `anyOf`/`oneOf`/`allOf`, structured JSONPath error details, and optional Pydantic v2 / dataclass interop. |
| [`mcp_orchestrator/resilience.py`](mcp_orchestrator/resilience.py) | Per-tool monotonic-clock `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN` with probe budget), `TokenBucketRateLimiter`, `TurnBudgetTracker` (per-turn call cap, cumulative USD cost ceiling, payload byte limit, concurrency slot enforcement), and recursive `ArgumentSanitizer`. |
| [`mcp_orchestrator/router.py`](mcp_orchestrator/router.py) | `MCPAgentRouter`: multi-server namespaced registry (`server.tool`), Okapi `BM25ToolIndex` capability discovery (`discover_tools`), async & sync dispatch with timeout enforcement, exponential-backoff retries, and cycle-safe fallback tool routing. |
| [`mcp_orchestrator/tracing.py`](mcp_orchestrator/tracing.py) | OpenTelemetry-compatible `TraceCollector`, `TraceContext` (W3C `traceparent` generation & strict validation), parent-child span trees, P50/P90/P99 latency & error-rate rollup, and standard OTLP/JSON export. |
| [`mcp_orchestrator/cli.py`](mcp_orchestrator/cli.py) | Scriptable 50-turn multi-agent simulation & SLA benchmark (`python -m mcp_orchestrator.cli`) generating Markdown or JSON telemetry reports and OTLP trace artifacts. |

---

## Quickstart

### Installation

```bash
git clone https://github.com/krishna-bairagi/mcp-agent-orchestrator-sdk.git
cd mcp-agent-orchestrator-sdk
pip install -e ".[dev]"
```

### Multi-Server Tool Routing, Discovery, Failover & Tracing

```python
import asyncio
from mcp_orchestrator import (
    CircuitBreakerConfig,
    GuardrailConfig,
    MCPAgentRouter,
    MCPProtocolHandler,
    RetryPolicy,
    TraceContext,
)

router = MCPAgentRouter(
    default_timeout_seconds=3.0,
    default_circuit_breaker=CircuitBreakerConfig(
        failure_threshold=3,
        recovery_timeout_seconds=15.0,
        half_open_max_calls=1,
    ),
    default_retry_policy=RetryPolicy(max_retries=2, base_delay_seconds=0.05),
    guardrails=GuardrailConfig(
        max_tool_calls_per_turn=8,
        max_cost_usd=0.50,
        max_payload_bytes=32_768,
        max_concurrent_calls=4,
    ),
)


@router.tool(
    name="billing_quote",
    server="payments",
    description="Compute live enterprise billing quote and invoice pricing",
    tags=("payments", "billing", "pricing"),
    estimated_cost_usd=0.005,
    fallback_tool="payments.cached_quote",
    input_schema={
        "type": "object",
        "required": ["account_id", "units"],
        "additionalProperties": False,
        "properties": {
            "account_id": {"type": "string", "pattern": r"^acct_[0-9a-z]+$"},
            "units": {"type": "integer", "minimum": 1, "maximum": 100000},
        },
    },
)
async def billing_quote(account_id: str, units: int) -> dict:
    return {"source": "live", "account_id": account_id, "total_usd": round(units * 0.04, 2)}


@router.tool(
    name="cached_quote",
    server="payments",
    description="Fallback cached billing tariff calculator",
    tags=("payments", "billing", "fallback"),
    estimated_cost_usd=0.001,
    input_schema={
        "type": "object",
        "required": ["account_id", "units"],
        "properties": {
            "account_id": {"type": "string"},
            "units": {"type": "integer", "minimum": 1},
        },
    },
)
async def cached_quote(account_id: str, units: int) -> dict:
    return {"source": "cache", "account_id": account_id, "total_usd": round(units * 0.04, 2)}


async def main() -> None:
    # 1. Capability-based BM25 tool discovery
    matches = router.discover_tools("enterprise invoice pricing", top_k=2)
    print("Top tool:", matches[0].qualified_name, "score:", matches[0].score)

    # 2. Traced tool execution with W3C traceparent
    root_ctx = TraceContext.new_root()
    result = await router.call_tool_async(
        "payments.billing_quote",
        {"account_id": "acct_1024", "units": 250},
        trace_context=root_ctx,
    )
    print("Result:", result.structured_content, "Trace:", result.metadata["traceparent"])

    # 3. Serve over JSON-RPC 2.0 MCP wire protocol
    handler = MCPProtocolHandler(router)
    rpc_response = await handler.handle_request_async(
        {
            "jsonrpc": "2.0",
            "id": "req-1",
            "method": "tools/list",
            "params": {"server": "payments"},
        }
    )
    assert rpc_response is not None
    print("Registered tools:", [t["name"] for t in rpc_response.result["tools"]])


asyncio.run(main())
```

---

## Security & Resilience Model

1. **Fail-Fast Validation Before Side Effects:**
   Payload size, strict JSON Schema validation (`True`/`False` are never coerced to `int`/`float`), and recursive security sanitization run *before* acquiring rate-limit tokens or touching the circuit breaker. Malformed LLM calls never pollute downstream health metrics or trigger pointless retries.
2. **Defense-in-Depth Argument Sanitization:**
   `ArgumentSanitizer` walks arbitrary nested dicts/lists to strip unsafe ASCII control characters and block common path-traversal payloads (`../`, `%2e%2e`, null bytes, `/etc/passwd`, `~/.ssh/`) and prompt-injection override directives with exact JSONPath diagnostics.
3. **Monotonic-Clock Per-Tool Circuit Breaker:**
   Each registered tool maintains an isolated `CLOSED -> OPEN -> HALF_OPEN` state machine backed by `time.monotonic()`. Sustained outages trip the breaker cleanly, immediately failing over to `fallback_tool` (with cycle detection) and automatically probing recovery after `recovery_timeout_seconds`.
4. **Atomic Turn, Cost & Concurrency Guardrails:**
   `TurnBudgetTracker` bounds tool calls per agent turn, cumulative USD spend across a session, serialized payload size, and concurrent in-flight executions—releasing primary concurrency slots cleanly prior to fallback failover.
5. **Standards-Based Observability:**
   Every tool call and failover records linked W3C `traceparent` spans with P50/P90/P99 latency summaries and OTLP/JSON export ready for Jaeger, Tempo, Honeycomb, or Datadog ingestion.

---

## CLI Benchmark & Verified Simulation Output

Run the built-in 50-turn multi-agent simulation harness (covering healthy primary calls, JSON Schema rejections, injection/traversal blocks, transient retry recoveries, sustained outage circuit-breaker failover + half-open recovery, turn budget enforcement, BM25 discovery, and JSON-RPC 2.0 verification):

```bash
python -m mcp_orchestrator.cli --turns 50
# Optional: export OTLP JSON traces or structured JSON report
python -m mcp_orchestrator.cli --turns 50 --otlp-out traces.json
python -m mcp_orchestrator.cli --turns 50 --json
```

### Verified Output (`python -m mcp_orchestrator.cli`)

```markdown
# MCP Agent Orchestrator — Telemetry & SLA Report

## Executive Summary

| Metric | Value |
| --- | ---: |
| Simulated Agent Turns | 50 |
| Total Tool Dispatches | 59 |
| Fulfilled — Primary (1st Attempt) | 32 |
| Fulfilled — Recovered via Retry | 4 |
| Fulfilled — Circuit-Breaker Failover | 10 |
| Effective SLA (Valid Calls Fulfilled) | 100.0% |
| Blocked — JSON Schema Violations | 5 |
| Blocked — Security Guardrails (Injection/Traversal) | 5 |
| Blocked — Turn Budget Exceeded | 3 |
| Unhandled Failures | 0 |
| Circuit Breaker Trips | 1 |
| JSON-RPC 2.0 Protocol Checks Passed | 3/3 |

## Latency & Reliability Percentiles (All Tool Spans)

| P50 (ms) | P90 (ms) | P99 (ms) | Mean (ms) | Max (ms) | Span Error Rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.028 | 0.073 | 0.136 | 0.039 | 0.161 | 18.6% |

## Per-Tool Circuit Breaker & Telemetry Breakdown

| Tool | Calls | Errors | P99 (ms) | Circuit State | Trips |
| --- | ---: | ---: | ---: | :---: | ---: |
| `analytics.sql_query` | 4 | 0 | 0.125 | `closed` | 0 |
| `code.run_linter` | 8 | 0 | 0.152 | `closed` | 0 |
| `payments.billing_quote` | 18 | 0 | 0.084 | `closed` | 1 |
| `payments.cached_quote` | 10 | 0 | 0.034 | `closed` | 0 |
| `search.cached_search` | 0 | 0 | 0.000 | `closed` | 0 |
| `search.web_search` | 15 | 7 | 0.090 | `closed` | 0 |
| `workspace.read_file` | 15 | 6 | 0.026 | `closed` | 0 |

## BM25 Capability Discovery Showcase

| Agent Query | Top Discovered Tool | BM25 Score | Runner-Up |
| --- | --- | ---: | --- |
| invoice pricing enterprise billing quote | `payments.billing_quote` | 11.182 | `payments.cached_quote` |
| warehouse sql metrics query | `analytics.sql_query` | 10.796 | `search.cached_search` |
| python lint static analysis | `code.run_linter` | 7.726 | — |

## OpenTelemetry Export

- **Recorded OTLP Spans:** `71`
- **Sample W3C `traceparent`:** `00-2059a5d552b0b0d8cec8454dd7ffeca8-9b91d20c5942cc88-01`
```

---

## Development & Verification

```bash
PYTHONPATH=. pytest -W error -v
ruff check .
ruff format --check .
PYTHONPATH=. python -m mcp_orchestrator.cli
```

## License

MIT License — Copyright (c) 2026 [Krishna Bairagi](https://github.com/krishna-bairagi).
