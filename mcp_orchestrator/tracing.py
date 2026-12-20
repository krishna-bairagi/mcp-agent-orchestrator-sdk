"""OpenTelemetry-compatible lightweight tracing and latency rollup.

Provides W3C ``traceparent`` context propagation, parent-child span trees,
exact percentile latency & error-rate summarization (P50 / P90 / P99), and
OTLP/JSON export without requiring external collector daemons or heavy SDKs.
"""

from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

_TRACEPARENT_RE = re.compile(r"^([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_ALL_ZERO_TRACE_ID = "0" * 32
_ALL_ZERO_SPAN_ID = "0" * 16


class SpanStatus(str, Enum):
    """OTel-compatible span completion status."""

    UNSET = "UNSET"
    OK = "OK"
    ERROR = "ERROR"

    @property
    def otlp_code(self) -> int:
        return {
            SpanStatus.UNSET: 0,
            SpanStatus.OK: 1,
            SpanStatus.ERROR: 2,
        }[self]


_SPAN_KIND_OTLP: dict[str, int] = {
    "INTERNAL": 1,
    "SERVER": 2,
    "CLIENT": 3,
    "PRODUCER": 4,
    "CONSUMER": 5,
}


def _generate_trace_id() -> str:
    while True:
        tid = secrets.token_hex(16)
        if tid != _ALL_ZERO_TRACE_ID:
            return tid


def _generate_span_id() -> str:
    while True:
        sid = secrets.token_hex(8)
        if sid != _ALL_ZERO_SPAN_ID:
            return sid


@dataclass(frozen=True, slots=True)
class TraceContext:
    """W3C Trace Context (``traceparent``) carrier."""

    trace_id: str
    span_id: str
    trace_flags: str = "01"
    version: str = "00"

    def __post_init__(self) -> None:
        if len(self.version) != 2 or not re.fullmatch(r"[0-9a-f]{2}", self.version) or self.version == "ff":
            raise ValueError(f"Invalid W3C traceparent version: {self.version!r}")
        if not re.fullmatch(r"[0-9a-f]{32}", self.trace_id) or self.trace_id == _ALL_ZERO_TRACE_ID:
            raise ValueError(f"Invalid trace_id: {self.trace_id!r}")
        if not re.fullmatch(r"[0-9a-f]{16}", self.span_id) or self.span_id == _ALL_ZERO_SPAN_ID:
            raise ValueError(f"Invalid span_id: {self.span_id!r}")
        if not re.fullmatch(r"[0-9a-f]{2}", self.trace_flags):
            raise ValueError(f"Invalid trace_flags: {self.trace_flags!r}")

    @classmethod
    def new_root(cls, *, sampled: bool = True) -> TraceContext:
        return cls(
            trace_id=_generate_trace_id(),
            span_id=_generate_span_id(),
            trace_flags="01" if sampled else "00",
        )

    def child(self) -> TraceContext:
        return TraceContext(
            trace_id=self.trace_id,
            span_id=_generate_span_id(),
            trace_flags=self.trace_flags,
            version=self.version,
        )

    def to_traceparent(self) -> str:
        return f"{self.version}-{self.trace_id}-{self.span_id}-{self.trace_flags}"

    @classmethod
    def from_traceparent(cls, header: str) -> TraceContext:
        if not isinstance(header, str):
            raise ValueError("traceparent header must be a string")
        cleaned = header.strip()
        match = _TRACEPARENT_RE.match(cleaned)
        if not match:
            raise ValueError(f"Malformed W3C traceparent header: {header!r}")
        version, trace_id, span_id, flags = match.groups()
        return cls(trace_id=trace_id, span_id=span_id, trace_flags=flags, version=version)


@dataclass(frozen=True, slots=True)
class SpanEvent:
    """Timestamped event recorded inside a span."""

    name: str
    timestamp_ns: int
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_otlp_dict(self) -> dict[str, Any]:
        return {
            "timeUnixNano": str(self.timestamp_ns),
            "name": self.name,
            "attributes": _encode_otlp_attributes(self.attributes),
        }


def _encode_otlp_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_encode_otlp_value(v) for v in value]}}
    return {"stringValue": str(value)}


def _encode_otlp_attributes(attributes: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"key": str(k), "value": _encode_otlp_value(v)} for k, v in sorted(attributes.items())]


@dataclass
class Span:
    """Single execution span in a distributed multi-agent trace."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    kind: str = "INTERNAL"
    start_time_ns: int = field(default_factory=time.time_ns)
    end_time_ns: int | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[SpanEvent] = field(default_factory=list)
    status: SpanStatus = SpanStatus.UNSET
    status_message: str = ""

    @property
    def context(self) -> TraceContext:
        return TraceContext(trace_id=self.trace_id, span_id=self.span_id)

    @property
    def traceparent(self) -> str:
        return self.context.to_traceparent()

    @property
    def duration_ms(self) -> float:
        end = self.end_time_ns if self.end_time_ns is not None else time.time_ns()
        return max(0.0, (end - self.start_time_ns) / 1_000_000.0)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        self.events.append(
            SpanEvent(
                name=name,
                timestamp_ns=time.time_ns(),
                attributes=dict(attributes) if attributes else {},
            )
        )

    def set_status(self, status: SpanStatus, message: str = "") -> None:
        self.status = status
        self.status_message = message

    def record_exception(self, exc: BaseException) -> None:
        self.set_status(SpanStatus.ERROR, str(exc))
        self.add_event(
            "exception",
            {
                "exception.type": type(exc).__name__,
                "exception.message": str(exc),
            },
        )

    def end(self, end_time_ns: int | None = None) -> None:
        if self.end_time_ns is None:
            self.end_time_ns = end_time_ns if end_time_ns is not None else time.time_ns()

    def to_otlp_dict(self) -> dict[str, Any]:
        end_ns = self.end_time_ns if self.end_time_ns is not None else self.start_time_ns
        payload: dict[str, Any] = {
            "traceId": self.trace_id,
            "spanId": self.span_id,
            "name": self.name,
            "kind": _SPAN_KIND_OTLP.get(self.kind.upper(), 1),
            "startTimeUnixNano": str(self.start_time_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": _encode_otlp_attributes(self.attributes),
            "events": [ev.to_otlp_dict() for ev in self.events],
            "status": {
                "code": self.status.otlp_code,
                "message": self.status_message,
            },
        }
        if self.parent_span_id is not None:
            payload["parentSpanId"] = self.parent_span_id
        return payload


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


@dataclass(frozen=True, slots=True)
class ToolTelemetry:
    """Aggregated SLA statistics for a single tool."""

    tool_name: str
    calls: int
    errors: int
    error_rate: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    latency_max_ms: float


@dataclass(frozen=True, slots=True)
class TelemetrySummary:
    """Global latency and reliability rollup across collected spans."""

    total_spans: int
    error_spans: int
    error_rate: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    latency_max_ms: float
    by_tool: dict[str, ToolTelemetry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_spans": self.total_spans,
            "error_spans": self.error_spans,
            "error_rate": round(self.error_rate, 6),
            "latency_p50_ms": round(self.latency_p50_ms, 3),
            "latency_p90_ms": round(self.latency_p90_ms, 3),
            "latency_p99_ms": round(self.latency_p99_ms, 3),
            "latency_mean_ms": round(self.latency_mean_ms, 3),
            "latency_max_ms": round(self.latency_max_ms, 3),
            "by_tool": {
                name: {
                    "calls": stats.calls,
                    "errors": stats.errors,
                    "error_rate": round(stats.error_rate, 6),
                    "latency_p50_ms": round(stats.latency_p50_ms, 3),
                    "latency_p90_ms": round(stats.latency_p90_ms, 3),
                    "latency_p99_ms": round(stats.latency_p99_ms, 3),
                    "latency_mean_ms": round(stats.latency_mean_ms, 3),
                    "latency_max_ms": round(stats.latency_max_ms, 3),
                }
                for name, stats in self.by_tool.items()
            },
        }


class TraceCollector:
    """Thread-safe in-memory OTel span collector with tree building and OTLP export."""

    def __init__(self, *, service_name: str = "mcp-agent-orchestrator-sdk") -> None:
        self.service_name = service_name
        self._lock = threading.RLock()
        self._spans: list[Span] = []

    def record_span(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()

    @property
    def spans(self) -> list[Span]:
        with self._lock:
            return list(self._spans)

    @contextmanager
    def start_span(
        self,
        name: str,
        *,
        parent: TraceContext | Span | str | None = None,
        attributes: Mapping[str, Any] | None = None,
        kind: str = "INTERNAL",
    ) -> Iterator[Span]:
        """Start a span linked to an optional parent context or W3C traceparent."""
        parent_ctx: TraceContext | None = None
        if isinstance(parent, Span):
            parent_ctx = parent.context
        elif isinstance(parent, TraceContext):
            parent_ctx = parent
        elif isinstance(parent, str):
            parent_ctx = TraceContext.from_traceparent(parent)

        if parent_ctx is not None:
            trace_id = parent_ctx.trace_id
            parent_span_id: str | None = parent_ctx.span_id
            span_id = _generate_span_id()
        else:
            root = TraceContext.new_root()
            trace_id = root.trace_id
            parent_span_id = None
            span_id = root.span_id

        span = Span(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            kind=kind,
            attributes=dict(attributes) if attributes else {},
        )
        try:
            yield span
        except BaseException as exc:
            span.record_exception(exc)
            raise
        else:
            if span.status == SpanStatus.UNSET:
                span.set_status(SpanStatus.OK)
        finally:
            span.end()
            self.record_span(span)

    def get_trace(self, trace_id: str) -> list[Span]:
        with self._lock:
            return [s for s in self._spans if s.trace_id == trace_id]

    def build_span_tree(self, trace_id: str) -> list[dict[str, Any]]:
        """Build a hierarchical parent-child tree for a given ``trace_id``."""
        trace_spans = self.get_trace(trace_id)
        nodes: dict[str, dict[str, Any]] = {}
        for s in trace_spans:
            nodes[s.span_id] = {
                "span_id": s.span_id,
                "parent_span_id": s.parent_span_id,
                "name": s.name,
                "status": s.status.value,
                "duration_ms": round(s.duration_ms, 3),
                "attributes": dict(s.attributes),
                "children": [],
            }

        roots: list[dict[str, Any]] = []
        for s in trace_spans:
            node = nodes[s.span_id]
            if s.parent_span_id and s.parent_span_id in nodes:
                nodes[s.parent_span_id]["children"].append(node)
            else:
                roots.append(node)
        return roots

    def summarize(self, *, span_name: str | None = None) -> TelemetrySummary:
        """Compute latency P50/P90/P99 and error rates across recorded spans."""
        with self._lock:
            selected = [s for s in self._spans if span_name is None or s.name == span_name]

        latencies = sorted(s.duration_ms for s in selected)
        total = len(selected)
        errors = sum(1 for s in selected if s.status == SpanStatus.ERROR)

        grouped: dict[str, list[Span]] = {}
        for s in selected:
            tool_key = s.attributes.get("mcp.tool.name")
            if isinstance(tool_key, str) and tool_key:
                grouped.setdefault(tool_key, []).append(s)

        by_tool: dict[str, ToolTelemetry] = {}
        for tool_name, tool_spans in sorted(grouped.items()):
            t_lats = sorted(s.duration_ms for s in tool_spans)
            t_calls = len(tool_spans)
            t_errs = sum(1 for s in tool_spans if s.status == SpanStatus.ERROR)
            by_tool[tool_name] = ToolTelemetry(
                tool_name=tool_name,
                calls=t_calls,
                errors=t_errs,
                error_rate=(t_errs / t_calls) if t_calls else 0.0,
                latency_p50_ms=_percentile(t_lats, 50.0),
                latency_p90_ms=_percentile(t_lats, 90.0),
                latency_p99_ms=_percentile(t_lats, 99.0),
                latency_mean_ms=(sum(t_lats) / t_calls) if t_calls else 0.0,
                latency_max_ms=t_lats[-1] if t_lats else 0.0,
            )

        return TelemetrySummary(
            total_spans=total,
            error_spans=errors,
            error_rate=(errors / total) if total else 0.0,
            latency_p50_ms=_percentile(latencies, 50.0),
            latency_p90_ms=_percentile(latencies, 90.0),
            latency_p99_ms=_percentile(latencies, 99.0),
            latency_mean_ms=(sum(latencies) / total) if total else 0.0,
            latency_max_ms=latencies[-1] if latencies else 0.0,
            by_tool=by_tool,
        )

    def export_otlp_json(self, *, service_name: str | None = None) -> dict[str, Any]:
        """Export recorded spans in standard OTLP/JSON ``ExportTraceServiceRequest`` format."""
        svc = service_name or self.service_name
        with self._lock:
            encoded_spans = [s.to_otlp_dict() for s in self._spans]
        return {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": _encode_otlp_attributes({"service.name": svc}),
                    },
                    "scopeSpans": [
                        {
                            "scope": {
                                "name": "mcp_orchestrator",
                                "version": "0.1.0",
                            },
                            "spans": encoded_spans,
                        }
                    ],
                }
            ]
        }

    def export_otlp_json_str(self, *, service_name: str | None = None, indent: int | None = 2) -> str:
        return json.dumps(self.export_otlp_json(service_name=service_name), indent=indent)
