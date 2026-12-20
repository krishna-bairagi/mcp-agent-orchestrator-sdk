"""Tests for OpenTelemetry-compatible tracing, W3C traceparent, trees, and OTLP export."""

from __future__ import annotations

import json

import pytest

from mcp_orchestrator.tracing import Span, SpanStatus, TraceCollector, TraceContext


def test_w3c_traceparent_generation_parsing_and_validation() -> None:
    root = TraceContext.new_root()
    header = root.to_traceparent()
    parsed = TraceContext.from_traceparent(header)
    assert parsed == root
    assert header.startswith("00-")
    assert header.endswith("-01")

    child = root.child()
    assert child.trace_id == root.trace_id
    assert child.span_id != root.span_id

    for bad in [
        "invalid-header",
        "ff-" + "a" * 32 + "-" + "b" * 16 + "-01",
        "00-" + "0" * 32 + "-" + "b" * 16 + "-01",
        "00-" + "a" * 32 + "-" + "0" * 16 + "-01",
        "00-" + "A" * 32 + "-" + "b" * 16 + "-01",  # uppercase invalid per W3C spec
    ]:
        with pytest.raises(ValueError):
            TraceContext.from_traceparent(bad)


def test_parent_child_span_tree_and_exception_capture() -> None:
    collector = TraceCollector(service_name="test-agent-service")
    root_ctx = TraceContext.new_root()

    with collector.start_span("agent.turn", parent=root_ctx, attributes={"turn": 1}) as turn_span:
        with collector.start_span(
            "mcp.tool.call", parent=turn_span, attributes={"mcp.tool.name": "search.web"}
        ) as ok_span:
            ok_span.add_event("cache.miss", {"key": "q1"})

        with (
            pytest.raises(RuntimeError),
            collector.start_span(
                "mcp.tool.call", parent=turn_span, attributes={"mcp.tool.name": "payments.quote"}
            ),
        ):
            raise RuntimeError("boom")

    tree = collector.build_span_tree(root_ctx.trace_id)
    assert len(tree) == 1
    assert tree[0]["name"] == "agent.turn"
    assert len(tree[0]["children"]) == 2
    statuses = {child["attributes"]["mcp.tool.name"]: child["status"] for child in tree[0]["children"]}
    assert statuses == {"search.web": "OK", "payments.quote": "ERROR"}


def test_latency_percentiles_and_otlp_json_export() -> None:
    collector = TraceCollector(service_name="sla-svc")
    trace_id = "a" * 32

    # Record deterministic spans with exact durations: 10ms, 20ms, ..., 100ms
    for idx in range(1, 11):
        start = idx * 1_000_000_000
        end = start + idx * 10_000_000  # idx * 10 ms
        span = Span(
            name="mcp.tool.call",
            trace_id=trace_id,
            span_id=f"{idx:016x}",
            start_time_ns=start,
            end_time_ns=end,
            attributes={"mcp.tool.name": "search.web", "mcp.attempts": 1, "mcp.ok": idx <= 8},
            status=SpanStatus.ERROR if idx > 8 else SpanStatus.OK,
        )
        collector.record_span(span)

    summary = collector.summarize(span_name="mcp.tool.call")
    assert summary.total_spans == 10
    assert summary.error_spans == 2
    assert pytest.approx(summary.error_rate, rel=1e-6) == 0.2
    assert pytest.approx(summary.latency_p50_ms, rel=1e-6) == 55.0
    assert pytest.approx(summary.latency_p90_ms, rel=1e-6) == 91.0
    assert pytest.approx(summary.latency_p99_ms, rel=1e-6) == 99.1
    assert pytest.approx(summary.latency_mean_ms, rel=1e-6) == 55.0
    assert pytest.approx(summary.latency_max_ms, rel=1e-6) == 100.0
    assert "search.web" in summary.by_tool

    otlp_str = collector.export_otlp_json_str()
    otlp = json.loads(otlp_str)
    res_spans = otlp["resourceSpans"][0]
    assert res_spans["resource"]["attributes"] == [
        {"key": "service.name", "value": {"stringValue": "sla-svc"}}
    ]
    exported_spans = res_spans["scopeSpans"][0]["spans"]
    assert len(exported_spans) == 10
    assert exported_spans[0]["traceId"] == trace_id
    assert exported_spans[0]["status"]["code"] == 1
    assert exported_spans[-1]["status"]["code"] == 2
