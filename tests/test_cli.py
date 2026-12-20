"""Tests for the CLI multi-agent orchestration simulation harness."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from mcp_orchestrator.cli import format_markdown_report, main, run_simulation_async


def test_50_turn_simulation_exercises_all_guardrails_and_failover(tmp_path: Path) -> None:
    otlp_path = tmp_path / "otlp_traces.json"
    report = asyncio.run(run_simulation_async(turns=50, seed=42, otlp_out=otlp_path))

    assert report.turns == 50
    assert report.succeeded_primary > 0
    assert report.succeeded_after_retry > 0
    assert report.succeeded_via_fallback > 0
    assert report.schema_rejections > 0
    assert report.security_blocks > 0
    assert report.budget_blocks > 0
    assert report.circuit_trips >= 1
    assert report.unhandled_failures == 0
    assert report.jsonrpc_checks_passed == 3
    assert report.otlp_span_count > 50

    assert otlp_path.exists()
    otlp_data = json.loads(otlp_path.read_text(encoding="utf-8"))
    assert "resourceSpans" in otlp_data
    assert len(otlp_data["resourceSpans"][0]["scopeSpans"][0]["spans"]) == report.otlp_span_count

    markdown = format_markdown_report(report)
    assert "# MCP Agent Orchestrator — Telemetry & SLA Report" in markdown
    assert "payments.billing_quote" in markdown
    assert "Effective SLA (Valid Calls Fulfilled) | 100.0%" in markdown


def test_cli_main_markdown_and_json_modes(capsys: pytest.CaptureFixture[str]) -> None:
    rc_md = main(["--turns", "20", "--seed", "7"])
    assert rc_md == 0
    md_out = capsys.readouterr().out
    assert "## Executive Summary" in md_out
    assert "## BM25 Capability Discovery Showcase" in md_out

    rc_json = main(["--turns", "20", "--seed", "7", "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["turns"] == 20
    assert payload["unhandled_failures"] == 0
    assert payload["jsonrpc_checks_passed"] == 3
