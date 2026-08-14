from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from llama_autotune.benchmark.benchy_adapter import parse_benchy_report
from llama_autotune.errors import BenchmarkError
from llama_autotune.types import Fidelity, Workload

FIXTURE = Path(__file__).parent / "fixtures" / "llama_benchy_0_4_0_cached.json"


def cached_workload(new_prompt: int = 256, generation: int = 64) -> Workload:
    return Workload(
        "cached",
        new_prompt,
        generation,
        1.0,
        Fidelity.CORE,
        "english",
        workload_type="cached_short_followup",
        cached_prefix_tokens=32768,
        new_prompt_tokens=new_prompt,
        cache_reuse_expected=True,
    )


def report() -> dict[str, object]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_protocol_completion_without_runtime_telemetry_is_unconfirmed() -> None:
    metric = parse_benchy_report(
        report(),
        cached_workload(),
        expected_concurrency=1,
        cache_evidence_policy="protocol",
    )
    evidence = metric.raw["cache_evidence"]
    assert metric.correctness_passed
    assert evidence["prefix_cache_protocol_completed"]
    assert evidence["cache_reuse_status"] == "unconfirmed"
    assert not evidence["cache_semantic_valid"]
    assert not evidence["cache_reuse_inferred"]
    assert not evidence["direct_cache_telemetry_available"]
    assert evidence["direct_cache_hit_tokens"] is None
    assert not evidence["cache_reuse_confirmed"]
    assert evidence["cache_evidence_source"] == "unavailable"


def test_strict_direct_fails_without_direct_tokens() -> None:
    metric = parse_benchy_report(
        report(),
        cached_workload(),
        expected_concurrency=1,
        cache_evidence_policy="strict_direct",
    )
    assert metric.correctness_passed
    assert metric.correctness_failure_reason is None
    assert not metric.raw["cache_evidence"]["cache_semantic_valid"]


def test_direct_tokens_confirm_reuse() -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    rows[2]["cache_hit_tokens"] = 32768
    rows[2]["uncached_prompt_tokens"] = 256
    metric = parse_benchy_report(
        value,
        cached_workload(),
        expected_concurrency=1,
        cache_evidence_policy="strict_direct",
    )
    assert metric.correctness_passed
    assert metric.raw["cache_evidence"]["cache_reuse_confirmed"]


def test_newly_evaluated_tokens_strongly_infer_reuse() -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    rows[2]["newly_evaluated_tokens"] = 256
    metric = parse_benchy_report(
        value,
        cached_workload(),
        expected_concurrency=1,
        cache_evidence_policy="protocol",
    )
    evidence = metric.raw["cache_evidence"]
    assert metric.correctness_passed
    assert evidence["cache_reuse_status"] == "inferred"
    assert evidence["cache_semantic_valid"]
    assert not evidence["cache_reuse_confirmed"]


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("missing-prefill", "missing"),
        ("missing-followup", "matching raw workload"),
        ("mismatched-depth", "matching raw workload"),
        ("failed-prefill", "did not complete"),
        ("failed-followup", "did not complete"),
    ],
)
def test_protocol_failures(mutation: str, reason: str) -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    if mutation == "missing-prefill":
        value["benchmarks"] = [
            row
            for row in rows
            if not (row.get("prompt_size") == 256 and row.get("is_context_prefill_phase") is True)
        ]
    elif mutation == "missing-followup":
        value["benchmarks"] = [
            row
            for row in rows
            if not (row.get("prompt_size") == 256 and row.get("is_context_prefill_phase") is False)
        ]
    elif mutation == "mismatched-depth":
        rows[2]["context_size"] = 16384
    elif mutation == "failed-prefill":
        rows[0]["error"] = "request failed"
    elif mutation == "failed-followup":
        rows[2]["error"] = "request failed"
    try:
        metric = parse_benchy_report(
            value,
            cached_workload(),
            expected_concurrency=1,
        )
    except BenchmarkError as exc:
        assert reason in str(exc)
    else:
        assert not metric.correctness_passed
        assert reason in (metric.correctness_failure_reason or "")


def test_multiple_cached_workloads_pair_only_same_case_and_ignore_order() -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    value["benchmarks"] = list(reversed(copy.deepcopy(rows)))
    short = parse_benchy_report(value, cached_workload(), expected_concurrency=1)
    medium = parse_benchy_report(
        value,
        cached_workload(4096, 128),
        expected_concurrency=1,
    )
    assert short.prompt_tokens_actual == 256
    assert medium.prompt_tokens_actual == 4096
    assert short.correctness_passed and medium.correctness_passed
    assert short.raw["cache_evidence"]["cache_reuse_status"] == "unconfirmed"
    assert medium.raw["cache_evidence"]["cache_reuse_status"] == "unconfirmed"


def test_metric_semantics_are_explicit_and_total_latency_is_null() -> None:
    metric = parse_benchy_report(report(), cached_workload(), expected_concurrency=1)
    assert metric.ttfr_ms == 20
    assert metric.estimated_prompt_processing_ms == 18
    assert metric.e2e_ttft_ms == 25
    assert metric.ttft_ms is None
    assert metric.total_request_latency_ms is None
    assert metric.metric_schema_version == 3


def test_invalid_unit_and_nonfinite_value_are_rejected() -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    rows[2]["ttfr"] = {"mean": 20, "unit": "fortnights"}
    rows[2]["est_ppt"] = {"mean": float("nan"), "unit": "ms"}
    metric = parse_benchy_report(value, cached_workload(), expected_concurrency=1)
    assert metric.ttfr_ms is None
    assert metric.estimated_prompt_processing_ms is None
