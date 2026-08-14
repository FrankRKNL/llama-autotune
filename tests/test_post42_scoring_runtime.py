from __future__ import annotations

from types import SimpleNamespace

import pytest

from llama_autotune.analysis.scoring import (
    UNCERTAINTY_KIND,
    MissingRequiredEvidence,
    prepare_metrics_for_scoring,
    score_confidence,
    score_metrics,
)
from llama_autotune.benchmark.protocol_cost import BenchmarkProtocolContract
from llama_autotune.benchmark.workloads import planned_workload_prompt_tokens
from llama_autotune.config.schema import SafetySettings, StressSettings
from llama_autotune.runtime.endpoint import (
    calculate_near_full_prompt,
    calculate_near_full_token_plan,
)
from llama_autotune.telemetry.sampler import (
    ThermalThresholds,
    assess_gpu_thermal_policy,
    gpu_state,
)
from llama_autotune.types import Fidelity, Workload, WorkloadMetrics
from llama_autotune.validation.stress import assess_stress_samples


def _metric(
    name: str,
    generation: list[float],
    prompt: list[float],
    latency: list[float],
) -> WorkloadMetrics:
    return WorkloadMetrics(
        workload=name,
        prompt_tokens_requested=1024,
        generation_tps=sum(generation) / len(generation),
        prompt_tps=sum(prompt) / len(prompt),
        ttfr_ms=sum(latency) / len(latency),
        correctness_passed=True,
        raw={
            "selected_benchmark": {
                "tg_req_throughput": {"values": generation},
                "pp_req_throughput": {"values": prompt},
                "ttfr": {"values": latency},
            }
        },
    )


def test_uncertainty_recomputes_point_estimator_and_labels_dispersion() -> None:
    workload = Workload("w", 1024, 64, 1.0, Fidelity.SMOKE, "english")
    candidate = _metric("w", [20, 30, 40], [100, 120, 140], [80, 100, 120])
    baseline = _metric("w", [10, 20, 30], [70, 80, 90], [130, 150, 170])
    point = score_metrics([candidate], (workload,), baseline={"w": baseline}).score
    uncertainty = score_confidence(
        [candidate], (workload,), baseline={"w": baseline}, seed=9, draws=4000
    )
    expected = ((30 / 20) * (120 / 80) * (150 / 100)) ** (1 / 3)
    assert point == pytest.approx(expected)
    assert uncertainty.estimate == pytest.approx(point)
    assert uncertainty.uncertainty_kind == UNCERTAINTY_KIND
    assert uncertainty.coverage_claim is False
    assert uncertainty.low < uncertainty.high


def test_uncertainty_represents_baseline_with_unequal_sample_depth() -> None:
    workload = Workload("w", 1024, 64, 1.0, Fidelity.SMOKE, "english")
    candidate = _metric("w", [20], [100], [100])
    baseline = _metric("w", [8, 10, 14], [70, 100, 160], [80, 100, 140])
    uncertainty = score_confidence(
        [candidate], (workload,), baseline={"w": baseline}, seed=17, draws=2000
    )
    # The old index-paired/min-length implementation always selected baseline
    # index zero here. Independent baseline resampling retains its uncertainty.
    assert uncertainty.repetitions == 1
    assert uncertainty.low < uncertainty.high


def test_missing_required_workload_and_metric_fail_closed() -> None:
    required_a = Workload("a", 1024, 64, 0.5, Fidelity.SMOKE, "english")
    required_b = Workload("b", 2048, 64, 0.5, Fidelity.CORE, "english")
    metric_a = _metric("a", [10], [100], [100])
    with pytest.raises(MissingRequiredEvidence, match="b:workload"):
        score_metrics(
            [metric_a],
            (required_a, required_b),
            baseline={"a": metric_a},
            fidelity=Fidelity.CORE,
        )

    incomplete = _metric("a", [10], [100], [100])
    incomplete.ttfr_ms = None
    with pytest.raises(MissingRequiredEvidence, match="ttfr_ms"):
        score_metrics([incomplete], (required_a,), baseline={"a": metric_a})


def test_optional_workload_has_explicit_coverage_floor() -> None:
    required = Workload("required", 1024, 64, 0.7, Fidelity.SMOKE, "english")
    optional = Workload("optional", 2048, 64, 0.3, Fidelity.SMOKE, "english", required=False)
    metric = _metric("required", [10], [100], [100])
    scored = score_metrics(
        [metric],
        (required, optional),
        baseline={"required": metric},
        minimum_workload_coverage=0.7,
    )
    assert scored.required_workload_coverage == pytest.approx(0.7)
    with pytest.raises(MissingRequiredEvidence, match="coverage"):
        score_metrics(
            [metric],
            (required, optional),
            baseline={"required": metric},
            minimum_workload_coverage=0.8,
        )


def test_cache_fallback_is_not_scored_as_cache_specific_evidence() -> None:
    ordinary = Workload("ordinary", 1024, 64, 0.8, Fidelity.SMOKE, "english")
    cached = Workload(
        "cached",
        256,
        64,
        0.2,
        Fidelity.SMOKE,
        "english",
        prefix_cached=True,
        workload_type="cached_append",
        cached_prefix_tokens=32768,
        new_prompt_tokens=256,
        cache_reuse_expected=True,
        required=False,
    )
    ordinary_metric = _metric("ordinary", [20], [200], [50])
    ordinary_baseline = _metric("ordinary", [10], [100], [100])
    cached_metric = _metric("cached", [100], [1000], [10])
    cached_metric.raw["cache_evidence"] = {
        "cache_reuse_status": "fallback",
        "cache_semantic_valid": False,
        "scoring_disposition": "ordinary_full_context_only",
    }
    cached_baseline = _metric("cached", [10], [100], [100])
    cached_baseline.raw["cache_evidence"] = dict(cached_metric.raw["cache_evidence"])
    scored = score_metrics(
        [ordinary_metric, cached_metric],
        (ordinary, cached),
        baseline={"ordinary": ordinary_baseline, "cached": cached_baseline},
    )
    assert set(scored.components) == {"ordinary"}
    assert scored.required_workload_coverage == pytest.approx(0.8)


def test_mad_policy_changes_the_actual_point_estimator() -> None:
    workload = Workload("w", 1024, 64, 1.0, Fidelity.SMOKE, "english")
    candidate = _metric(
        "w",
        [9, 10, 11, 1000],
        [90, 100, 110, 120],
        [110, 100, 90, 80],
    )
    baseline = _metric("w", [10, 10, 10, 10], [100, 100, 100, 100], [100, 100, 100, 100])
    raw_score = score_metrics([candidate], (workload,), baseline={"w": baseline}).score
    robust = score_metrics(
        [candidate],
        (workload,),
        baseline={"w": baseline},
        outlier_policy="mad",
    )
    prepared = prepare_metrics_for_scoring([candidate], outlier_policy="mad")
    assert prepared.excluded_indices == {"w": (3,)}
    assert robust.excluded_outliers == 1
    assert robust.score < raw_score
    assert robust.score == pytest.approx(1.0)


def test_thermal_policy_checks_junction_independently_of_edge() -> None:
    state = gpu_state(
        {
            "rocm": {
                "value": {
                    "card0": {
                        "Temperature (Sensor edge) (C)": 64,
                        "Temperature (Sensor junction) (C)": 106,
                        "Temperature (Sensor memory) (C)": 82,
                    }
                }
            }
        }
    )
    assert state["card0"]["temperature_c"] == 106
    result = assess_gpu_thermal_policy(
        state,
        ThermalThresholds(edge_c=85, junction_c=105, memory_c=95),
    )
    assert not result.passed
    assert "junction" in result.violations[0]


def test_safety_settings_expose_distinct_maximum_and_cooldown_thresholds() -> None:
    settings = SafetySettings(
        max_gpu_edge_temperature_c=84,
        max_gpu_junction_temperature_c=104,
        max_gpu_memory_temperature_c=94,
        cooldown_gpu_edge_temperature_c=70,
        cooldown_gpu_junction_temperature_c=88,
        cooldown_gpu_memory_temperature_c=78,
    )
    assert settings.maximum_thermal_thresholds() == ThermalThresholds(84, 104, 94)
    assert settings.cooldown_thermal_thresholds() == ThermalThresholds(70, 88, 78)


def test_missing_thermal_sensor_is_explicit_and_optionally_fail_closed() -> None:
    states = {"card0": {"temperature_edge_c": 65.0, "temperature_c": 65.0}}
    permissive = assess_gpu_thermal_policy(
        states,
        ThermalThresholds(edge_c=85, junction_c=105, memory_c=95),
    )
    assert permissive.passed
    assert permissive.unavailable_by_gpu["card0"] == ("junction", "memory")
    strict = assess_gpu_thermal_policy(
        states,
        ThermalThresholds(edge_c=85, junction_c=105, memory_c=95),
        require_all_sensors=True,
    )
    assert not strict.passed


def test_stress_qualification_uses_sensor_specific_thermal_policy() -> None:
    result = assess_stress_samples(
        [
            {
                "elapsed_seconds": 0,
                "stable_checkpoint": True,
                "temperature_by_gpu": {"card0": 106.0},
                "temperature_edge_by_gpu": {"card0": 70.0},
                "temperature_junction_by_gpu": {"card0": 106.0},
                "temperature_memory_by_gpu": {"card0": 80.0},
            }
        ],
        StressSettings(),
        completed_cycles=5,
        restart_cycles=3,
        duration_minutes=30,
        request_failures=0,
        unexpected_server_restarts=0,
        memory_reclaimed_after_restart=True,
        near_full_completed_successfully=2,
    )
    assert not result["passed"]
    assert result["failures"] == ["card0 junction temperature 106.0 C exceeds 105.0 C"]
    assert result["thermal_policy_assessment"]["observed_by_gpu"]["card0"] == {
        "edge": 70.0,
        "junction": 106.0,
        "memory": 80.0,
    }


def test_near_full_planner_and_runtime_share_one_token_contract() -> None:
    parameters = {
        "context_size": 262144,
        "generation_tokens": 512,
        "template_overhead": 11,
        "special_tokens": 3,
        "safety_margin": 512,
        "target_utilization": 0.98,
    }
    plan = calculate_near_full_token_plan(**parameters)
    assert calculate_near_full_prompt(**parameters) == plan.target_prompt_tokens
    assert plan.target_prompt_tokens == int(262144 * 0.98)
    assert plan.planned_total_tokens == plan.target_prompt_tokens + 512

    config = SimpleNamespace(
        immutable=SimpleNamespace(ctx_size=262144),
        near_full_context=SimpleNamespace(
            target_utilization=0.98,
            required_special_tokens=3,
            safety_margin_tokens=512,
        ),
    )
    workload = Workload(
        "near-full",
        0,
        512,
        0.1,
        Fidelity.NEAR_FULL,
        "long-document",
        qualification_gate=True,
        target_utilization=0.98,
    )
    # The configured planning call uses zero template overhead until discovery;
    # in this utilization-bound contract the measured 11-token overhead cannot
    # change the target. Both routes therefore produce the exact same request.
    assert planned_workload_prompt_tokens(config, workload) == plan.target_prompt_tokens
    assert planned_workload_prompt_tokens(
        config, workload, template_overhead=11
    ) == plan.target_prompt_tokens


def test_near_full_template_overhead_changes_hard_bound_identically() -> None:
    config = SimpleNamespace(
        immutable=SimpleNamespace(ctx_size=4096),
        near_full_context=SimpleNamespace(
            target_utilization=1.0,
            required_special_tokens=32,
            safety_margin_tokens=64,
        ),
    )
    workload = Workload(
        "near-full-boundary",
        0,
        512,
        0.1,
        Fidelity.NEAR_FULL,
        "long-document",
        qualification_gate=True,
        target_utilization=1.0,
    )
    plan = calculate_near_full_token_plan(
        context_size=4096,
        generation_tokens=512,
        template_overhead=128,
        special_tokens=32,
        safety_margin=64,
        target_utilization=1.0,
    )
    assert plan.target_prompt_tokens == 3360
    assert planned_workload_prompt_tokens(
        config, workload, template_overhead=128
    ) == plan.target_prompt_tokens
    assert planned_workload_prompt_tokens(config, workload) == 3488


def test_resolved_workload_prompt_is_authoritative_for_physical_cost() -> None:
    from tests.test_cache_evidence_and_cost import _cost_config

    cost_config = _cost_config()
    workload = next(item for item in cost_config.workloads if item.name == "short")
    ordinary = BenchmarkProtocolContract(
        protocol="test-runtime-prompt-v1",
        main_warmup_runs=0,
        cache_prefill_probe_tokens=1,
    )
    resolved = BenchmarkProtocolContract(
        protocol="test-runtime-prompt-v1",
        main_warmup_runs=0,
        cache_prefill_probe_tokens=1,
        workload_prompt_tokens=workload.prompt_tokens + 19,
    )
    from llama_autotune.benchmark.workloads import workload_cost_breakdown

    normal_cost = workload_cost_breakdown(
        cost_config, Fidelity.SMOKE, workload, protocol_contract=ordinary
    )
    resolved_cost = workload_cost_breakdown(
        cost_config, Fidelity.SMOKE, workload, protocol_contract=resolved
    )
    assert resolved_cost.physical_tokens_reserved - normal_cost.physical_tokens_reserved == 19


def test_near_full_contract_validates_all_reserves() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_near_full_token_plan(
            context_size=4096,
            generation_tokens=128,
            template_overhead=-1,
            special_tokens=0,
            safety_margin=64,
            target_utilization=0.9,
        )
    with pytest.raises(ValueError, match="consume the complete context"):
        calculate_near_full_token_plan(
            context_size=4096,
            generation_tokens=2048,
            template_overhead=1024,
            special_tokens=512,
            safety_margin=512,
            target_utilization=0.9,
        )


def test_comparison_marker_treats_invalid_optional_cache_as_optional_coverage() -> None:
    from llama_autotune.optimizer.racing import build_comparison_evidence

    required = Workload("required", 1024, 64, 0.8, Fidelity.SMOKE, "english")
    cached = Workload(
        "cached",
        256,
        64,
        0.2,
        Fidelity.SMOKE,
        "english",
        prefix_cached=True,
        workload_type="cached_append",
        cached_prefix_tokens=32768,
        new_prompt_tokens=256,
        cache_reuse_expected=True,
        required=False,
    )
    good = _metric("required", [10, 11, 12], [100, 101, 102], [100, 99, 98])
    good.raw["_measurement_runs"] = 3
    invalid_cache = _metric("cached", [30, 31, 32], [300, 301, 302], [30, 29, 28])
    invalid_cache.raw["_measurement_runs"] = 3
    invalid_cache.raw["cache_evidence"] = {
        "cache_reuse_status": "fallback",
        "cache_semantic_valid": False,
    }
    benchmark = SimpleNamespace(
        repetitions_for=lambda fidelity: 3,
        minimum_comparable_workload_coverage=0.8,
    )
    config = SimpleNamespace(workloads=(required, cached), benchmark=benchmark)
    evidence = build_comparison_evidence(
        config, Fidelity.EXTENDED, [good, invalid_cache]
    )
    assert evidence["comparable"]
    assert evidence["comparable_workload_coverage"] == pytest.approx(0.8)
    assert evidence["semantically_unusable_optional_workloads"] == ["cached"]
    assert evidence["missing_required_workloads"] == []

    config.benchmark.minimum_comparable_workload_coverage = 0.81
    blocked = build_comparison_evidence(
        config, Fidelity.EXTENDED, [good, invalid_cache]
    )
    assert not blocked["comparable"]
    assert blocked["reason"] == "insufficient-comparable-workload-coverage"
