from __future__ import annotations

import pytest

from llama_autotune.analysis.scoring import (
    SCORE_CONFIDENCE_PROTOCOL,
    calibrate_confidence_to_score,
    objective_summary,
    score_confidence,
)
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.types import (
    Fidelity,
    TrialOutcome,
    TrialStatus,
    Workload,
    WorkloadMetrics,
)
from tests.helpers import capabilities, make_config


def _metric(name: str, gen: float, pp: float, ttfr: float, reps: int = 2) -> WorkloadMetrics:
    return WorkloadMetrics(
        workload=name,
        prompt_tokens_requested=1024,
        prompt_tps=pp,
        generation_tps=gen,
        ttfr_ms=ttfr,
        correctness_passed=True,
        raw={
            "selected_benchmark": {
                "tg_req_throughput": {"values": [gen] * reps},
                "pp_req_throughput": {"values": [pp] * reps},
                "ttfr": {"values": [ttfr] * reps},
            }
        },
    )


def test_post18_resource_factor_scales_composite_confidence(tmp_path):
    config = make_config(tmp_path / "model.gguf")
    workloads = config.workloads[:2]
    metrics = [
        _metric(workloads[0].name, 50.0, 1200.0, 900.0),
        _metric(workloads[1].name, 48.0, 1300.0, 3000.0),
    ]
    baseline = {
        workloads[0].name: _metric(workloads[0].name, 25.0, 900.0, 1200.0),
        workloads[1].name: _metric(workloads[1].name, 24.0, 950.0, 4200.0),
    }
    raw = score_confidence(metrics, workloads, baseline=baseline, seed=7)
    adjusted = score_confidence(
        metrics,
        workloads,
        baseline=baseline,
        resource_factors={"memory_headroom": 0.5, "thermal": 1.0},
        seed=7,
    )
    assert adjusted.median == pytest.approx(raw.median * 0.5)
    assert adjusted.low == pytest.approx(raw.low * 0.5)
    assert adjusted.high == pytest.approx(raw.high * 0.5)
    assert adjusted.repetitions == raw.repetitions


def test_post42_compatibility_calibration_does_not_move_dispersion():
    from llama_autotune.optimizer.promotion import ConfidenceScore

    confidence = ConfidenceScore(median=1.6, low=1.5, high=1.7, repetitions=2)
    calibrated = calibrate_confidence_to_score(confidence, 1.2)
    assert calibrated.median == pytest.approx(1.6)
    assert calibrated.low == pytest.approx(1.5)
    assert calibrated.high == pytest.approx(1.7)
    assert calibrated.estimate == pytest.approx(1.2)
    assert calibrated.repetitions == 2


def test_post18_objective_summary_ignores_zero_weight_workload():
    scored = Workload("short", 1024, 64, 1.0, Fidelity.SMOKE, "english")
    sentinel = Workload("sentinel", 65536, 64, 0.0, Fidelity.SMOKE, "long-document")
    summary = objective_summary(
        [
            _metric("short", 50.0, 1200.0, 900.0),
            _metric("sentinel", 500.0, 5000.0, 10.0),
        ],
        (scored, sentinel),
    )
    assert summary["generation_tps"] == pytest.approx(50.0)
    assert summary["prompt_tps"] == pytest.approx(1200.0)
    assert summary["ttfr_ms"] == pytest.approx(900.0)


def test_post18_objective_diversity_preserves_generation_record(tmp_path):
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.completed.clear()

    from dataclasses import replace

    incumbent_candidate = replace(optimizer._initial_candidates()[0], fidelity=Fidelity.CORE)
    incumbent = TrialOutcome(
        status=TrialStatus.PROMOTED,
        trial_id=100,
        score=1.7,
        resource_summary={
            "score_components": {"short": 1.7},
            "objective_summary": {
                "generation_tps": 50.0,
                "prompt_tps": 1300.0,
                "ttfr_ms": 10000.0,
            },
        },
    )
    optimizer.completed.append((incumbent_candidate, incumbent))

    row_like = TrialOutcome(
        status=TrialStatus.COMPLETED,
        trial_id=101,
        score=1.15,
        resource_summary={
            "score_components": {"short": 1.1},
            "objective_summary": {
                "generation_tps": 63.0,
                "prompt_tps": 670.0,
                "ttfr_ms": 20000.0,
            },
        },
    )
    assert optimizer._is_diversity_winner(row_like, Fidelity.CORE) is True


def test_score_confidence_protocol_requires_a_strict_baseline():
    assert SCORE_CONFIDENCE_PROTOCOL == "independent-side-estimator-bootstrap-v4-dispersion"


def test_post18_recovers_balanced_pruned_objective_diversity(tmp_path):
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    optimizer.completed.clear()

    from dataclasses import replace

    baseline = replace(optimizer._initial_candidates()[0], fidelity=Fidelity.CORE)
    optimizer.completed.append(
        (
            baseline,
            TrialOutcome(
                status=TrialStatus.PROMOTED,
                trial_id=200,
                score=1.7,
                resource_summary={
                    "score_components": {"short": 1.7},
                    "objective_summary": {
                        "generation_tps": 50.0,
                        "prompt_tps": 1300.0,
                        "ttfr_ms": 10000.0,
                    },
                    "disqualifications": [],
                    "sequential_pruning": {"pruned": False},
                },
            ),
        )
    )
    row_candidate = replace(
        baseline,
        reason=baseline.reason,
        parent_trial_id=14,
        parameters={**baseline.parameters, "split_mode": "row", "tensor_split": None},
    )
    optimizer.completed.append(
        (
            row_candidate,
            TrialOutcome(
                status=TrialStatus.PRUNED,
                trial_id=201,
                score=1.15,
                resource_summary={
                    "score_components": {"short": 1.1},
                    "objective_summary": {
                        "generation_tps": 63.0,
                        "prompt_tps": 670.0,
                        "ttfr_ms": 20000.0,
                    },
                    "disqualifications": [],
                    "sequential_pruning": {"pruned": False},
                },
            ),
        )
    )
    recovered = optimizer.recover_objective_diversity_promotions()
    assert len(recovered) == 1
    assert recovered[0]["source_trial_id"] == 201
    assert recovered[0]["to_fidelity"] == int(Fidelity.EXTENDED)
    queued = list(optimizer.queue)
    assert len(queued) == 1
    assert queued[0].reason.value == "pareto_diversification"
    assert queued[0].fidelity == Fidelity.EXTENDED
