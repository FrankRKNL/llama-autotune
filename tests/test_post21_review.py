from __future__ import annotations

from dataclasses import replace

import pytest

from llama_autotune.optimizer.racing import RacingOptimizer, _candidate_fingerprint
from llama_autotune.optimizer.sequential import evaluate_objective_lane_prune
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
)
from tests.helpers import capabilities, make_config


def _optimizer(tmp_path) -> RacingOptimizer:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    optimizer.completed.clear()
    optimizer.observed_trial_ids.clear()
    return optimizer


def _confidence(median: float, low: float, high: float, repetitions: int = 3) -> dict:
    return {
        "median": median,
        "low": low,
        "high": high,
        "repetitions": repetitions,
    }


def test_post21_generation_lane_survives_balanced_tradeoff() -> None:
    decision = evaluate_objective_lane_prune(
        candidate_objectives={
            "generation_tps": 60.2193,
            "prompt_tps": 387.9591,
            "ttfr_ms": 14318.45,
        },
        frontier_objectives={
            "generation_tps": 48.4374,
            "prompt_tps": 787.5869,
            "ttfr_ms": 7151.85,
        },
        repetitions=2,
        minimum_repetitions=2,
        practical_fraction=0.01,
        latency_metric="ttfr_ms",
    )
    assert decision.prune is False
    assert decision.objective_lane == "generation_tps"
    assert decision.mode == "objective-lane:generation_tps"
    assert decision.candidate_objective == pytest.approx(60.2193)


def test_post21_generation_lane_can_still_be_pruned_when_it_loses_frontier() -> None:
    decision = evaluate_objective_lane_prune(
        candidate_objectives={
            "generation_tps": 44.0,
            "prompt_tps": 380.0,
            "ttfr_ms": 15000.0,
        },
        frontier_objectives={
            "generation_tps": 50.0,
            "prompt_tps": 800.0,
            "ttfr_ms": 7000.0,
        },
        repetitions=2,
        minimum_repetitions=2,
        practical_fraction=0.01,
        latency_metric="ttfr_ms",
    )
    assert decision.prune is True
    assert decision.objective_lane == "generation_tps"
    assert "lost protected generation_tps lane" in (decision.reason or "")


def test_post21_final_race_does_not_balanced_prune_objective_winner(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = replace(optimizer._initial_candidates()[0], fidelity=Fidelity.EXTENDED)
    incumbent = TrialOutcome(
        status=TrialStatus.PROMOTED,
        trial_id=38,
        score=1.3969,
        resource_summary={
            "score_confidence": _confidence(1.3969, 1.3706, 1.4181),
            "objective_summary": {
                "generation_tps": 48.4374,
                "prompt_tps": 787.5869,
                "ttfr_ms": 7151.85,
            },
            "score_components": {},
        },
    )
    optimizer.completed.append((base, incumbent))

    row = Candidate(
        parameters={**base.parameters, "split_mode": "row", "tensor_split": None},
        reason=ProposalReason.PARETO_DIVERSIFICATION,
        parent_trial_id=36,
        fidelity=Fidelity.EXTENDED,
    )
    outcome = TrialOutcome(
        status=TrialStatus.COMPLETED,
        trial_id=40,
        score=1.0925,
        resource_summary={
            "score_confidence": _confidence(1.0925, 1.0855, 1.0994),
            "objective_summary": {
                "generation_tps": 60.2193,
                "prompt_tps": 387.9591,
                "ttfr_ms": 14318.45,
            },
            "score_components": {},
        },
    )

    optimizer.observe(row, outcome)

    assert outcome.status is TrialStatus.PROMOTED
    queued = list(optimizer.queue)
    assert len(queued) == 1
    assert queued[0].fidelity is Fidelity.FINALIST
    assert queued[0].reason is ProposalReason.PARETO_DIVERSIFICATION
    assert queued[0].parent_trial_id == 40


def test_post21_recovers_sequentially_pruned_pareto_at_same_fidelity(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = replace(optimizer._initial_candidates()[0], fidelity=Fidelity.EXTENDED)
    optimizer.completed.append(
        (
            base,
            TrialOutcome(
                status=TrialStatus.PROMOTED,
                trial_id=38,
                score=1.3969,
                resource_summary={
                    "objective_summary": {
                        "generation_tps": 48.4374,
                        "prompt_tps": 787.5869,
                        "ttfr_ms": 7151.85,
                    },
                    "score_components": {},
                },
            ),
        )
    )
    row = Candidate(
        parameters={**base.parameters, "split_mode": "row", "tensor_split": None},
        reason=ProposalReason.PARETO_DIVERSIFICATION,
        parent_trial_id=36,
        fidelity=Fidelity.EXTENDED,
    )
    optimizer.completed.append(
        (
            row,
            TrialOutcome(
                status=TrialStatus.PRUNED,
                trial_id=39,
                score=1.0925,
                resource_summary={
                    "objective_summary": {
                        "generation_tps": 60.2193,
                        "prompt_tps": 387.9591,
                        "ttfr_ms": 14318.45,
                    },
                    "score_components": {},
                    "sequential_pruning": {
                        "pruned": True,
                        "mode": "confidence-bound",
                    },
                    "disqualifications": [
                        "sequential pruning: candidate optimistic score bound is below "
                        "incumbent pessimistic bound"
                    ],
                },
            ),
        )
    )
    optimizer.seen.add(_candidate_fingerprint(row))

    recovered = optimizer.recover_sequentially_pruned_diversity_continuations()

    assert recovered == [
        {
            "source_trial_id": 39,
            "fidelity": int(Fidelity.EXTENDED),
            "reason": "pareto_continuation",
            "objective_summary": {
                "generation_tps": 60.2193,
                "prompt_tps": 387.9591,
                "ttfr_ms": 14318.45,
            },
        }
    ]
    queued = list(optimizer.queue)
    assert len(queued) == 1
    assert queued[0].reason is ProposalReason.PARETO_CONTINUATION
    assert queued[0].fidelity is Fidelity.EXTENDED
    assert queued[0].parent_trial_id == 39
    assert _candidate_fingerprint(queued[0]) == _candidate_fingerprint(row)


def test_post21_recovery_is_idempotent_when_same_fingerprint_succeeded(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = replace(optimizer._initial_candidates()[0], fidelity=Fidelity.EXTENDED)
    row = Candidate(
        parameters={**base.parameters, "split_mode": "row", "tensor_split": None},
        reason=ProposalReason.PARETO_DIVERSIFICATION,
        parent_trial_id=36,
        fidelity=Fidelity.EXTENDED,
    )
    optimizer.completed.extend(
        [
            (
                base,
                TrialOutcome(
                    status=TrialStatus.PROMOTED,
                    trial_id=38,
                    score=1.4,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 48.0,
                            "prompt_tps": 780.0,
                            "ttfr_ms": 7100.0,
                        }
                    },
                ),
            ),
            (
                row,
                TrialOutcome(
                    status=TrialStatus.PRUNED,
                    trial_id=39,
                    score=1.09,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 60.0,
                            "prompt_tps": 390.0,
                            "ttfr_ms": 14300.0,
                        },
                        "sequential_pruning": {"pruned": True},
                        "disqualifications": ["sequential pruning: old balanced gate"],
                    },
                ),
            ),
            (
                replace(row, reason=ProposalReason.PARETO_CONTINUATION, parent_trial_id=39),
                TrialOutcome(
                    status=TrialStatus.PROMOTED,
                    trial_id=40,
                    score=1.1,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 60.5,
                            "prompt_tps": 389.0,
                            "ttfr_ms": 14200.0,
                        }
                    },
                ),
            ),
        ]
    )

    assert optimizer.recover_sequentially_pruned_diversity_continuations() == []
    assert list(optimizer.queue) == []
