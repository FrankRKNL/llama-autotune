from __future__ import annotations

from dataclasses import replace

from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus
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
    return optimizer


def _record(
    optimizer: RacingOptimizer,
    *,
    trial_id: int,
    score: float,
    fidelity: Fidelity = Fidelity.CORE,
    status: TrialStatus = TrialStatus.PROMOTED,
) -> Candidate:
    candidate = replace(
        optimizer._initial_candidates()[1],
        fidelity=fidelity,
        parent_trial_id=None,
    )
    optimizer.completed.append(
        (candidate, TrialOutcome(status=status, trial_id=trial_id, score=score))
    )
    return candidate


def _queued(
    base: Candidate,
    *,
    reason: ProposalReason,
    fidelity: Fidelity,
    parent: int | None,
    split_mode: str | None = None,
) -> Candidate:
    parameters = dict(base.parameters)
    if split_mode is not None:
        parameters["split_mode"] = split_mode
        if split_mode == "row":
            parameters["tensor_split"] = None
    return Candidate(
        parameters=parameters,
        reason=reason,
        parent_trial_id=parent,
        fidelity=fidelity,
    )


def test_post19_prioritizes_incumbent_pareto_and_baseline_before_f1_tail(tmp_path):
    optimizer = _optimizer(tmp_path)
    base = _record(optimizer, trial_id=32, score=1.0)
    _record(optimizer, trial_id=33, score=1.18)
    _record(optimizer, trial_id=35, score=1.70)
    _record(
        optimizer,
        trial_id=36,
        score=1.15,
        status=TrialStatus.PRUNED,
    )
    _record(optimizer, trial_id=16, score=1.30)

    optimizer.queue.extend(
        [
            _queued(
                base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.CORE,
                parent=16,
            ),
            _queued(
                base,
                reason=ProposalReason.BASELINE,
                fidelity=Fidelity.EXTENDED,
                parent=32,
            ),
            _queued(
                base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.EXTENDED,
                parent=33,
            ),
            _queued(
                base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.EXTENDED,
                parent=35,
                split_mode="layer",
            ),
            _queued(
                base,
                reason=ProposalReason.PARETO_DIVERSIFICATION,
                fidelity=Fidelity.EXTENDED,
                parent=36,
                split_mode="row",
            ),
            _queued(
                base,
                reason=ProposalReason.ORDERED_NEIGHBOR,
                fidelity=Fidelity.SMOKE,
                parent=16,
            ),
        ]
    )

    result = optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=72.0,
    )
    queue = list(optimizer.queue)

    assert result["budget_pressure"] is True
    # The baseline and ordinary F2 promotions have the same effective runtime
    # identity as the incumbent F2 promotion, so post24 queue compaction keeps
    # only the highest-priority copy.
    assert [item.parent_trial_id for item in queue] == [35, 36, 16, 16]
    assert result["dropped_duplicates"] == 2
    assert queue[0].reason == ProposalReason.PROMOTION
    assert queue[1].reason == ProposalReason.PARETO_DIVERSIFICATION
    assert queue[2].fidelity == Fidelity.CORE
    assert all(item.fidelity > Fidelity.SMOKE for item in queue[:-1])


def test_post19_propose_cannot_starve_f2_incumbent_behind_f1_promotions(tmp_path):
    optimizer = _optimizer(tmp_path)
    base = _record(optimizer, trial_id=35, score=1.70)
    for trial_id in range(16, 31):
        _record(optimizer, trial_id=trial_id, score=1.0 + trial_id / 1000)
        optimizer.queue.append(
            _queued(
                base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.CORE,
                parent=trial_id,
            )
        )
    optimizer.queue.append(
        _queued(
            base,
            reason=ProposalReason.PROMOTION,
            fidelity=Fidelity.EXTENDED,
            parent=35,
            split_mode="layer",
        )
    )

    candidate = optimizer.propose(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=72.0,
    )

    assert candidate is not None
    assert candidate.fidelity == Fidelity.EXTENDED
    assert candidate.parent_trial_id == 35


def test_post19_budget_pressure_is_explicit_and_not_a_hard_gate(tmp_path):
    optimizer = _optimizer(tmp_path)
    base = _record(optimizer, trial_id=35, score=1.70)
    expensive = _queued(
        base,
        reason=ProposalReason.PROMOTION,
        fidelity=Fidelity.EXTENDED,
        parent=35,
    )
    optimizer.queue.append(expensive)

    result = optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=1.0,
    )

    assert result["budget_pressure"] is True
    assert list(optimizer.queue) == [expensive]
    assert optimizer.propose(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=1.0,
    ) == expensive


def test_post20_budget_pressure_finishes_f2_frontier_before_f0_incumbent_f1_child(tmp_path):
    optimizer = _optimizer(tmp_path)

    f0_base = _record(
        optimizer,
        trial_id=16,
        score=1.52,
        fidelity=Fidelity.SMOKE,
    )
    f1_base = _record(
        optimizer,
        trial_id=32,
        score=1.00,
        fidelity=Fidelity.CORE,
    )
    _record(
        optimizer,
        trial_id=33,
        score=1.18,
        fidelity=Fidelity.CORE,
    )
    _record(
        optimizer,
        trial_id=35,
        score=1.70,
        fidelity=Fidelity.CORE,
    )
    _record(
        optimizer,
        trial_id=36,
        score=1.15,
        fidelity=Fidelity.CORE,
        status=TrialStatus.PRUNED,
    )

    optimizer.queue.extend(
        [
            _queued(
                f0_base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.CORE,
                parent=16,
                split_mode="layer",
            ),
            _queued(
                f1_base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.EXTENDED,
                parent=35,
                split_mode="layer",
            ),
            _queued(
                f1_base,
                reason=ProposalReason.PARETO_DIVERSIFICATION,
                fidelity=Fidelity.EXTENDED,
                parent=36,
                split_mode="row",
            ),
            _queued(
                f1_base,
                reason=ProposalReason.BASELINE,
                fidelity=Fidelity.EXTENDED,
                parent=32,
            ),
            _queued(
                f1_base,
                reason=ProposalReason.PROMOTION,
                fidelity=Fidelity.EXTENDED,
                parent=33,
                split_mode="layer",
            ),
        ]
    )

    result = optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=62.5,
    )
    queue = list(optimizer.queue)

    assert result["budget_pressure"] is True
    assert [item.parent_trial_id for item in queue] == [35, 36, 16]
    assert result["dropped_duplicates"] == 2
    assert queue[0].fidelity == Fidelity.EXTENDED
    assert queue[1].reason == ProposalReason.PARETO_DIVERSIFICATION
    assert queue[2].fidelity == Fidelity.CORE
