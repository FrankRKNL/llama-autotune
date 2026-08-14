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
    candidate: Candidate,
    *,
    trial_id: int,
    score: float,
    status: TrialStatus = TrialStatus.PROMOTED,
) -> None:
    optimizer.completed.append(
        (
            candidate,
            TrialOutcome(status=status, trial_id=trial_id, score=score),
        )
    )


def _live_standard_shape(optimizer: RacingOptimizer):
    base = optimizer._initial_candidates()[1]

    f1_baseline_parent = replace(
        base,
        fidelity=Fidelity.CORE,
        reason=ProposalReason.BASELINE,
    )
    layer_parent = replace(
        base,
        parameters={**base.parameters, "split_mode": "layer", "tensor_split": [0.5, 0.5]},
        fidelity=Fidelity.SMOKE,
        reason=ProposalReason.BRANCH_SEED,
    )
    row_parent = replace(
        base,
        parameters={**base.parameters, "split_mode": "row", "tensor_split": None},
        fidelity=Fidelity.SMOKE,
        reason=ProposalReason.BRANCH_SEED,
    )

    _record(optimizer, f1_baseline_parent, trial_id=2, score=1.0)
    _record(optimizer, layer_parent, trial_id=4, score=1.724285442937618, status=TrialStatus.COMPLETED)
    _record(optimizer, row_parent, trial_id=5, score=1.1717)

    f2_baseline = Candidate(
        parameters=dict(f1_baseline_parent.parameters),
        reason=ProposalReason.BASELINE,
        parent_trial_id=2,
        fidelity=Fidelity.EXTENDED,
    )
    f1_layer = Candidate(
        parameters=dict(layer_parent.parameters),
        reason=ProposalReason.PROMOTION,
        parent_trial_id=4,
        fidelity=Fidelity.CORE,
    )
    f1_row = Candidate(
        parameters=dict(row_parent.parameters),
        reason=ProposalReason.PROMOTION,
        parent_trial_id=5,
        fidelity=Fidelity.CORE,
    )
    return f2_baseline, f1_layer, f1_row


def test_post37_standard_phase_entry_prefers_branch_promotions_before_f2_baseline(tmp_path):
    optimizer = _optimizer(tmp_path)
    f2_baseline, f1_layer, f1_row = _live_standard_shape(optimizer)
    optimizer.queue.extend([f2_baseline, f1_layer, f1_row])

    result = optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=120.0,
        durable_pending_authoritative=True,
    )
    ordered = list(optimizer.queue)

    # The exact pressure threshold is config-dependent; strategic branch
    # continuations stay protected in either regime.
    assert ordered[:3] == [f1_layer, f1_row, f2_baseline]


def test_post37_branch_promotion_remains_protected_after_first_f1_triggers_budget_pressure(tmp_path):
    optimizer = _optimizer(tmp_path)
    f2_baseline, f1_layer, f1_row = _live_standard_shape(optimizer)
    optimizer.queue.extend([f2_baseline, f1_layer, f1_row])

    first = optimizer.propose_frontier(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=120.0,
    )
    assert first == f1_layer

    # Simulate the layer F1 completing and earning a deeper F2 promotion.  At this
    # point STANDARD has spent roughly one F1 candidate, which turns the historic
    # two-F2-cost pressure signal on.  The still-unvalidated row branch must remain
    # ahead of both the old F2 baseline and the newly-earned F2 layer child.
    optimizer.observe(
        first,
        TrialOutcome(
            status=TrialStatus.PROMOTED,
            trial_id=14,
            score=1.4,
        ),
    )
    optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=109.5,
        durable_pending_authoritative=True,
    )
    ordered = list(optimizer.queue)

    assert ordered[0] == f1_row
    assert any(
        item.fidelity == Fidelity.EXTENDED and item.parent_trial_id == 14
        for item in ordered[1:]
    )
    assert any(item.fidelity == Fidelity.EXTENDED for item in ordered[1:])


def test_post37_does_not_change_post20_pressure_rule_for_ordinary_nonbranch_f1_tail(tmp_path):
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]

    f0_ordinary = replace(base, fidelity=Fidelity.SMOKE, reason=ProposalReason.ADAPTIVE_REFINEMENT)
    f1_incumbent = replace(base, fidelity=Fidelity.CORE, reason=ProposalReason.ADAPTIVE_REFINEMENT)
    _record(optimizer, f0_ordinary, trial_id=16, score=1.5)
    _record(optimizer, f1_incumbent, trial_id=35, score=1.7)

    ordinary_f1 = Candidate(
        parameters=dict(f0_ordinary.parameters),
        reason=ProposalReason.PROMOTION,
        parent_trial_id=16,
        fidelity=Fidelity.CORE,
    )
    protected_f2 = Candidate(
        parameters=dict(f1_incumbent.parameters),
        reason=ProposalReason.PROMOTION,
        parent_trial_id=35,
        fidelity=Fidelity.EXTENDED,
    )
    optimizer.queue.extend([ordinary_f1, protected_f2])

    optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=62.5,
        durable_pending_authoritative=True,
    )
    assert list(optimizer.queue)[0] == protected_f2
