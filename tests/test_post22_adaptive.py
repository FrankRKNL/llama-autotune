from __future__ import annotations

from dataclasses import replace

from llama_autotune.optimizer.ordered_search import OrderedExplorer
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    RuntimeCapabilities,
    TrialOutcome,
    TrialStatus,
)
from tests.helpers import capabilities, make_config


def _mtp_capabilities() -> RuntimeCapabilities:
    base = capabilities()
    flags = set(base.flags)
    flags.update(
        {
            "--spec-draft-n-max",
            "--spec-draft-p-split",
            "--spec-draft-n-min",
            "--spec-draft-p-min",
        }
    )
    enum_values = dict(base.enum_values)
    enum_values["--split-mode"] = ("none", "layer", "row", "tensor")
    return replace(base, flags=frozenset(flags), enum_values=enum_values)


def _optimizer(tmp_path, *, mtp: bool = True) -> RacingOptimizer:
    config = make_config(tmp_path / "model.gguf")
    runtime = _mtp_capabilities() if mtp else capabilities()
    host = {
        "cpu": {"logical_count": 24},
        "gpu": {"cards": [{}, {}, {}, {}]},
    }
    space = build_search_space(config, runtime, host)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    optimizer.completed.clear()
    optimizer.observed_trial_ids.clear()
    return optimizer


def test_post22_dynamic_batch_follows_direction_then_brackets() -> None:
    explorer = OrderedExplorer(
        (256, 512, 1024, 2048, 4096, 8192, 16384),
        practical_fraction=0.01,
        confirmations=2,
        lower_bound=256,
        upper_bound=16384,
        quantum=256,
    )
    explorer.observe(2048, 1.00)
    explorer.observe(4096, 1.10)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (6144, "directional-expansion")

    explorer.observe(6144, 1.16)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (8192, "directional-expansion")

    explorer.observe(8192, 1.08)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (8192, "regression-confirmation")
    explorer.observe(8192, 1.07)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (7168, "bracket-refinement")


def test_post22_validator_accepts_non_anchor_quantized_batch(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    candidate = optimizer._initial_candidates()[1]
    parameters = {**candidate.parameters, "batch_size": 6144, "ubatch_size": 256}
    assert optimizer.validator.validate(replace(candidate, parameters=parameters)).valid


def test_post22_mtp_numeric_domains_are_truly_adaptive(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    draft = optimizer.search_space.get("mtp_draft_tokens")
    split = optimizer.search_space.get("mtp_p_split")
    assert (draft.lower_bound, draft.upper_bound, draft.quantum) == (1, 64, 1)
    assert (split.lower_bound, split.upper_bound, split.quantum) == (0.0, 1.0, 0.025)
    assert draft.accepts(11)
    assert split.accepts(0.125)


def test_post22_recovers_balanced_and_generation_adaptive_frontiers(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    layer = replace(
        base,
        parameters={
            **base.parameters,
            "split_mode": "layer",
            "batch_size": 4096,
            "ubatch_size": 256,
            "mtp_draft_tokens": 6,
            "mtp_p_split": 0.1,
        },
        fidelity=Fidelity.EXTENDED,
    )
    row = replace(
        layer,
        parameters={**layer.parameters, "split_mode": "row", "tensor_split": None},
    )
    optimizer.completed.extend(
        [
            (
                layer,
                TrialOutcome(
                    TrialStatus.PROMOTED,
                    trial_id=38,
                    score=1.3969,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 48.44,
                            "prompt_tps": 787.59,
                            "ttfr_ms": 7151.8,
                        }
                    },
                ),
            ),
            (
                row,
                TrialOutcome(
                    TrialStatus.PROMOTED,
                    trial_id=40,
                    score=1.10,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 60.22,
                            "prompt_tps": 388.0,
                            "ttfr_ms": 14318.0,
                        }
                    },
                ),
            ),
        ]
    )

    recovered = optimizer.recover_adaptive_frontier_refinements()
    assert recovered
    assert any(item["lane"] == "balanced" for item in recovered)
    assert any(item["lane"] == "generation_tps" for item in recovered)
    assert any(item["parameter"] == "batch_size" for item in recovered)
    assert any(item["parameter"] == "mtp_draft_tokens" for item in recovered)
    assert any(item["parameter"] == "batch_size×ubatch_size" for item in recovered)
    assert any(item["parameter"] == "mtp_draft_tokens×mtp_p_split" for item in recovered)
    assert all(
        item["reason"] in {"adaptive_refinement", "adaptive_interaction"}
        for item in recovered
    )


def test_post22_adaptive_work_beats_old_f1_breadth_but_not_protected_f2(tmp_path) -> None:
    optimizer = _optimizer(tmp_path, mtp=False)
    base = optimizer._initial_candidates()[1]
    optimizer.completed.append(
        (
            replace(base, fidelity=Fidelity.CORE),
            TrialOutcome(TrialStatus.PROMOTED, trial_id=35, score=1.7),
        )
    )
    f2 = Candidate(
        dict(base.parameters),
        ProposalReason.PROMOTION,
        parent_trial_id=35,
        fidelity=Fidelity.EXTENDED,
    )
    adaptive = Candidate(
        {**base.parameters, "batch_size": 6144},
        ProposalReason.ADAPTIVE_REFINEMENT,
        parent_trial_id=35,
        fidelity=Fidelity.SMOKE,
    )
    f1 = Candidate(
        dict(base.parameters),
        ProposalReason.PROMOTION,
        parent_trial_id=16,
        fidelity=Fidelity.CORE,
    )
    optimizer.queue.extend([f1, adaptive, f2])
    optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=1.0,
    )
    ordered = list(optimizer.queue)
    assert ordered[0] == f2
    assert ordered[1] == adaptive
    assert ordered[2] == f1


def test_post22_adaptive_state_roundtrip(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    adaptive = replace(
        base,
        parameters={
            **base.parameters,
            "batch_size": 4096,
            "ubatch_size": 256,
            "mtp_draft_tokens": 6,
            "mtp_p_split": 0.1,
        },
        reason=ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    optimizer.observe(
        adaptive,
        TrialOutcome(TrialStatus.COMPLETED, trial_id=100, score=1.0),
    )
    state = optimizer.state_dict()

    restored = _optimizer(tmp_path / "restored")
    restored.load_state_dict(state)
    assert restored.ordered_explorers
    assert restored.ordered_metadata
    key = next(iter(restored.ordered_explorers))
    explorer = restored.ordered_explorers[key]
    assert explorer.lower_bound is not None
    assert explorer.quantum is not None


def test_post22_keeps_lower_fidelity_pareto_specialist_when_balanced_is_one_stage_ahead(
    tmp_path,
) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    layer = replace(
        base,
        parameters={
            **base.parameters,
            "split_mode": "layer",
            "batch_size": 4096,
            "ubatch_size": 256,
            "mtp_draft_tokens": 6,
            "mtp_p_split": 0.1,
        },
        reason=ProposalReason.PROMOTION,
        fidelity=Fidelity.FINALIST,
    )
    row = replace(
        layer,
        parameters={**layer.parameters, "split_mode": "row", "tensor_split": None},
        reason=ProposalReason.PARETO_DIVERSIFICATION,
        fidelity=Fidelity.EXTENDED,
    )
    optimizer.completed.extend(
        [
            (
                layer,
                TrialOutcome(
                    TrialStatus.PROMOTED,
                    trial_id=41,
                    score=1.42,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 47.5,
                            "prompt_tps": 790.0,
                            "ttfr_ms": 7200.0,
                        }
                    },
                ),
            ),
            (
                row,
                TrialOutcome(
                    TrialStatus.PROMOTED,
                    trial_id=40,
                    score=1.10,
                    resource_summary={
                        "objective_summary": {
                            "generation_tps": 60.2,
                            "prompt_tps": 388.0,
                            "ttfr_ms": 14300.0,
                        }
                    },
                ),
            ),
        ]
    )

    recovered = optimizer.recover_adaptive_frontier_refinements()
    generation = [item for item in recovered if item["lane"] == "generation_tps"]
    assert generation
    assert all(item["source_trial_id"] == 40 for item in generation)


def test_practical_ties_use_one_deterministic_leader_and_honest_reason() -> None:
    explorer = OrderedExplorer(
        (256, 512, 1024, 2048, 4096, 8192, 16384),
        practical_fraction=0.01,
        lower_bound=256,
        upper_bound=16384,
        quantum=256,
    )
    for value in (2048, 4096, 6144):
        explorer.observe(value, 1.0)

    assert explorer.best_value() == 4096
    assert explorer.practical_best_values() == (2048, 4096, 6144)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (3072, "tie-exploration")
    restored = OrderedExplorer.from_state_dict(explorer.state_dict())
    assert restored.best_value() == explorer.best_value()
    assert restored.propose() == proposal


def test_log2_dynamic_domains_probe_multiplicatively(tmp_path) -> None:
    explorer = OrderedExplorer(
        (256, 512, 1024, 2048, 4096, 8192, 16384),
        lower_bound=256,
        upper_bound=16384,
        quantum=256,
        scale="log2",
    )
    assert explorer.neighbor_values(4096) == (2048, 8192)
    explorer.observe(2048, 1.0)
    explorer.observe(4096, 1.1)
    proposal = explorer.propose()
    assert proposal is not None
    assert (proposal.value, proposal.reason) == (8192, "directional-expansion")

    optimizer = _optimizer(tmp_path)
    assert optimizer.search_space.get("batch_size").scale == "log2"
    assert optimizer.search_space.get("ubatch_size").scale == "log2"
    assert optimizer.search_space.get("mtp_draft_tokens").scale == "log2"
    assert optimizer.search_space.get("threads").scale == "linear"


def test_smoke_calibration_baseline_precedes_branch_seeds(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    optimizer.queue.extend(optimizer._initial_candidates())
    proposed = optimizer.propose(max_fidelity=Fidelity.SMOKE)
    assert proposed is not None
    assert proposed.reason == ProposalReason.BASELINE


def test_drift_and_mandatory_branch_work_precede_adaptive_refinement(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    adaptive = replace(
        base,
        parameters={**base.parameters, "batch_size": 4096},
        reason=ProposalReason.ADAPTIVE_REFINEMENT,
    )
    branch = replace(base, reason=ProposalReason.BRANCH_SEED)
    drift = replace(base, reason=ProposalReason.DRIFT_ANCHOR)
    optimizer.queue.extend([adaptive, branch, drift])
    optimizer.prioritize_queue(max_fidelity=Fidelity.EXTENDED)
    reasons = [candidate.reason for candidate in optimizer.queue]
    assert reasons.index(ProposalReason.BRANCH_SEED) < reasons.index(
        ProposalReason.ADAPTIVE_REFINEMENT
    )
    assert reasons.index(ProposalReason.DRIFT_ANCHOR) < reasons.index(
        ProposalReason.ADAPTIVE_REFINEMENT
    )


def test_single_frontier_does_not_fabricate_objective_lanes(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    parent = replace(
        optimizer._initial_candidates()[1],
        parameters={
            **optimizer._initial_candidates()[1].parameters,
            "batch_size": 4096,
            "ubatch_size": 256,
            "mtp_draft_tokens": 8,
            "mtp_p_split": 0.1,
        },
        fidelity=Fidelity.EXTENDED,
    )
    optimizer.completed.append(
        (
            parent,
            TrialOutcome(
                TrialStatus.PROMOTED,
                trial_id=10,
                score=1.2,
                resource_summary={
                    "objective_summary": {
                        "generation_tps": 50.0,
                        "prompt_tps": 500.0,
                        "ttfr_ms": 5000.0,
                    }
                },
            ),
        )
    )

    recovered = optimizer.recover_adaptive_frontier_refinements()
    assert recovered
    assert {item["lane"] for item in recovered} == {"balanced"}


def test_tensor_refinement_queue_is_unique_and_bounded(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    optimizer.queue.clear()
    for index in range(12):
        first = 0.10 + index * 0.01
        split = (first, 0.20, 0.30, 0.50 - index * 0.01)
        optimizer.queue.append(
            replace(
                base,
                parameters={**base.parameters, "tensor_split": split},
                reason=ProposalReason.TENSOR_SPLIT_REFINEMENT,
            )
        )
    # Include an exact duplicate to exercise reservation independently of the cap.
    optimizer.queue.append(optimizer.queue[0])
    result = optimizer.prioritize_queue(max_fidelity=Fidelity.SMOKE)
    tensor = [
        candidate
        for candidate in optimizer.queue
        if candidate.reason == ProposalReason.TENSOR_SPLIT_REFINEMENT
    ]
    assert len(tensor) == 2
    assert result["dropped_duplicates"] == 1
    assert result["dropped_tensor_refinements"] == 10


def test_corrected_persisted_scores_can_rebuild_adaptive_evidence(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    candidate = replace(
        base,
        parameters={**base.parameters, "batch_size": 4096},
        reason=ProposalReason.ADAPTIVE_REFINEMENT,
    )
    optimizer.observe(
        candidate,
        TrialOutcome(TrialStatus.COMPLETED, trial_id=71, score=1.0),
    )
    queue_before = list(optimizer.queue)
    rng_before = optimizer.rng.getstate()

    assert optimizer.refresh_persisted_outcome(
        71,
        resource_summary={"scoring_protocol": "corrected"},
        score=1.75,
        status=TrialStatus.COMPLETED,
        qualified=True,
    )
    rebuilt = optimizer.rebuild_adaptive_evidence()

    assert rebuilt["outcomes"] == 1
    assert list(optimizer.queue) == queue_before
    assert optimizer.rng.getstate() == rng_before
    stored = next(outcome for _, outcome in optimizer.completed if outcome.trial_id == 71)
    assert (stored.score, stored.status, stored.qualified) == (
        1.75,
        TrialStatus.COMPLETED,
        True,
    )
    assert stored.resource_summary == {"scoring_protocol": "corrected"}
    scores = [
        score
        for explorer in optimizer.ordered_explorers.values()
        for values in explorer.observations.values()
        for score in values
    ]
    assert scores == [1.75]


def test_log2_frontier_gap_stays_in_coordinate_space() -> None:
    explorer = OrderedExplorer(
        (2048, 4096, 8192),
        lower_bound=256,
        upper_bound=16384,
        quantum=256,
        scale="log2",
    )

    step = explorer._frontier_step([2048, 4096], 2048, -1)

    assert step == 1.0
    assert explorer._offset(2048, -step) == 1024


def test_reopen_persisted_trial_permits_exactly_one_new_observation(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    optimizer.queue.clear()
    candidate = Candidate(
        parameters=dict(optimizer.config.baseline),
        reason=ProposalReason.DIAGNOSTIC_CONTROL,
        fidelity=Fidelity.SMOKE,
        diagnostic_only=True,
    )
    optimizer.observe(
        candidate,
        TrialOutcome(TrialStatus.COMPLETED, trial_id=91, score=1.0),
    )
    queue_before = list(optimizer.queue)
    rng_before = optimizer.rng.getstate()

    assert optimizer.reopen_persisted_trial(91) == candidate
    assert 91 not in optimizer.observed_trial_ids
    assert not optimizer.completed
    assert list(optimizer.queue) == queue_before
    assert optimizer.rng.getstate() == rng_before

    optimizer.observe(
        candidate,
        TrialOutcome(TrialStatus.COMPLETED, trial_id=91, score=1.2),
    )
    optimizer.observe(
        candidate,
        TrialOutcome(TrialStatus.COMPLETED, trial_id=91, score=9.9),
    )
    assert len(optimizer.completed) == 1
    assert optimizer.completed[0][1].score == 1.2


def test_corrected_promotion_recovery_calibrates_baseline_and_leader(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    baseline = Candidate(
        dict(optimizer.config.baseline),
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    leader = replace(
        baseline,
        parameters={
            **baseline.parameters,
            "batch_size": 4096,
            "mtp_enabled": True,
            "spec_type": "draft-mtp",
        },
        reason=ProposalReason.ADAPTIVE_REFINEMENT,
    )
    failed_baseline_child = replace(
        baseline,
        reason=ProposalReason.BASELINE,
        fidelity=Fidelity.CORE,
    )
    optimizer.completed = [
        (baseline, TrialOutcome(TrialStatus.COMPLETED, trial_id=1, score=1.0)),
        (leader, TrialOutcome(TrialStatus.COMPLETED, trial_id=8, score=1.06)),
        (
            failed_baseline_child,
            TrialOutcome(TrialStatus.HTTP_FAILURE, trial_id=30, score=None),
        ),
    ]
    recovered = optimizer.recover_corrected_promotions(max_fidelity=Fidelity.CORE)

    queued = list(optimizer.queue)
    assert {candidate.reason for candidate in queued} == {
        ProposalReason.BASELINE,
        ProposalReason.PROMOTION,
    }
    assert all(candidate.fidelity is Fidelity.CORE for candidate in queued)
    assert {item["source_trial_id"] for item in recovered} == {1, 8}
