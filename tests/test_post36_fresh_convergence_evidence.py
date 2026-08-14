from __future__ import annotations

from types import SimpleNamespace

from llama_autotune.optimizer.racing import (
    CONVERGENCE_EVIDENCE_PROTOCOL,
    RacingOptimizer,
    convergence_evidence_marker,
    convergence_lane_statistics,
    has_current_convergence_evidence_marker,
)
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.study import (
    StudyRunner,
    _fresh_measurement_schedule_reason,
    _requires_fresh_measurement,
)
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialStatus, WorkloadMetrics
from llama_autotune.util import json_fingerprint

from helpers import capabilities, make_config


def _trial(
    trial_id: int,
    score: float,
    *,
    fresh: bool,
) -> dict[str, object]:
    return {
        "id": trial_id,
        "phase_id": "quick",
        "status": TrialStatus.COMPLETED.value,
        "fidelity": int(Fidelity.SMOKE),
        "score": score,
        "diagnostic_only": False,
        "resource": {
            "workload_reuse": {
                "new_executions_added": 1 if fresh else 0,
            }
        },
    }


def test_post35_reuse_only_confirmations_do_not_advance_convergence(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    # Mirrors the audited QUICK F0 score sequence. Trials 7/8/10/12 were exact
    # execution reuse and must not become independent observations.
    trials = [
        _trial(4, 1.7242854429, fresh=True),
        _trial(5, 1.1717, fresh=True),
        _trial(6, 0.7810, fresh=True),
        _trial(7, 0.9980, fresh=False),
        _trial(8, 0.7810, fresh=False),
        _trial(9, 1.0351, fresh=True),
        _trial(10, 1.0351, fresh=False),
        _trial(11, 1.0534, fresh=True),
        _trial(12, 1.0534, fresh=False),
        _trial(13, 0.8540, fresh=True),
    ]
    lanes = convergence_lane_statistics(config, trials, meaningful_fraction=0.01)
    assert len(lanes) == 1
    lane = next(iter(lanes.values()))
    assert lane["informative"] == 6
    assert lane["without_improvement"] == 5
    assert lane["best_score"] == 1.7242854429


def test_explicit_marker_prevents_sentinel_only_trial_from_counting() -> None:
    resource = {
        "workload_reuse": {"new_executions_added": 1},
        "convergence_evidence": {
            "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
            "fresh_objective_executions": 0,
            "fresh_total_executions": 1,
            "eligible": False,
            "source": "test",
        },
    }
    marker = convergence_evidence_marker(resource)
    assert marker["eligible"] is False
    assert marker["fresh_objective_executions"] == 0
    assert has_current_convergence_evidence_marker(resource)


def test_confirmation_reasons_force_fresh_normal_workloads() -> None:
    for reason in (
        ProposalReason.DRIFT_ANCHOR,
        ProposalReason.REGRESSION_VERIFICATION,
        ProposalReason.FINALIST_CONFIRMATION,
    ):
        assert _requires_fresh_measurement(reason, "standard")
        assert not _requires_fresh_measurement(reason, "long_context_sentinel")

    assert not _requires_fresh_measurement(ProposalReason.ADAPTIVE_REFINEMENT, "standard")
    assert _fresh_measurement_schedule_reason(ProposalReason.DRIFT_ANCHOR) == "drift-check"
    assert (
        _fresh_measurement_schedule_reason(ProposalReason.REGRESSION_VERIFICATION)
        == "regression-verification"
    )
    assert (
        _fresh_measurement_schedule_reason(ProposalReason.FINALIST_CONFIRMATION)
        == "finalist-confirmation"
    )


def test_reuse_only_outcome_does_not_advance_optimizer_learning(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime, None)
    optimizer = RacingOptimizer(
        config,
        space,
        CandidateValidator(config, runtime, space),
    )
    candidate = Candidate(
        {**config.baseline, "batch_size": 4096},
        ProposalReason.REGRESSION_VERIFICATION,
        fidelity=Fidelity.SMOKE,
    )
    outcome = SimpleNamespace(
        status=TrialStatus.COMPLETED,
        trial_id=99,
        score=1.1,
        qualified=False,
        resource_summary={
            "workload_reuse": {"new_executions_added": 0},
            "objective_summary": {"generation_tps": 100.0},
        },
        error_class=None,
        error_message=None,
    )
    optimizer.observe(candidate, outcome)
    assert optimizer.trials_since_anchor == 0
    assert optimizer.ordered_explorers == {}


def test_db_migration_reconstructs_objective_vs_sentinel_evidence(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    db_path = tmp_path / "study.sqlite3"
    with StudyDatabase(db_path) as database:
        database.create_study(
            study_id="study",
            name="Study",
            config={},
            config_fingerprint="config",
        )
        candidate = Candidate(
            dict(config.baseline),
            ProposalReason.REGRESSION_VERIFICATION,
            fidelity=Fidelity.SMOKE,
        )
        trial_id = database.propose_trial("study", candidate, "candidate", phase_id="quick")

        objective_definition = {"name": "short"}
        objective_fp = json_fingerprint(objective_definition)
        database.register_workload_definition(
            "study",
            name="short",
            fingerprint=objective_fp,
            definition=objective_definition,
        )
        sentinel_definition = {"name": "long-context-sentinel"}
        sentinel_fp = json_fingerprint(sentinel_definition)
        database.register_workload_definition(
            "study",
            name="long-context-sentinel",
            fingerprint=sentinel_fp,
            definition=sentinel_definition,
        )

        objective_execution = database.start_workload_execution(
            "study",
            trial_id=trial_id,
            phase_id="quick",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint=objective_fp,
            benchmark_environment_fingerprint="env",
            fidelity_requested=0,
            repetition_index=0,
            randomization_block=0,
            prompt_tokens_requested=1024,
            generation_tokens_requested=64,
            raw_artifact_path="objective.json",
        )
        database.finish_workload_execution(
            objective_execution,
            WorkloadMetrics(
                workload="short",
                prompt_tokens_requested=1024,
                generated_tokens=64,
                correctness_passed=True,
                raw={},
            ),
        )
        sentinel_execution = database.start_workload_execution(
            "study",
            trial_id=trial_id,
            phase_id="quick",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint=sentinel_fp,
            benchmark_environment_fingerprint="env",
            fidelity_requested=0,
            repetition_index=0,
            randomization_block=0,
            prompt_tokens_requested=65536,
            generation_tokens_requested=64,
            raw_artifact_path="sentinel.json",
        )
        database.finish_workload_execution(
            sentinel_execution,
            WorkloadMetrics(
                workload="long-context-sentinel",
                prompt_tokens_requested=65536,
                generated_tokens=64,
                correctness_passed=True,
                raw={},
            ),
        )

        fake_runner = SimpleNamespace(study_id="study", config=config)
        marker = StudyRunner._reconstruct_convergence_evidence(
            fake_runner,
            database,
            trial_id,
            {"workload_reuse": {"new_executions_added": 2}},
        )
        assert marker["fresh_total_executions"] == 2
        assert marker["fresh_objective_executions"] == 1
        assert marker["eligible"] is True


def test_protocol_rebuild_preserves_all_fresh_durable_promotions(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime, None)
    optimizer = RacingOptimizer(
        config,
        space,
        CandidateValidator(config, runtime, space),
    )
    # This regression targets durable promotion reconstruction, not candidate
    # domain validation (the tiny generic test config does not expose row mode).
    optimizer.validator = SimpleNamespace(
        validate=lambda _candidate: SimpleNamespace(valid=True)
    )

    layer = Candidate(
        {**config.baseline, "split_mode": "layer"},
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    row = Candidate(
        {**config.baseline, "split_mode": "row"},
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    fresh_resource = {
        "convergence_evidence": {
            "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
            "fresh_objective_executions": 1,
            "fresh_total_executions": 1,
            "eligible": True,
            "source": "test",
        }
    }
    for trial_id, candidate, score in ((4, layer, 1.72), (5, row, 1.17)):
        outcome = SimpleNamespace(
            status=TrialStatus.PROMOTED,
            trial_id=trial_id,
            score=score,
            qualified=False,
            resource_summary=dict(fresh_resource),
            error_class=None,
            error_message=None,
        )
        optimizer.completed.append((candidate, outcome))

    recovered = optimizer.recover_corrected_promotions(max_fidelity=Fidelity.CORE)
    promoted = [
        candidate
        for candidate in optimizer.queue
        if candidate.fidelity == Fidelity.CORE
        and candidate.reason == ProposalReason.PROMOTION
    ]
    by_split = {candidate.parameters.get("split_mode"): candidate for candidate in promoted}
    assert set(by_split) >= {"layer", "row"}
    assert by_split["layer"].parent_trial_id == 4
    assert by_split["row"].parent_trial_id == 5
    recovered_sources = {item["source_trial_id"] for item in recovered}
    assert {4, 5} <= recovered_sources
