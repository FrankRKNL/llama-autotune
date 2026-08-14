from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_autotune.config.schema import PhaseBudgetSettings, StudyConfig
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason
from tests.helpers import capabilities, config_mapping


def _budget_config(tmp_path: Path, *, phase_budget: float, study_budget: float = 500.0) -> StudyConfig:
    mapping = config_mapping(tmp_path / "model.gguf")
    mapping["study"]["mode"] = "quick"
    mapping["study"]["normalized_cost_budget"] = study_budget
    mapping["study"]["max_trials"] = 0
    mapping["workloads"] = [
        {
            "name": "short-chat",
            "prompt_tokens": 1024,
            "generation_tokens": 512,
            "weight": 0.5,
            "min_fidelity": 0,
            "content_profile": "english",
        },
        {
            "name": "small-chat",
            "prompt_tokens": 4096,
            "generation_tokens": 512,
            "weight": 0.5,
            "min_fidelity": 0,
            "content_profile": "dutch",
        },
        {
            "name": "long-context",
            "prompt_tokens": 65536,
            "generation_tokens": 256,
            "weight": 0.0,
            "min_fidelity": 2,
            "content_profile": "long-document",
        },
        {
            "name": "near-full",
            "prompt_tokens": 0,
            "generation_tokens": 512,
            "weight": 0.0,
            "min_fidelity": 4,
            "content_profile": "long-document",
            "qualification_gate": True,
            "target_utilization": 0.98,
        },
    ]
    mapping["benchmark"]["runs_by_fidelity"] = [1, 2, 3, 3, 3, 7]
    mapping["long_context_sentinel"] = {
        "enabled": True,
        "prompt_tokens": 65536,
        "generation_tokens": 256,
        "run_for_baseline": True,
        "run_for_first_candidate_in_branch": False,
        "run_for_first_candidate_min_fidelity": 2,
        "run_every_n_completed_trials": 0,
        "run_for_new_incumbent": True,
        "run_for_incumbent_child": False,
        "run_before_promotion_to_fidelity": 3,
        "memory_boundary_headroom_mib": 2048,
    }
    mapping["phases"] = {
        "smoke": {
            "enabled": True,
            "max_trials": 1,
            "max_active_hours": 0.5,
            "normalized_cost_budget": phase_budget,
            "early_stopping": {
                "enabled": True,
                "minimum_trials": 0,
                "patience_trials": 0,
                "minimum_relative_improvement": 0.0,
            },
        },
        "quick": {
            "enabled": True,
            "max_trials": 24,
            "max_active_hours": 2.0,
            "normalized_cost_budget": 40.0,
            "early_stopping": {
                "enabled": True,
                "minimum_trials": 10,
                "patience_trials": 8,
                "minimum_relative_improvement": 0.01,
            },
        },
    }
    return StudyConfig.from_mapping(mapping)


def _runner(tmp_path: Path, *, phase_budget: float, study_budget: float = 500.0) -> StudyRunner:
    config = _budget_config(tmp_path, phase_budget=phase_budget, study_budget=study_budget)
    runtime = capabilities()
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.search_space = build_search_space(config, runtime)
    runner.optimizer = SimpleNamespace(config=config, search_space=runner.search_space)
    runner.study_id = "study"
    runner.paths = StudyPaths(tmp_path / "study-root")
    runner.paths.root.mkdir(parents=True, exist_ok=True)
    runner.phase = PhaseName.SMOKE
    runner.phase_policy = PHASE_POLICIES[PhaseName.SMOKE]
    runner.discovery = {}
    return runner


def _database(tmp_path: Path, runner: StudyRunner) -> StudyDatabase:
    database = StudyDatabase(runner.paths.database)
    database.create_study(
        study_id=runner.study_id,
        name="Study",
        config=runner.config.to_dict(),
        config_fingerprint="config",
    )
    return database


def _baseline(runner: StudyRunner) -> Candidate:
    return Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.SMOKE)


def test_real_smoke_budget_5_rejects_trial_plus_mandatory_sentinel(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=5.0)
    with _database(tmp_path, runner) as database:
        decision = runner._budget_admission_decision(database, _baseline(runner))

    assert decision.allowed is False
    assert decision.base_cost == pytest.approx(1.0)
    assert decision.sentinel_cost == pytest.approx(65792 / 6144)
    assert decision.required_cost == pytest.approx(11.708333333333334)
    assert decision.phase_remaining == pytest.approx(5.0)
    assert "baseline" in decision.sentinel_reasons
    assert "phase remaining=5" in (decision.reason or "")


@pytest.mark.parametrize(
    ("budget", "allowed"),
    [
        (11.7083, False),
        (11.7084, True),
        (12.0, True),
    ],
)
def test_mandatory_sentinel_admission_honors_exact_boundary(
    tmp_path: Path, budget: float, allowed: bool
) -> None:
    runner = _runner(tmp_path, phase_budget=budget)
    with _database(tmp_path, runner) as database:
        decision = runner._budget_admission_decision(database, _baseline(runner))
    assert decision.allowed is allowed


def test_study_level_budget_is_also_a_hard_admission_cap(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=100.0, study_budget=5.0)
    with _database(tmp_path, runner) as database:
        decision = runner._budget_admission_decision(database, _baseline(runner))

    assert decision.allowed is False
    assert decision.phase_remaining == pytest.approx(100.0)
    assert decision.study_remaining == pytest.approx(5.0)
    assert "study remaining=5" in (decision.reason or "")


def test_post_score_sentinel_is_deferred_when_additional_cost_does_not_fit(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=5.0)
    candidate = _baseline(runner)
    with _database(tmp_path, runner) as database:
        trial_id = database.propose_trial(
            runner.study_id,
            candidate,
            runner._candidate_fingerprint(candidate),
            phase_id=runner.phase.value,
        )
        database.start_trial(runner.study_id, trial_id)
        sentinel_cost = 65792 / 6144
        fits, budget = runner._additional_cost_fits_budget(database, sentinel_cost)

    # A RUNNING trial is conservatively reserved at its full base fidelity cost.
    assert fits is False
    assert budget["phase_remaining"] == pytest.approx(4.0)
    assert budget["additional_cost"] == pytest.approx(sentinel_cost)


def test_post_score_sentinel_fits_when_reserved_room_is_available(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=12.0)
    candidate = _baseline(runner)
    with _database(tmp_path, runner) as database:
        trial_id = database.propose_trial(
            runner.study_id,
            candidate,
            runner._candidate_fingerprint(candidate),
            phase_id=runner.phase.value,
        )
        database.start_trial(runner.study_id, trial_id)
        sentinel_cost = 65792 / 6144
        fits, budget = runner._additional_cost_fits_budget(database, sentinel_cost)

    assert fits is True
    assert budget["phase_remaining"] == pytest.approx(11.0)


def test_persisted_sentinel_reservation_survives_resume_budget_recheck(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=5.0)
    candidate = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    with _database(tmp_path, runner) as database:
        trial_id = database.propose_trial(
            runner.study_id,
            candidate,
            runner._candidate_fingerprint(candidate),
            phase_id=runner.phase.value,
        )
        database.record_sentinel_event(
            runner.study_id,
            trial_id=trial_id,
            candidate_fingerprint=runner._candidate_fingerprint(candidate),
            reason="completed-trial-cadence",
            status="scheduled",
            scheduled=True,
            completed=False,
        )
        decision = runner._sentinel_decision(
            database,
            candidate,
            candidate_fingerprint=runner._candidate_fingerprint(candidate),
        )
        admitted = runner._trial_was_already_admitted(database, trial_id)

    assert admitted is True
    assert decision.run is True
    assert decision.reasons == ("completed-trial-cadence",)


def test_optional_prescore_sentinel_is_dropped_before_rejecting_candidate(tmp_path: Path) -> None:
    runner = _runner(tmp_path, phase_budget=2.0)
    runner.config = replace(
        runner.config,
        long_context_sentinel=replace(
            runner.config.long_context_sentinel,
            run_for_baseline=False,
            run_every_n_completed_trials=1,
            run_for_new_incumbent=False,
        ),
    )
    runner.optimizer.config = runner.config
    candidate = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    with _database(tmp_path, runner) as database:
        prior = Candidate(
            {**runner.config.baseline, "batch_size": 2048},
            ProposalReason.ADAPTIVE_REFINEMENT,
            fidelity=Fidelity.SMOKE,
        )
        prior_id = database.propose_trial(
            runner.study_id,
            prior,
            runner._candidate_fingerprint(prior),
            phase_id=runner.phase.value,
        )
        database.start_trial(runner.study_id, prior_id)
        from llama_autotune.types import TrialOutcome, TrialStatus

        database.finish_trial(
            runner.study_id,
            prior_id,
            TrialOutcome(
                status=TrialStatus.COMPLETED,
                trial_id=prior_id,
                score=1.0,
                resource_summary={"normalized_cost_actual": 1.0},
            ),
        )
        sentinel = runner._sentinel_decision(
            database,
            candidate,
            candidate_fingerprint=runner._candidate_fingerprint(candidate),
        )
        admission = runner._budget_admission_decision(database, candidate)

    assert sentinel.run is False
    assert admission.allowed is True
    assert admission.base_cost == pytest.approx(1.0)
    assert admission.sentinel_cost == pytest.approx(0.0)
    assert admission.phase_remaining == pytest.approx(1.0)


def test_pending_post_score_sentinel_blocks_promotion(tmp_path: Path) -> None:
    from llama_autotune.optimizer.racing import RacingOptimizer
    from llama_autotune.search_space.constraints import CandidateValidator
    from llama_autotune.types import TrialOutcome, TrialStatus

    runner = _runner(tmp_path, phase_budget=20.0)
    runtime = capabilities()
    optimizer = RacingOptimizer(
        runner.config,
        runner.search_space,
        CandidateValidator(runner.config, runtime, runner.search_space),
    )
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.completed.clear()
    optimizer.seen.clear()
    optimizer.observed_trial_ids.clear()
    optimizer._has_comparable_evidence = lambda _candidate, _outcome: True  # type: ignore[method-assign]

    candidate = _baseline(runner)
    pending = TrialOutcome(
        status=TrialStatus.COMPLETED,
        trial_id=101,
        score=1.1,
        qualified=False,
        resource_summary={
            "long_context_sentinel": {"incumbent_pending_sentinel": True}
        },
    )
    optimizer.observe(candidate, pending)

    assert pending.status is TrialStatus.COMPLETED
    assert not any(item.fidelity is Fidelity.CORE for item in optimizer.queue)

    control_optimizer = RacingOptimizer(
        runner.config,
        runner.search_space,
        CandidateValidator(runner.config, runtime, runner.search_space),
    )
    control_optimizer.queue.clear()
    control_optimizer.finalist_pool.clear()
    control_optimizer.completed.clear()
    control_optimizer.seen.clear()
    control_optimizer.observed_trial_ids.clear()
    control_optimizer._has_comparable_evidence = (  # type: ignore[method-assign]
        lambda _candidate, _outcome: True
    )
    control = TrialOutcome(
        status=TrialStatus.COMPLETED,
        trial_id=102,
        score=1.1,
        qualified=True,
        resource_summary={},
    )
    control_optimizer.observe(candidate, control)
    assert any(item.fidelity is Fidelity.CORE for item in control_optimizer.queue)


def test_historical_smoke_overspend_does_not_consume_quick_phase_budget(tmp_path: Path) -> None:
    from llama_autotune.types import TrialOutcome, TrialStatus

    runner = _runner(tmp_path, phase_budget=5.0)
    smoke_candidate = _baseline(runner)
    with _database(tmp_path, runner) as database:
        trial_id = database.propose_trial(
            runner.study_id,
            smoke_candidate,
            runner._candidate_fingerprint(smoke_candidate),
            phase_id=PhaseName.SMOKE.value,
        )
        database.start_trial(runner.study_id, trial_id)
        database.finish_trial(
            runner.study_id,
            trial_id,
            TrialOutcome(
                status=TrialStatus.COMPLETED,
                trial_id=trial_id,
                score=1.0,
                resource_summary={"normalized_cost_actual": 11.708333333333334},
            ),
        )
        runner.phase = PhaseName.QUICK
        runner.phase_policy = PHASE_POLICIES[PhaseName.QUICK]
        assert runner._remaining_phase_normalized_cost(database) == pytest.approx(40.0)
        assert runner._remaining_study_normalized_cost(database) == pytest.approx(
            500.0 - 11.708333333333334
        )
