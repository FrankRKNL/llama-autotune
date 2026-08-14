from __future__ import annotations

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_autotune.benchmark.workloads import normalized_fidelity_cost, normalized_workload_cost
from llama_autotune.config.schema import StudyConfig
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus, WorkloadMetrics
from llama_autotune.util import json_fingerprint
from tests.helpers import capabilities, config_mapping


def _config(tmp_path: Path, budget: float = 120.0) -> StudyConfig:
    data = config_mapping(tmp_path / "model.gguf")
    data["study"]["mode"] = "standard"
    data["study"]["normalized_cost_budget"] = 500.0
    data["study"]["max_trials"] = 0
    data["benchmark"]["runs_by_fidelity"] = [1, 2, 3, 3, 3, 7]
    data["workloads"] = [
        {
            "name": "short",
            "prompt_tokens": 1024,
            "generation_tokens": 64,
            "weight": 0.3,
            "min_fidelity": 0,
            "content_profile": "english",
        },
        {
            "name": "medium",
            "prompt_tokens": 4096,
            "generation_tokens": 64,
            "weight": 0.3,
            "min_fidelity": 1,
            "content_profile": "dutch",
        },
        {
            "name": "extended",
            "prompt_tokens": 65536,
            "generation_tokens": 64,
            "weight": 0.3,
            "min_fidelity": 2,
            "content_profile": "long-document",
        },
        {
            "name": "near-full",
            "prompt_tokens": 0,
            "generation_tokens": 64,
            "weight": 0.1,
            "min_fidelity": 4,
            "content_profile": "long-document",
            "qualification_gate": True,
            "target_utilization": 0.98,
        },
    ]
    data["long_context_sentinel"] = {
        "enabled": False,
        "prompt_tokens": 65536,
        "generation_tokens": 256,
        "run_for_baseline": False,
        "run_for_first_candidate_in_branch": False,
        "run_for_first_candidate_min_fidelity": 2,
        "run_every_n_completed_trials": 0,
        "run_for_new_incumbent": False,
        "run_for_incumbent_child": False,
        "run_before_promotion_to_fidelity": 3,
        "memory_boundary_headroom_mib": 2048,
    }
    data["phases"] = {
        "standard": {
            "enabled": True,
            "max_trials": 60,
            "max_active_hours": 6.0,
            "normalized_cost_budget": budget,
            "early_stopping": {
                "enabled": True,
                "minimum_trials": 0,
                "patience_trials": 40,
                "minimum_relative_improvement": 0.01,
            },
        }
    }
    return StudyConfig.from_mapping(data)


def _runner(tmp_path: Path, budget: float = 120.0) -> StudyRunner:
    config = _config(tmp_path, budget)
    runtime = capabilities()
    runner = object.__new__(StudyRunner)
    runner.config = config
    runner.study_id = "study"
    runner.phase = PhaseName.STANDARD
    runner.phase_policy = PHASE_POLICIES[PhaseName.STANDARD]
    runner.paths = StudyPaths(tmp_path / "study")
    runner.paths.root.mkdir(parents=True, exist_ok=True)
    runner.search_space = build_search_space(config, runtime)
    runner.optimizer = SimpleNamespace(
        config=config,
        search_space=runner.search_space,
        queue=deque(),
    )
    runner.discovery = {
        "environment_fingerprint": "env",
        "tokenizer_policy": {"manifest_fingerprint": "tok"},
        "chat_template_policy": {"effective_mode": "embedded"},
        "llama_benchy": {
            "distribution_version": "0.4.0",
            "help_fingerprint": "help",
        },
    }
    runner.current_environment = {"environment_fingerprint": "env"}
    return runner


def _db(runner: StudyRunner) -> StudyDatabase:
    db = StudyDatabase(runner.paths.database)
    db.create_study(
        study_id=runner.study_id,
        name="Study",
        config=runner.config.to_dict(),
        config_fingerprint="cfg",
    )
    db.ensure_phase(runner.study_id, PhaseName.STANDARD)
    db.add_environment(runner.study_id, "current", "env", {}, set_primary=True)
    return db


def _complete_execution(
    runner: StudyRunner,
    db: StudyDatabase,
    candidate: Candidate,
    trial_id: int,
    workload,
    repetition: int,
) -> None:
    definition = runner._workload_definition(workload)
    definition_fp = json_fingerprint(definition)
    db.register_workload_definition(
        runner.study_id,
        name=workload.name,
        fingerprint=definition_fp,
        definition=definition,
    )
    execution_id = db.start_workload_execution(
        runner.study_id,
        trial_id=trial_id,
        phase_id=runner.phase.value,
        candidate_fingerprint=runner._candidate_fingerprint(candidate),
        workload_definition_fingerprint=definition_fp,
        benchmark_environment_fingerprint="env",
        fidelity_requested=int(candidate.fidelity),
        repetition_index=repetition,
        randomization_block=0,
        prompt_tokens_requested=workload.prompt_tokens,
        generation_tokens_requested=workload.generation_tokens,
        raw_artifact_path=f"{workload.name}-{repetition}.json",
    )
    db.finish_workload_execution(
        execution_id,
        WorkloadMetrics(
            workload=workload.name,
            prompt_tokens_requested=workload.prompt_tokens,
            generated_tokens=workload.generation_tokens,
            prompt_tps=100.0,
            generation_tps=10.0,
            ttfr_ms=100.0,
            correctness_passed=True,
            raw={},
        ),
    )


def _create_trial(
    runner: StudyRunner,
    db: StudyDatabase,
    candidate: Candidate,
    *,
    status: TrialStatus,
    actual_cost: float | None = None,
    error_class: str | None = None,
) -> int:
    fp = runner._candidate_fingerprint(candidate)
    tid = db.propose_trial(
        runner.study_id,
        candidate,
        fp,
        phase_id=runner.phase.value,
        metadata={
            "candidate_fingerprint": fp,
            "configuration_fingerprint": fp,
            "environment_fingerprint": "env",
        },
    )
    db.start_trial(runner.study_id, tid)
    db.finish_trial(
        runner.study_id,
        tid,
        TrialOutcome(
            status=status,
            trial_id=tid,
            score=(1.0 if status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED} else None),
            error_class=error_class,
            error_message=("missing baseline" if error_class else None),
            resource_summary=(
                {"normalized_cost_actual": actual_cost}
                if actual_cost is not None
                else {}
            ),
        ),
    )
    return tid


def test_post39_reuse_aware_admission_reserves_only_missing_repetitions(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    baseline_f1 = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.CORE)
    baseline_f2 = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)

    with _db(runner) as db:
        tid = _create_trial(runner, db, baseline_f1, status=TrialStatus.COMPLETED, actual_cost=2.0)
        for workload in runner.config.workloads:
            if workload.min_fidelity <= Fidelity.CORE:
                _complete_execution(runner, db, baseline_f1, tid, workload, 0)
                _complete_execution(runner, db, baseline_f1, tid, workload, 1)

        decision = runner._budget_admission_decision(db, baseline_f2)
        full = normalized_fidelity_cost(runner.config, Fidelity.EXTENDED)
        expected = 0.0
        reps = runner.config.benchmark.repetitions_for(Fidelity.EXTENDED)
        for workload in runner.config.workloads:
            if workload.min_fidelity > Fidelity.EXTENDED:
                continue
            missing = 1 if workload.min_fidelity <= Fidelity.CORE else 3
            expected += normalized_workload_cost(runner.config, Fidelity.EXTENDED, workload) / reps * missing

        assert decision.base_cost == pytest.approx(expected)
        assert decision.required_cost == pytest.approx(expected)
        assert decision.planned_full_cost == pytest.approx(full)
        assert decision.reusable_cost_avoided == pytest.approx(full - expected)
        assert decision.required_cost < full


def test_post39_target_scoped_allowance_does_not_expand_unrelated_candidate(tmp_path: Path) -> None:
    runner = _runner(tmp_path, budget=5.0)
    target = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)
    unrelated = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.EXTENDED,
    )
    target_fp = runner._candidate_fingerprint(target)

    with _db(runner) as db:
        db.grant_recovery_budget_allowance(
            runner.study_id,
            runner.phase.value,
            kind="missing-baseline-prerequisite",
            source_trial_id=None,
            amount=3.0,
            reason="test",
            evidence={
                "target_candidate_fingerprint": target_fp,
                "target_fidelity": int(Fidelity.EXTENDED),
            },
        )
        runner._remaining_phase_normalized_cost = lambda *args, **kwargs: 4.0  # type: ignore[method-assign]
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 500.0  # type: ignore[method-assign]
        target_decision = runner._budget_admission_decision(db, target)
        unrelated_decision = runner._budget_admission_decision(db, unrelated)

        assert target_decision.phase_remaining == pytest.approx(4.0)
        # Global remaining includes +3 allowance; candidate-specific admission removes
        # it again for unrelated work, leaving the normal 1.0.
        assert unrelated_decision.phase_remaining == pytest.approx(1.0)
        assert target_decision.phase_recovery_allowance == pytest.approx(3.0)
        assert unrelated_decision.phase_recovery_allowance == pytest.approx(0.0)


def test_post39_recovery_priority_moves_baseline_then_salvaged_candidate(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    baseline_f2 = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)
    layer_f2 = Candidate(
        {**runner.config.baseline, "split_mode": "layer", "tensor_split": [0.5, 0.5]},
        ProposalReason.PROMOTION,
        parent_trial_id=14,
        fidelity=Fidelity.EXTENDED,
    )
    noise = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.REGRESSION_VERIFICATION,
        fidelity=Fidelity.SMOKE,
    )
    source = Candidate(
        dict(layer_f2.parameters), ProposalReason.PROMOTION, parent_trial_id=None, fidelity=Fidelity.EXTENDED
    )

    with _db(runner) as db:
        source_id = _create_trial(
            runner,
            db,
            source,
            status=TrialStatus.INTERNAL_ERROR,
            error_class="MissingBaselineEvidence",
        )
        db.grant_recovery_budget_allowance(
            runner.study_id,
            runner.phase.value,
            kind="missing-baseline-prerequisite",
            source_trial_id=source_id,
            amount=1.0,
            reason="test",
            evidence={
                "target_candidate_fingerprint": runner._candidate_fingerprint(baseline_f2),
                "target_fidelity": int(Fidelity.EXTENDED),
                "recovery_candidate_fingerprint": runner._candidate_fingerprint(layer_f2),
            },
        )
        runner.optimizer.queue = deque([noise, layer_f2, baseline_f2])
        first = runner._prioritize_recovery_queue(db)
        assert first["active"] is True
        assert list(runner.optimizer.queue)[0] == baseline_f2

        _create_trial(runner, db, baseline_f2, status=TrialStatus.COMPLETED, actual_cost=1.0)
        runner.optimizer.queue = deque([noise, layer_f2])
        second = runner._prioritize_recovery_queue(db)
        assert second["active"] is True
        assert list(runner.optimizer.queue)[0] == layer_f2


def test_post39_allowance_is_durable_unique_and_auditable(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    with _db(runner) as db:
        row = db.grant_recovery_budget_allowance(
            runner.study_id,
            runner.phase.value,
            kind="missing-baseline-prerequisite",
            source_trial_id=None,
            amount=6.5,
            reason="software recovery",
            evidence={"target_fidelity": 2, "ticket": "POST39"},
        )
        assert row["amount"] == pytest.approx(6.5)
        assert row["evidence"]["ticket"] == "POST39"
        assert db.recovery_budget_allowance_total(runner.study_id, runner.phase.value) == pytest.approx(6.5)
        with pytest.raises(ValueError, match="already exists"):
            db.grant_recovery_budget_allowance(
                runner.study_id,
                runner.phase.value,
                kind="missing-baseline-prerequisite",
                source_trial_id=None,
                amount=6.5,
                reason="duplicate",
            )
        events = db.list_events(runner.study_id)
        assert any(e["event"] == "recovery_budget_allowance_granted" for e in events)


def test_post39_recovery_plan_compensates_only_minimum_deficit(tmp_path: Path) -> None:
    # Pick a budget where the already-paid failed candidate plus the missing
    # baseline leave a small, attributable deficit.  This exercises the full
    # recovery-plan math instead of only the admission primitives.
    runner = _runner(tmp_path, budget=372.0)
    baseline_f1 = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.CORE)
    baseline_f2 = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)
    layer_f2 = Candidate(
        {**runner.config.baseline, "split_mode": "layer", "tensor_split": [0.5, 0.5]},
        ProposalReason.PROMOTION,
        parent_trial_id=None,
        fidelity=Fidelity.EXTENDED,
    )

    with _db(runner) as db:
        baseline_id = _create_trial(
            runner,
            db,
            baseline_f1,
            status=TrialStatus.COMPLETED,
            actual_cost=2.0,
        )
        for workload in runner.config.workloads:
            if workload.min_fidelity <= Fidelity.CORE:
                _complete_execution(runner, db, baseline_f1, baseline_id, workload, 0)
                _complete_execution(runner, db, baseline_f1, baseline_id, workload, 1)

        source_id = _create_trial(
            runner,
            db,
            layer_f2,
            status=TrialStatus.INTERNAL_ERROR,
            error_class="MissingBaselineEvidence",
        )
        for workload in runner.config.workloads:
            if workload.min_fidelity > Fidelity.EXTENDED:
                continue
            repetitions = (
                [2]
                if workload.min_fidelity <= Fidelity.CORE
                else [0, 1, 2]
            )
            for repetition in repetitions:
                _complete_execution(runner, db, layer_f2, source_id, workload, repetition)

        plan = runner._missing_baseline_recovery_budget_plan(db, source_id)
        target_decision = runner._incremental_candidate_cost(
            db, baseline_f2, sentinel_run=False
        )
        target_incremental = float(target_decision[0])
        source_cost = float(plan["source_actual_cost"])
        corrected = float(plan["phase_cost_corrected"])
        deficit = max(0.0, corrected + target_incremental - 372.0)

        assert plan["target_candidate_fingerprint"] == runner._candidate_fingerprint(baseline_f2)
        assert plan["recovery_candidate_fingerprint"] == runner._candidate_fingerprint(layer_f2)
        assert plan["target_incremental_required_cost"] == pytest.approx(target_incremental)
        assert plan["target_reuse_avoided_cost"] > 0
        assert source_cost == pytest.approx(target_incremental)
        assert 0 < deficit < source_cost
        assert plan["recovery_allowance_required"] == pytest.approx(deficit + 1e-9)
        assert plan["effective_phase_budget_after_grant"] == pytest.approx(
            372.0 + deficit + 1e-9
        )
