from __future__ import annotations

from collections import deque
import json
from pathlib import Path

from llama_autotune.optimizer.racing import _candidate_fingerprint
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus

from test_post29_work_conserving_budget import _config, _optimizer


def _live_resume_queue(optimizer):
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    layer = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer"
    )
    row = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "row"
    )
    f1a = Candidate(dict(base.parameters), ProposalReason.TENSOR_SPLIT_REFINEMENT, fidelity=Fidelity.CORE)
    f1b_params = dict(base.parameters)
    f1b_params["tensor_split"] = (0.62, 0.38)
    f1b = Candidate(f1b_params, ProposalReason.TENSOR_SPLIT_REFINEMENT, fidelity=Fidelity.CORE)
    f2 = Candidate(dict(base.parameters), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)
    return f1a, f1b, f2, layer, row


def test_real_study_runner_resume_preserves_stale_seen_branches_and_proposes_f0(tmp_path: Path) -> None:
    """Integration regression for the live post32 starvation.

    This deliberately goes through StudyRunner._run_with_dataset and a real SQLite
    StudyDatabase.  The restored queue contains expensive F1/F2 work before affordable
    F0 layer/row branch seeds, and every queued fingerprint is provisionally/stale seen.

    pre-post33, startup compact_pending_branch_seeds()/prioritize_queue() used normal
    optimizer semantics and deleted the F0 branches before propose_frontier() could
    reach them.  The real runner then stayed alive without creating a trial.

    The test only stubs external execution/recovery.  Scheduling, SQLite proposal,
    budget admission, startup queue compaction and frontier selection are real.
    """
    config = _config(tmp_path)
    paths = StudyPaths(tmp_path / "study")
    paths.root.mkdir(parents=True, exist_ok=True)

    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.paths = paths
    runner.study_id = "post33-live-resume"
    runner.phase = PhaseName.QUICK
    runner.phase_policy = PHASE_POLICIES[PhaseName.QUICK]
    runner.optimizer = _optimizer(config)
    runner.search_space = runner.optimizer.search_space
    runner.discovery = {"environment_fingerprint": "env-test"}
    runner.current_environment = None
    runner.stop_requested = False
    runner.best_score = None
    runner.no_improvement = 0
    runner.best_score_by_evidence = {}
    runner.no_improvement_by_evidence = {}

    f1a, f1b, f2, layer, row = _live_resume_queue(runner.optimizer)
    runner.optimizer.queue = deque([f1a, f1b, f2, layer, row])
    runner.optimizer.seen.update(_candidate_fingerprint(c) for c in runner.optimizer.queue)

    # Keep this integration test focused on the resume scheduler.  These hooks concern
    # container/artifact recovery or unrelated evidence reconstruction and do not alter
    # proposal/admission semantics.
    runner._recover_clean_external_interrupts = lambda database: 0  # type: ignore[method-assign]
    runner._reconcile_artifacts = lambda database: 0  # type: ignore[method-assign]
    runner._reconcile_optimizer = lambda database: None  # type: ignore[method-assign]
    runner._restore_convergence_state = lambda database=None: None  # type: ignore[method-assign]
    runner._seed_qualification_phase = lambda database: 0  # type: ignore[method-assign]
    runner._trailing_driver_failures = lambda database: 0  # type: ignore[method-assign]
    runner._trailing_startup_failures = lambda database: 0  # type: ignore[method-assign]
    runner._early_stopping_reached = lambda database: False  # type: ignore[method-assign]
    runner._pending_trial_was_already_admitted = lambda database, pending: False  # type: ignore[method-assign]
    runner._exclude_busy_gpus = lambda candidate: candidate  # type: ignore[method-assign]
    # post38 baseline-prerequisite enforcement is outside this post33 starvation regression.
    runner._missing_baseline_prerequisite_workloads = lambda database, candidate: []  # type: ignore[method-assign]
    runner._update_convergence = lambda outcome: None  # type: ignore[method-assign]

    # Exact live QUICK remainder from the acceptance study.
    runner._remaining_phase_normalized_cost = (  # type: ignore[method-assign]
        lambda *args, **kwargs: 9.458333333333336
    )
    runner._remaining_study_normalized_cost = (  # type: ignore[method-assign]
        lambda *args, **kwargs: 457.75
    )
    runner._trial_metadata = lambda candidate, fp: {  # type: ignore[method-assign]
        "candidate_fingerprint": fp,
        "configuration_fingerprint": fp,
        "environment_fingerprint": "env-test",
        "promotion_status": "none",
        "source_of_suggestion": candidate.reason.value,
        "optimizer_generation": 0,
    }

    # Recovery generators are outside this regression and can otherwise add unrelated
    # work to the queue before the scheduler reaches the live frontier shape.
    runner.optimizer.recover_corrected_promotions = lambda **kwargs: []  # type: ignore[method-assign]
    runner.optimizer.recover_objective_diversity_promotions = lambda: []  # type: ignore[method-assign]
    runner.optimizer.recover_sequentially_pruned_diversity_continuations = lambda **kwargs: []  # type: ignore[method-assign]
    runner.optimizer.recover_adaptive_frontier_refinements = lambda: []  # type: ignore[method-assign]

    captured: dict[str, object] = {}

    def fake_execute(database: StudyDatabase, candidate: Candidate, *, trial_id: int) -> TrialOutcome:
        rows = database.list_trials(runner.study_id)
        row = next(item for item in rows if int(item["id"]) == trial_id)
        # This is the integration boundary that the old unit tests missed: a real
        # SQLite PROPOSED row must exist before we count the scheduler as making progress.
        assert row["status"] == TrialStatus.PROPOSED.value
        captured["candidate"] = candidate
        captured["trial_id"] = trial_id
        outcome = TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=trial_id,
            score=0.5,
            qualified=False,
            resource_summary={"normalized_cost_actual": 1.0},
        )
        database.start_trial(runner.study_id, trial_id)
        database.finish_trial(runner.study_id, trial_id, outcome)
        runner.stop_requested = True
        return outcome

    runner._execute = fake_execute  # type: ignore[method-assign]

    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id=runner.study_id,
            name="post33-live-resume",
            config=config.to_dict(),
            config_fingerprint="config-test",
        )

    runner._run_with_dataset()

    startup_progress = json.loads(
        (paths.root / "resume-startup-progress.json").read_text(encoding="utf-8")
    )
    assert startup_progress["current_stage"] == "scheduler_ready"
    assert startup_progress["state"] == "completed"

    candidate = captured.get("candidate")
    assert isinstance(candidate, Candidate)
    assert candidate.fidelity == Fidelity.SMOKE
    assert candidate.reason == ProposalReason.BRANCH_SEED
    assert candidate.parameters.get("split_mode") in {"layer", "row"}

    with StudyDatabase(paths.database) as database:
        rows = database.list_trials(runner.study_id)
    assert len(rows) == 1
    assert rows[0]["phase_id"] == PhaseName.QUICK.value
    assert rows[0]["proposal_reason"] == ProposalReason.BRANCH_SEED.value
    assert rows[0]["status"] in {TrialStatus.COMPLETED.value, TrialStatus.PROMOTED.value}


def test_resume_branch_compaction_itself_uses_durable_pending_semantics(tmp_path: Path) -> None:
    """Directly guard the pre-frontier startup call that caused post32 starvation."""
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_resume_queue(optimizer)
    optimizer.queue = deque([f1a, f1b, f2, layer, row])
    optimizer.seen.update(_candidate_fingerprint(c) for c in optimizer.queue)

    result = optimizer.compact_pending_branch_seeds(durable_pending_authoritative=True)

    queued = list(optimizer.queue)
    assert any(c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer" for c in queued)
    assert any(c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "row" for c in queued)
    assert _candidate_fingerprint(layer) not in optimizer.seen
    assert _candidate_fingerprint(row) not in optimizer.seen
    assert result["cleared_stale_seen"] >= 2
