from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from llama_autotune.benchmark.workloads import (
    normalized_cost_consumed,
    normalized_fidelity_cost,
)
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)
from tests.test_post39_recovery_budget import (
    _complete_execution,
    _create_trial,
    _db,
    _runner,
)


def _complete_scored_baseline(runner, db: StudyDatabase, fidelity: Fidelity) -> int:
    candidate = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=fidelity,
    )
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
    metrics = []
    for workload in runner.config.workloads:
        if workload.min_fidelity > fidelity:
            continue
        for repetition in range(runner.config.benchmark.repetitions_for(fidelity)):
            _complete_execution(runner, db, candidate, tid, workload, repetition)
        metrics.append(
            WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                prompt_tokens_actual=workload.prompt_tokens,
                generated_tokens=workload.generation_tokens,
                prompt_tps=100.0,
                generation_tps=10.0,
                ttfr_ms=100.0,
                correctness_passed=True,
                raw={"_measurement_runs": runner.config.benchmark.repetitions_for(fidelity)},
            )
        )
    db.finish_trial(
        runner.study_id,
        tid,
        TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=tid,
            score=1.0,
            qualified=True,
            metrics=metrics,
            resource_summary={
                "normalized_cost_actual": normalized_fidelity_cost(runner.config, fidelity),
            },
        ),
    )
    return tid


def _failed_f2_candidate_with_full_rows(runner, db: StudyDatabase) -> tuple[Candidate, int]:
    params = dict(runner.config.baseline)
    # Any material non-baseline identity is sufficient for the recovery contract.
    params["batch_size"] = max(1, int(params.get("batch_size", 1024)) // 2)
    candidate = Candidate(
        params,
        ProposalReason.PROMOTION,
        parent_trial_id=None,
        fidelity=Fidelity.EXTENDED,
    )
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
    for workload in runner.config.workloads:
        if workload.min_fidelity > Fidelity.EXTENDED:
            continue
        for repetition in range(
            runner.config.benchmark.repetitions_for(Fidelity.EXTENDED)
        ):
            _complete_execution(runner, db, candidate, tid, workload, repetition)
    cost = runner._trial_execution_cost_summary(db, candidate, tid)
    db.finish_trial(
        runner.study_id,
        tid,
        TrialOutcome(
            status=TrialStatus.INTERNAL_ERROR,
            trial_id=tid,
            error_class="MissingBaselineEvidence",
            error_message="baseline absent",
            resource_summary={
                **cost,
                "normalized_cost_planned": normalized_fidelity_cost(
                    runner.config, Fidelity.EXTENDED
                ),
                "normalized_cost_avoided": max(
                    0.0,
                    normalized_fidelity_cost(runner.config, Fidelity.EXTENDED)
                    - float(cost["normalized_cost_actual"]),
                ),
                "failure_cost_accounting": {
                    "protocol": "post38-committed-execution-cost-v1",
                    "source_status": TrialStatus.INTERNAL_ERROR.value,
                    "source_error_class": "MissingBaselineEvidence",
                    "raw_measurements_preserved": True,
                },
                "baseline_prerequisite_recovery": {
                    "protocol": "same-fidelity-baseline-prerequisite-v1",
                    "requeue_after_baseline": True,
                    "source_trial_id": tid,
                },
            },
        ),
    )
    return candidate, tid


def test_post40_reopens_same_superseded_trial_after_baseline_without_new_samples(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        candidate, tid = _failed_f2_candidate_with_full_rows(runner, db)
        # Convert the late failure into the POST38/39 durable salvage state first.
        recovered = runner._recover_missing_baseline_failures(db)
        assert [runner._candidate_fingerprint(item) for item in recovered] == [
            runner._candidate_fingerprint(candidate)
        ]
        assert db.get_trial(tid)["status"] == TrialStatus.SUPERSEDED.value

        _complete_scored_baseline(runner, db, Fidelity.EXTENDED)
        before_rows = db.connection.execute(
            "SELECT COUNT(*) FROM workload_executions WHERE study_id=? AND trial_id=?",
            (runner.study_id, tid),
        ).fetchone()[0]

        reopened = runner._reopen_ready_missing_baseline_rescores(db)
        assert [(item[1]) for item in reopened] == [tid]
        row = db.get_trial(tid)
        assert row["status"] == TrialStatus.PROPOSED.value
        assert row["error_class"] is None
        marker = row["resource"]["zero_cost_rescore_recovery"]
        assert marker["protocol"] == "post40-same-row-zero-cost-rescore-v1"
        assert marker["status"] == "pending"
        assert marker["incremental_required_cost"] == pytest.approx(0.0)
        assert runner._trial_was_already_admitted(db, tid)
        after_rows = db.connection.execute(
            "SELECT COUNT(*) FROM workload_executions WHERE study_id=? AND trial_id=?",
            (runner.study_id, tid),
        ).fetchone()[0]
        assert after_rows == before_rows

        evidence = runner._reconstruct_convergence_evidence(db, tid, row["resource"])
        assert evidence["eligible"] is True
        assert evidence["fresh_objective_executions"] > 0


def test_post40_running_cost_uses_reuse_aware_reservation_not_full_fidelity(tmp_path):
    runner = _runner(tmp_path)
    candidate = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.EXTENDED,
    )
    with _db(runner) as db:
        tid = _create_trial(
            runner,
            db,
            candidate,
            status=TrialStatus.COMPLETED,
            actual_cost=1.0,
        )
        # Create a second trial and leave it running with a precise admission reservation.
        fp = runner._candidate_fingerprint(candidate)
        running = db.propose_trial(
            runner.study_id,
            Candidate(dict(candidate.parameters), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED),
            fp + "-running",
            phase_id=runner.phase.value,
            metadata={
                "candidate_fingerprint": fp + "-running",
                "configuration_fingerprint": fp + "-running",
                "environment_fingerprint": "env",
            },
        )
        db.record_trial_admission_reservation(
            runner.study_id,
            running,
            required_cost=4.25,
            base_cost=4.25,
            sentinel_cost=0.0,
            planned_full_cost=normalized_fidelity_cost(runner.config, Fidelity.EXTENDED),
            reusable_cost_avoided=2.0,
            phase_remaining=4.25,
            study_remaining=100.0,
        )
        db.start_trial(runner.study_id, running)
        rows = db.list_trials(runner.study_id)
        # completed first trial contributes 1.0; running trial contributes exact reservation 4.25.
        assert normalized_cost_consumed(runner.config, rows) == pytest.approx(5.25)
        resource = db.get_trial(running)["resource"]
        assert resource["normalized_cost_reserved"] == pytest.approx(4.25)
        assert (
            resource["normalized_cost_reservation"]["protocol"]
            == "post40-reuse-aware-running-reservation-v1"
        )


def test_post40_zero_cost_persisted_frontier_survives_nominal_budget_floor(tmp_path):
    runner = _runner(tmp_path, budget=1.0)
    runner.validator = SimpleNamespace(validate=lambda _candidate: SimpleNamespace(valid=True))
    with _db(runner) as db:
        _complete_scored_baseline(runner, db, Fidelity.EXTENDED)
        candidate, tid = _failed_f2_candidate_with_full_rows(runner, db)
        runner._recover_missing_baseline_failures(db)
        # Baseline already exists now; raw source executions cover every F2 repetition.
        runner.optimizer.queue = deque([candidate])
        # Simulate a phase/study with literally no normal budget left.
        runner._remaining_phase_normalized_cost = lambda *args, **kwargs: 0.0
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 0.0
        tail = runner._affordable_persisted_frontier_tail(db)
        assert tail is not None
        assert tail["required_cost"] == pytest.approx(0.0)
        assert tail["candidate_fingerprint"] == runner._candidate_fingerprint(candidate)
        assert db.get_trial(tid)["status"] == TrialStatus.SUPERSEDED.value


def test_post40_recovery_priority_materializes_missing_salvaged_candidate_from_sqlite(tmp_path):
    runner = _runner(tmp_path)

    class Optimizer:
        def __init__(self):
            self.queue = deque()
            self.seen = set()

        def recover_prerequisite_blocked(self, candidate):
            fp = runner._candidate_fingerprint(candidate)
            if any(runner._candidate_fingerprint(item) == fp for item in self.queue):
                return False
            self.queue.append(candidate)
            return True

    runner.optimizer = Optimizer()
    with _db(runner) as db:
        _complete_scored_baseline(runner, db, Fidelity.EXTENDED)
        candidate, tid = _failed_f2_candidate_with_full_rows(runner, db)
        runner._recover_missing_baseline_failures(db)
        fp = runner._candidate_fingerprint(candidate)
        db.grant_recovery_budget_allowance(
            runner.study_id,
            runner.phase.value,
            source_trial_id=tid,
            kind="missing-baseline-prerequisite",
            amount=1.0,
            reason="test",
            evidence={
                "target_fidelity": int(Fidelity.EXTENDED),
                "target_candidate_fingerprint": runner._canonical_baseline_fingerprint(),
                "recovery_candidate_fingerprint": fp,
                "target_reason": "baseline",
            },
        )
        result = runner._prioritize_recovery_queue(db)
        assert result["active"] is True
        assert result["ensured"] == 1
        assert runner.optimizer.queue
        materialized = runner.optimizer.queue[0]
        assert runner._candidate_fingerprint(materialized) == fp
        assert materialized.parent_trial_id == candidate.parent_trial_id
        assert materialized.reason == candidate.reason


def test_post40_same_row_reopen_is_idempotent(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        candidate, tid = _failed_f2_candidate_with_full_rows(runner, db)
        runner._recover_missing_baseline_failures(db)
        _complete_scored_baseline(runner, db, Fidelity.EXTENDED)
        first = runner._reopen_ready_missing_baseline_rescores(db)
        second = runner._reopen_ready_missing_baseline_rescores(db)
        assert [trial_id for _candidate, trial_id in first] == [tid]
        assert second == []
        assert db.get_trial(tid)["status"] == TrialStatus.PROPOSED.value
        assert runner._candidate_fingerprint(candidate) == runner._candidate_fingerprint(first[0][0])
