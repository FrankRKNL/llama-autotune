from __future__ import annotations

from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialStatus
from tests.test_post39_recovery_budget import _create_trial, _db, _runner
from tests.test_post41_quiescent_finalization import _complete_same_row_recovery


def test_reuse_events_are_idempotent_and_keep_target_trial(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        source = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.CORE)
        target = Candidate(
            {**runner.config.baseline, "batch_size": 4096},
            ProposalReason.ADAPTIVE_REFINEMENT,
            fidelity=Fidelity.CORE,
        )
        source_id = _create_trial(runner, db, source, status=TrialStatus.COMPLETED)
        target_id = _create_trial(runner, db, target, status=TrialStatus.COMPLETED)
        for _ in range(3):
            db.record_reuse(
                runner.study_id,
                phase_id=runner.phase.value,
                source_trial_id=source_id,
                target_trial_id=target_id,
                candidate_fingerprint="candidate-fp",
                fidelity=int(Fidelity.CORE),
                kind="execution_reused",
                detail={"workload": "short", "executions_reused": 1},
            )
        rows = db.connection.execute(
            "SELECT * FROM reuse_events WHERE study_id=?",
            (runner.study_id,),
        ).fetchall()
        assert len(rows) == 1
        assert int(rows[0]["source_trial_id"]) == source_id
        assert int(rows[0]["target_trial_id"]) == target_id
        assert rows[0]["event_key"]


def test_completed_same_row_recovery_consumes_allowance(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        _candidate, tid, _baseline_tid = _complete_same_row_recovery(runner, db)
        assert db.recovery_budget_allowance_total(runner.study_id, runner.phase.value) > 0
        assert runner._prioritize_recovery_queue(db)["active"] is False
        assert db.recovery_budget_allowance_total(runner.study_id, runner.phase.value) == 0
        rows = db.recovery_budget_allowances(
            runner.study_id, runner.phase.value, include_revoked=True
        )
        assert len(rows) == 1
        assert rows[0]["consumed_at"] is not None
        assert int(rows[0]["consumed_by_trial_id"]) == tid
