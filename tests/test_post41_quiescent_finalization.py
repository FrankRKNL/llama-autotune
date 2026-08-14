from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from llama_autotune.types import Fidelity, TrialOutcome, TrialStatus
from tests.test_post39_recovery_budget import _db, _runner
from tests.test_post40_zero_cost_rescore import (
    _complete_scored_baseline,
    _failed_f2_candidate_with_full_rows,
)


def _complete_same_row_recovery(runner, db):
    candidate, tid = _failed_f2_candidate_with_full_rows(runner, db)
    runner._recover_missing_baseline_failures(db)
    baseline_tid = _complete_scored_baseline(runner, db, Fidelity.EXTENDED)
    baseline = db.get_trial(baseline_tid)
    recovery_fp = runner._candidate_fingerprint(candidate)
    target_fp = str(baseline["candidate_fingerprint"])
    db.grant_recovery_budget_allowance(
        runner.study_id,
        runner.phase.value,
        source_trial_id=tid,
        kind="missing-baseline-prerequisite",
        amount=1.0,
        reason="post41-test",
        evidence={
            "target_fidelity": int(Fidelity.EXTENDED),
            "target_candidate_fingerprint": target_fp,
            "recovery_candidate_fingerprint": recovery_fp,
            "target_reason": "baseline",
        },
    )
    reopened = runner._reopen_ready_missing_baseline_rescores(db)
    assert [trial_id for _candidate, trial_id in reopened] == [tid]
    row = db.get_trial(tid)
    resource = dict(row["resource"])
    cost = float(resource["normalized_cost_actual"])
    avoided = float(resource["normalized_cost_avoided"])
    marker = dict(resource["zero_cost_rescore_recovery"])
    marker.update(
        {
            "status": "completed",
            "new_workload_executions": 0,
            "new_objective_executions": 0,
            "same_trial_evidence_recredited": True,
        }
    )
    resource["zero_cost_rescore_recovery"] = marker
    db.start_trial(runner.study_id, tid)
    db.finish_trial(
        runner.study_id,
        tid,
        TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=tid,
            score=1.65,
            qualified=True,
            metrics=[],
            resource_summary={
                **resource,
                "normalized_cost_actual": cost,
                "normalized_cost_avoided": avoided,
            },
        ),
    )
    return candidate, tid, baseline_tid


def test_post41_same_row_completion_satisfies_durable_recovery_target(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        candidate, tid, _baseline_tid = _complete_same_row_recovery(runner, db)
        assert db.get_trial(tid)["status"] == TrialStatus.COMPLETED.value
        assert db.get_trial(tid)["score"] == pytest.approx(1.65)
        assert runner._recovery_priority_specs(db) == []
        result = runner._prioritize_recovery_queue(db)
        assert result == {"active": False, "moved": 0, "ensured": 0, "targets": []}
        assert runner._candidate_fingerprint(candidate)


def test_post41_affordable_tail_ignores_stale_successful_recovery_duplicate(tmp_path):
    runner = _runner(tmp_path)
    runner.validator = SimpleNamespace(
        validate=lambda _candidate: SimpleNamespace(valid=True)
    )
    with _db(runner) as db:
        candidate, _tid, _baseline_tid = _complete_same_row_recovery(runner, db)
        # This is the exact stale queue shape that kept POST40 alive: recovery is
        # already successful in SQLite but an old durable queue copy still exists.
        runner.optimizer.queue = deque([candidate])
        runner._remaining_phase_normalized_cost = lambda *args, **kwargs: 0.0
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 0.0
        assert runner._affordable_persisted_frontier_tail(db) is None


def test_post41_quiescent_budget_completion_fires_with_stale_duplicate_at_ceiling(tmp_path):
    runner = _runner(tmp_path)
    runner.validator = SimpleNamespace(
        validate=lambda _candidate: SimpleNamespace(valid=True)
    )
    with _db(runner) as db:
        candidate, _tid, _baseline_tid = _complete_same_row_recovery(runner, db)
        runner.optimizer.queue = deque([candidate])
        runner._effective_phase_normalized_cost_budget = lambda _db: 126.458333334
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 100.0
        reason = runner._quiescent_budget_completion_reason(
            db,
            phase_normalized_cost=126.458333334,
            normalized_cost=126.458333334,
            has_pending=False,
        )
        assert reason is not None
        assert "quiescent after draining zero-cost recovery work" in reason
        assert "effective phase normalized-cost budget exhausted" in reason


def test_post41_quiescent_completion_does_not_fire_while_pending_work_exists(tmp_path):
    runner = _runner(tmp_path)
    with _db(runner) as db:
        runner._effective_phase_normalized_cost_budget = lambda _db: 1.0
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 0.0
        assert (
            runner._quiescent_budget_completion_reason(
                db,
                phase_normalized_cost=1.0,
                normalized_cost=1.0,
                has_pending=True,
            )
            is None
        )
