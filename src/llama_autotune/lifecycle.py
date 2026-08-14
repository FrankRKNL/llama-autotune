from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .errors import AutotuneError
from .storage.database import StudyDatabase
from .types import TrialStatus
from .util import canonical_json, utc_now


def backup_database(source: Path, destination: Path) -> None:
    """Create a transactionally consistent SQLite backup, including WAL state.

    Connections are closed explicitly, not merely committed: an open handle
    keeps the file locked (visibly on Windows) and defeats the purpose of a
    backup that must survive the running study.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(source)) as origin, closing(
        sqlite3.connect(destination)
    ) as backup:
        origin.backup(backup)
        row = backup.execute("PRAGMA integrity_check").fetchone()
        if row is None or str(row[0]).lower() != "ok":
            raise AutotuneError(f"SQLite backup integrity check failed: {destination}")


def recovery_state(database: StudyDatabase, study_id: str) -> dict[str, Any]:
    study = database.get_study(study_id)
    if study is None:
        raise AutotuneError(f"study {study_id!r} does not exist")
    phase_id = str(study.get("active_phase_id") or "")
    phase = database.get_phase(study_id, phase_id) if phase_id else None

    running_trials = [
        dict(row)
        for row in database.connection.execute(
            """
            SELECT id, phase_id, started_at, candidate_fingerprint
            FROM trials WHERE study_id=? AND status=? ORDER BY id
            """,
            (study_id, TrialStatus.RUNNING.value),
        ).fetchall()
    ]
    running_executions = [
        dict(row)
        for row in database.connection.execute(
            """
            SELECT execution_id, trial_id, phase_id, started_at,
                   workload_definition_fingerprint
            FROM workload_executions
            WHERE study_id=? AND status='running'
            ORDER BY execution_id
            """,
            (study_id,),
        ).fetchall()
    ]
    pending_terminal_schedule = int(
        database.connection.execute(
            """
            SELECT COUNT(*)
            FROM phase_schedules AS schedule
            JOIN trials AS trial ON trial.id=schedule.trial_id
            WHERE schedule.study_id=?
              AND schedule.status IN ('pending', 'running')
              AND trial.status NOT IN (?, ?)
            """,
            (study_id, TrialStatus.PROPOSED.value, TrialStatus.RUNNING.value),
        ).fetchone()[0]
    )
    stale = bool(
        running_trials
        or running_executions
        or pending_terminal_schedule
        or study.get("status") == "running"
        or (phase and phase.get("status") == "running")
    )
    return {
        "stale": stale,
        "study_status": study.get("status"),
        "active_phase": phase_id or None,
        "active_phase_status": phase.get("status") if phase else None,
        "running_trials": running_trials,
        "running_executions": running_executions,
        "pending_or_running_schedule_for_terminal_trials": pending_terminal_schedule,
    }


def recover_stale_lifecycle(
    database: StudyDatabase,
    study_id: str,
    *,
    close_active_phase: bool,
    reason: str,
) -> dict[str, Any]:
    """Reconcile an optimizer that died without committing terminal state.

    The method never deletes evidence. Completed samples belonging to a trial
    that was still running are retained but explicitly excluded from reuse, so
    a half-completed trial cannot silently influence later optimization.
    """

    before = recovery_state(database, study_id)
    if not before["stale"] and not close_active_phase:
        return {"changed": False, "before": before, "after": before}

    study = database.get_study(study_id)
    if study is None:
        raise AutotuneError(f"study {study_id!r} does not exist")
    phase_id = str(study.get("active_phase_id") or "")
    if close_active_phase and not phase_id:
        raise AutotuneError("cannot close a study without an active phase")

    now = utc_now()
    running_trial_ids = [int(row["id"]) for row in before["running_trials"]]
    excluded_completed_executions = 0
    historical_qualifications = 0

    with database.connection:
        if running_trial_ids:
            placeholders = ",".join("?" for _ in running_trial_ids)
            excluded_completed_executions = database.connection.execute(
                f"""
                UPDATE workload_executions
                SET status='invalid',
                    excluded_sample_reason=COALESCE(
                        excluded_sample_reason,
                        'parent trial was incomplete when post11 recovered the study'
                    )
                WHERE trial_id IN ({placeholders}) AND status='completed'
                """,
                running_trial_ids,
            ).rowcount
            historical_qualifications = database.connection.execute(
                f"""
                UPDATE qualification_results SET historical=1
                WHERE trial_id IN ({placeholders}) AND historical=0
                """,
                running_trial_ids,
            ).rowcount

        interrupted_executions = database.connection.execute(
            """
            UPDATE workload_executions
            SET completed_at=?, status='interrupted',
                correctness_passed=0,
                correctness_failure_reason=COALESCE(
                    correctness_failure_reason,
                    'optimizer process ended before sample commit'
                ),
                excluded_sample_reason=COALESCE(
                    excluded_sample_reason,
                    'post11 stale-lifecycle recovery'
                )
            WHERE study_id=? AND status='running'
            """,
            (now, study_id),
        ).rowcount

        interrupted_trials = database.connection.execute(
            """
            UPDATE trials
            SET status=?, ended_at=?, error_class='post11_stale_lifecycle_recovery',
                error_message='optimizer process ended before terminal trial state was committed'
            WHERE study_id=? AND status=?
            """,
            (
                TrialStatus.EXTERNALLY_INTERRUPTED.value,
                now,
                study_id,
                TrialStatus.RUNNING.value,
            ),
        ).rowcount

        reset_running_schedule = database.connection.execute(
            """
            UPDATE phase_schedules SET status='pending', started_at=NULL
            WHERE study_id=? AND status='running'
            """,
            (study_id,),
        ).rowcount
        skipped_terminal_schedule = database.connection.execute(
            """
            UPDATE phase_schedules
            SET status='skipped', completed_at=?
            WHERE study_id=? AND status='pending'
              AND EXISTS (
                  SELECT 1 FROM trials AS trial
                  WHERE trial.id=phase_schedules.trial_id
                    AND trial.status NOT IN (?, ?)
              )
            """,
            (now, study_id, TrialStatus.PROPOSED.value, TrialStatus.RUNNING.value),
        ).rowcount

        phase_status = "completed" if close_active_phase else "paused"
        study_status = "ready" if close_active_phase else "paused"
        effective_reason = reason.strip() or "unclean optimizer exit recovered by post11"
        if phase_id:
            database.connection.execute(
                """
                UPDATE phases
                SET status=?, stop_reason=?, ended_at=?, updated_at=?
                WHERE study_id=? AND id=?
                """,
                (phase_status, effective_reason, now, now, study_id, phase_id),
            )
        database.connection.execute(
            """
            UPDATE studies SET status=?, stop_reason=?, updated_at=? WHERE id=?
            """,
            (
                study_status,
                f"{phase_id}: {effective_reason}" if phase_id else effective_reason,
                now,
                study_id,
            ),
        )
        database._event(
            study_id,
            None,
            "stale_lifecycle_recovered",
            {
                "phase": phase_id or None,
                "phase_status": phase_status,
                "reason": effective_reason,
                "running_trial_ids": running_trial_ids,
                "interrupted_trials": interrupted_trials,
                "interrupted_executions": interrupted_executions,
                "excluded_completed_executions": excluded_completed_executions,
                "historical_qualifications": historical_qualifications,
                "reset_running_schedule": reset_running_schedule,
                "skipped_terminal_schedule": skipped_terminal_schedule,
            },
        )
        if phase_id:
            database.connection.execute(
                """
                INSERT INTO phase_stop_events(
                    study_id, phase_id, created_at, reason, evidence_json
                ) VALUES(?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    phase_id,
                    now,
                    effective_reason,
                    canonical_json(
                        {
                            "status": phase_status,
                            "recovered_by": "0.2.2.post11",
                            "running_trial_ids": running_trial_ids,
                        }
                    ),
                ),
            )

    after = recovery_state(database, study_id)
    return {
        "changed": True,
        "close_active_phase": close_active_phase,
        "reason": reason,
        "backup_required": True,
        "reconciled": {
            "interrupted_trials": interrupted_trials,
            "interrupted_executions": interrupted_executions,
            "excluded_completed_executions": excluded_completed_executions,
            "historical_qualifications": historical_qualifications,
            "reset_running_schedule": reset_running_schedule,
            "skipped_terminal_schedule": skipped_terminal_schedule,
        },
        "before": before,
        "after": after,
    }
