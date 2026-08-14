from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from helpers import make_config

from llama_autotune.lifecycle import backup_database, recover_stale_lifecycle, recovery_state
from llama_autotune.phases import PhaseName
from llama_autotune.progress import format_progress, progress_snapshot
from llama_autotune.reporting.markdown import _llama_version_display
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)


class Post11LifecycleTests(unittest.TestCase):
    def test_stale_recovery_excludes_partial_trial_and_closes_phase(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database_path = root / "study.sqlite3"
            with StudyDatabase(database_path) as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="config",
                )
                database.activate_phase("study", PhaseName.QUICK)
                candidate = Candidate(
                    {"batch_size": 4096},
                    ProposalReason.BRANCH_SEED,
                    fidelity=Fidelity.CORE,
                )
                trial_id = database.propose_trial(
                    "study",
                    candidate,
                    "candidate",
                    phase_id="quick",
                )
                database.start_trial("study", trial_id)
                database.register_workload_definition(
                    "study",
                    name="short",
                    fingerprint="workload",
                    definition={"name": "short", "prompt_tokens": 1024},
                )
                completed = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=1,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="completed.json",
                )
                database.finish_workload_execution(
                    completed,
                    WorkloadMetrics(
                        workload="short",
                        prompt_tokens_requested=1024,
                        prompt_tokens_actual=1024,
                        generated_tokens=64,
                        prompt_tps=1000,
                        generation_tps=50,
                        correctness_passed=True,
                    ),
                )
                running = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload-running",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=1,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=65536,
                    generation_tokens_requested=256,
                    raw_artifact_path="running.json",
                )
                database.connection.execute(
                    """
                    INSERT INTO phase_schedules(
                        study_id, phase_id, randomization_block, sequence_position,
                        trial_id, candidate_fingerprint,
                        workload_definition_fingerprint, repetition_index,
                        schedule_reason, seed, status, created_at
                    ) VALUES('study', 'quick', 0, 0, ?, 'candidate',
                             'workload', 0, 'optimizer-trial', 42, 'pending', 'now')
                    """,
                    (trial_id,),
                )
                database.connection.commit()

                before = recovery_state(database, "study")
                self.assertTrue(before["stale"])
                result = recover_stale_lifecycle(
                    database,
                    "study",
                    close_active_phase=True,
                    reason="quick accepted after unclean exit",
                )

                self.assertTrue(result["changed"])
                trial = database.list_trials("study")[0]
                self.assertEqual(trial["status"], TrialStatus.EXTERNALLY_INTERRUPTED.value)
                executions = database.connection.execute(
                    """
                    SELECT execution_id, status, excluded_sample_reason
                    FROM workload_executions ORDER BY execution_id
                    """
                ).fetchall()
                self.assertEqual(executions[0]["status"], "invalid")
                self.assertIsNotNone(executions[0]["excluded_sample_reason"])
                self.assertEqual(executions[1]["execution_id"], running)
                self.assertEqual(executions[1]["status"], "interrupted")
                schedule = database.connection.execute(
                    "SELECT status FROM phase_schedules"
                ).fetchone()
                self.assertEqual(schedule["status"], "skipped")
                phase = database.get_phase("study", "quick")
                self.assertEqual(phase["status"], "completed")
                self.assertEqual(database.get_study("study")["status"], "ready")
                reusable = database.compatible_workload_executions(
                    "study",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                )
                self.assertEqual(reusable, [])

    def test_sqlite_backup_contains_wal_commits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "study.sqlite3"
            destination = root / "backup.sqlite3"
            with StudyDatabase(source) as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="config",
                )
                backup_database(source, destination)
            with StudyDatabase(destination) as restored:
                self.assertEqual(restored.get_study("study")["name"], "Study")

    def test_completed_phase_resumes_at_next_enabled_phase(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.gguf"
            model.write_bytes(b"GGUF")
            config = make_config(model)
            paths = StudyPaths(root / "study")
            with StudyDatabase(paths.database) as database:
                database.create_study(
                    study_id="test-study",
                    name="test-study",
                    config=config.to_dict(),
                    config_fingerprint="config",
                )
                database.activate_phase("test-study", PhaseName.QUICK)
                database.finish_phase(
                    "test-study",
                    PhaseName.QUICK,
                    status="completed",
                    reason="quick complete",
                )
            runner = StudyRunner.__new__(StudyRunner)
            runner.config = config
            runner.paths = paths
            runner.study_id = "test-study"
            self.assertEqual(runner._resolve_phase(None), PhaseName.STANDARD)

    def test_progress_distinguishes_attempted_trials_from_all_records(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.gguf"
            model.write_bytes(b"GGUF")
            config = make_config(model)
            paths = StudyPaths(root / "study")
            with StudyDatabase(paths.database) as database:
                database.create_study(
                    study_id="test-study",
                    name="test-study",
                    config=config.to_dict(),
                    config_fingerprint="config",
                )
                database.activate_phase("test-study", PhaseName.QUICK)
                valid = Candidate(
                    {"batch_size": 4096},
                    ProposalReason.BRANCH_SEED,
                    fidelity=Fidelity.CORE,
                )
                valid_id = database.propose_trial("test-study", valid, "valid", phase_id="quick")
                database.start_trial("test-study", valid_id)
                database.finish_trial(
                    "test-study",
                    valid_id,
                    TrialOutcome(status=TrialStatus.COMPLETED, score=1.0),
                )
                invalid_id = database.propose_trial(
                    "test-study", valid, "invalid", phase_id="quick"
                )
                database.finish_trial(
                    "test-study",
                    invalid_id,
                    TrialOutcome(status=TrialStatus.INFEASIBLE),
                )
            snapshot = progress_snapshot(paths, config, include_runtime=False)
            self.assertEqual(snapshot["attempted_trials"], 1)
            self.assertEqual(snapshot["phase_trial_records"], 2)
            self.assertIn("Uitgevoerde trials:    1", format_progress(snapshot))

    def test_report_version_display_removes_rocm_diagnostic(self) -> None:
        dirty = (
            "0.00.000.837 E ggml_rocm_init: failed to initialize ROCm: "
            "no ROCm-capable device is detected version: 1 (b41ce12) "
            "built with GNU 13.3.0 for Linux x86_64"
        )
        cleaned = _llama_version_display(dirty)
        self.assertEqual(
            cleaned,
            "version: 1 (b41ce12); built with GNU 13.3.0 for Linux x86_64",
        )
        self.assertNotIn("failed to initialize", cleaned)


if __name__ == "__main__":
    unittest.main()
