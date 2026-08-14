from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llama_autotune.optimizer.schedule import ScheduledExecution
from llama_autotune.phases import PhaseName
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyRunner
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)


class StorageTests(unittest.TestCase):
    def test_summary_counts_only_workloads_that_request_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "study.sqlite3"
            with StudyDatabase(path) as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                candidate = Candidate(
                    {"batch_size": 2048},
                    ProposalReason.BASELINE,
                    fidelity=Fidelity.SMOKE,
                )
                trial_id = database.propose_trial("study", candidate, "params")

                for index, cache_reuse_expected in enumerate((False, True)):
                    execution_id = database.start_workload_execution(
                        "study",
                        trial_id=trial_id,
                        phase_id="smoke",
                        candidate_fingerprint="candidate",
                        workload_definition_fingerprint=f"workload-{index}",
                        benchmark_environment_fingerprint="environment",
                        fidelity_requested=0,
                        repetition_index=0,
                        randomization_block=0,
                        prompt_tokens_requested=1024,
                        generation_tokens_requested=64,
                        raw_artifact_path=f"workload-{index}.json",
                    )
                    cache_evidence = {
                        "cache_reuse_expected": cache_reuse_expected,
                        "prefix_cache_protocol_requested": cache_reuse_expected,
                        "prefix_cache_protocol_completed": cache_reuse_expected,
                        "direct_cache_telemetry_available": False,
                        "cache_reuse_inferred": cache_reuse_expected,
                        "cache_reuse_confirmed": False,
                        "cache_evidence_policy": "protocol",
                    }
                    database.finish_workload_execution(
                        execution_id,
                        WorkloadMetrics(
                            workload=f"workload-{index}",
                            prompt_tokens_requested=1024,
                            prompt_tokens_actual=1024,
                            generated_tokens=64,
                            prompt_tps=1000,
                            generation_tps=50,
                            correctness_passed=True,
                            raw={"cache_evidence": cache_evidence},
                        ),
                    )

                cached = database.summary("study")["cached_workloads"]
                self.assertEqual(cached["executions"], 1)
                self.assertEqual(cached["protocol_completed"], 1)
                self.assertEqual(cached["reuse_inferred"], 1)
                self.assertEqual(cached["reuse_confirmed"], 0)
                self.assertEqual(cached["evidence_policies"], ["protocol"])

    def test_finishing_terminal_trial_skips_orphaned_schedule_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                database.ensure_phase("study", PhaseName.QUICK)
                candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION)
                trial_id = database.propose_trial(
                    "study", candidate, "candidate", phase_id="quick"
                )
                database.ensure_phase_schedule(
                    "study",
                    "quick",
                    [
                        ScheduledExecution(
                            randomization_block=0,
                            sequence_position=index,
                            candidate_fingerprint="candidate",
                            workload_definition_fingerprint=f"w{index}",
                            repetition_index=0,
                            schedule_reason="optimizer-trial",
                            seed=42,
                            trial_id=trial_id,
                        )
                        for index in range(2)
                    ],
                )
                database.start_trial("study", trial_id)
                execution_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="w0",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="trials/trial-000001/w0.benchy.json",
                )
                database.finish_trial(
                    "study",
                    trial_id,
                    TrialOutcome(
                        status=TrialStatus.CORRECTNESS_FAILURE,
                        trial_id=trial_id,
                        error_message="failed",
                    ),
                )
                statuses = [
                    row["status"]
                    for row in database.schedule_entries(
                        "study", "quick", trial_id=trial_id
                    )
                ]
                self.assertEqual(statuses, ["skipped", "skipped"])
                execution = database.connection.execute(
                    "SELECT * FROM workload_executions WHERE execution_id=?",
                    (execution_id,),
                ).fetchone()
                self.assertEqual(execution["status"], "interrupted")
                self.assertIsNotNone(execution["completed_at"])
                self.assertEqual(
                    execution["excluded_sample_reason"],
                    "parent trial terminalized before sample commit",
                )
                self.assertEqual(
                    execution["raw_artifact_path"],
                    "trials/trial-000001/w0.benchy.json",
                )

    def test_pause_trial_at_sample_boundary_preserves_committed_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                database.ensure_phase("study", PhaseName.QUICK)
                candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION)
                trial_id = database.propose_trial(
                    "study", candidate, "candidate", phase_id="quick"
                )
                database.ensure_phase_schedule(
                    "study",
                    "quick",
                    [
                        ScheduledExecution(
                            randomization_block=0,
                            sequence_position=index,
                            candidate_fingerprint="candidate",
                            workload_definition_fingerprint=f"w{index}",
                            repetition_index=0,
                            schedule_reason="optimizer-trial",
                            seed=42,
                            trial_id=trial_id,
                        )
                        for index in range(2)
                    ],
                )
                database.start_trial("study", trial_id)
                entries = database.schedule_entries(
                    "study", "quick", trial_id=trial_id
                )
                database.transition_schedule_entry(
                    int(entries[0]["schedule_id"]),
                    from_status="pending",
                    to_status="running",
                )
                database.transition_schedule_entry(
                    int(entries[1]["schedule_id"]),
                    from_status="pending",
                    to_status="running",
                )

                completed_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="w0",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="completed.benchy.json",
                )
                database.finish_workload_execution(
                    completed_id,
                    WorkloadMetrics(
                        workload="completed",
                        prompt_tokens_requested=1024,
                        prompt_tokens_actual=1024,
                        generated_tokens=64,
                        generation_tps=50,
                        correctness_passed=True,
                    ),
                )
                running_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="w1",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="running.benchy.json",
                )

                changed = database.pause_trial_at_sample_boundary(
                    "study", trial_id, reason="interrupted by user"
                )

                self.assertEqual(
                    changed,
                    {
                        "interrupted_workload_executions": 1,
                        "completed_schedule_entries": 1,
                        "reset_schedule_entries": 1,
                    },
                )
                trial = database.list_trials("study")[0]
                self.assertEqual(trial["status"], TrialStatus.PROPOSED.value)
                self.assertIsNone(trial["started_at"])
                executions = {
                    int(row["execution_id"]): row
                    for row in database.trial_workload_executions("study", trial_id)
                }
                self.assertEqual(executions[completed_id]["status"], "completed")
                self.assertEqual(
                    executions[completed_id]["raw_artifact_path"],
                    "completed.benchy.json",
                )
                self.assertEqual(executions[running_id]["status"], "interrupted")
                self.assertIsNotNone(executions[running_id]["completed_at"])
                self.assertEqual(
                    executions[running_id]["excluded_sample_reason"],
                    "interrupted by user",
                )
                self.assertEqual(
                    executions[running_id]["raw_artifact_path"],
                    "running.benchy.json",
                )
                schedules = database.schedule_entries(
                    "study", "quick", trial_id=trial_id
                )
                self.assertEqual([row["status"] for row in schedules], ["completed", "pending"])
                self.assertIsNotNone(schedules[0]["started_at"])
                self.assertIsNotNone(schedules[0]["completed_at"])
                self.assertIsNone(schedules[1]["started_at"])
                self.assertIsNone(schedules[1]["completed_at"])

    def test_verified_legacy_interrupt_reopens_only_uncommitted_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                database.ensure_phase("study", PhaseName.QUICK)
                candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION)
                trial_id = database.propose_trial(
                    "study", candidate, "candidate", phase_id="quick"
                )
                database.ensure_phase_schedule(
                    "study",
                    "quick",
                    [
                        ScheduledExecution(
                            randomization_block=0,
                            sequence_position=index,
                            candidate_fingerprint="candidate",
                            workload_definition_fingerprint=f"w{index}",
                            repetition_index=0,
                            schedule_reason="optimizer-trial",
                            seed=42,
                            trial_id=trial_id,
                        )
                        for index in range(2)
                    ],
                )
                database.start_trial("study", trial_id)
                entries = database.schedule_entries(
                    "study", "quick", trial_id=trial_id
                )
                for entry in entries:
                    database.transition_schedule_entry(
                        int(entry["schedule_id"]),
                        from_status="pending",
                        to_status="running",
                    )

                completed_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="w0",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="completed.benchy.json",
                )
                database.finish_workload_execution(
                    completed_id,
                    WorkloadMetrics(
                        workload="completed",
                        prompt_tokens_requested=1024,
                        generated_tokens=64,
                        generation_tps=50,
                        correctness_passed=True,
                    ),
                )
                interrupted_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="w1",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="interrupted.benchy.json",
                )
                database.finish_trial(
                    "study",
                    trial_id,
                    TrialOutcome(status=TrialStatus.EXTERNALLY_INTERRUPTED),
                )

                detail = database.reopen_cleanly_interrupted_trial(
                    "study", trial_id, reason="verified cleanup"
                )

                self.assertEqual(
                    detail,
                    {
                        "completed_schedule_entries": 1,
                        "reset_schedule_entries": 1,
                    },
                )
                self.assertEqual(
                    database.list_trials("study")[0]["status"],
                    TrialStatus.PROPOSED.value,
                )
                executions = {
                    int(row["execution_id"]): row
                    for row in database.trial_workload_executions("study", trial_id)
                }
                self.assertEqual(executions[completed_id]["status"], "completed")
                self.assertEqual(executions[interrupted_id]["status"], "interrupted")
                schedules = database.schedule_entries(
                    "study", "quick", trial_id=trial_id
                )
                self.assertEqual(
                    [row["status"] for row in schedules],
                    ["completed", "pending"],
                )

    def test_trial_persistence_and_resume_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "study.sqlite3"
            with StudyDatabase(path) as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={"immutable": {"ctx_size": 262144}},
                    config_fingerprint="abc",
                )
                self.assertEqual(database.active_runtime_seconds("study"), 0.0)
                database.add_active_runtime_seconds("study", 12.5)
                self.assertEqual(database.active_runtime_seconds("study"), 12.5)
                candidate = Candidate(
                    {"batch_size": 2048},
                    ProposalReason.BASELINE,
                    fidelity=Fidelity.SMOKE,
                )
                trial_id = database.propose_trial("study", candidate, "params")
                database.start_trial("study", trial_id)
                self.assertEqual(database.mark_running_interrupted("study"), 1)
                recovered = database.list_trials("study")[0]
                self.assertEqual(recovered["status"], TrialStatus.PROPOSED.value)

                # Resume the same durable trial identity; do not create a duplicate.
                second = trial_id
                database.start_trial("study", second)
                outcome = TrialOutcome(
                    status=TrialStatus.COMPLETED,
                    metrics=[
                        WorkloadMetrics(
                            workload="short",
                            prompt_tokens_requested=1024,
                            generation_tps=50,
                            correctness_passed=True,
                        )
                    ],
                    score=1.0,
                )
                database.finish_trial("study", second, outcome)
                self.assertEqual(database.workload_metrics(second)[0]["generation_tps"], 50)
                with self.assertRaises(KeyError):
                    database.start_trial("study", second)
                with self.assertRaises(KeyError):
                    database.finish_trial("study", second, outcome)
                database.reclassify_trial("study", second, TrialStatus.PROMOTED)
                self.assertEqual(
                    database.list_trials("study")[-1]["status"],
                    TrialStatus.PROMOTED.value,
                )
                artifact_dir = Path(temporary) / "trials" / "trial-000001"
                artifact_dir.mkdir(parents=True)
                (artifact_dir / "server.log").write_text("evidence\n")
                self.assertEqual(database.register_artifacts(second, artifact_dir), 1)
                artifact = database.connection.execute(
                    "SELECT * FROM artifacts WHERE trial_id=?",
                    (second,),
                ).fetchone()
                self.assertIsNotNone(artifact)
                self.assertEqual(artifact["path"], "trials/trial-000001/server.log")
                self.assertEqual(database.register_artifacts(second, artifact_dir), 1)
                self.assertEqual(len(database.list_events("study")), 8)
            self.assertTrue((Path(temporary) / "events.jsonl").is_file())

    def test_derived_evidence_migration_is_limited_to_successful_trials(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                candidate = Candidate(
                    {"batch_size": 2048},
                    ProposalReason.BASELINE,
                    fidelity=Fidelity.SMOKE,
                )
                trial_id = database.propose_trial("study", candidate, "successful")
                database.start_trial("study", trial_id)
                execution_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="smoke",
                    candidate_fingerprint="successful",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path="raw.benchy.json",
                )
                database.finish_workload_execution(
                    execution_id,
                    WorkloadMetrics(
                        workload="short",
                        prompt_tokens_requested=1024,
                        prompt_tokens_actual=1024,
                        generated_tokens=64,
                        generation_tps=50,
                        correctness_passed=True,
                    ),
                )
                database.finish_trial(
                    "study",
                    trial_id,
                    TrialOutcome(
                        status=TrialStatus.COMPLETED,
                        trial_id=trial_id,
                        score=1.0,
                        resource_summary={"score_protocol": "old"},
                    ),
                )

                database.update_trial_derived_evidence(
                    "study",
                    trial_id,
                    score=2.5,
                    resource_summary={
                        "score_protocol": "fixed",
                        "score_components": {"throughput": 2.5},
                    },
                )

                migrated = database.list_trials("study")[0]
                self.assertEqual(migrated["status"], TrialStatus.COMPLETED.value)
                self.assertEqual(migrated["score"], 2.5)
                self.assertEqual(migrated["resource"]["score_protocol"], "fixed")
                execution = database.trial_workload_executions("study", trial_id)[0]
                self.assertEqual(execution["status"], "completed")
                self.assertEqual(execution["raw_artifact_path"], "raw.benchy.json")
                event = database.list_events("study")[-1]
                self.assertEqual(event["event"], "trial_derived_evidence_updated")
                self.assertEqual(event["payload"]["previous_score"], 1.0)
                self.assertEqual(event["payload"]["score"], 2.5)
                self.assertNotEqual(
                    event["payload"]["previous_resource_fingerprint"],
                    event["payload"]["resource_fingerprint"],
                )

                proposed_id = database.propose_trial("study", candidate, "proposed")
                with self.assertRaises(KeyError):
                    database.update_trial_derived_evidence(
                        "study",
                        proposed_id,
                        score=3.0,
                        resource_summary={"score_protocol": "invalid"},
                    )

    def test_proposed_trial_remains_resumable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                candidate = Candidate(
                    {"batch_size": 4096},
                    ProposalReason.RANDOM_EXPLORATION,
                    fidelity=Fidelity.CORE,
                )
                trial_id = database.propose_trial("study", candidate, "params")
                self.assertEqual(database.mark_running_interrupted("study"), 0)
                runner = StudyRunner.__new__(StudyRunner)
                runner.study_id = "study"
                pending = runner._pending_trials(database)
                self.assertEqual(pending, [(candidate, trial_id)])

    def test_artifact_registration_skips_symlinks_and_rejects_escape(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            tempfile.TemporaryDirectory() as external,
        ):
            root = Path(temporary)
            with StudyDatabase(root / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                candidate = Candidate({}, ProposalReason.BASELINE)
                trial_id = database.propose_trial("study", candidate, "params")
                artifact_dir = root / "trials" / "trial-000001"
                artifact_dir.mkdir(parents=True)
                outside = Path(external) / "outside.log"
                outside.write_text("outside\n")
                try:
                    (artifact_dir / "escape.log").symlink_to(outside)
                except OSError as exc:
                    self.skipTest(f"symbolic links are unavailable on this host: {exc}")
                self.assertEqual(database.register_artifacts(trial_id, artifact_dir), 0)
                count = database.connection.execute(
                    "SELECT COUNT(*) FROM artifacts WHERE trial_id=?",
                    (trial_id,),
                ).fetchone()[0]
                self.assertEqual(count, 0)
                with self.assertRaises(ValueError):
                    database.register_artifacts(trial_id, Path(external))


if __name__ == "__main__":
    unittest.main()
