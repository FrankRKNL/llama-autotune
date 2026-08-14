from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from llama_autotune.storage.database import SCHEMA_VERSION, StudyDatabase
from llama_autotune.types import Candidate, ProposalReason, WorkloadMetrics


class SamplePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "study.sqlite3"
        self.database = StudyDatabase(self.path)
        self.database.create_study(
            study_id="study",
            name="Study",
            config={},
            config_fingerprint="config",
        )
        candidate = Candidate({"batch_size": 1024}, ProposalReason.BASELINE)
        self.trial_id = self.database.propose_trial("study", candidate, "candidate")

    def tearDown(self) -> None:
        self.database.close()
        self.temporary.cleanup()

    def _add(
        self,
        index: int,
        *,
        environment: str = "environment",
        prompt_tps: float = 1000.0,
        artifact: str | None = None,
    ) -> int:
        execution_id = self.database.start_workload_execution(
            "study",
            trial_id=self.trial_id,
            phase_id="quick",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint="workload",
            benchmark_environment_fingerprint=environment,
            fidelity_requested=1,
            repetition_index=index,
            randomization_block=0,
            prompt_tokens_requested=1024,
            generation_tokens_requested=64,
            raw_artifact_path=artifact or f"trials/sample-{index}.json",
        )
        self.database.finish_workload_execution(
            execution_id,
            WorkloadMetrics(
                workload="short",
                prompt_tokens_requested=1024,
                prompt_tokens_actual=1024,
                generated_tokens=64,
                prompt_tps=prompt_tps,
                generation_tps=50,
                ttft_ms=25,
                correctness_passed=True,
                raw={"selected_benchmark": {"prompt_size": 1024}},
            ),
        )
        return execution_id

    def test_f0_one_plus_f1_one_produces_two_total_samples(self) -> None:
        self._add(0)
        self.assertEqual(
            self.database.missing_repetition_indices(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                target_repetitions=2,
            ),
            [1],
        )
        self._add(1)
        self.assertEqual(
            len(
                self.database.compatible_workload_executions(
                    "study",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                )
            ),
            2,
        )

    def test_promotion_from_three_to_seven_adds_exactly_four(self) -> None:
        for index in range(3):
            self._add(index)
        self.assertEqual(
            self.database.missing_repetition_indices(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                target_repetitions=7,
            ),
            [3, 4, 5, 6],
        )

    def test_incompatible_environment_samples_do_not_combine(self) -> None:
        self._add(0, environment="old")
        self.assertEqual(
            self.database.missing_repetition_indices(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="new",
                target_repetitions=1,
            ),
            [0],
        )

    def test_raw_artifact_paths_remain_distinct(self) -> None:
        self._add(0, artifact="trials/a.json")
        self._add(1, artifact="trials/b.json")
        rows = self.database.compatible_workload_executions(
            "study",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint="workload",
            benchmark_environment_fingerprint="environment",
        )
        self.assertEqual(
            {row["raw_artifact_path"] for row in rows},
            {"trials/a.json", "trials/b.json"},
        )

    def test_resume_retries_interrupted_index_without_duplicate_completion(self) -> None:
        execution = self.database.start_workload_execution(
            "study",
            trial_id=self.trial_id,
            phase_id="quick",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint="workload",
            benchmark_environment_fingerprint="environment",
            fidelity_requested=0,
            repetition_index=0,
            randomization_block=0,
            prompt_tokens_requested=1024,
            generation_tokens_requested=64,
            raw_artifact_path="interrupted.json",
        )
        self.assertGreater(execution, 0)
        self.database.reconcile_running_workload_executions("study")
        self.assertEqual(
            self.database.missing_repetition_indices(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                target_repetitions=1,
            ),
            [0],
        )
        self._add(0)
        self.assertEqual(
            self.database.missing_repetition_indices(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                target_repetitions=1,
            ),
            [],
        )

    def test_trial_repetition_target_is_persisted_once_for_resume(self) -> None:
        self.assertEqual(
            self.database.ensure_trial_schedule_target("study", self.trial_id, 4),
            4,
        )
        self.assertEqual(
            self.database.ensure_trial_schedule_target("study", self.trial_id, 9),
            4,
        )

    def test_fresh_workload_index_advances_past_failed_attempts(self) -> None:
        execution = self.database.start_workload_execution(
            "study",
            trial_id=self.trial_id,
            phase_id="quick",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint="workload",
            benchmark_environment_fingerprint="environment",
            fidelity_requested=0,
            repetition_index=5,
            randomization_block=0,
            prompt_tokens_requested=1024,
            generation_tokens_requested=64,
            raw_artifact_path="failed.json",
        )
        self.database.fail_workload_execution(
            execution,
            status="failed",
            reason="transient failure",
        )
        self.assertEqual(
            self.database.next_workload_repetition_index(
                "study",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
            ),
            6,
        )

    def test_outlier_policy_preserves_all_raw_samples(self) -> None:
        for index, value in enumerate((1000, 1001, 999, 5000)):
            self._add(index, prompt_tps=value)
        aggregate = self.database.recompute_workload_aggregate(
            "study",
            candidate_fingerprint="candidate",
            workload_definition_fingerprint="workload",
            benchmark_environment_fingerprint="environment",
            outlier_policy="mad",
        )
        self.assertEqual(aggregate["raw"]["prompt_tps"]["count"], 4)
        self.assertEqual(
            len(
                self.database.compatible_workload_executions(
                    "study",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                )
            ),
            4,
        )
        self.assertTrue(aggregate["detected_outliers"]["prompt_tps"])

    def test_legacy_aggregate_is_not_fabricated_into_samples(self) -> None:
        self.database.close()
        legacy = sqlite3.connect(self.path)
        legacy.execute("UPDATE metadata SET value='4' WHERE key='schema_version'")
        legacy.commit()
        legacy.close()
        with StudyDatabase(self.path) as migrated:
            version = migrated.connection.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()[0]
            self.assertEqual(int(version), SCHEMA_VERSION)
            count = migrated.connection.execute(
                "SELECT COUNT(*) FROM workload_executions"
            ).fetchone()[0]
            self.assertEqual(count, 0)
        self.database = StudyDatabase(self.path)


if __name__ == "__main__":
    unittest.main()
