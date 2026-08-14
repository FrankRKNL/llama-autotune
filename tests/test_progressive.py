from __future__ import annotations

import json
import signal
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from helpers import capabilities, make_config

from llama_autotune.cli import _study_summary, build_parser
from llama_autotune.config.schema import ChatTemplateSettings
from llama_autotune.errors import DiscoveryError
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.optimizer.warm_start import classify_environment_compatibility
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.simulator.harness import run_simulation
from llama_autotune.storage.database import SCHEMA_VERSION, StudyDatabase
from llama_autotune.study import (
    StudyPaths,
    StudyRunner,
    _aggregate_execution_rows,
    _failure_outcome,
    _verify_benchy_pin,
    inspect_chat_template_policy,
    inspect_tokenizer_policy,
)
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)
from llama_autotune.util import atomic_write_json


def json_line(value: object) -> str:
    return json.dumps(value)


class ProgressiveStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"model")
        self.config = make_config(self.model)
        self.capabilities = capabilities()
        self.space = build_search_space(
            self.config,
            self.capabilities,
            {"gpu": {"devices": [{"runtime_key": f"card{index}"} for index in range(4)]}},
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_both_termination_signals_install_pause_handler(self) -> None:
        runner = StudyRunner.__new__(StudyRunner)
        runner.stop_requested = False
        with patch("llama_autotune.study.signal.signal") as install:
            runner._install_signal_handlers()
        self.assertEqual(
            [call.args[0] for call in install.call_args_list],
            [signal.SIGINT, signal.SIGTERM],
        )

    def test_mtp_sequence_removal_fatal_is_never_successful_evidence(self) -> None:
        outcome = _failure_outcome(
            RuntimeError("server disconnected"),
            "fatal: failed to remove sequence during checkpoint rollback",
        )
        self.assertEqual(outcome.status, TrialStatus.CORRECTNESS_FAILURE)
        self.assertFalse(outcome.qualified)

    def _runner(self) -> StudyRunner:
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        runner.phase = PhaseName.DEEP
        runner.phase_policy = PHASE_POLICIES[PhaseName.DEEP]
        runner.study_id = "study"
        runner.search_space = self.space
        runner.discovery = {
            "environment_fingerprint": "environment",
            "llama_benchy": {
                "version": "llama-benchy 0.4.0",
                "flags": ["--concurrency"],
            },
            "model": {"fingerprint": {"sha256": "model"}},
            "image": {
                "binary_sha256": "binary",
                "image_id": "image",
                "repo_digests": ["image@sha256:digest"],
            },
            "tokenizer_policy": {
                "resolved": True,
                "value": "Qwen/Qwen3.6-27B",
            },
            "chat_template_policy": {"effective_mode": "external"},
        }
        runner.current_environment = {"environment_fingerprint": "environment"}
        runner.optimizer = RacingOptimizer(
            self.config,
            self.space,
            CandidateValidator(self.config, self.capabilities, self.space),
        )
        return runner

    def test_cli_exposes_explicit_progressive_phase(self) -> None:
        args = build_parser().parse_args(
            [
                "optimize",
                "--study-dir",
                "study",
                "--phase",
                "deep",
            ]
        )
        self.assertEqual(args.phase, "deep")

    def test_benchy_version_mismatch_is_rejected(self) -> None:
        config = replace(
            self.config,
            benchmark=replace(
                self.config.benchmark,
                version_requirement="0.4.0",
            ),
        )
        with self.assertRaisesRegex(Exception, "does not contain configured pin"):
            _verify_benchy_pin(
                config,
                {"llama_benchy": {"version": "llama-benchy 0.3.0"}},
            )

    def test_tokenizer_auto_is_rejected_when_no_exact_source_exists(self) -> None:
        policy = inspect_tokenizer_policy(self.config)
        self.assertFalse(policy["resolved"])
        explicit = replace(
            self.config,
            model=replace(
                self.config.model,
                tokenizer="Qwen/Qwen3.6-27B",
            ),
        )
        resolved = inspect_tokenizer_policy(explicit)
        self.assertTrue(resolved["resolved"])
        self.assertEqual(resolved["resolved_model"], "Qwen/Qwen3.6-27B")

    def test_external_template_is_required_and_fingerprint_changes(self) -> None:
        template = self.model.parent / "chat_template.jinja"
        external = replace(
            self.config,
            model=replace(
                self.config.model,
                chat_template=ChatTemplateSettings(
                    mode="external",
                    external_container_path="/models/chat_template.jinja",
                ),
            ),
        )
        with self.assertRaises(DiscoveryError):
            inspect_chat_template_policy(
                external,
                {"summary": {"chat_templates": {}}},
            )
        template.write_text("{{ messages }}", encoding="utf-8")
        first = inspect_chat_template_policy(
            external,
            {"summary": {"chat_templates": {}}},
        )
        template.write_text("{{ messages | list }}", encoding="utf-8")
        second = inspect_chat_template_policy(
            external,
            {"summary": {"chat_templates": {}}},
        )
        self.assertNotEqual(
            first["external_fingerprint"]["sha256"],
            second["external_fingerprint"]["sha256"],
        )

    def test_quick_state_continues_into_deep_without_reset(self) -> None:
        validator = CandidateValidator(
            self.config,
            self.capabilities,
            self.space,
        )
        quick = RacingOptimizer(self.config, self.space, validator)
        candidate = quick.propose(max_fidelity=Fidelity.CORE)
        self.assertIsNotNone(candidate)
        assert candidate is not None
        quick.observe(
            candidate,
            TrialOutcome(
                TrialStatus.COMPLETED,
                trial_id=1,
                score=10.0,
                resource_summary={
                    "score_confidence": {
                        "median": 10.0,
                        "low": 9.9,
                        "high": 10.1,
                        "repetitions": 2,
                    }
                },
            ),
        )
        restored = RacingOptimizer(self.config, self.space, validator)
        restored.load_state_dict(quick.state_dict())
        self.assertEqual(restored.observed_trial_ids, {1})
        self.assertEqual(len(restored.completed), 1)
        promoted = [
            item
            for item in restored.queue
            if item.parent_trial_id == 1 and item.fidelity == Fidelity.CORE
        ]
        self.assertEqual(len(promoted), 1)
        self.assertEqual(
            restored.state_dict()["empirical_memory_model"],
            quick.state_dict()["empirical_memory_model"],
        )

    def test_environment_compatibility_has_four_explicit_classes(self) -> None:
        base = {
            "environment_fingerprint": "same",
            "model": {
                "fingerprint": {"sha256": "model"},
                "summary": {"architecture": "qwen", "block_count": 64},
            },
            "image": {"binary_sha256": "binary", "image_id": "image"},
            "llama_benchy": {"version": "0.4.0"},
            "chat_template_policy": {"external_fingerprint": "template"},
            "tokenizer_policy": {"fingerprint": "tokenizer"},
            "host": {"gpu": {"backend": "rocm"}},
        }
        self.assertEqual(
            classify_environment_compatibility(base, dict(base)),
            "fully compatible",
        )
        drifted = {**base, "environment_fingerprint": "other"}
        self.assertEqual(
            classify_environment_compatibility(base, drifted),
            "compatible after confirmation",
        )
        historical = {
            "model": {"summary": {"architecture": "qwen", "block_count": 64}},
            "host": {"gpu": {"backend": "rocm"}},
        }
        self.assertEqual(
            classify_environment_compatibility(base, historical),
            "historical prior only",
        )
        incompatible = {
            "model": {"summary": {"architecture": "llama"}},
            "host": {"gpu": {"backend": "cuda"}},
        }
        self.assertEqual(
            classify_environment_compatibility(base, incompatible),
            "incompatible",
        )

    def test_semantically_equal_tensor_splits_share_fingerprint(self) -> None:
        left = Candidate(
            {"tensor_split": [1, 1], "split_mode": "tensor"},
            ProposalReason.RANDOM_EXPLORATION,
        )
        right = Candidate(
            {"split_mode": "tensor", "tensor_split": [2, 2]},
            ProposalReason.LOCAL_NEIGHBOR,
        )
        self.assertEqual(left.canonical_parameters(), right.canonical_parameters())

    def test_asymmetric_splits_are_generated_for_four_gpus(self) -> None:
        spec = self.space.get("tensor_split")
        two_gpu = [value for value in spec.values if len(value) == 2]
        four_gpu = [value for value in spec.values if len(value) == 4]
        self.assertTrue(any(value[0] != value[1] for value in two_gpu))
        self.assertTrue(any(len(set(value)) > 1 for value in four_gpu))
        self.assertTrue(all(abs(sum(value) - 1.0) < 1e-7 for value in spec.values))

    def test_new_external_gpu_process_marks_trial_contaminated(self) -> None:
        runner = self._runner()
        telemetry = self.root / "telemetry.jsonl"
        telemetry.write_text(
            json_line(
                {
                    "rocm": {
                        "value": {
                            "card0": {
                                "process_100": {"pid": 100},
                                "process_200": {"pid": 200},
                            }
                        }
                    }
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = runner._trial_gpu_interference(
            telemetry,
            before={"rocm": {"value": {}}},
            candidate=Candidate(
                {**self.config.baseline, "gpu_subset": (0, 1)},
                ProposalReason.BASELINE,
            ),
            owned_host_pid=100,
        )
        self.assertTrue(result["contaminated"])
        self.assertEqual(result["unexpected_pids"]["card0"], [200])

    def test_rocm_compound_pid_row_does_not_treat_gpu_count_or_vram_as_pids(self) -> None:
        runner = self._runner()
        telemetry = self.root / "telemetry.jsonl"
        telemetry.write_text(
            json_line(
                {"rocm": {"value": {"system": {"PID": ["1142178 llama-server 2 35339673600 0 0"]}}}}
            )
            + "\n",
            encoding="utf-8",
        )
        result = runner._trial_gpu_interference(
            telemetry,
            before={"rocm": {"value": {}}},
            candidate=Candidate(
                {**self.config.baseline, "gpu_subset": (0, 1)},
                ProposalReason.BASELINE,
            ),
            owned_host_pid=1142178,
        )
        self.assertFalse(result["contaminated"])
        self.assertEqual(result["unexpected_pids"], {})

    def test_non_cached_workload_ignores_inapplicable_cache_evidence(self) -> None:
        workload = self.config.workloads[0]
        metric = _aggregate_execution_rows(
            workload,
            [
                {
                    "execution_id": 1,
                    "repetition_index": 0,
                    "prompt_tokens_requested": 1024,
                    "prompt_tokens_actual": 1024,
                    "generation_tokens_actual": 64,
                    "prompt_tps": 900.0,
                    "generation_tps": 20.0,
                    "correctness_passed": True,
                    "correctness_failure_reason": None,
                    "raw": {
                        "cache_evidence": {
                            "evidence_policy_satisfied": False,
                            "prefix_cache_protocol_completed": False,
                            "cache_reuse_inferred": False,
                            "cache_reuse_confirmed": False,
                            "direct_cache_hit_tokens": None,
                            "newly_processed_prompt_tokens": None,
                        }
                    },
                }
            ],
        )
        self.assertFalse(workload.cache_reuse_expected)
        self.assertTrue(metric.correctness_passed)

    def test_exclude_busy_gpu_policy_rewrites_new_candidate_identity(self) -> None:
        runner = self._runner()
        runner.config = replace(
            self.config,
            gpu_occupancy=replace(
                self.config.gpu_occupancy,
                policy="exclude-busy-gpus",
            ),
        )
        candidate = Candidate(
            {
                **self.config.baseline,
                "gpu_subset": (0, 1, 2),
                "split_mode": "tensor",
                "tensor_split": [0.2, 0.3, 0.5],
                "main_gpu": 2,
            },
            ProposalReason.RANDOM_EXPLORATION,
        )
        telemetry = {
            "rocm": {
                "value": {
                    "card0": {
                        "VRAM Total Memory (B)": 24 * 1024**3,
                        "VRAM Total Used Memory (B)": 0,
                    },
                    "card1": {
                        "VRAM Total Memory (B)": 24 * 1024**3,
                        "VRAM Total Used Memory (B)": 1024**3,
                        "process_200": {"pid": 200},
                    },
                    "card2": {
                        "VRAM Total Memory (B)": 24 * 1024**3,
                        "VRAM Total Used Memory (B)": 0,
                    },
                }
            }
        }
        with patch("llama_autotune.study.capture_telemetry", return_value=telemetry):
            rewritten = runner._exclude_busy_gpus(candidate)
        self.assertEqual(rewritten.parameters["gpu_subset"], (0, 2))
        self.assertEqual(rewritten.parameters["visible_device_indices"], "0,2")
        self.assertEqual(rewritten.parameters["tensor_split"], (0.28571429, 0.71428571))
        self.assertEqual(rewritten.parameters["main_gpu"], 1)
        self.assertNotEqual(
            runner._candidate_fingerprint(candidate),
            runner._candidate_fingerprint(rewritten),
        )

    def test_workload_reuse_requires_compatible_definition_and_enough_runs(self) -> None:
        runner = self._runner()
        candidate = Candidate(
            dict(self.config.baseline),
            ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        )
        fingerprint = runner._candidate_fingerprint(candidate)
        definition = runner._benchmark_definition_fingerprint()
        database_path = self.root / "study.sqlite3"
        with StudyDatabase(database_path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            trial_id = database.propose_trial(
                "study",
                candidate,
                fingerprint,
                phase_id="quick",
                metadata={
                    "candidate_fingerprint": fingerprint,
                    "environment_fingerprint": "environment",
                    "benchmark_definition_fingerprint": definition,
                },
            )
            database.start_trial("study", trial_id)
            metric = WorkloadMetrics(
                workload="short",
                prompt_tokens_requested=1024,
                prompt_tokens_actual=1024,
                generated_tokens=64,
                prompt_tps=100.0,
                generation_tps=50.0,
                correctness_passed=True,
                raw={
                    "_measurement_runs": 5,
                    "_benchmark_definition_fingerprint": definition,
                },
            )
            database.finish_trial(
                "study",
                trial_id,
                TrialOutcome(
                    TrialStatus.COMPLETED,
                    trial_id=trial_id,
                    metrics=[metric],
                    score=1.0,
                ),
            )
            promoted = Candidate(
                dict(self.config.baseline),
                ProposalReason.PROMOTION,
                parent_trial_id=trial_id,
                fidelity=Fidelity.CORE,
            )
            reusable = runner._reusable_metrics(database, promoted)
            self.assertEqual(set(reusable), {"short"})
            self.assertEqual(
                reusable["short"].raw["_source_trial_id"],
                trial_id,
            )

    def test_deterministic_failures_reuse_but_transient_failures_retry(self) -> None:
        candidate = Candidate(
            dict(self.config.baseline),
            ProposalReason.BASELINE,
        )
        path = self.root / "failures.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            deterministic = database.propose_trial(
                "study",
                candidate,
                "deterministic",
                metadata={
                    "candidate_fingerprint": "deterministic",
                    "environment_fingerprint": "environment",
                },
            )
            database.finish_trial(
                "study",
                deterministic,
                TrialOutcome(
                    TrialStatus.UNSUPPORTED,
                    trial_id=deterministic,
                    error_class="UnsupportedError",
                ),
            )
            transient = database.propose_trial(
                "study",
                candidate,
                "transient",
                metadata={
                    "candidate_fingerprint": "transient",
                    "environment_fingerprint": "environment",
                },
            )
            database.finish_trial(
                "study",
                transient,
                TrialOutcome(
                    TrialStatus.REQUEST_TIMEOUT,
                    trial_id=transient,
                    error_class="RequestTimeout",
                ),
            )
            self.assertIsNotNone(
                database.find_reusable_failure(
                    "study",
                    candidate_fingerprint="deterministic",
                    environment_fingerprint="environment",
                    fidelity=0,
                )
            )
            self.assertIsNone(
                database.find_reusable_failure(
                    "study",
                    candidate_fingerprint="transient",
                    environment_fingerprint="environment",
                    fidelity=0,
                )
            )

    def test_status_reports_phase_budget_reuse_and_coverage(self) -> None:
        study_root = self.root / "status-study"
        study_root.mkdir()
        raw_config = self.config.to_dict()
        raw_config.pop("source_path", None)
        atomic_write_json(study_root / "study.json", raw_config)
        candidate = Candidate(
            dict(self.config.baseline),
            ProposalReason.BASELINE,
        )
        with StudyDatabase(study_root / "study.sqlite3") as database:
            database.create_study(
                study_id="test-study",
                name="test-study",
                config=raw_config,
                config_fingerprint="config",
            )
            database.activate_phase("test-study", PhaseName.QUICK)
            trial_id = database.propose_trial(
                "test-study",
                candidate,
                "candidate",
                phase_id="quick",
                metadata={
                    "candidate_fingerprint": "candidate",
                    "environment_fingerprint": "environment",
                },
            )
            database.finish_trial(
                "test-study",
                trial_id,
                TrialOutcome(
                    TrialStatus.COMPLETED,
                    trial_id=trial_id,
                    score=1.0,
                ),
            )
            database.record_reuse(
                "test-study",
                phase_id="quick",
                source_trial_id=trial_id,
                candidate_fingerprint="candidate",
                fidelity=0,
                kind="exact_duplicate_avoided",
            )
        with patch(
            "llama_autotune.cli.capture_telemetry",
            return_value={"captured_at": "test"},
        ):
            summary = _study_summary(StudyPaths(study_root))
        self.assertEqual(summary["current_phase"], "quick")
        self.assertEqual(summary["duplicate_trials_avoided"], 1)
        self.assertTrue(summary["budget"]["budget_is_maximum"])
        self.assertEqual(
            summary["estimated_search_coverage"]["unique_candidates"],
            1,
        )

    def test_schema_migration_is_backed_up_and_preserves_legacy_trial(self) -> None:
        path = self.root / "legacy.sqlite3"
        connection = sqlite3.connect(path)
        connection.executescript(
            """
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO metadata VALUES('schema_version', '3');
            CREATE TABLE studies(
                id TEXT PRIMARY KEY, name TEXT, created_at TEXT, updated_at TEXT,
                status TEXT, config_json TEXT, config_fingerprint TEXT,
                environment_fingerprint TEXT, stop_reason TEXT,
                active_runtime_seconds REAL DEFAULT 0
            );
            INSERT INTO studies VALUES(
                'study', 'Study', 'now', 'now', 'created', '{}', 'config',
                'environment', NULL, 0
            );
            CREATE TABLE trials(
                id INTEGER PRIMARY KEY, study_id TEXT, status TEXT, fidelity INTEGER,
                proposal_reason TEXT, parent_trial_id INTEGER, diagnostic_only INTEGER,
                parameters_json TEXT, parameters_fingerprint TEXT, proposed_at TEXT,
                started_at TEXT, ended_at TEXT, score REAL, qualified INTEGER,
                error_class TEXT, error_message TEXT, resource_json TEXT
            );
            INSERT INTO trials VALUES(
                1, 'study', 'completed', 0, 'baseline', NULL, 0, '{}',
                'candidate', 'now', 'now', 'now', 1.0, 0, NULL, NULL, '{}'
            );
            CREATE TABLE environment_snapshots(
                id INTEGER PRIMARY KEY, study_id TEXT, captured_at TEXT, kind TEXT,
                fingerprint TEXT, snapshot_json TEXT
            );
            CREATE TABLE workload_metrics(
                id INTEGER PRIMARY KEY, trial_id INTEGER, workload TEXT,
                repetition INTEGER DEFAULT 0, prompt_tokens_requested INTEGER,
                prompt_tokens_actual INTEGER, generated_tokens INTEGER,
                prompt_tps REAL, generation_tps REAL, ttft_ms REAL, e2e_ms REAL,
                inter_token_ms REAL, mtp_proposed INTEGER, mtp_accepted INTEGER,
                correctness_passed INTEGER, raw_json TEXT
            );
            CREATE TABLE artifacts(
                id INTEGER PRIMARY KEY, trial_id INTEGER, kind TEXT, path TEXT,
                sha256 TEXT, size_bytes INTEGER, created_at TEXT
            );
            CREATE TABLE events(
                sequence INTEGER PRIMARY KEY, study_id TEXT, trial_id INTEGER,
                created_at TEXT, event TEXT, payload_json TEXT
            );
            """
        )
        connection.close()
        with StudyDatabase(path) as database:
            trial = database.list_trials("study")[0]
            self.assertEqual(trial["phase_id"], "legacy")
            version = database.connection.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()
            self.assertEqual(int(version["value"]), SCHEMA_VERSION)
        backups = list(self.root.glob("legacy.sqlite3.backup-v3-*"))
        self.assertEqual(len(backups), 1)
        backup = sqlite3.connect(backups[0])
        self.assertEqual(
            backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
            "3",
        )
        backup.close()

    def test_progressive_simulator_uses_fewer_new_deep_trials(self) -> None:
        result = run_simulation(trials=120, seed=42)
        self.assertLess(
            result.progressive_new_deep_trials,
            result.fresh_deep_trials_to_strong_result,
        )
        self.assertGreaterEqual(result.diverse_warm_start_candidates, 4)
        self.assertGreater(result.promoted_normalized_cost_saved, 0)
        self.assertGreater(result.duplicate_evaluations_avoided, 0)

    def test_confirmation_phase_persists_diverse_finalists_once(self) -> None:
        runner = self._runner()
        runner.phase = PhaseName.CONFIRMATION
        runner.phase_policy = PHASE_POLICIES[PhaseName.CONFIRMATION]
        path = self.root / "confirmation.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            for index, score in enumerate((10.0, 9.5, 9.0), start=1):
                candidate = Candidate(
                    {**self.config.baseline, "batch_size": 1024 * index},
                    ProposalReason.RANDOM_EXPLORATION,
                    fidelity=Fidelity.EXTENDED,
                )
                fingerprint = runner._candidate_fingerprint(candidate)
                trial_id = database.propose_trial(
                    "study",
                    candidate,
                    fingerprint,
                    phase_id="deep",
                    metadata=runner._trial_metadata(candidate, fingerprint),
                )
                database.finish_trial(
                    "study",
                    trial_id,
                    TrialOutcome(
                        TrialStatus.COMPLETED,
                        trial_id=trial_id,
                        score=score,
                        resource_summary={
                            "score_components": {
                                "interactive": score if index != 2 else 20.0,
                                "memory": score if index != 3 else 20.0,
                            }
                        },
                    ),
                )
            self.assertEqual(runner._seed_qualification_phase(database), 6)
            self.assertEqual(runner._seed_qualification_phase(database), 0)
            confirmation = [
                row
                for row in database.list_trials("study")
                if row["phase_id"] == PhaseName.CONFIRMATION.value
            ]
            self.assertEqual(len(confirmation), 6)
            self.assertTrue(
                all(
                    row["proposal_reason"] == ProposalReason.FINALIST_CONFIRMATION.value
                    and row["fidelity"] == int(Fidelity.CONFIRMATION)
                    and row["parent_trial_id"] is not None
                    for row in confirmation
                )
            )
            self.assertEqual(
                [row["randomization_block"] for row in confirmation],
                [0, 0, 0, 1, 1, 1],
            )

    def test_failed_phase_marks_study_failed(self) -> None:
        path = self.root / "phase-failure.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            database.activate_phase("study", PhaseName.DEEP)
            database.finish_phase(
                "study",
                PhaseName.DEEP,
                status="failed",
                reason="failure injection",
            )
            self.assertEqual(database.get_study("study")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
