from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from helpers import capabilities, make_config, fixture_path

from llama_autotune.reporting.export import _is_export_qualified, export_profiles
from llama_autotune.reporting.markdown import generate_report
from llama_autotune.runtime.docker_runner import build_docker_run_args
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)
from llama_autotune.util import atomic_write_json


class ReportingTests(unittest.TestCase):
    def test_export_rechecks_finalist_gates_instead_of_trusting_flag(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        trial = {
            "qualified": True,
            "score": 1.1,
            "fidelity": int(Fidelity.SMOKE),
            "status": TrialStatus.COMPLETED.value,
            "parameters": {"mtp_enabled": True},
            "resource": {
                "restart_validation": {"passed": True},
                "mtp_evidence": {"verified": True},
            },
        }
        metrics = [
            {
                "workload": "near-full",
                "prompt_tokens_actual": 260500,
                "correctness_passed": 1,
                "raw": {
                    "near_full_qualification": {
                        "qualification_passed": True,
                    }
                },
            }
        ]
        self.assertFalse(_is_export_qualified(config, trial, metrics))
        trial["fidelity"] = int(Fidelity.FINALIST)
        self.assertFalse(_is_export_qualified(config, trial, metrics))
        trial["resource"]["mtp_evidence"].update({"proposed_tokens": 100, "accepted_tokens": 70})
        self.assertTrue(_is_export_qualified(config, trial, metrics))
        trial["resource"]["restart_validation"]["passed"] = False
        self.assertFalse(_is_export_qualified(config, trial, metrics))

    def test_report_and_qualified_export_are_evidence_backed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.gguf"
            model.touch()
            config = make_config(model)
            discovery = {
                "model": {"fingerprint": {"sha256": "model-sha"}},
                "image": {
                    "image_id": "sha256:image",
                    "repo_digests": ["example@sha256:digest"],
                    "version": "llama.cpp test",
                    "binary_sha256": "binary-sha",
                },
                "llama_benchy": {"version": "benchy test"},
                "environment_fingerprint": "environment-sha",
                "chat_template_policy": {"effective_mode": "embedded"},
            }
            atomic_write_json(root / "discovery.json", discovery)
            candidate = Candidate(
                dict(config.baseline),
                ProposalReason.BASELINE,
                fidelity=Fidelity.FINALIST,
            )
            metrics = [
                WorkloadMetrics(
                    workload="short",
                    prompt_tokens_requested=1024,
                    prompt_tokens_actual=1024,
                    generated_tokens=64,
                    prompt_tps=1000,
                    generation_tps=50,
                    ttfr_ms=25,
                    correctness_passed=True,
                ),
                WorkloadMetrics(
                    workload="long-sentinel",
                    prompt_tokens_requested=65536,
                    prompt_tokens_actual=65536,
                    generated_tokens=64,
                    prompt_tps=800,
                    generation_tps=45,
                    ttfr_ms=200,
                    correctness_passed=True,
                ),
                WorkloadMetrics(
                    workload="near-full",
                    prompt_tokens_requested=260608,
                    prompt_tokens_actual=260500,
                    generated_tokens=64,
                    prompt_tps=500,
                    generation_tps=40,
                    ttfr_ms=500,
                    correctness_passed=True,
                    raw={
                        "near_full_qualification": {
                            "qualification_passed": True,
                        }
                    },
                ),
            ]
            with StudyDatabase(root / "study.sqlite3") as database:
                database.create_study(
                    study_id="test-study",
                    name="test-study",
                    config=config.to_dict(),
                    config_fingerprint="config-sha",
                )
                trial_id = database.propose_trial("test-study", candidate, "candidate-sha")
                database.start_trial("test-study", trial_id)
                database.finish_trial(
                    "test-study",
                    trial_id,
                    TrialOutcome(
                        status=TrialStatus.COMPLETED,
                        trial_id=trial_id,
                        metrics=metrics,
                        score=1.1,
                        qualified=True,
                        resource_summary={
                            "score_confidence": {
                                "median": 1.1,
                                "low": 1.05,
                                "high": 1.15,
                                "repetitions": 7,
                            },
                            "telemetry": {
                                "gpu": {
                                    "card0": {
                                        "minimum_free_vram_mib": 2048,
                                        "peak_power_w": 250,
                                    }
                                }
                            },
                            "mtp_evidence": {
                                "verified": True,
                                "proposed_tokens": 100,
                                "accepted_tokens": 70,
                            },
                            "restart_validation": {"passed": True},
                        },
                    ),
                )
                interactive_candidate = Candidate(
                    {**config.baseline, "threads": 8},
                    ProposalReason.PARETO_DIVERSIFICATION,
                    fidelity=Fidelity.FINALIST,
                )
                interactive_metrics = [
                    WorkloadMetrics(
                        workload="short",
                        prompt_tokens_requested=1024,
                        prompt_tokens_actual=1024,
                        generated_tokens=64,
                        prompt_tps=900,
                        generation_tps=48,
                        ttfr_ms=10,
                        correctness_passed=True,
                    ),
                    WorkloadMetrics(
                        workload="long-sentinel",
                        prompt_tokens_requested=65536,
                        prompt_tokens_actual=65536,
                        generated_tokens=64,
                        prompt_tps=700,
                        generation_tps=42,
                        ttfr_ms=180,
                        correctness_passed=True,
                    ),
                    WorkloadMetrics(
                        workload="near-full",
                        prompt_tokens_requested=260608,
                        prompt_tokens_actual=260500,
                        generated_tokens=64,
                        prompt_tps=450,
                        generation_tps=38,
                        ttfr_ms=450,
                        correctness_passed=True,
                        raw={
                            "near_full_qualification": {
                                "qualification_passed": True,
                            }
                        },
                    ),
                ]
                interactive_trial_id = database.propose_trial(
                    "test-study",
                    interactive_candidate,
                    "interactive-candidate-sha",
                )
                database.start_trial("test-study", interactive_trial_id)
                database.finish_trial(
                    "test-study",
                    interactive_trial_id,
                    TrialOutcome(
                        status=TrialStatus.COMPLETED,
                        trial_id=interactive_trial_id,
                        metrics=interactive_metrics,
                        score=1.0,
                        qualified=True,
                        resource_summary={
                            "score_confidence": {
                                "median": 1.0,
                                "low": 0.95,
                                "high": 1.05,
                                "repetitions": 7,
                            },
                            "telemetry": {
                                "gpu": {
                                    "card0": {
                                        "minimum_free_vram_mib": 2300,
                                        "peak_power_w": 245,
                                    }
                                }
                            },
                            "mtp_evidence": {
                                "verified": True,
                                "proposed_tokens": 100,
                                "accepted_tokens": 72,
                            },
                            "restart_validation": {"passed": True},
                        },
                    ),
                )
            trial_dir = root / "trials" / f"trial-{trial_id:06d}"
            trial_dir.mkdir(parents=True)
            space = build_search_space(config, capabilities())
            args = build_docker_run_args(
                config,
                capabilities(),
                space,
                candidate,
                study_id="test-study",
                trial_id=str(trial_id),
                port=18000,
            )
            atomic_write_json(trial_dir / "docker-command.json", {"args": args})
            interactive_dir = root / "trials" / f"trial-{interactive_trial_id:06d}"
            interactive_dir.mkdir(parents=True)
            interactive_args = build_docker_run_args(
                config,
                capabilities(),
                space,
                interactive_candidate,
                study_id="test-study",
                trial_id=str(interactive_trial_id),
                port=18001,
            )
            atomic_write_json(
                interactive_dir / "docker-command.json",
                {"args": interactive_args},
            )

            report = generate_report(config, root)
            self.assertTrue(report["markdown"].is_file())
            summary = json.loads(report["json"].read_text())
            self.assertEqual(
                summary["profiles"]["balanced-default"]["qualified_winner"]["trial_id"],
                trial_id,
            )
            self.assertGreater(
                summary["summary"]["budget"]["normalized_cost_consumed"],
                1,
            )
            markdown = report["markdown"].read_text()
            self.assertIn("Budgets and resource cost", markdown)
            self.assertIn("MTP evidence", markdown)
            self.assertTrue(report["trials_jsonl"].is_file())

            exported = export_profiles(config, root)
            self.assertIn("interactive-chat.profile", exported)
            profile_path = exported["balanced-default.profile"]
            profile = json.loads(profile_path.read_text())
            self.assertEqual(profile["source_trial"], trial_id)
            self.assertEqual(profile["tested_max_actual_context_depth"], 260500)
            interactive_profile = json.loads(exported["interactive-chat.profile"].read_text())
            self.assertEqual(interactive_profile["source_trial"], interactive_trial_id)
            command = exported["balanced-default.docker_run"].read_text()
            self.assertIn("--restart unless-stopped", command)
            self.assertIn("--ctx-size 262144", command)
            self.assertIn("example@sha256:digest", command)
            self.assertNotIn("example/llama:test", command)
            compose = exported["balanced-default.compose"].read_text()
            self.assertIn("llama-autotune-balanced-default", compose)
            self.assertIn("example@sha256:digest", compose)


if __name__ == "__main__":
    unittest.main()
