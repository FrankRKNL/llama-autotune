from __future__ import annotations

import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from helpers import config_mapping, make_config, fixture_path

from llama_autotune.benchmark.benchy_adapter import (
    BenchyAdapter,
    BenchyCapabilities,
    parse_benchy_report,
    validate_benchy_version,
)
from llama_autotune.config.schema import StudyConfig
from llama_autotune.discovery.tokenizer import (
    resolve_tokenizer_snapshot,
    verify_tokenizer_manifest,
)
from llama_autotune.errors import (
    BenchmarkError,
    ConfigurationError,
    DiscoveryError,
    EnvironmentChanged,
)
from llama_autotune.optimizer.sentinel import decide_long_context_sentinel
from llama_autotune.phases import PhaseName
from llama_autotune.runtime.endpoint import (
    calculate_near_full_prompt,
    qualify_near_full_context,
)
from llama_autotune.search_space.tensor_refinement import (
    adaptive_simplex_neighbors,
    normalize_simplex,
)
from llama_autotune.study import _qualification_state
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    QualificationState,
    Workload,
    WorkloadMetrics,
)
from llama_autotune.validation.stress import assess_stress_samples, linear_resource_slope


class FidelityPolicyTests(unittest.TestCase):
    def test_fidelity_zero_does_not_require_65k(self) -> None:
        mapping = config_mapping(fixture_path("/tmp/model.gguf"))
        self.assertFalse(
            any(
                row["min_fidelity"] == 0 and row["prompt_tokens"] >= 65536
                for row in mapping["workloads"]
            )
        )
        StudyConfig.from_mapping(mapping)

    def test_later_long_context_workload_remains_mandatory(self) -> None:
        mapping = config_mapping(fixture_path("/tmp/model.gguf"))
        mapping["workloads"] = [
            row for row in mapping["workloads"] if row["name"] != "long-sentinel"
        ]
        mapping["workloads"][0]["weight"] += 0.4
        with self.assertRaisesRegex(ConfigurationError, "later long-context"):
            StudyConfig.from_mapping(mapping)

    def test_near_full_gate_is_mandatory_at_fidelity_four(self) -> None:
        mapping = config_mapping(fixture_path("/tmp/model.gguf"))
        near_full = next(row for row in mapping["workloads"] if row.get("qualification_gate"))
        near_full["min_fidelity"] = 3
        with self.assertRaisesRegex(ConfigurationError, "fidelity 4"):
            StudyConfig.from_mapping(mapping)

    def test_phase_budgets_override_defaults(self) -> None:
        mapping = config_mapping(fixture_path("/tmp/model.gguf"))
        mapping["phases"] = {
            "quick": {
                "max_trials": 24,
                "max_active_hours": 2,
                "normalized_cost_budget": 40,
                "early_stopping": {
                    "minimum_trials": 10,
                    "patience_trials": 8,
                    "minimum_relative_improvement": 0.01,
                },
            }
        }
        config = StudyConfig.from_mapping(mapping)
        self.assertEqual(config.phases["quick"].max_trials, 24)
        self.assertEqual(config.phases["quick"].early_stopping.patience_trials, 8)

    def test_sentinel_reasons_cover_baseline_branch_cadence_and_incumbent(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        candidate = Candidate(
            dict(config.baseline),
            ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        )
        decision = decide_long_context_sentinel(
            config.long_context_sentinel,
            candidate,
            completed_trials=10,
            completed_branch_fingerprints=set(),
            sentinel_already_completed=False,
            is_new_incumbent=True,
        )
        self.assertTrue(decision.run)
        self.assertEqual(
            set(decision.reasons),
            {
                "baseline",
                "completed-trial-cadence",
                "new-incumbent",
            },
        )

    def test_first_branch_sentinel_is_deferred_until_configured_fidelity(self) -> None:
        config = make_config(Path.cwd() / "model.gguf")
        low = Candidate(
            dict(config.baseline),
            ProposalReason.RANDOM_EXPLORATION,
            fidelity=Fidelity.SMOKE,
        )
        extended = Candidate(
            dict(config.baseline),
            ProposalReason.RANDOM_EXPLORATION,
            fidelity=Fidelity.EXTENDED,
        )
        low_decision = decide_long_context_sentinel(
            config.long_context_sentinel,
            low,
            completed_trials=1,
            completed_branch_fingerprints=set(),
            sentinel_already_completed=False,
        )
        extended_decision = decide_long_context_sentinel(
            config.long_context_sentinel,
            extended,
            completed_trials=1,
            completed_branch_fingerprints=set(),
            sentinel_already_completed=False,
        )
        self.assertNotIn("first-candidate-in-branch", low_decision.reasons)
        self.assertIn("first-candidate-in-branch", extended_decision.reasons)

    def test_weak_candidate_can_be_pruned_without_sentinel(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        candidate = Candidate(
            dict(config.baseline),
            ProposalReason.RANDOM_EXPLORATION,
        )
        branch = decide_long_context_sentinel(
            config.long_context_sentinel,
            candidate,
            completed_trials=3,
            completed_branch_fingerprints=set(),
            sentinel_already_completed=False,
        ).branch_fingerprint
        decision = decide_long_context_sentinel(
            config.long_context_sentinel,
            candidate,
            completed_trials=3,
            completed_branch_fingerprints={branch},
            sentinel_already_completed=False,
        )
        self.assertFalse(decision.run)


class NearFullTests(unittest.TestCase):
    def test_200k_never_qualifies_for_calculated_target(self) -> None:
        result = qualify_near_full_context(
            context_size=262144,
            target_prompt_tokens=260608,
            actual_prompt_tokens=200000,
            actual_generation_tokens=512,
            non_prompt_runtime_overhead=512,
            absolute_tolerance_tokens=256,
            relative_tolerance=0.001,
        )
        self.assertFalse(result.qualification_passed)

    def test_target_calculation_reserves_template_generation_and_margin(self) -> None:
        target = calculate_near_full_prompt(
            context_size=262144,
            generation_tokens=1024,
            template_overhead=128,
            special_tokens=4,
            safety_margin=512,
            target_utilization=0.999,
        )
        self.assertLessEqual(target + 1024 + 128 + 4 + 512, 262144)

    def test_exact_target_within_tolerance_passes(self) -> None:
        result = qualify_near_full_context(
            context_size=262144,
            target_prompt_tokens=260608,
            actual_prompt_tokens=260500,
            actual_generation_tokens=512,
            non_prompt_runtime_overhead=512,
            absolute_tolerance_tokens=256,
            relative_tolerance=0.001,
        )
        self.assertTrue(result.qualification_passed)

    def test_truncation_and_context_shift_fail(self) -> None:
        for key in ("prompt_truncated", "context_shifted"):
            kwargs = {key: True}
            result = qualify_near_full_context(
                context_size=262144,
                target_prompt_tokens=260608,
                actual_prompt_tokens=260608,
                actual_generation_tokens=512,
                non_prompt_runtime_overhead=512,
                absolute_tolerance_tokens=256,
                relative_tolerance=0.001,
                **kwargs,
            )
            self.assertFalse(result.qualification_passed)


class BenchyAndMetricTests(unittest.TestCase):
    def _capability(self, version: str | None = "0.4.0") -> BenchyCapabilities:
        return BenchyCapabilities(
            "benchy",
            version or "",
            "",
            frozenset(),
            distribution_version=version,
        )

    def test_semantic_version_requirement_prevents_substring_match(self) -> None:
        with self.assertRaises(BenchmarkError):
            validate_benchy_version(self._capability("10.4.0"), "==0.4.0")
        validate_benchy_version(self._capability("0.4.0"), ">=0.4,<0.5")

    def test_missing_distribution_metadata_fails(self) -> None:
        with self.assertRaisesRegex(BenchmarkError, "metadata"):
            validate_benchy_version(self._capability(None), "==0.4.0")

    def test_e2e_ttft_is_not_total_latency(self) -> None:
        workload = Workload("short", 1024, 64, 1.0, Fidelity.SMOKE, "english")
        metric = parse_benchy_report(
            {
                "benchmarks": [
                    {
                        "concurrency": 1,
                        "prompt_size": 1024,
                        "response_size": 64,
                        "e2e_ttft": {"mean": 0.03, "unit": "s"},
                        "future_unknown": 42,
                    }
                ]
            },
            workload,
            expected_concurrency=1,
        )
        self.assertEqual(metric.e2e_ttft_ms, 30)
        self.assertIsNone(metric.total_request_latency_ms)
        self.assertIsNone(metric.e2e_ms)

    def test_cached_followup_requires_positive_cache_evidence(self) -> None:
        workload = Workload(
            "cached",
            256,
            64,
            1.0,
            Fidelity.CORE,
            "english",
            workload_type="cached_short_followup",
            cached_prefix_tokens=32768,
            new_prompt_tokens=256,
            cache_reuse_expected=True,
        )
        metric = parse_benchy_report(
            {
                "prefix_caching_enabled": True,
                "benchmarks": [
                    {
                        "concurrency": 1,
                        "context_size": 32768,
                        "prompt_size": 256,
                        "response_size": 64,
                        "is_context_prefill_phase": True,
                        "pp_req_throughput": {"mean": 1000},
                    },
                    {
                        "concurrency": 1,
                        "context_size": 32768,
                        "prompt_size": 256,
                        "response_size": 64,
                        "is_context_prefill_phase": False,
                        "pp_req_throughput": {"mean": 900},
                        "cache_hit_tokens": 32768,
                        "uncached_prompt_tokens": 256,
                    },
                ],
            },
            workload,
            expected_concurrency=1,
        )
        self.assertTrue(metric.raw["cache_evidence"]["cache_reuse_confirmed"])
        self.assertEqual(
            metric.raw["cache_evidence"]["newly_processed_prompt_tokens"],
            256,
        )

    def test_cached_command_keeps_prefix_and_new_prompt_separate(self) -> None:
        flags = BenchyAdapter.REQUIRED_FLAGS | {
            "--enable-prefix-caching",
            "--depth",
            "--tokenizer",
        }
        adapter = BenchyAdapter(
            StudyConfig.from_mapping(config_mapping(fixture_path("/tmp/model.gguf"))).benchmark,
            BenchyCapabilities("benchy", "0.4.0", "", frozenset(flags)),
        )
        workload = Workload(
            "cached",
            256,
            64,
            1,
            Fidelity.CORE,
            "english",
            cached_prefix_tokens=32768,
            new_prompt_tokens=256,
            cache_reuse_expected=True,
        )
        command = adapter.build_command(
            endpoint="http://127.0.0.1:8080",
            model="model",
            workload=workload,
            prompt_tokens=256,
            runs=1,
            artifact_dir=fixture_path("/tmp"),
            tokenizer="/immutable/tokenizer",
        )
        self.assertEqual(command[command.index("--pp") + 1], "256")
        self.assertEqual(command[command.index("--depth") + 1], "32768")


class TokenizerTests(unittest.TestCase):
    def _source(self, root: Path) -> Path:
        source = root / "tokenizer"
        source.mkdir()
        (source / "tokenizer.json").write_text('{"version":"1.0"}')
        (source / "tokenizer_config.json").write_text("{}")
        return source

    def test_local_snapshot_is_hashed_and_changes_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._source(root)
            mapping = config_mapping(fixture_path("/tmp/model.gguf"))
            mapping["tokenizer"] = {"source": "local", "path": str(source)}
            config = StudyConfig.from_mapping(mapping)
            with patch(
                "llama_autotune.discovery.tokenizer._load_and_self_test",
                return_value={"passed": True},
            ):
                first = resolve_tokenizer_snapshot(config, root / "cache")
                (source / "tokenizer.json").write_text('{"version":"2.0"}')
                second = resolve_tokenizer_snapshot(config, root / "cache")
            self.assertNotEqual(first["manifest_fingerprint"], second["manifest_fingerprint"])
            self.assertTrue(Path(first["value"]).is_dir())

    def test_changed_snapshot_is_rejected_offline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._source(root)
            mapping = config_mapping(fixture_path("/tmp/model.gguf"))
            mapping["tokenizer"] = {"source": "local", "path": str(source)}
            with patch(
                "llama_autotune.discovery.tokenizer._load_and_self_test",
                return_value={"passed": True},
            ):
                policy = resolve_tokenizer_snapshot(
                    StudyConfig.from_mapping(mapping),
                    root / "cache",
                )
            Path(policy["value"], "tokenizer.json").write_text('{"changed":true}')
            with self.assertRaisesRegex(EnvironmentChanged, "changed"):
                verify_tokenizer_manifest(policy)

    def test_huggingface_source_resolves_exact_commit_and_local_path(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit = "a" * 40

            class FakeApi:
                def model_info(self, repository: str, revision: str | None = None) -> object:
                    self.repository = repository
                    self.revision = revision
                    return types.SimpleNamespace(sha=commit)

            def snapshot_download(**kwargs: object) -> None:
                destination = Path(str(kwargs["local_dir"]))
                destination.mkdir(parents=True, exist_ok=True)
                (destination / "tokenizer.json").write_text('{"version":"1"}')

            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.HfApi = FakeApi
            fake_hub.snapshot_download = snapshot_download
            mapping = config_mapping(fixture_path("/tmp/model.gguf"))
            mapping["tokenizer"] = {
                "source": "huggingface",
                "repository": "org/model",
                "revision": "main",
            }
            with (
                patch.dict("sys.modules", {"huggingface_hub": fake_hub}),
                patch(
                    "llama_autotune.discovery.tokenizer._load_and_self_test",
                    return_value={"passed": True},
                ),
            ):
                policy = resolve_tokenizer_snapshot(
                    StudyConfig.from_mapping(mapping),
                    root / "cache",
                )
            self.assertEqual(policy["resolved_revision"], commit)
            self.assertTrue(Path(policy["value"]).is_dir())

    def test_custom_tokenizer_code_is_rejected_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._source(root)
            (source / "tokenization_custom.py").write_text("raise RuntimeError")
            mapping = config_mapping(fixture_path("/tmp/model.gguf"))
            mapping["tokenizer"] = {"source": "local", "path": str(source)}
            config = StudyConfig.from_mapping(mapping)
            with self.assertRaisesRegex(DiscoveryError, "custom code"):
                resolve_tokenizer_snapshot(config, root / "cache")


class TensorAndStressTests(unittest.TestCase):
    def test_equivalent_ratios_normalize_identically_and_order_matters(self) -> None:
        self.assertEqual(normalize_simplex((1, 1)), normalize_simplex((2, 2)))
        self.assertNotEqual(normalize_simplex((2, 1)), normalize_simplex((1, 2)))
        with self.assertRaises(ValueError):
            normalize_simplex((1, 0))

    def test_adaptive_refinement_reaches_non_seed_region(self) -> None:
        current = 0.6
        target = 0.62
        for generation in range(60):
            neighbors = adaptive_simplex_neighbors(
                (current, 1 - current),
                refinement_generation=generation,
            )
            current = min(
                {current, *(neighbor[0] for neighbor in neighbors)},
                key=lambda value: abs(value - target),
            )
        self.assertLess(abs(current - target), 0.01)

    def test_resource_growth_and_temperature_fail_stress(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        settings = replace(
            config.stress,
            enabled=True,
            minimum_duration_minutes=0,
            minimum_completed_cycles=2,
            restart_cycles=1,
            near_full_cycles=0,
            maximum_ram_growth_mib_per_hour=100,
            maximum_gpu_temperature_c=80,
        )
        samples = [
            {
                "elapsed_seconds": 0,
                "stable_checkpoint": True,
                "ram_mib": 1000,
                "vram_by_gpu": {"card0": 1000},
                "temperature_by_gpu": {"card0": 70},
                "temperature_edge_by_gpu": {"card0": 70},
            },
            {
                "elapsed_seconds": 3600,
                "stable_checkpoint": True,
                "ram_mib": 1300,
                "vram_by_gpu": {"card0": 1200},
                "temperature_by_gpu": {"card0": 90},
                "temperature_edge_by_gpu": {"card0": 90},
            },
        ]
        result = assess_stress_samples(
            samples,
            settings,
            completed_cycles=2,
            restart_cycles=1,
            duration_minutes=60,
            request_failures=0,
            unexpected_server_restarts=0,
            memory_reclaimed_after_restart=True,
        )
        self.assertFalse(result["passed"])
        self.assertGreater(
            linear_resource_slope([(0, 1000), (3600, 1300)]).slope_per_hour or 0,
            100,
        )

    def test_production_state_requires_prior_confirmation(self) -> None:
        candidate = Candidate(
            {"batch_size": 1024},
            ProposalReason.REGRESSION_VERIFICATION,
            fidelity=Fidelity.CONFIRMATION,
        )
        metrics = [
            WorkloadMetrics(
                workload="near-full",
                prompt_tokens_requested=260608,
                prompt_tokens_actual=260608,
                generated_tokens=512,
                prompt_tps=100,
                generation_tps=20,
                ttft_ms=100,
                correctness_passed=True,
                raw={"near_full_qualification": {"qualification_passed": True}},
            )
        ]
        without_confirmation = _qualification_state(
            candidate,
            metrics,
            phase=PhaseName.STRESS,
            restart_validation={"passed": True},
            stress_passed=True,
            prior_confirmation_qualified=False,
            unresolved_failures=False,
        )
        with_confirmation = _qualification_state(
            candidate,
            metrics,
            phase=PhaseName.STRESS,
            restart_validation={"passed": True},
            stress_passed=True,
            prior_confirmation_qualified=True,
            unresolved_failures=False,
        )
        self.assertEqual(without_confirmation, QualificationState.STRESS)
        self.assertEqual(with_confirmation, QualificationState.PRODUCTION)


if __name__ == "__main__":
    unittest.main()
