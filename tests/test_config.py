from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from helpers import capabilities, config_mapping, fixture_path

from llama_autotune.benchmark.workloads import normalized_fidelity_cost
from llama_autotune.config.loader import load_study_config
from llama_autotune.config.schema import StudyConfig
from llama_autotune.errors import AutotuneError, ConfigurationError
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.study import StudyPaths
from llama_autotune.types import Candidate, Fidelity, ProposalReason


class ConfigTests(unittest.TestCase):
    def test_json_schema_exposes_evidence_and_sensor_specific_policy(self) -> None:
        path = Path(__file__).parents[1] / "schema/study.schema.json"
        schema = json.loads(path.read_text(encoding="utf-8"))
        properties = schema["properties"]
        self.assertIn(
            "minimum_comparable_workload_coverage",
            properties["benchmark"]["properties"],
        )
        safety = properties["safety"]["properties"]
        for sensor in ("edge", "junction", "memory"):
            self.assertIn(f"max_gpu_{sensor}_temperature_c", safety)
            self.assertIn(f"cooldown_gpu_{sensor}_temperature_c", safety)
            self.assertIn(
                f"maximum_gpu_{sensor}_temperature_c",
                schema["$defs"]["phase"]["properties"],
            )
        self.assertIn("required", schema["$defs"]["workload"]["properties"])

    def test_evidence_and_sensor_specific_settings_load_from_mapping(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["benchmark"]["minimum_comparable_workload_coverage"] = 0.75
        data["workloads"][1]["required"] = False
        data["phases"] = {
            "stress": {
                "maximum_gpu_edge_temperature_c": 83,
                "maximum_gpu_junction_temperature_c": 103,
                "maximum_gpu_memory_temperature_c": 93,
            }
        }
        data["safety"] = {
            "max_gpu_edge_temperature_c": 84,
            "max_gpu_junction_temperature_c": 104,
            "max_gpu_memory_temperature_c": 94,
            "cooldown_gpu_edge_temperature_c": 70,
            "cooldown_gpu_junction_temperature_c": 88,
            "cooldown_gpu_memory_temperature_c": 78,
        }
        config = StudyConfig.from_mapping(data)
        self.assertEqual(config.benchmark.minimum_comparable_workload_coverage, 0.75)
        self.assertFalse(config.workloads[1].required)
        self.assertEqual(config.safety.maximum_thermal_thresholds().junction_c, 104)
        self.assertEqual(config.safety.cooldown_thermal_thresholds().memory_c, 78)
        self.assertEqual(config.stress.maximum_thermal_thresholds().edge_c, 83)

    def test_example_loads_and_enforces_contract(self) -> None:
        path = Path(__file__).parents[1] / "examples/qwen36-rocmfpx.toml"
        text = path.read_text(encoding="utf-8")
        if not Path("/home/frank/models").is_absolute():
            # The bundled example targets POSIX production hosts.  Rewrite the
            # host model root to a platform-absolute location so configuration
            # validation exercises the same contract on Windows test hosts.
            portable_root = fixture_path("/home/frank/models")
            text = text.replace("/home/frank/models", str(portable_root).replace("\\", "\\\\"))
            with tempfile.TemporaryDirectory() as temporary:
                portable = Path(temporary) / "qwen36-rocmfpx.toml"
                portable.write_text(text, encoding="utf-8")
                config = load_study_config(portable)
                self._assert_example_contract(config)
            return
        config = load_study_config(path)
        self._assert_example_contract(config)

    def _assert_example_contract(self, config: StudyConfig) -> None:
        self.assertEqual(config.immutable.ctx_size, 262144)
        self.assertEqual(config.immutable.parallel, 1)
        self.assertEqual(config.immutable.benchmark_concurrency, 1)
        self.assertEqual(config.immutable.cache_ram_mib, 0)
        self.assertEqual(config.immutable.ctx_checkpoints, 0)
        self.assertEqual(config.immutable.slot_prompt_similarity, 0.0)
        self.assertEqual(config.immutable.fit, "off")
        self.assertTrue(all(mount.read_only for mount in config.container.mounts))
        self.assertEqual(config.benchmark.runs_by_fidelity, (1, 2, 3, 3, 3, 7))
        self.assertFalse(
            any(
                workload.min_fidelity == Fidelity.SMOKE and workload.prompt_tokens >= 65536
                for workload in config.workloads
            )
        )
        self.assertEqual(normalized_fidelity_cost(config, Fidelity.SMOKE), 1.0)
        self.assertGreater(
            normalized_fidelity_cost(config, Fidelity.FINALIST),
            normalized_fidelity_cost(config, Fidelity.EXTENDED),
        )
        space = build_search_space(config, capabilities())
        validation = CandidateValidator(config, capabilities(), space).validate(
            Candidate(dict(config.baseline), ProposalReason.BASELINE)
        )
        self.assertTrue(validation.valid, validation.reasons)
        self.assertEqual(config.baseline["gpu_layers"], 999)
        self.assertEqual(config.baseline["cache_type_v"], "f16")
        self.assertEqual(config.baseline["spec_type"], "draft-mtp")

    def test_rejects_lower_context(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["immutable"]["ctx_size"] = 131072
        with self.assertRaisesRegex(ConfigurationError, "262144"):
            StudyConfig.from_mapping(data)

    def test_rejects_non_loopback_trial_endpoint(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["container"]["bind_host"] = "0.0.0.0"
        with self.assertRaisesRegex(ConfigurationError, "127.0.0.1"):
            StudyConfig.from_mapping(data)

    def test_rejects_nonpositive_normalized_cost_budget(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["study"]["normalized_cost_budget"] = 0
        with self.assertRaisesRegex(ConfigurationError, "normalized_cost_budget"):
            StudyConfig.from_mapping(data)

    def test_rejects_bad_weights_and_missing_sentinel(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["workloads"][0]["weight"] = 0.7
        data["workloads"][1]["prompt_tokens"] = 32000
        with self.assertRaises(ConfigurationError) as caught:
            StudyConfig.from_mapping(data)
        self.assertIn("weights", str(caught.exception))
        self.assertIn("long-context sentinel", str(caught.exception))

    def test_rejects_duplicate_names_negative_weights_and_unknown_profiles(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["workloads"][1]["name"] = data["workloads"][0]["name"]
        data["workloads"][0]["weight"] = -0.1
        data["workloads"][1]["weight"] = 1.0
        data["workloads"][2]["content_profile"] = "typo-profile"
        with self.assertRaises(ConfigurationError) as caught:
            StudyConfig.from_mapping(data)
        message = str(caught.exception)
        self.assertIn("unique", message)
        self.assertIn("invalid weight", message)
        self.assertIn("unknown content profile", message)

    def test_rejects_nonfinite_confidence(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["benchmark"]["confidence_level"] = float("nan")
        with self.assertRaisesRegex(ConfigurationError, "confidence_level"):
            StudyConfig.from_mapping(data)

    def test_rejects_invalid_baseline_tensor_split(self) -> None:
        data = config_mapping(fixture_path("/tmp/model.gguf"))
        data["baseline"]["tensor_split"] = [1.0, float("nan")]
        with self.assertRaisesRegex(ConfigurationError, "tensor_split values"):
            StudyConfig.from_mapping(data)

    def test_study_configuration_preserves_supported_source_format(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configuration = root / "study.json"
            configuration.write_text(
                json.dumps(config_mapping(fixture_path("/tmp/model.gguf"))),
                encoding="utf-8",
            )
            loaded = load_study_config(configuration)
            self.assertEqual(loaded.source_path, configuration.resolve())
            paths = StudyPaths(root)
            self.assertEqual(paths.configuration, configuration)
            (root / "study.toml").write_text("[study]\nname='ambiguous'\n")
            with self.assertRaisesRegex(AutotuneError, "multiple configuration"):
                _ = paths.configuration


if __name__ == "__main__":
    unittest.main()
