from __future__ import annotations

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any

from helpers import make_config, fixture_path

from llama_autotune.config.loader import config_fingerprint
from llama_autotune.errors import EnvironmentChanged
from llama_autotune.study import (
    StudyRunner,
    _fingerprint_with_config_identity,
    _legacy_environment_fingerprint,
    _reconcile_environment_fingerprint,
    _stable_llama_version_identity,
    environment_fingerprint,
)
from llama_autotune.util import json_fingerprint

REAL_VERSION_INITIAL = """\
0.00.000.839 E ggml_rocm_init: failed to initialize ROCm: no ROCm-capable device is detected
version: 1 (b41ce12)
built with GNU 13.3.0 for Linux x86_64
"""
REAL_VERSION_RESUME = """\
0.00.000.852 E ggml_rocm_init: failed to initialize ROCm: no ROCm-capable device is detected
version: 1 (b41ce12)
built with GNU 13.3.0 for Linux x86_64
"""


def _discovery() -> dict[str, Any]:
    return {
        "host": {
            "platform": {"release": "7.0.0-28-generic", "machine": "x86_64"},
            "cpu": {"topology": {"cores": 12, "threads": 24}},
            "gpu": {
                "devices": [
                    {
                        "runtime_key": "card0",
                        "unique_id": "gpu-0",
                        "pci_bus": "0000:01:00.0",
                        "architecture": "gfx1100",
                    }
                ]
            },
            "docker": {"version": "27.5.1"},
            "commands": {
                "rocm_smi_version": {"returncode": 0, "stdout": "7.14.0", "stderr": ""},
                "nvidia_driver": {"returncode": 127, "stdout": "", "stderr": "missing"},
            },
        },
        "image": {
            "image_id": "sha256:image",
            "repo_digests": ["image@sha256:digest"],
            "binary_sha256": "binary-sha256",
            "version": REAL_VERSION_INITIAL,
        },
        "model": {
            "fingerprint": {
                "algorithm": "sha256",
                "sha256": "model-sha256",
                "size_bytes": 123,
                "mtime_ns": 1,
            }
        },
        "chat_template_policy": {
            "configured_mode": "external",
            "effective_mode": "external",
            "embedded_templates": ["tokenizer.chat_template"],
            "embedded_fingerprint": "embedded-sha256",
            "external_container_path": "/models/qwen_fix.jinja",
            "external_host_path": "/home/frank/models/qwen_fix.jinja",
            "external_fingerprint": {
                "algorithm": "sha256",
                "sha256": "external-sha256",
                "size_bytes": 16290,
                "mtime_ns": 1,
            },
            "decision": "explicit external template; silent fallback is forbidden",
            "mount_mapping_validated": True,
            "server_flag_validated": True,
        },
        "tokenizer_policy": {
            "configured": "Qwen/Qwen3.6-27B",
            "resolved": True,
            "value": "Qwen/Qwen3.6-27B@revision",
            "kind": "huggingface",
            "source": "huggingface",
            "repository": "Qwen/Qwen3.6-27B",
            "resolved_revision": "revision",
            "manifest_fingerprint": "tokenizer-manifest",
            "self_test": {"token_ids": [1, 2, 3]},
            "fingerprint": {"files": {}},
        },
        "llama_benchy": {
            "executable": "/opt/llama-autotune-legacy/.venv/bin/llama-benchy",
            "version": "llama-benchy 0.4.0",
            "help": "usage: llama-benchy --base-url --model --pp --tg --runs "
            "--concurrency --save-result --format --book-url",
            "flags": [
                "--base-url",
                "--model",
                "--pp",
                "--tg",
                "--runs",
                "--concurrency",
                "--save-result",
                "--format",
                "--book-url",
            ],
            "distribution_version": "0.4.0",
            "package_location": "/opt/llama-autotune-legacy/.venv/lib/site-packages",
            "executable_version_output": "llama-benchy 0.4.0",
            "help_fingerprint": "help-sha256",
            "source_commit": None,
            "capability_model": {
                "metric_schema_version": 3,
                "executable": "/opt/llama-autotune-legacy/.venv/bin/llama-benchy",
                "package_location": "/opt/llama-autotune-legacy/.venv/lib/site-packages",
            },
        },
        "benchmark_dataset": {
            "fingerprint": {
                "algorithm": "sha256",
                "sha256": "dataset-sha256",
                "size_bytes": 456,
                "mtime_ns": 1,
            }
        },
    }


class EnvironmentFingerprintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = make_config(fixture_path("/tmp/model.gguf"))

    def fingerprint(self, discovery: dict[str, Any]) -> str:
        return environment_fingerprint(self.config, discovery)

    def changed(self, *path: str, value: Any) -> dict[str, Any]:
        discovery = copy.deepcopy(_discovery())
        target: dict[str, Any] = discovery
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        return discovery

    def test_real_rocm_timestamp_prefix_does_not_change_fingerprint(self) -> None:
        initial = _discovery()
        resume = self.changed("image", "version", value=REAL_VERSION_RESUME)
        self.assertEqual(self.fingerprint(initial), self.fingerprint(resume))

    def test_rocm_runtime_order_mapping_is_not_additional_identity(self) -> None:
        initial = _discovery()
        resume = copy.deepcopy(initial)
        resume["host"]["gpu"]["runtime_order"] = [
            {
                "runtime_index": 0,
                "runtime_key": "card0",
                "uuid": "GPU-gpu-0",
                "matched": True,
            }
        ]
        self.assertEqual(self.fingerprint(initial), self.fingerprint(resume))

    def test_server_flag_validation_is_not_identity(self) -> None:
        initial = _discovery()
        resume = copy.deepcopy(initial)
        resume["chat_template_policy"].pop("server_flag_validated")
        self.assertEqual(self.fingerprint(initial), self.fingerprint(resume))

    def test_mount_mapping_validation_is_not_identity(self) -> None:
        initial = _discovery()
        resume = copy.deepcopy(initial)
        resume["chat_template_policy"].pop("mount_mapping_validated")
        self.assertEqual(self.fingerprint(initial), self.fingerprint(resume))

    def test_actual_llama_commit_changes_fingerprint(self) -> None:
        changed = self.changed(
            "image",
            "version",
            value=REAL_VERSION_INITIAL.replace("b41ce12", "deadbee"),
        )
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_llama_build_toolchain_changes_fingerprint(self) -> None:
        changed = self.changed(
            "image",
            "version",
            value=REAL_VERSION_INITIAL.replace("GNU 13.3.0", "Clang 23.0.0"),
        )
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_external_template_sha_changes_fingerprint(self) -> None:
        changed = self.changed(
            "chat_template_policy",
            "external_fingerprint",
            "sha256",
            value="changed-external-sha256",
        )
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_external_template_mtime_is_not_identity(self) -> None:
        changed = self.changed(
            "chat_template_policy",
            "external_fingerprint",
            "mtime_ns",
            value=999,
        )
        self.assertEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_embedded_template_fingerprint_changes_fingerprint(self) -> None:
        changed = self.changed(
            "chat_template_policy",
            "embedded_fingerprint",
            value="changed-embedded-sha256",
        )
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_image_id_changes_fingerprint(self) -> None:
        changed = self.changed("image", "image_id", value="sha256:other-image")
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_binary_sha256_changes_fingerprint(self) -> None:
        changed = self.changed("image", "binary_sha256", value="other-binary-sha256")
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_rocm_runtime_telemetry_is_not_gpu_identity(self) -> None:
        changed = copy.deepcopy(_discovery())
        changed["host"]["gpu"]["devices"][0].update(
            {
                "pcie clock level": "2 (16.0GT/s x16)",
                "sclk clock speed:": "(2455Mhz)",
                "Average Graphics Package Power (W)": "91.0",
                "Temperature (Sensor junction) (C)": "55.0",
                "GPU use (%)": "100",
                "VRAM Total Used Memory (B)": "123456789",
            }
        )
        self.assertEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_gpu_unique_id_change_remains_hardware_identity(self) -> None:
        changed = self.changed(
            "host", "gpu", "devices", value=copy.deepcopy(_discovery()["host"]["gpu"]["devices"])
        )
        changed["host"]["gpu"]["devices"][0]["unique_id"] = "replacement-gpu"
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_benchy_install_paths_are_not_capability_identity(self) -> None:
        changed = self.changed(
            "llama_benchy",
            "capability_model",
            "executable",
            value="/opt/llama-autotune-current/.venv/bin/llama-benchy",
        )
        changed["llama_benchy"]["capability_model"]["package_location"] = (
            "/opt/llama-autotune-current/.venv/lib/site-packages"
        )
        changed["llama_benchy"]["executable"] = "/opt/llama-autotune-current/.venv/bin/llama-benchy"
        changed["llama_benchy"]["package_location"] = (
            "/opt/llama-autotune-current/.venv/lib/site-packages"
        )
        self.assertEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_real_benchy_capability_change_remains_identity(self) -> None:
        changed = self.changed(
            "llama_benchy",
            "capability_model",
            "metric_schema_version",
            value=4,
        )
        self.assertNotEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_legacy_path_fingerprint_is_accepted_without_changing_study_id(self) -> None:
        initial = _discovery()
        recorded = _legacy_environment_fingerprint(self.config, initial)
        initial["environment_fingerprint"] = recorded
        current = self.changed(
            "llama_benchy",
            "capability_model",
            "executable",
            value="/opt/llama-autotune-current/.venv/bin/llama-benchy",
        )
        current["llama_benchy"]["capability_model"]["package_location"] = (
            "/opt/llama-autotune-current/.venv/lib/site-packages"
        )
        current["llama_benchy"]["executable"] = "/opt/llama-autotune-current/.venv/bin/llama-benchy"
        current["llama_benchy"]["package_location"] = (
            "/opt/llama-autotune-current/.venv/lib/site-packages"
        )
        current["host"]["gpu"]["devices"][0]["pcie clock level"] = "2 (16.0GT/s x16)"

        fingerprint, evidence = _reconcile_environment_fingerprint(
            self.config,
            initial,
            current,
        )

        self.assertEqual(fingerprint, recorded)
        self.assertEqual(evidence["compatibility"], "legacy-provenance-normalized")

    def test_stored_config_schema_bridge_accepts_only_additive_defaults(self) -> None:
        stored_snapshot = json.loads(json.dumps(self.config.to_dict()))
        stored_snapshot.pop("source_path", None)
        stored_snapshot["safety"].pop("max_gpu_junction_temperature_c")
        stored_config_fingerprint = json_fingerprint(stored_snapshot)

        initial = _discovery()
        recorded = _fingerprint_with_config_identity(
            self.config,
            initial,
            stored_config_fingerprint,
        )
        initial["environment_fingerprint"] = recorded
        current = copy.deepcopy(initial)

        fingerprint, evidence = _reconcile_environment_fingerprint(
            self.config,
            initial,
            current,
            stored_config_fingerprint=stored_config_fingerprint,
            stored_config_snapshot=stored_snapshot,
        )

        self.assertEqual(fingerprint, recorded)
        self.assertEqual(evidence["compatibility"], "stored-config-schema-normalized")
        self.assertEqual(
            evidence["config_schema_bridge"]["current_config_fingerprint"],
            config_fingerprint(self.config),
        )

    def test_stored_config_schema_bridge_rejects_real_config_change(self) -> None:
        stored_snapshot = json.loads(json.dumps(self.config.to_dict()))
        stored_snapshot.pop("source_path", None)
        stored_snapshot["safety"].pop("max_gpu_junction_temperature_c")
        stored_config_fingerprint = json_fingerprint(stored_snapshot)

        initial = _discovery()
        initial["environment_fingerprint"] = _fingerprint_with_config_identity(
            self.config,
            initial,
            stored_config_fingerprint,
        )
        changed_config = replace(
            self.config,
            safety=replace(
                self.config.safety,
                max_gpu_junction_temperature_c=99.0,
            ),
        )

        with self.assertRaisesRegex(EnvironmentChanged, "environment changed"):
            _reconcile_environment_fingerprint(
                changed_config,
                initial,
                copy.deepcopy(initial),
                stored_config_fingerprint=stored_config_fingerprint,
                stored_config_snapshot=stored_snapshot,
            )

    def test_legacy_migration_still_rejects_real_capability_change(self) -> None:
        initial = _discovery()
        initial["environment_fingerprint"] = _legacy_environment_fingerprint(
            self.config,
            initial,
        )
        current = self.changed(
            "llama_benchy",
            "capability_model",
            "metric_schema_version",
            value=4,
        )
        with self.assertRaisesRegex(EnvironmentChanged, "environment changed"):
            _reconcile_environment_fingerprint(self.config, initial, current)

    def test_current_benchy_executable_can_replace_discovery_path(self) -> None:
        current = _discovery()
        current["llama_benchy"]["executable"] = "/opt/llama-autotune-current/.venv/bin/llama-benchy"
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        runner._activate_benchy(current)
        self.assertEqual(
            runner.benchy_capabilities.executable,
            "/opt/llama-autotune-current/.venv/bin/llama-benchy",
        )
        self.assertEqual(
            runner.benchy.capabilities.executable,
            "/opt/llama-autotune-current/.venv/bin/llama-benchy",
        )

    def test_host_path_and_decision_are_redundant_diagnostics(self) -> None:
        changed = self.changed(
            "chat_template_policy",
            "external_host_path",
            value="/different/host/path/qwen_fix.jinja",
        )
        changed["chat_template_policy"]["decision"] = "same modes, revised explanation"
        self.assertEqual(self.fingerprint(_discovery()), self.fingerprint(changed))

    def test_fingerprint_does_not_mutate_discovery(self) -> None:
        discovery = _discovery()
        original = copy.deepcopy(discovery)
        self.fingerprint(discovery)
        self.assertEqual(discovery, original)

    def test_unknown_version_format_uses_normalized_raw_fallback(self) -> None:
        self.assertEqual(
            _stable_llama_version_identity("  custom   identity\r\n"),
            {"kind": "raw-fallback", "text": "custom identity"},
        )
        self.assertNotEqual(
            _stable_llama_version_identity("custom identity"),
            _stable_llama_version_identity("different identity"),
        )


if __name__ == "__main__":
    unittest.main()
