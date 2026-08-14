from __future__ import annotations

import socket
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from helpers import capabilities, make_config, fixture_path

from llama_autotune.benchmark.workloads import normalized_fidelity_cost
from llama_autotune.config.schema import MtpSettings
from llama_autotune.errors import EnvironmentBusy
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.runtime.docker_runner import (
    _redact_docker_args,
    build_docker_run_args,
)
from llama_autotune.runtime.endpoint import calculate_near_full_prompt
from llama_autotune.runtime.ports import PortAllocator
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import (
    StudyPaths,
    StudyRunner,
    _aggregate_execution_telemetry,
    _mtp_evidence,
    _speculation_counts,
    _stress_sample,
)
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    RuntimeCapabilities,
    WorkloadMetrics,
)


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        model = Path(self.temporary.name) / "model.gguf"
        model.touch()
        self.config = make_config(model)
        self.capabilities = capabilities()
        self.space = build_search_space(self.config, self.capabilities)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_command_has_immutable_and_safety_arguments(self) -> None:
        candidate = Candidate(dict(self.config.baseline), ProposalReason.BASELINE)
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.space,
            candidate,
            study_id="study",
            trial_id="1",
            port=18000,
        )
        self.assertEqual(args[args.index("--ctx-size") + 1], "262144")
        self.assertEqual(args[args.index("--parallel") + 1], "1")
        self.assertEqual(args[args.index("--cache-ram") + 1], "0")
        self.assertEqual(args[args.index("--ctx-checkpoints") + 1], "0")
        self.assertEqual(args[args.index("--slot-prompt-similarity") + 1], "0.0")
        self.assertEqual(args[args.index("--sleep-idle-seconds") + 1], "-1")
        self.assertEqual(args[args.index("--fit") + 1], "off")
        self.assertEqual(args[args.index("--host") + 1], "0.0.0.0")
        self.assertEqual(args[args.index("--port") + 1], "8080")
        self.assertEqual(args[args.index("--restart") + 1], "no")
        self.assertEqual(args[args.index("-p") + 1], "127.0.0.1:18000:8080")
        volume = args[args.index("-v") + 1]
        self.assertTrue(volume.endswith(":ro"))
        self.assertNotIn("sh", args[:2])

    def test_immutable_runtime_arguments_are_capability_gated(self) -> None:
        runtime = self.capabilities
        legacy = RuntimeCapabilities(
            version_text=runtime.version_text,
            help_text=runtime.help_text,
            device_text=runtime.device_text,
            flags=frozenset(
                flag
                for flag in runtime.flags
                if flag
                not in {
                    "--cache-ram",
                    "--ctx-checkpoints",
                    "--slot-prompt-similarity",
                    "--sleep-idle-seconds",
                    "--fit",
                }
            ),
            aliases=runtime.aliases,
            enum_values=runtime.enum_values,
        )
        space = build_search_space(self.config, legacy)
        args = build_docker_run_args(
            self.config,
            legacy,
            space,
            Candidate(dict(self.config.baseline), ProposalReason.BASELINE),
            study_id="study",
            trial_id="legacy",
            port=18003,
        )
        self.assertNotIn("--cache-ram", args)
        self.assertNotIn("--ctx-checkpoints", args)
        self.assertNotIn("--slot-prompt-similarity", args)
        self.assertNotIn("--sleep-idle-seconds", args)
        self.assertNotIn("--fit", args)

    def test_mtp_draft_baseline_arguments_are_forwarded(self) -> None:
        parameters = {
            **self.config.baseline,
            "mtp_enabled": True,
            "spec_type": "draft-mtp",
            "mtp_draft_device": "ROCm0",
            "mtp_draft_gpu_layers": "all",
            "mtp_draft_cache_type_k": "q4_0",
            "mtp_draft_cache_type_v": "q4_0",
        }
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.space,
            Candidate(parameters, ProposalReason.BASELINE),
            study_id="study",
            trial_id="mtp-full",
            port=18005,
        )
        expected = {
            "--spec-type": "draft-mtp",
            "--spec-draft-device": "ROCm0",
            "--spec-draft-ngl": "all",
            "--spec-draft-type-k": "q4_0",
            "--spec-draft-type-v": "q4_0",
        }
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_required_mtp_is_explicit_for_legacy_baseline(self) -> None:
        parameters = dict(self.config.baseline)
        parameters.pop("spec_type", None)
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.space,
            Candidate(parameters, ProposalReason.BASELINE),
            study_id="study",
            trial_id="legacy-mtp",
            port=18004,
        )
        positions = [index for index, value in enumerate(args) if value == "--spec-type"]
        self.assertEqual(len(positions), 1)
        self.assertEqual(args[positions[0] + 1], "draft-mtp")

    def test_arguments_do_not_execute_shell_metacharacters(self) -> None:
        parameters = {
            **self.config.baseline,
            "environment": {"SAFE_VALUE": "$(touch /tmp/should-not-exist);`id`"},
        }
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.space,
            Candidate(parameters, ProposalReason.BASELINE),
            study_id="study",
            trial_id="1",
            port=18000,
        )
        self.assertIn("SAFE_VALUE=$(touch /tmp/should-not-exist);`id`", args)
        self.assertFalse(fixture_path("/tmp/should-not-exist").exists())

    def test_persisted_docker_command_redacts_sensitive_environment(self) -> None:
        redacted = _redact_docker_args(
            [
                "docker",
                "run",
                "-e",
                "API_TOKEN=super-secret",
                "-e",
                "OMP_NUM_THREADS=12",
                "image",
            ]
        )
        self.assertIn("API_TOKEN=<redacted>", redacted)
        self.assertNotIn("API_TOKEN=super-secret", redacted)
        self.assertIn("OMP_NUM_THREADS=12", redacted)

    def test_tensor_constraints_reject_quantized_cache_and_one_gpu(self) -> None:
        candidate = Candidate(
            {
                **self.config.baseline,
                "llama_devices": ["ROCm0"],
                "tensor_split": [1],
                "cache_type_k": "q8_0",
                "split_mode": "tensor",
            },
            ProposalReason.RANDOM_EXPLORATION,
        )
        result = CandidateValidator(self.config, self.capabilities, self.space).validate(candidate)
        self.assertFalse(result.valid)
        self.assertTrue(any("two" in reason for reason in result.reasons))
        self.assertTrue(any("non-quantized" in reason for reason in result.reasons))

    def test_malformed_tensor_split_is_statically_invalid_not_an_exception(self) -> None:
        candidate = Candidate(
            {
                **self.config.baseline,
                "tensor_split": [1.0, float("nan")],
            },
            ProposalReason.RANDOM_EXPLORATION,
        )
        result = CandidateValidator(self.config, self.capabilities, self.space).validate(candidate)
        self.assertFalse(result.valid)
        self.assertEqual(result.classification, "statically_invalid")
        self.assertIn("normalization failed", result.reasons[0])

    def test_split_none_is_rejected_before_start_with_multiple_gpus(self) -> None:
        candidate = Candidate(
            {
                **self.config.baseline,
                "llama_devices": ["ROCm0", "ROCm1"],
                "split_mode": "none",
            },
            ProposalReason.RANDOM_EXPLORATION,
        )
        result = CandidateValidator(self.config, self.capabilities, self.space).validate(candidate)
        self.assertFalse(result.valid)
        self.assertEqual(result.classification, "infeasible")
        self.assertTrue(any("256k KV cache" in reason for reason in result.reasons))

    def test_port_allocator_skips_occupied_port(self) -> None:
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            port = occupied.getsockname()[1]
            allocator = PortAllocator(
                Path(self.temporary.name) / "ports", port, port + 1, "127.0.0.1"
            )
            reservation = allocator.reserve()
            try:
                self.assertEqual(reservation.port, port + 1)
            finally:
                reservation.release()

    def test_near_full_calculation_reserves_output_and_overhead(self) -> None:
        prompt = calculate_near_full_prompt(
            context_size=262144,
            generation_tokens=512,
            template_overhead=40,
            special_tokens=2,
            safety_margin=1024,
            target_utilization=0.98,
        )
        self.assertLess(
            prompt + 512 + 40 + 2 + 1024,
            262145,
        )
        self.assertGreater(prompt, 250000)

    def test_gpu_subset_remaps_host_and_container_indices(self) -> None:
        host = {
            "cpu": {"logical_count": 24, "thread_siblings": {}},
            "gpu": {"devices": [{}, {}, {}, {}]},
        }
        space = build_search_space(self.config, self.capabilities, host)
        parameters = space.normalize(
            {
                **self.config.baseline,
                "gpu_subset": (1, 2, 3),
                "split_mode": "tensor",
                "tensor_split": [1, 1],
                "spec_type": "draft-mtp",
                "mtp_enabled": True,
            }
        )
        self.assertEqual(parameters["visible_device_indices"], "1,2,3")
        self.assertEqual(parameters["llama_devices"], ["ROCm0", "ROCm1", "ROCm2"])
        self.assertEqual(parameters["tensor_split"], (0.33333333, 0.33333333, 0.33333334))
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            space,
            Candidate(parameters, ProposalReason.BRANCH_SEED),
            study_id="study",
            trial_id="2",
            port=18001,
        )
        self.assertIn("HIP_VISIBLE_DEVICES=1,2,3", args)
        server_device_index = max(index for index, value in enumerate(args) if value == "--device")
        self.assertEqual(args[server_device_index + 1], "ROCm0,ROCm1,ROCm2")

    def test_baseline_tensor_split_survives_normalization_without_gpu_subset(self) -> None:
        host = {
            "cpu": {"logical_count": 24, "thread_siblings": {}},
            "gpu": {"devices": [{}, {}, {}, {}]},
        }
        space = build_search_space(self.config, self.capabilities, host)
        parameters = space.normalize({**self.config.baseline, "split_mode": "layer"})
        self.assertEqual(parameters["tensor_split"], (0.5, 0.5))
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            space,
            Candidate(parameters, ProposalReason.BASELINE),
            study_id="study",
            trial_id="baseline-split",
            port=18006,
        )
        self.assertEqual(args[args.index("--tensor-split") + 1], "0.5,0.5")

    def test_gpu_subset_remaps_out_of_range_mtp_draft_device(self) -> None:
        host = {
            "cpu": {"logical_count": 24, "thread_siblings": {}},
            "gpu": {"devices": [{}, {}, {}, {}]},
        }
        space = build_search_space(self.config, self.capabilities, host)
        parameters = space.normalize(
            {
                **self.config.baseline,
                "gpu_subset": (1, 3),
                "mtp_enabled": True,
                "mtp_draft_device": "ROCm3",
            }
        )
        self.assertEqual(parameters["llama_devices"], ["ROCm0", "ROCm1"])
        self.assertEqual(parameters["mtp_draft_device"], "ROCm0")

    def test_cleanup_ignores_vram_changes_on_unselected_gpus(self) -> None:
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        candidate = Candidate(
            {**self.config.baseline, "gpu_subset": (0, 1)},
            ProposalReason.BASELINE,
        )

        def snapshot(card2_used_mib: int, card1_used_mib: int = 100) -> dict:
            mib = 1024 * 1024
            return {
                "rocm": {
                    "value": {
                        "card0": {
                            "VRAM Total Memory (B)": 24000 * mib,
                            "VRAM Total Used Memory (B)": 100 * mib,
                        },
                        "card1": {
                            "VRAM Total Memory (B)": 24000 * mib,
                            "VRAM Total Used Memory (B)": card1_used_mib * mib,
                        },
                        "card2": {
                            "VRAM Total Memory (B)": 24000 * mib,
                            "VRAM Total Used Memory (B)": card2_used_mib * mib,
                        },
                    }
                }
            }

        before = snapshot(100)
        self.assertIsNone(runner._gpu_release_error(before, snapshot(5000), candidate))
        self.assertIsNotNone(runner._gpu_release_error(before, snapshot(100, 1000), candidate))

    def test_resource_assessment_uses_physically_active_rocm_cards(self) -> None:
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        candidate = Candidate(
            {**self.config.baseline, "gpu_subset": (0, 1)},
            ProposalReason.BASELINE,
        )
        mib = 1024 * 1024
        before = {
            "rocm": {
                "value": {
                    f"card{index}": {
                        "VRAM Total Memory (B)": 24560 * mib,
                        "VRAM Total Used Memory (B)": 27 * mib,
                    }
                    for index in range(4)
                }
            }
        }
        summary = {
            "gpu": {
                "card0": {
                    "peak_vram_used_mib": 27.0,
                    "minimum_free_vram_mib": 24533.0,
                    "peak_temperature_c": 54.0,
                    "peak_temperature_edge_c": 54.0,
                    "peak_temperature_junction_c": 65.0,
                    "peak_temperature_memory_c": 60.0,
                },
                "card1": {
                    "peak_vram_used_mib": 27.0,
                    "minimum_free_vram_mib": 24533.0,
                    "peak_temperature_c": 54.0,
                    "peak_temperature_edge_c": 54.0,
                    "peak_temperature_junction_c": 65.0,
                    "peak_temperature_memory_c": 60.0,
                },
                "card2": {
                    "peak_vram_used_mib": 17014.0,
                    "minimum_free_vram_mib": 500.0,
                    "peak_temperature_c": 106.0,
                    "peak_temperature_edge_c": 84.0,
                    "peak_temperature_junction_c": 106.0,
                    "peak_temperature_memory_c": 90.0,
                },
                "card3": {
                    "peak_vram_used_mib": 17035.0,
                    "minimum_free_vram_mib": 7524.0,
                    "peak_temperature_c": 89.0,
                    "peak_temperature_edge_c": 76.0,
                    "peak_temperature_junction_c": 89.0,
                    "peak_temperature_memory_c": 81.0,
                },
            },
            "peak_host_ram_used_gib": 10.9,
        }
        _factors, violations = runner._resource_assessment(
            summary,
            candidate,
            before=before,
        )
        selection = summary["gpu_selection"]
        self.assertEqual(selection["logical_selected_indices"], [0, 1])
        self.assertEqual(selection["observed_active_cards"], ["card2", "card3"])
        self.assertEqual(selection["assessment_cards"], ["card2", "card3"])
        self.assertEqual(selection["method"], "pretrial-vram-delta")
        self.assertEqual(selection["activation_threshold_mib"], 64.0)
        self.assertTrue(any("card2 minimum free VRAM" in item for item in violations))
        self.assertTrue(any("card2 junction temperature" in item for item in violations))
        thermal = summary["thermal_policy_assessment"]
        self.assertEqual(thermal["observed_by_gpu"]["card2"]["junction"], 106.0)
        self.assertEqual(thermal["maximum_thresholds_c"]["junction"], 105.0)

    def test_execution_telemetry_aggregation_preserves_explicit_sensor_peaks(self) -> None:
        aggregated = _aggregate_execution_telemetry(
            [
                {
                    "raw_sample_count": 2,
                    "peak_temperature_by_gpu": {"card0": 91.0},
                    "peak_temperature_edge_by_gpu": {"card0": 70.0},
                    "peak_temperature_junction_by_gpu": {"card0": 91.0},
                    "peak_temperature_memory_by_gpu": {"card0": 78.0},
                },
                {
                    "raw_sample_count": 3,
                    "peak_temperature_by_gpu": {"card0": 93.0},
                    "peak_temperature_edge_by_gpu": {"card0": 72.0},
                    "peak_temperature_junction_by_gpu": {"card0": 93.0},
                    "peak_temperature_memory_by_gpu": {"card0": 81.0},
                },
            ]
        )
        self.assertEqual(
            aggregated["gpu"]["card0"],
            {
                "peak_temperature_c": 93.0,
                "peak_temperature_edge_c": 72.0,
                "peak_temperature_junction_c": 93.0,
                "peak_temperature_memory_c": 81.0,
            },
        )

    def test_stress_sample_preserves_explicit_thermal_sensors(self) -> None:
        sample = _stress_sample(
            {
                "rocm": {
                    "value": {
                        "card0": {
                            "Temperature (Sensor edge) (C)": 70,
                            "Temperature (Sensor junction) (C)": 92,
                            "Temperature (Sensor memory) (C)": 81,
                        }
                    }
                }
            },
            elapsed_seconds=1,
            probe=None,
            stable_checkpoint=True,
            requested_prompt_tokens=1024,
            request_succeeded=True,
        )
        self.assertEqual(sample["temperature_by_gpu"], {"card0": 92.0})
        self.assertEqual(sample["temperature_edge_by_gpu"], {"card0": 70.0})
        self.assertEqual(sample["temperature_junction_by_gpu"], {"card0": 92.0})
        self.assertEqual(sample["temperature_memory_by_gpu"], {"card0": 81.0})

    def test_cooldown_uses_junction_threshold_independently_of_edge(self) -> None:
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        runner.discovery = {}
        candidate = Candidate(dict(self.config.baseline), ProposalReason.BASELINE)
        mib = 1024 * 1024

        def snapshot(junction: float) -> dict:
            return {
                "rocm": {
                    "value": {
                        "card0": {
                            "VRAM Total Memory (B)": 24560 * mib,
                            "VRAM Total Used Memory (B)": 27 * mib,
                            "Temperature (Sensor edge) (C)": 65,
                            "Temperature (Sensor junction) (C)": junction,
                            "Temperature (Sensor memory) (C)": 70,
                        }
                    }
                },
                "memory": {},
            }

        with (
            patch(
                "llama_autotune.study.capture_telemetry", side_effect=[snapshot(91), snapshot(89)]
            ),
            patch("llama_autotune.study.time.sleep"),
        ):
            result = runner._wait_for_safe_environment(candidate)
        self.assertGreater(result["cooldown_seconds"], 0)
        self.assertTrue(result["cooldown_thermal_assessment"]["passed"])

    def test_runtime_gpu_uuid_mapping_targets_physical_rocm_cards(self) -> None:
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        runner.discovery = {}
        runner.current_environment = {
            "host": {
                "gpu": {
                    "runtime_order": [
                        {"runtime_index": 0, "runtime_key": "card2", "unique_id": "u2"},
                        {"runtime_index": 1, "runtime_key": "card3", "unique_id": "u3"},
                        {"runtime_index": 2, "runtime_key": "card0", "unique_id": "u0"},
                        {"runtime_index": 3, "runtime_key": "card1", "unique_id": "u1"},
                    ]
                }
            }
        }
        candidate = Candidate(
            {**self.config.baseline, "gpu_subset": (0, 1)},
            ProposalReason.RANDOM_EXPLORATION,
        )
        self.assertEqual(runner._selected_gpu_cards(candidate), {"card2", "card3"})
        mib = 1024 * 1024
        snapshot = {
            "rocm": {
                "value": {
                    "card0": {
                        "VRAM Total Memory (B)": 24560 * mib,
                        "VRAM Total Used Memory (B)": 27 * mib,
                        "Temperature (Sensor junction) (C)": 99,
                    },
                    "card2": {
                        "VRAM Total Memory (B)": 24560 * mib,
                        "VRAM Total Used Memory (B)": 27 * mib,
                        "Temperature (Sensor junction) (C)": 55,
                    },
                    "card3": {
                        "VRAM Total Memory (B)": 24560 * mib,
                        "VRAM Total Used Memory (B)": 27 * mib,
                        "Temperature (Sensor junction) (C)": 56,
                    },
                }
            },
            "memory": {},
        }
        self.assertFalse(
            any(
                "temperature" in item for item in runner._environment_rejection(snapshot, candidate)
            )
        )
        snapshot["rocm"]["value"]["card2"]["Temperature (Sensor junction) (C)"] = 106
        self.assertTrue(
            any(
                "card2 junction temperature" in item
                for item in runner._environment_rejection(snapshot, candidate)
            )
        )

    def test_optimizer_cost_uses_authoritative_near_full_planner(self) -> None:
        optimizer = RacingOptimizer(
            self.config,
            self.space,
            CandidateValidator(self.config, self.capabilities, self.space),
        )
        self.assertEqual(
            optimizer._configured_fidelity_cost(Fidelity.NEAR_FULL),
            normalized_fidelity_cost(self.config, Fidelity.NEAR_FULL),
        )

    def test_no_mtp_control_is_explicit(self) -> None:
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.space,
            Candidate(
                {**self.config.baseline, "mtp_enabled": False},
                ProposalReason.DIAGNOSTIC_CONTROL,
                diagnostic_only=True,
            ),
            study_id="study",
            trial_id="3",
            port=18002,
        )
        positions = [index for index, value in enumerate(args) if value == "--spec-type"]
        self.assertEqual(len(positions), 1)
        self.assertEqual(args[positions[0] + 1], "none")

    def test_required_mtp_unavailable_is_rejected(self) -> None:
        runtime = capabilities()
        no_mtp = RuntimeCapabilities(
            version_text=runtime.version_text,
            help_text=runtime.help_text,
            device_text=runtime.device_text,
            flags=frozenset(flag for flag in runtime.flags if not flag.startswith("--spec-")),
            aliases=runtime.aliases,
            enum_values={},
        )
        space = build_search_space(self.config, no_mtp)
        result = CandidateValidator(self.config, no_mtp, space).validate(
            Candidate(dict(self.config.baseline), ProposalReason.BASELINE)
        )
        self.assertFalse(result.valid)
        self.assertEqual(result.classification, "unsupported")

    def test_disabled_mtp_policy_emits_explicit_none_for_tuned_candidates(self) -> None:
        config = replace(self.config, mtp=MtpSettings(policy="disabled"))
        space = build_search_space(config, self.capabilities)
        candidate = Candidate(
            {**config.baseline, "mtp_enabled": False},
            ProposalReason.CONSERVATIVE_BASELINE,
        )
        args = build_docker_run_args(
            config,
            self.capabilities,
            space,
            candidate,
            study_id="study",
            trial_id="4",
            port=18003,
        )
        self.assertEqual(args[args.index("--spec-type") + 1], "none")

    def test_capability_gated_memory_numa_and_offload_flags(self) -> None:
        runtime = replace(
            self.capabilities,
            flags=self.capabilities.flags
            | {
                "--main-gpu",
                "--numa",
                "--mmap",
                "--no-mmap",
                "--mlock",
                "--no-kv-offload",
                "--no-op-offload",
            },
            enum_values={**self.capabilities.enum_values, "--numa": ("distribute",)},
        )
        space = build_search_space(
            self.config,
            runtime,
            {"gpu": {"devices": [{"runtime_key": "card0"}, {"runtime_key": "card1"}]}},
        )
        candidate = Candidate(
            {
                **self.config.baseline,
                "gpu_subset": (0, 1),
                "main_gpu": 0,
                "numa": "distribute",
                "mmap": False,
                "mlock": True,
                "kv_offload": False,
                "op_offload": False,
                "gpu_max_hw_queues": 2,
            },
            ProposalReason.RANDOM_EXPLORATION,
        )
        args = build_docker_run_args(
            self.config,
            runtime,
            space,
            candidate,
            study_id="study",
            trial_id="optional",
            port=18009,
        )
        self.assertEqual(args[args.index("--main-gpu") + 1], "0")
        self.assertEqual(args[args.index("--numa") + 1], "distribute")
        self.assertIn("--no-mmap", args)
        self.assertIn("--mlock", args)
        self.assertIn("--no-kv-offload", args)
        self.assertIn("--no-op-offload", args)
        self.assertIn("GPU_MAX_HW_QUEUES=2", args)

    def test_mtp_requires_observed_proposal_and_acceptance_counters(self) -> None:
        candidate = Candidate(
            {**self.config.baseline, "spec_type": "draft-mtp", "mtp_enabled": True},
            ProposalReason.BASELINE,
        )
        slot_only = _mtp_evidence(
            candidate,
            ({"speculative": True},),
            "draft-mtp enabled",
            [],
        )
        self.assertFalse(slot_only["verified"])
        measured = _mtp_evidence(
            candidate,
            ({"speculative": True},),
            "draft-mtp enabled",
            [
                WorkloadMetrics(
                    workload="short",
                    prompt_tokens_requested=1024,
                    mtp_proposed=100,
                    mtp_accepted=70,
                )
            ],
        )
        self.assertTrue(measured["verified"])
        self.assertEqual(measured["rejected_tokens"], 30)
        self.assertEqual(measured["acceptance_ratio"], 0.7)

    def test_mtp_counts_current_llama_server_timing_names(self) -> None:
        self.assertEqual(
            _speculation_counts({"draft_n": 53, "draft_n_accepted": 47}),
            (53, 47),
        )

    def test_busy_environment_pauses_without_consuming_the_proposal(self) -> None:
        root = Path(self.temporary.name) / "study"
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = self.config
        runner.paths = StudyPaths(root)
        runner.study_id = "study"
        runner.validator = CandidateValidator(
            self.config,
            self.capabilities,
            self.space,
        )
        runner.optimizer = RacingOptimizer(
            self.config,
            self.space,
            runner.validator,
        )
        candidate = Candidate(dict(self.config.baseline), ProposalReason.BASELINE)
        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="abc",
            )
            trial_id = database.propose_trial("study", candidate, "candidate")
            with (
                patch.object(
                    StudyRunner,
                    "_wait_for_safe_environment",
                    return_value={"captured_at": "test"},
                ),
                patch.object(
                    StudyRunner,
                    "_environment_rejection",
                    return_value=["selected GPU has an unrelated process"],
                ),
                self.assertRaises(EnvironmentBusy),
            ):
                runner._execute(database, candidate, trial_id=trial_id)
            trial = database.list_trials("study")[0]
            self.assertEqual(trial["status"], "proposed")
            self.assertTrue(
                (root / "trials" / "trial-000001" / "environment-blocked.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
