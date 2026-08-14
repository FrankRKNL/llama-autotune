from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from llama_autotune.config.schema import StudyConfig
from llama_autotune.types import RuntimeCapabilities


def fixture_path(value: str) -> Path:
    """Return a portable absolute fixture path.

    Tests use POSIX-style fixture locations such as ``/tmp/model.gguf``.  Those
    strings are already absolute on production/Linux hosts, but ``Path`` does
    not consider them absolute on Windows.  Map the fixture root onto the local
    system temporary drive there so configuration validation and mount checks
    behave identically on both platforms.
    """

    path = Path(value)
    if path.is_absolute():
        return path
    if os.name == "nt":
        root = Path(tempfile.gettempdir()).anchor.rstrip("\\")
        return Path(root + str(path))
    return path


def config_mapping(model_path: Path) -> dict[str, Any]:
    return {
        "study": {
            "name": "test-study",
            "mode": "quick",
            "seed": 42,
            "wall_time_budget_hours": 1,
            "normalized_cost_budget": 10,
            "max_trials": 2,
            "artifact_root": "studies",
        },
        "model": {
            "host_path": str(model_path),
            "container_path": "/models/model.gguf",
            "alias": "test-model",
            "chat_template": {"mode": "embedded"},
        },
        "llama_cpp": {
            "image": "example/llama:test",
            "server_binary": "/opt/llama-server",
        },
        "immutable": {
            "ctx_size": 262144,
            "parallel": 1,
            "benchmark_concurrency": 1,
        },
        "features": {
            "mtp": {
                "policy": "required",
                "allow_disabled_diagnostic_control": True,
            }
        },
        "container": {
            "devices": ["/dev/kfd", "/dev/dri"],
            "groups": ["video", "render"],
            "memory_limit": "64g",
            "memory_swap_limit": "64g",
            "bind_host": "127.0.0.1",
            "server_port": 8080,
            "port_start": 18000,
            "port_end": 18010,
            "restart_policy": "no",
            "mounts": [{"source": str(model_path.parent), "target": "/models", "read_only": True}],
        },
        "baseline": {
            "hip_visible_devices": "0,1",
            "llama_devices": ["ROCm0", "ROCm1"],
            "gpu_layers": 999,
            "split_mode": "tensor",
            "tensor_split": [1, 1],
            "batch_size": 8192,
            "ubatch_size": 512,
            "threads": 12,
            "threads_batch": 12,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "cpuset_cpus": "0-11",
            "environment": {"OMP_NUM_THREADS": "12"},
        },
        "workloads": [
            {
                "name": "short",
                "prompt_tokens": 1024,
                "generation_tokens": 64,
                "weight": 0.5,
                "min_fidelity": 0,
                "content_profile": "english",
            },
            {
                "name": "long-sentinel",
                "prompt_tokens": 65536,
                "generation_tokens": 64,
                "weight": 0.4,
                "min_fidelity": 2,
                "content_profile": "long-document",
            },
            {
                "name": "near-full",
                "prompt_tokens": 0,
                "generation_tokens": 64,
                "weight": 0.1,
                "min_fidelity": 4,
                "content_profile": "long-document",
                "qualification_gate": True,
                "target_utilization": 0.98,
            },
        ],
        "benchmark": {
            "executable": "llama-benchy",
            "runs_by_fidelity": [1, 2, 3, 5],
        },
        "warm_start": {"enabled": False, "study_dirs": [], "max_candidates": 4},
    }


def make_config(model_path: Path) -> StudyConfig:
    return StudyConfig.from_mapping(config_mapping(model_path))


def capabilities() -> RuntimeCapabilities:
    flags = {
        "--ctx-size",
        "--parallel",
        "--model",
        "--alias",
        "--host",
        "--port",
        "--device",
        "--gpu-layers",
        "--split-mode",
        "--tensor-split",
        "--batch-size",
        "--ubatch-size",
        "--threads",
        "--threads-batch",
        "--cache-type-k",
        "--cache-type-v",
        "--flash-attn",
        "--poll",
        "--poll-batch",
        "--spec-type",
        "--cache-ram",
        "--ctx-checkpoints",
        "--slot-prompt-similarity",
        "--sleep-idle-seconds",
        "--fit",
        "--spec-draft-device",
        "--spec-draft-ngl",
        "--spec-draft-type-k",
        "--spec-draft-type-v",
        "--chat-template-file",
    }
    return RuntimeCapabilities(
        version_text="test",
        help_text="",
        device_text="ROCm0 ROCm1",
        flags=frozenset(flags),
        aliases={},
        enum_values={
            "--split-mode": ("none", "layer", "tensor"),
            "--flash-attn": ("auto", "on", "off"),
            "--spec-type": ("none", "draft-mtp"),
        },
    )
