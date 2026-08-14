from __future__ import annotations

import math
import random
import re
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..config.schema import StudyConfig
from ..errors import ConfigurationError
from ..types import RuntimeCapabilities

Activation = Callable[[dict[str, Any]], bool]


class ParameterKind(StrEnum):
    CATEGORICAL = "categorical"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    ORDERED = "ordered"


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    kind: ParameterKind
    values: tuple[Any, ...]
    activation: Activation | None = None
    runtime_flag: str | None = None
    experimental: bool = False
    # post22: numeric ordered parameters may refine between coarse anchors.
    # These bounds are search-space metadata only; they are intentionally not
    # part of StudyConfig, preserving compatibility with existing studies.
    lower_bound: int | float | None = None
    upper_bound: int | float | None = None
    quantum: int | float | None = None
    # Coordinate system used by adaptive ordered search. Values remain native
    # integers/floats in candidates and are quantized after inverse transform.
    scale: str = "linear"
    # post23: documented llama.cpp default used for adaptive seeding when the
    # baseline intentionally leaves an option unset. It is not emitted unless
    # a candidate actually selects the dimension.
    default_value: Any = None

    def __post_init__(self) -> None:
        if self.scale not in {"linear", "log2"}:
            raise ValueError("parameter scale must be 'linear' or 'log2'")
        if self.scale == "log2" and (
            any(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and float(value) <= 0
                for value in self.values
            )
            or self.lower_bound is not None
            and float(self.lower_bound) <= 0
        ):
            raise ValueError("log2 parameter domains must be positive")

    def active(self, candidate: dict[str, Any]) -> bool:
        return self.activation(candidate) if self.activation else True

    def accepts(self, value: Any) -> bool:
        if (
            self.kind == ParameterKind.ORDERED
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and self.lower_bound is not None
            and self.upper_bound is not None
        ):
            number = float(value)
            if not float(self.lower_bound) <= number <= float(self.upper_bound):
                return False
            if self.quantum is not None and float(self.quantum) > 0:
                quantum = float(self.quantum)
                origin = float(self.lower_bound)
                steps = (number - origin) / quantum
                if abs(steps - round(steps)) > 1e-7:
                    return False
            return True
        return value in self.values


@dataclass(frozen=True)
class SearchSpace:
    parameters: tuple[ParameterSpec, ...]
    visibility_env: str | None = None
    device_prefix: str | None = None
    allowed_gpu_subsets: tuple[tuple[int, ...], ...] = ()
    minimum_tensor_split_share: float = 0.0

    def sample(self, rng: random.Random, base: dict[str, Any] | None = None) -> dict[str, Any]:
        candidate = dict(base or {})
        if base:
            active = [spec for spec in self.parameters if spec.active(candidate)]
            rng.shuffle(active)
            changes = rng.randint(1, min(3, len(active))) if active else 0
            changed = 0
            for spec in active:
                choices = self._choices_for(spec, candidate)
                choices = [value for value in choices if value != candidate.get(spec.name)]
                if not choices:
                    continue
                candidate[spec.name] = rng.choice(choices)
                candidate = self.normalize(candidate)
                changed += 1
                if changed >= changes:
                    break
        for spec in self.parameters:
            if spec.name not in candidate and spec.active(candidate):
                choices = self._choices_for(spec, candidate)
                if choices:
                    candidate[spec.name] = rng.choice(choices)
        return self.normalize(candidate)

    @staticmethod
    def _choices_for(spec: ParameterSpec, candidate: dict[str, Any]) -> list[Any]:
        if spec.name != "tensor_split":
            return list(spec.values)
        count = _selected_gpu_count(candidate)
        return [
            value
            for value in spec.values
            if isinstance(value, (list, tuple)) and len(value) == count
        ]

    def normalize(self, candidate: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(candidate)
        subset = normalized.get("gpu_subset")
        if self.allowed_gpu_subsets:
            requested = (
                tuple(int(value) for value in subset)
                if isinstance(subset, (list, tuple)) and subset
                else None
            )
            if requested not in self.allowed_gpu_subsets:
                requested = self.allowed_gpu_subsets[0]
            subset = requested
            normalized["gpu_subset"] = subset
        if not isinstance(subset, (list, tuple)) or not subset:
            # Older configurations declared the same topology through
            # HIP_VISIBLE_DEVICES only, while generated branch candidates persisted
            # an explicit gpu_subset.  Canonical identity must collapse those aliases
            # or a runtime-equivalent branch seed cannot establish baseline evidence.
            #
            # Do not, however, let that compatibility alias overwrite an explicit
            # ``llama_devices`` choice.  A candidate can intentionally select a
            # strict subset of the visible devices (for example ROCm0 while
            # HIP_VISIBLE_DEVICES remains ``0,1``).  Treating visibility as the
            # selected topology in that case silently changes the candidate before
            # validation and can hide a real one-GPU/tensor-split incompatibility.
            visible = normalized.get(
                "visible_device_indices",
                normalized.get("hip_visible_devices"),
            )
            if isinstance(visible, str):
                parts = [part.strip() for part in visible.split(",")]
                explicit_devices = normalized.get("llama_devices")
                device_count_matches_visibility = (
                    not isinstance(explicit_devices, (list, tuple))
                    or not explicit_devices
                    or len(explicit_devices) == len(parts)
                )
                if (
                    parts
                    and all(part.isdigit() for part in parts)
                    and device_count_matches_visibility
                ):
                    subset = tuple(int(part) for part in parts)
                    normalized["gpu_subset"] = subset
        if isinstance(subset, (list, tuple)) and subset:
            selected = tuple(int(value) for value in subset)
            normalized["gpu_subset"] = selected
            normalized["visible_device_indices"] = ",".join(str(value) for value in selected)
            if self.visibility_env:
                normalized["device_visibility_env"] = self.visibility_env
            if self.device_prefix:
                normalized["llama_devices"] = [
                    f"{self.device_prefix}{index}" for index in range(len(selected))
                ]
            main_gpu = normalized.get("main_gpu")
            if isinstance(main_gpu, int) and not 0 <= main_gpu < len(selected):
                normalized["main_gpu"] = 0
        selected_count = _selected_gpu_count(normalized)
        if normalized.get("split_mode") in {"none", "row"}:
            normalized.pop("tensor_split", None)
        elif "tensor_split" in normalized and selected_count:
            split = normalized["tensor_split"]
            if not isinstance(split, (list, tuple)) or len(split) != selected_count:
                split = (1.0,) * selected_count
            normalized["tensor_split"] = _normalize_tensor_split(split)
        draft_device = normalized.get("mtp_draft_device")
        if isinstance(draft_device, str) and self.device_prefix and selected_count:
            match = re.fullmatch(rf"{re.escape(self.device_prefix)}(\d+)", draft_device)
            if match and int(match.group(1)) >= selected_count:
                normalized["mtp_draft_device"] = f"{self.device_prefix}0"
        for spec in self.parameters:
            if not spec.active(normalized):
                normalized.pop(spec.name, None)
        return normalized

    def get(self, name: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise KeyError(name)


def build_search_space(
    config: StudyConfig,
    capabilities: RuntimeCapabilities,
    host_snapshot: dict[str, Any] | None = None,
) -> SearchSpace:
    """Build only branches advertised by the exact binary.

    Bounds are intentionally broad anchors. Ordered refinement is responsible
    for filling useful non-power-of-two values.
    """
    baseline = config.baseline
    parameters: list[ParameterSpec] = []
    gpu_count = _gpu_count(host_snapshot)
    visibility_env, device_prefix = _gpu_mapping(baseline, capabilities)

    fixed_topology = config.gpu_topology.policy == "fixed"
    allowed_gpu_subsets: tuple[tuple[int, ...], ...] = ()
    selected_gpu_count = gpu_count
    if fixed_topology:
        fixed = tuple(config.gpu_topology.devices)
        if gpu_count <= 0:
            raise ConfigurationError("fixed GPU topology requires a discovered GPU inventory")
        if not fixed or max(fixed) >= gpu_count:
            raise ConfigurationError(
                "fixed GPU topology references a GPU index outside the discovered inventory"
            )
        if config.gpu_topology.expected_physical_ids:
            _validate_fixed_gpu_physical_ids(
                host_snapshot, fixed, config.gpu_topology.expected_physical_ids
            )
        ordered = [fixed]
        reversed_fixed = tuple(reversed(fixed))
        if (
            config.gpu_topology.allow_reordering
            and len(fixed) > 1
            and reversed_fixed != fixed
        ):
            ordered.append(reversed_fixed)
        allowed_gpu_subsets = tuple(ordered)
        selected_gpu_count = len(fixed)
        if visibility_env and device_prefix:
            parameters.append(
                ParameterSpec(
                    "gpu_subset",
                    ParameterKind.CATEGORICAL,
                    allowed_gpu_subsets,
                )
            )
    elif gpu_count > 0 and visibility_env and device_prefix:
        parameters.append(
            ParameterSpec(
                "gpu_subset",
                ParameterKind.CATEGORICAL,
                _representative_subsets(gpu_count, baseline.get("hip_visible_devices")),
            )
        )

    if capabilities.supports("--split-mode"):
        supported = capabilities.enum_values.get("--split-mode", ("none", "layer"))
        choices = tuple(item for item in ("none", "layer", "row", "tensor") if item in supported)
        configured_modes = config.gpu_topology.split_modes
        if configured_modes:
            if supported:
                unsupported = [mode for mode in configured_modes if mode not in supported]
                if unsupported:
                    raise ConfigurationError(
                        "gpu_topology.split_modes requests modes not advertised by the exact "
                        "runtime: " + ", ".join(unsupported)
                    )
            choices = tuple(item for item in choices if item in configured_modes)
        elif fixed_topology and selected_gpu_count > 1:
            # split_mode=none silently collapses multi-GPU execution onto one device
            # and is therefore not a meaningful branch under a hard membership policy.
            choices = tuple(item for item in choices if item != "none")
        parameters.append(
            ParameterSpec(
                "split_mode",
                ParameterKind.CATEGORICAL,
                choices or (str(baseline.get("split_mode", "layer")),),
                runtime_flag="--split-mode",
            )
        )

    if (
        selected_gpu_count > 0
        and capabilities.supports("--main-gpu")
        and (not fixed_topology or config.gpu_topology.tune_main_gpu)
    ):
        parameters.append(
            ParameterSpec(
                "main_gpu",
                ParameterKind.CATEGORICAL,
                tuple(range(selected_gpu_count)),
                activation=lambda candidate: (
                    candidate.get("split_mode") in {"none", "row", "tensor"}
                ),
                runtime_flag="--main-gpu",
            )
        )

    if (
        selected_gpu_count >= 2
        and capabilities.supports("--tensor-split")
        and (not fixed_topology or config.gpu_topology.tune_tensor_split)
    ):
        counts = (selected_gpu_count,) if fixed_topology else range(2, gpu_count + 1)
        split_values = {
            value
            for count in counts
            for value in _tensor_split_candidates(
                count,
                minimum_share=(
                    config.gpu_topology.minimum_tensor_split_share
                    if fixed_topology
                    else 0.0
                ),
            )
        }
        baseline_split = baseline.get("tensor_split")
        if (
            isinstance(baseline_split, (list, tuple))
            and len(baseline_split) == selected_gpu_count
        ):
            split_values.add(_normalize_tensor_split(baseline_split))
        parameters.append(
            ParameterSpec(
                "tensor_split",
                ParameterKind.CATEGORICAL,
                tuple(sorted(split_values)),
                activation=lambda candidate: (
                    candidate.get("split_mode") in {"layer", "tensor"}
                    and _selected_gpu_count(candidate) >= 2
                ),
                runtime_flag="--tensor-split",
            )
        )
    if capabilities.supports("--batch-size"):
        parameters.append(
            ParameterSpec(
                "batch_size",
                ParameterKind.ORDERED,
                _ordered_anchors(256, 16384, include=int(baseline.get("batch_size", 2048))),
                runtime_flag="--batch-size",
                lower_bound=256,
                upper_bound=16384,
                quantum=256,
                scale="log2",
            )
        )
    if capabilities.supports("--ubatch-size"):
        parameters.append(
            ParameterSpec(
                "ubatch_size",
                ParameterKind.ORDERED,
                _ordered_anchors(64, 4096, include=int(baseline.get("ubatch_size", 512))),
                runtime_flag="--ubatch-size",
                lower_bound=64,
                upper_bound=4096,
                quantum=64,
                scale="log2",
            )
        )
    logical, physical = _cpu_counts(host_snapshot)
    thread_values = tuple(
        sorted(
            {
                1,
                max(1, physical // 2),
                physical,
                logical,
                int(baseline.get("threads", physical)),
            }
        )
    )
    if capabilities.supports("--threads"):
        parameters.append(
            ParameterSpec(
                "threads", ParameterKind.ORDERED, thread_values, runtime_flag="--threads",
                lower_bound=1,
                upper_bound=max(1, logical, int(baseline.get("threads", 1))),
                quantum=1,
            )
        )
    if capabilities.supports("--threads-batch"):
        parameters.append(
            ParameterSpec(
                "threads_batch",
                ParameterKind.ORDERED,
                thread_values,
                runtime_flag="--threads-batch",
                lower_bound=1,
                upper_bound=max(1, logical, int(baseline.get("threads_batch", 1))),
                quantum=1,
            )
        )
    cpusets = _cpuset_candidates(host_snapshot, baseline.get("cpuset_cpus"))
    if cpusets:
        parameters.append(ParameterSpec("cpuset_cpus", ParameterKind.CATEGORICAL, cpusets))
    if capabilities.supports("--flash-attn"):
        values = capabilities.enum_values.get("--flash-attn", ("auto", "on", "off"))
        parameters.append(
            ParameterSpec(
                "flash_attention",
                ParameterKind.CATEGORICAL,
                tuple(value for value in ("auto", "on", "off") if value in values),
                runtime_flag="--flash-attn",
            )
        )
    cache_values = (
        "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
        "q4_0_rocmfp4", "q4_0_rocmfp4_fast", "q3_0_rocmfpx", "q6_0_rocmfpx",
        "q8_0_rocmfpx", "turbo3", "turbo4",
    )
    if capabilities.supports("--cache-type-k"):
        advertised = capabilities.enum_values.get("--cache-type-k")
        values = tuple(advertised or cache_values)
        if values:
            parameters.append(
                ParameterSpec(
                    "cache_type_k",
                    ParameterKind.CATEGORICAL,
                    values,
                    runtime_flag="--cache-type-k",
                )
            )
    if capabilities.supports("--cache-type-v"):
        advertised = capabilities.enum_values.get("--cache-type-v")
        values = tuple(advertised or cache_values)
        if values:
            parameters.append(
                ParameterSpec(
                    "cache_type_v",
                    ParameterKind.CATEGORICAL,
                    values,
                    runtime_flag="--cache-type-v",
                )
            )
    if capabilities.supports("--gpu-layers", "--n-gpu-layers"):
        parameters.append(
            ParameterSpec(
                "gpu_layers",
                ParameterKind.ORDERED,
                ("auto", 0, 16, 32, 64, 999),
                runtime_flag="--gpu-layers",
            )
        )
    if capabilities.supports("--poll"):
        parameters.append(
            ParameterSpec(
                "poll",
                ParameterKind.ORDERED,
                (0, 25, 50, 75, 100),
                runtime_flag="--poll",
                lower_bound=0,
                upper_bound=100,
                quantum=5,
            )
        )
    if capabilities.supports("--poll-batch"):
        parameters.append(
            ParameterSpec(
                "poll_batch",
                ParameterKind.CATEGORICAL,
                (0, 1),
                runtime_flag="--poll-batch",
            )
        )
    numa_flag = _first_supported(capabilities, "--numa")
    # NUMA mode changes placement semantics and llama.cpp explicitly recommends
    # page-cache handling when switching it. Only expose it on genuinely
    # multi-node hosts; the audited P620 is single-node so it remains guarded.
    if numa_flag and _numa_node_count(host_snapshot) > 1:
        advertised = capabilities.enum_values.get(numa_flag, ())
        values = tuple(
            value
            for value in ("distribute", "isolate", "numactl")
            if not advertised or value in advertised
        )
        if values:
            parameters.append(
                ParameterSpec(
                    "numa",
                    ParameterKind.CATEGORICAL,
                    values,
                    runtime_flag=numa_flag,
                )
            )
    if capabilities.supports("--mmap") or capabilities.supports("--no-mmap"):
        parameters.append(ParameterSpec("mmap", ParameterKind.BOOLEAN, (True, False)))
    if capabilities.supports("--mlock"):
        parameters.append(ParameterSpec("mlock", ParameterKind.BOOLEAN, (False, True)))
    if capabilities.supports("--no-kv-offload"):
        parameters.append(ParameterSpec("kv_offload", ParameterKind.BOOLEAN, (True, False)))
    if capabilities.supports("--no-op-offload"):
        parameters.append(ParameterSpec("op_offload", ParameterKind.BOOLEAN, (True, False)))
    if baseline.get("hip_visible_devices") is not None:
        parameters.append(
            ParameterSpec(
                "gpu_max_hw_queues",
                ParameterKind.ORDERED,
                (1, 2, 4),
            )
        )

    # Native llama.cpp has changed speculative flag names more than once.
    # Activate only the exact spelling advertised by this build.
    spec_flag = _first_supported(capabilities, "--spec-type")
    mtp_advertised = False
    if spec_flag:
        advertised = capabilities.enum_values.get(spec_flag, ())
        values = ("draft-mtp",) if not advertised or "draft-mtp" in advertised else ()
        if values:
            mtp_advertised = True
            parameters.append(
                ParameterSpec(
                    "spec_type",
                    ParameterKind.CATEGORICAL,
                    values,
                    activation=lambda c: c.get("mtp_enabled", True),
                    runtime_flag=spec_flag,
                )
            )
    draft_count_flag = _first_supported(capabilities, "--spec-draft-n-max")
    if draft_count_flag:
        parameters.append(
            ParameterSpec(
                "mtp_draft_tokens",
                ParameterKind.ORDERED,
                (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag=draft_count_flag,
                lower_bound=1,
                upper_bound=64,
                quantum=1,
                scale="log2",
                default_value=capabilities.defaults.get(draft_count_flag, 16),
            )
        )
    if capabilities.supports("--spec-draft-n-min"):
        parameters.append(
            ParameterSpec(
                "mtp_min_tokens",
                ParameterKind.ORDERED,
                (0, 1, 2, 4, 8, 16, 32, 64),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag="--spec-draft-n-min",
                lower_bound=0,
                upper_bound=64,
                quantum=1,
                default_value=capabilities.defaults.get("--spec-draft-n-min", 0),
            )
        )
    if capabilities.supports("--spec-draft-p-split"):
        parameters.append(
            ParameterSpec(
                "mtp_p_split",
                ParameterKind.ORDERED,
                (0.0, 0.05, 0.1, 0.2, 0.35, 0.5),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag="--spec-draft-p-split",
                lower_bound=0.0,
                upper_bound=1.0,
                quantum=0.025,
                default_value=capabilities.defaults.get("--spec-draft-p-split", 0.10),
            )
        )
    if capabilities.supports("--spec-draft-p-min"):
        parameters.append(
            ParameterSpec(
                "mtp_p_min",
                ParameterKind.ORDERED,
                (0.0, 0.25, 0.5, 0.75, 1.0),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag="--spec-draft-p-min",
                lower_bound=0.0,
                upper_bound=1.0,
                quantum=0.025,
                default_value=capabilities.defaults.get("--spec-draft-p-min", 0.75),
            )
        )
    draft_device_flag = _first_supported(capabilities, "--spec-draft-device", "--device-draft")
    if (
        draft_device_flag
        and device_prefix
        and (not fixed_topology or config.gpu_topology.tune_mtp_draft_device)
    ):
        device_count = max(1, selected_gpu_count)
        parameters.append(
            ParameterSpec(
                "mtp_draft_device",
                ParameterKind.CATEGORICAL,
                tuple(f"{device_prefix}{index}" for index in range(device_count)),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag=draft_device_flag,
            )
        )
    draft_layers_flag = _first_supported(
        capabilities,
        "--spec-draft-ngl",
        "--n-gpu-layers-draft",
    )
    if draft_layers_flag:
        parameters.append(
            ParameterSpec(
                "mtp_draft_gpu_layers",
                ParameterKind.CATEGORICAL,
                ("all", 0, 16, 32, 64, 999),
                activation=lambda c: c.get("mtp_enabled", True),
                runtime_flag=draft_layers_flag,
            )
        )
    for name, flags in (
        (
            "mtp_draft_cache_type_k",
            ("--spec-draft-type-k", "--cache-type-k-draft"),
        ),
        (
            "mtp_draft_cache_type_v",
            ("--spec-draft-type-v", "--cache-type-v-draft"),
        ),
    ):
        draft_cache_flag = _first_supported(capabilities, *flags)
        if draft_cache_flag:
            parameters.append(
                ParameterSpec(
                    name,
                    ParameterKind.CATEGORICAL,
                    tuple(capabilities.enum_values.get(draft_cache_flag) or cache_values),
                    activation=lambda c: c.get("mtp_enabled", True),
                    runtime_flag=draft_cache_flag,
                    default_value=capabilities.defaults.get(draft_cache_flag, "f16"),
                )
            )
    # post23: capability-derived steady-state scheduler/runtime toggles.
    if capabilities.supports("--threads-http"):
        parameters.append(ParameterSpec(
            "threads_http", ParameterKind.ORDERED, thread_values,
            runtime_flag="--threads-http", lower_bound=1,
            upper_bound=max(1, logical), quantum=1,
            default_value=capabilities.defaults.get("--threads-http"),
        ))
    for name, flag, default in (
        ("cpu_strict", "--cpu-strict", 0),
        ("cpu_strict_batch", "--cpu-strict-batch", 0),
    ):
        if capabilities.supports(flag):
            parameters.append(
                ParameterSpec(
                    name,
                    ParameterKind.CATEGORICAL,
                    (0, 1),
                    runtime_flag=flag,
                    default_value=capabilities.defaults.get(flag, default),
                )
            )
    for name, flag, values in (
        ("prio", "--prio", (-1, 0, 1, 2)),
        ("prio_batch", "--prio-batch", (0, 1, 2)),
    ):
        if capabilities.supports(flag):
            parameters.append(ParameterSpec(name, ParameterKind.ORDERED, values, runtime_flag=flag,
                                            default_value=capabilities.defaults.get(flag, 0)))
    if capabilities.supports("--backend-sampling"):
        parameters.append(
            ParameterSpec(
                "backend_sampling",
                ParameterKind.BOOLEAN,
                (False, True),
                default_value=capabilities.defaults.get("--backend-sampling", False),
            )
        )
    if capabilities.supports("--repack", "--no-repack"):
        parameters.append(
            ParameterSpec("repack", ParameterKind.BOOLEAN, (True, False), default_value=True)
        )
    if capabilities.supports("--kv-unified", "--no-kv-unified"):
        parameters.append(ParameterSpec("kv_unified", ParameterKind.BOOLEAN, (True, False)))
    if capabilities.supports("--swa-full"):
        parameters.append(
            ParameterSpec(
                "swa_full", ParameterKind.BOOLEAN, (False, True), default_value=False
            )
        )

    mtp_active = lambda c: c.get("mtp_enabled", True)
    draft_thread_values = thread_values
    for name, flags in (
        ("mtp_draft_threads", ("--spec-draft-threads", "--threads-draft")),
        ("mtp_draft_threads_batch", ("--spec-draft-threads-batch", "--threads-batch-draft")),
    ):
        flag = _first_supported(capabilities, *flags)
        if flag:
            parameters.append(ParameterSpec(
                name, ParameterKind.ORDERED, draft_thread_values, activation=mtp_active,
                runtime_flag=flag, lower_bound=1, upper_bound=max(1, logical), quantum=1,
                default_value=capabilities.defaults.get(flag),
            ))
    for name, flags, default in (
        ("mtp_draft_cpu_strict", ("--spec-draft-cpu-strict", "--cpu-strict-draft"), 0),
        (
            "mtp_draft_cpu_strict_batch",
            ("--spec-draft-cpu-strict-batch", "--cpu-strict-batch-draft"),
            0,
        ),
        ("mtp_draft_poll", ("--spec-draft-poll", "--poll-draft"), 0),
        ("mtp_draft_poll_batch", ("--spec-draft-poll-batch", "--poll-batch-draft"), 0),
    ):
        flag = _first_supported(capabilities, *flags)
        if flag:
            parameters.append(
                ParameterSpec(
                    name,
                    ParameterKind.CATEGORICAL,
                    (0, 1),
                    activation=mtp_active,
                    runtime_flag=flag,
                    default_value=capabilities.defaults.get(flag, default),
                )
            )
    for name, flags in (
        ("mtp_draft_prio", ("--spec-draft-prio", "--prio-draft")),
        ("mtp_draft_prio_batch", ("--spec-draft-prio-batch", "--prio-batch-draft")),
    ):
        flag = _first_supported(capabilities, *flags)
        if flag:
            parameters.append(
                ParameterSpec(
                    name,
                    ParameterKind.ORDERED,
                    (0, 1, 2),
                    activation=mtp_active,
                    runtime_flag=flag,
                    default_value=capabilities.defaults.get(flag, 0),
                )
            )
    if capabilities.supports("--spec-draft-backend-sampling", "--no-spec-draft-backend-sampling"):
        parameters.append(
            ParameterSpec(
                "mtp_backend_sampling",
                ParameterKind.BOOLEAN,
                (True, False),
                activation=mtp_active,
                default_value=True,
            )
        )

    mtp_values: tuple[bool, ...]
    if config.mtp.policy == "disabled":
        mtp_values = (False,)
    elif config.mtp.policy == "required" or (
        config.mtp.policy == "required_if_supported" and mtp_advertised
    ):
        mtp_values = (True,)
    else:
        mtp_values = (True, False)
    parameters.append(
        ParameterSpec(
            "mtp_enabled",
            ParameterKind.BOOLEAN,
            mtp_values,
            runtime_flag=None,
        )
    )
    include = set(config.search.include_parameters)
    exclude = set(config.search.exclude_parameters)
    available_parameter_names = {spec.name for spec in parameters}
    missing_includes = sorted(include - available_parameter_names)
    if missing_includes:
        raise ConfigurationError(
            "search.include_parameters are unavailable in the exact runtime/search policy: "
            + ", ".join(missing_includes)
        )
    protected = {"gpu_subset"} if fixed_topology else set()
    if include:
        parameters = [
            spec for spec in parameters if spec.name in include or spec.name in protected
        ]
    if exclude:
        parameters = [
            spec for spec in parameters if spec.name not in exclude or spec.name in protected
        ]

    return SearchSpace(
        tuple(parameters),
        visibility_env=visibility_env,
        device_prefix=device_prefix,
        allowed_gpu_subsets=allowed_gpu_subsets,
        minimum_tensor_split_share=(
            config.gpu_topology.minimum_tensor_split_share if fixed_topology else 0.0
        ),
    )


def _ordered_anchors(start: int, end: int, *, include: int) -> tuple[int, ...]:
    values = {include}
    current = start
    while current <= end:
        values.add(current)
        current *= 2
    return tuple(sorted(values))


def _normalize_tensor_split(value: Any) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("tensor split must be a non-empty sequence")
    numbers = tuple(float(item) for item in value)
    if any(not math.isfinite(item) or item <= 0 for item in numbers):
        raise ValueError("tensor split weights must be finite and positive")
    total = sum(numbers)
    normalized = tuple(round(item / total, 8) for item in numbers)
    correction = round(1.0 - sum(normalized), 8)
    if correction:
        normalized = (*normalized[:-1], round(normalized[-1] + correction, 8))
    return normalized


def _selected_gpu_count(candidate: dict[str, Any]) -> int:
    subset = candidate.get("gpu_subset")
    if isinstance(subset, (list, tuple)) and subset:
        return len(subset)
    devices = candidate.get("llama_devices")
    return len(devices) if isinstance(devices, (list, tuple)) else 0


def _tensor_split_candidates(
    count: int,
    *,
    minimum_share: float = 0.0,
) -> tuple[tuple[float, ...], ...]:
    if count < 2:
        return ()
    raw: set[tuple[float, ...]] = {tuple([1.0] * count)}
    for index in range(count):
        for weight in (1.5, 2.0, 3.0):
            values = [1.0] * count
            values[index] = weight
            raw.add(tuple(values))
    if count >= 3:
        raw.add(tuple(2.0 if index % 2 == 0 else 1.0 for index in range(count)))
        raw.add(tuple(1.0 if index % 2 == 0 else 2.0 for index in range(count)))
    normalized = {_normalize_tensor_split(value) for value in raw}
    if minimum_share > 0:
        normalized = {value for value in normalized if min(value) >= minimum_share - 1e-9}
    return tuple(sorted(normalized))


def _normalize_gpu_identity(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    text = re.sub(r"^(?:gpu-|0x)", "", text)
    text = re.sub(r"[^0-9a-f]", "", text)
    return text or None


def _validate_fixed_gpu_physical_ids(
    host_snapshot: dict[str, Any] | None,
    fixed: tuple[int, ...],
    expected: tuple[str, ...],
) -> None:
    gpu = host_snapshot.get("gpu", {}) if isinstance(host_snapshot, dict) else {}
    runtime_order = gpu.get("runtime_order") if isinstance(gpu, dict) else None
    if not isinstance(runtime_order, list):
        raise ConfigurationError(
            "fixed gpu_topology.expected_physical_ids cannot be authenticated because "
            "the discovered runtime-to-physical GPU mapping is unavailable"
        )
    by_index = {
        int(item["runtime_index"]): item
        for item in runtime_order
        if isinstance(item, dict) and isinstance(item.get("runtime_index"), int)
    }
    for position, runtime_index in enumerate(fixed):
        item = by_index.get(runtime_index)
        actual = _normalize_gpu_identity(
            (item or {}).get("unique_id") or (item or {}).get("uuid")
        )
        wanted = _normalize_gpu_identity(expected[position])
        if not actual or not wanted or actual != wanted:
            raise ConfigurationError(
                "fixed GPU physical identity mismatch at HIP runtime index "
                f"{runtime_index}: expected {expected[position]!r}, discovered "
                f"{(item or {}).get('unique_id') or (item or {}).get('uuid')!r}"
            )


def _cpu_counts(host_snapshot: dict[str, Any] | None) -> tuple[int, int]:
    if not host_snapshot:
        return 1, 1
    cpu = host_snapshot.get("cpu", {})
    logical = int(cpu.get("logical_count") or 1)
    siblings = cpu.get("thread_siblings", {})
    if isinstance(siblings, dict) and siblings:
        physical = len({tuple(value) for value in siblings.values() if isinstance(value, list)})
    else:
        physical = max(1, logical // 2)
    return logical, max(1, physical)


def _numa_node_count(host_snapshot: dict[str, Any] | None) -> int:
    if not host_snapshot:
        return 1
    cpu = host_snapshot.get("cpu", {})
    topology = cpu.get("topology") if isinstance(cpu, dict) else None
    rows = topology.get("cpus") if isinstance(topology, dict) else None
    if not isinstance(rows, list):
        return 1
    nodes = {
        str(row.get("node"))
        for row in rows
        if isinstance(row, dict) and row.get("node") not in {None, "-"}
    }
    return max(1, len(nodes))


def _gpu_count(host_snapshot: dict[str, Any] | None) -> int:
    if not host_snapshot:
        return 0
    gpu = host_snapshot.get("gpu", {})
    devices = gpu.get("devices")
    if isinstance(devices, list) and devices:
        return len(devices)
    nvidia = gpu.get("nvidia_devices")
    return len(nvidia) if isinstance(nvidia, list) else 0


def _gpu_mapping(
    baseline: dict[str, Any], capabilities: RuntimeCapabilities
) -> tuple[str | None, str | None]:
    if baseline.get("hip_visible_devices") is not None:
        return "HIP_VISIBLE_DEVICES", "ROCm"
    names = re.findall(r"\b(ROCm|CUDA)(?=\d+\b)", capabilities.device_text)
    if not names:
        return None, None
    prefix = names[0]
    return (
        ("HIP_VISIBLE_DEVICES", prefix)
        if prefix == "ROCm"
        else (
            "CUDA_VISIBLE_DEVICES",
            prefix,
        )
    )


def _representative_subsets(count: int, baseline_visible: Any) -> tuple[tuple[int, ...], ...]:
    subsets: set[tuple[int, ...]] = {(index,) for index in range(count)}
    subsets.add(tuple(range(count)))
    subsets.add(tuple(reversed(range(count))))
    for index in range(max(0, count - 1)):
        subsets.add((index, index + 1))
        subsets.add((index + 1, index))
    if count >= 3:
        subsets.add(tuple(range(3)))
        subsets.add(tuple(range(count - 3, count)))
    if baseline_visible is not None:
        with suppress(ValueError):
            baseline = tuple(
                int(value.strip()) for value in str(baseline_visible).split(",") if value.strip()
            )
            subsets.add(baseline)
            subsets.add(tuple(reversed(baseline)))
    return tuple(
        sorted((subset for subset in subsets if subset), key=lambda value: (len(value), value))
    )


def _cpuset_candidates(host_snapshot: dict[str, Any] | None, baseline: Any) -> tuple[str, ...]:
    values: set[str] = {str(baseline)} if baseline else set()
    if not host_snapshot:
        return tuple(sorted(values))
    cpu = host_snapshot.get("cpu", {})
    logical = int(cpu.get("logical_count") or 0)
    if logical:
        values.add(f"0-{logical - 1}")
    siblings = cpu.get("thread_siblings", {})
    if isinstance(siblings, dict) and siblings:
        physical = sorted(
            {min(int(item) for item in group) for group in siblings.values() if group}
        )
        if physical:
            values.add(",".join(str(item) for item in physical))
    topology = cpu.get("topology")
    rows = topology.get("cpus") if isinstance(topology, dict) else None
    if isinstance(rows, list):
        by_node: dict[str, list[int]] = {}
        physical_by_node: dict[str, dict[tuple[str, str], int]] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            raw_cpu = row.get("cpu")
            if not isinstance(raw_cpu, (str, int)):
                continue
            try:
                cpu_id = int(raw_cpu)
            except ValueError:
                continue
            node = str(row.get("node", "unknown"))
            socket = str(row.get("socket", "unknown"))
            core = str(row.get("core", cpu_id))
            by_node.setdefault(node, []).append(cpu_id)
            physical_by_node.setdefault(node, {}).setdefault((socket, core), cpu_id)
        for node, cpus in by_node.items():
            if cpus:
                values.add(_compress_cpu_list(sorted(cpus)))
            physical = sorted(physical_by_node.get(node, {}).values())
            if physical:
                values.add(",".join(str(item) for item in physical))
    return tuple(sorted(values))


def _first_supported(capabilities: RuntimeCapabilities, *names: str) -> str | None:
    return next((name for name in names if capabilities.supports(name)), None)


def _compress_cpu_list(values: list[int]) -> str:
    if not values:
        return ""
    ranges: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)
