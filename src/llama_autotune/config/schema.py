from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import ConfigurationError
from ..types import Fidelity, Workload

if TYPE_CHECKING:
    from ..telemetry.sampler import ThermalThresholds


def _require_table(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigurationError(f"missing or invalid [{key}] table")
    return value


@dataclass(frozen=True)
class StudySettings:
    name: str
    mode: str = "standard"
    seed: int = 42
    wall_time_budget_hours: float = 24.0
    normalized_cost_budget: float = 500.0
    max_trials: int = 0
    artifact_root: str = "studies"


@dataclass(frozen=True)
class ChatTemplateSettings:
    mode: str = "inspect_and_preserve"
    external_container_path: str | None = None


@dataclass(frozen=True)
class ModelSettings:
    host_path: Path
    container_path: str
    alias: str
    tokenizer: str = "auto"
    chat_template: ChatTemplateSettings = field(default_factory=ChatTemplateSettings)


@dataclass(frozen=True)
class TokenizerSettings:
    source: str = "legacy"
    repository: str = ""
    revision: str = ""
    local_snapshot: str = ""
    path: str = ""
    cache_dir: str = ""
    offline_after_discovery: bool = True
    trust_remote_code: bool = False
    allow_library_version_change_with_identical_self_test: bool = False


@dataclass(frozen=True)
class CachedWorkloadSettings:
    evidence_policy: str = "protocol"
    # POST45: once an optional cached-prefix workload has produced this many
    # explicit full-reprocessing fallbacks in the same immutable benchmark
    # environment, remaining repetitions add no cache-specific evidence. A
    # value of 0 disables suppression.
    stop_after_explicit_fallback_repetitions: int = 2


@dataclass(frozen=True)
class LatencyObjectiveSettings:
    metric: str = "ttfr_ms"


@dataclass(frozen=True)
class ObjectiveSettings:
    latency: LatencyObjectiveSettings = field(default_factory=LatencyObjectiveSettings)


@dataclass(frozen=True)
class LlamaCppSettings:
    image: str
    server_binary: str


@dataclass(frozen=True)
class ImmutableSettings:
    ctx_size: int = 262144
    parallel: int = 1
    benchmark_concurrency: int = 1
    cache_ram_mib: int = 0
    ctx_checkpoints: int = 0
    slot_prompt_similarity: float = 0.0
    sleep_idle_seconds: int = -1
    fit: str = "off"


@dataclass(frozen=True)
class MountSettings:
    source: Path
    target: str
    read_only: bool = True


@dataclass(frozen=True)
class ContainerSettings:
    devices: tuple[str, ...]
    groups: tuple[str, ...]
    mounts: tuple[MountSettings, ...]
    memory_limit: str
    memory_swap_limit: str
    bind_host: str = "127.0.0.1"
    server_port: int = 8080
    port_start: int = 18000
    port_end: int = 18999
    restart_policy: str = "no"


@dataclass(frozen=True)
class BenchmarkSettings:
    executable: str = "llama-benchy"
    version_requirement: str = ""
    latency_mode: str = "generation"
    warmup_runs: int = 1
    runs_by_fidelity: tuple[int, ...] = (1, 2, 3, 7)
    coherence_test: bool = True
    save_timeseries: bool = True
    sampling_seed: int = 42
    run_content_probes: bool = True
    content_probe_generation_tokens: int = 64
    content_probe_max_prompt_tokens: int = 16384
    finalist_sustained_generation_tokens: int = 2048
    book_url: str = "https://www.gutenberg.org/files/1661/1661-0.txt"
    maximum_dataset_bytes: int = 64 * 1024 * 1024
    confidence_level: float = 0.95
    outlier_policy: str = "none"
    telemetry_sample_interval_seconds: float = 1.0
    minimum_comparable_workload_coverage: float = 0.80

    def repetitions_for(self, fidelity: Fidelity | int) -> int:
        index = int(fidelity)
        return self.runs_by_fidelity[min(index, len(self.runs_by_fidelity) - 1)]


@dataclass(frozen=True)
class SafetySettings:
    # ``max_gpu_temperature_c`` and ``cooldown_temperature_c`` are retained as
    # compatibility aliases for the edge sensor.  The effective policy is
    # sensor-specific; junction/hotspot and memory limits are never inferred
    # from the edge limit.
    max_gpu_temperature_c: float = 85.0
    cooldown_temperature_c: float = 72.0
    max_gpu_edge_temperature_c: float | None = None
    max_gpu_junction_temperature_c: float = 105.0
    max_gpu_memory_temperature_c: float = 95.0
    cooldown_gpu_edge_temperature_c: float | None = None
    cooldown_gpu_junction_temperature_c: float = 90.0
    cooldown_gpu_memory_temperature_c: float = 80.0
    min_free_vram_mib: int = 1024
    max_host_ram_gib: float = 115.0
    startup_timeout_seconds: int = 900
    request_timeout_seconds: int = 1800
    cleanup_timeout_seconds: int = 120
    max_repeated_driver_errors: int = 2
    gpu_release_tolerance_mib: int = 256
    near_full_safety_margin_tokens: int = 1024

    @property
    def effective_max_gpu_edge_temperature_c(self) -> float:
        return float(
            self.max_gpu_edge_temperature_c
            if self.max_gpu_edge_temperature_c is not None
            else self.max_gpu_temperature_c
        )

    @property
    def effective_cooldown_gpu_edge_temperature_c(self) -> float:
        return float(
            self.cooldown_gpu_edge_temperature_c
            if self.cooldown_gpu_edge_temperature_c is not None
            else self.cooldown_temperature_c
        )

    def maximum_thermal_thresholds(self) -> ThermalThresholds:
        """Return the sampler policy object without a module-level import cycle."""
        from ..telemetry.sampler import ThermalThresholds

        return ThermalThresholds(
            edge_c=self.effective_max_gpu_edge_temperature_c,
            junction_c=float(self.max_gpu_junction_temperature_c),
            memory_c=float(self.max_gpu_memory_temperature_c),
        )

    def cooldown_thermal_thresholds(self) -> ThermalThresholds:
        from ..telemetry.sampler import ThermalThresholds

        return ThermalThresholds(
            edge_c=self.effective_cooldown_gpu_edge_temperature_c,
            junction_c=float(self.cooldown_gpu_junction_temperature_c),
            memory_c=float(self.cooldown_gpu_memory_temperature_c),
        )


@dataclass(frozen=True)
class NearFullContextSettings:
    target_utilization: float = 0.98
    safety_margin_tokens: int = 512
    absolute_tolerance_tokens: int = 256
    relative_tolerance: float = 0.001
    required_special_tokens: int = 0
    reject_context_shift: bool = True


@dataclass(frozen=True)
class LongContextSentinelSettings:
    enabled: bool = True
    prompt_tokens: int = 65536
    generation_tokens: int = 256
    run_for_baseline: bool = True
    run_for_first_candidate_in_branch: bool = True
    run_for_first_candidate_min_fidelity: int = 2
    run_every_n_completed_trials: int = 10
    run_for_new_incumbent: bool = True
    run_for_incumbent_child: bool = False
    run_before_promotion_to_fidelity: int = 3
    memory_boundary_headroom_mib: int = 2048
    allow_objective_evidence_dominance: bool = True
    evidence_max_age_hours: float = 168.0


@dataclass(frozen=True)
class EarlyStoppingSettings:
    enabled: bool = True
    minimum_trials: int = 0
    patience_trials: int = 0
    minimum_relative_improvement: float = 0.0


@dataclass(frozen=True)
class PhaseBudgetSettings:
    enabled: bool = True
    max_trials: int = 0
    max_candidates: int = 0
    max_active_hours: float = 0.0
    max_wall_clock_hours: float = 0.0
    normalized_cost_budget: float = 0.0
    early_stopping: EarlyStoppingSettings = field(default_factory=EarlyStoppingSettings)


@dataclass(frozen=True)
class StressSettings:
    enabled: bool = False
    max_candidates: int = 3
    max_active_hours: float = 8.0
    minimum_duration_minutes: float = 30.0
    minimum_completed_cycles: int = 5
    restart_cycles: int = 3
    short_generation_tokens_per_cycle: int = 4096
    near_full_cycles: int = 2
    near_full_generation_tokens: int = 1024
    cooldown_between_cycles_seconds: int = 10
    maximum_request_failures: int = 0
    maximum_server_restarts: int = 0
    maximum_vram_growth_mib_per_hour: float = 128.0
    maximum_ram_growth_mib_per_hour: float = 256.0
    # Retained as the legacy edge-temperature alias.
    maximum_gpu_temperature_c: float = 85.0
    maximum_gpu_edge_temperature_c: float | None = None
    maximum_gpu_junction_temperature_c: float = 105.0
    maximum_gpu_memory_temperature_c: float = 95.0
    minimum_clock_stability_ratio: float = 0.90

    @property
    def effective_maximum_gpu_edge_temperature_c(self) -> float:
        return float(
            self.maximum_gpu_edge_temperature_c
            if self.maximum_gpu_edge_temperature_c is not None
            else self.maximum_gpu_temperature_c
        )

    def maximum_thermal_thresholds(self) -> ThermalThresholds:
        from ..telemetry.sampler import ThermalThresholds

        return ThermalThresholds(
            edge_c=self.effective_maximum_gpu_edge_temperature_c,
            junction_c=float(self.maximum_gpu_junction_temperature_c),
            memory_c=float(self.maximum_gpu_memory_temperature_c),
        )


@dataclass(frozen=True)
class GpuOccupancySettings:
    policy: str = "fail"
    poll_interval_seconds: int = 30
    maximum_wait_minutes: int = 60
    maximum_external_vram_mib: int = 256


@dataclass(frozen=True)
class GpuTopologySettings:
    """Policy for which physical HIP-visible GPUs a study is allowed to use.

    ``search`` preserves the historical behavior and lets the optimizer explore
    representative GPU subsets. ``fixed`` makes ``devices`` a hard membership
    constraint.  Reordering can still be enabled explicitly without allowing the
    optimizer to add or remove GPUs.
    """

    policy: str = "search"
    devices: tuple[int, ...] = ()
    expected_physical_ids: tuple[str, ...] = ()
    allow_reordering: bool = True
    split_modes: tuple[str, ...] = ()
    tune_tensor_split: bool = True
    minimum_tensor_split_share: float = 0.25
    tune_main_gpu: bool = True
    tune_mtp_draft_device: bool = True


@dataclass(frozen=True)
class SearchSettings:
    """Optional proposal-space filters; measurements and runtime semantics are unchanged."""

    include_parameters: tuple[str, ...] = ()
    exclude_parameters: tuple[str, ...] = ()


@dataclass(frozen=True)
class OptimizerSettings:
    method: str = "racing"
    # POST45: a candidate that has already earned near-full qualification must
    # compete with the active frontier immediately instead of waiting for the
    # ordinary breadth queue to drain.
    prioritize_near_full_finalists: bool = True
    anchor_every_trials: int = 15
    practical_improvement_percent: float = 1.0
    minimum_repetitions_for_prune: int = 2
    ordered_confirmation_runs: int = 2
    max_no_improvement_trials: int = 40
    preserve_diverse_finalists: bool = True
    max_anchor_drift_percent: float = 3.0


@dataclass(frozen=True)
class ProductionSettings:
    bind_host: str = "127.0.0.1"
    host_port: int = 18087
    restart_policy: str = "unless-stopped"


@dataclass(frozen=True)
class MtpSettings:
    policy: str = "required"
    allow_disabled_diagnostic_control: bool = True


@dataclass(frozen=True)
class WarmStartSettings:
    enabled: bool = False
    study_dirs: tuple[Path, ...] = ()
    max_candidates: int = 8


@dataclass(frozen=True)
class StudyConfig:
    study: StudySettings
    model: ModelSettings
    llama_cpp: LlamaCppSettings
    immutable: ImmutableSettings
    container: ContainerSettings
    baseline: dict[str, Any]
    workloads: tuple[Workload, ...]
    benchmark: BenchmarkSettings
    safety: SafetySettings
    gpu_occupancy: GpuOccupancySettings
    gpu_topology: GpuTopologySettings
    search: SearchSettings
    optimizer: OptimizerSettings
    production: ProductionSettings
    mtp: MtpSettings
    warm_start: WarmStartSettings
    tokenizer: TokenizerSettings = field(default_factory=TokenizerSettings)
    near_full_context: NearFullContextSettings = field(default_factory=NearFullContextSettings)
    long_context_sentinel: LongContextSentinelSettings = field(
        default_factory=LongContextSentinelSettings
    )
    phases: dict[str, PhaseBudgetSettings] = field(default_factory=dict)
    stress: StressSettings = field(default_factory=StressSettings)
    cached_workloads: CachedWorkloadSettings = field(default_factory=CachedWorkloadSettings)
    objectives: ObjectiveSettings = field(default_factory=ObjectiveSettings)
    source_path: Path | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any], *, source_path: Path | None = None) -> StudyConfig:
        study_raw = _require_table(data, "study")
        model_raw = _require_table(data, "model")
        llama_raw = _require_table(data, "llama_cpp")
        immutable_raw = _require_table(data, "immutable")
        container_raw = _require_table(data, "container")
        baseline = dict(_require_table(data, "baseline"))

        template_raw = model_raw.get("chat_template", {})
        if not isinstance(template_raw, dict):
            raise ConfigurationError("[model.chat_template] must be a table")
        mounts_raw = container_raw.get("mounts", [])
        if not isinstance(mounts_raw, list):
            raise ConfigurationError("container.mounts must be an array of tables")
        workloads_raw = data.get("workloads")
        if not isinstance(workloads_raw, list) or not workloads_raw:
            raise ConfigurationError("[[workloads]] must contain at least one workload")

        features = data.get("features", {})
        if not isinstance(features, dict):
            raise ConfigurationError("[features] must be a table")
        mtp_raw = features.get("mtp", {})
        if not isinstance(mtp_raw, dict):
            raise ConfigurationError("[features.mtp] must be a table")
        warm_start_raw = data.get("warm_start", {})
        if not isinstance(warm_start_raw, dict):
            raise ConfigurationError("[warm_start] must be a table")
        tokenizer_raw = data.get("tokenizer", {})
        if not isinstance(tokenizer_raw, dict):
            raise ConfigurationError("[tokenizer] must be a table")
        phases_raw = data.get("phases", {})
        if not isinstance(phases_raw, dict):
            raise ConfigurationError("[phases] must be a table")
        stress_raw = dict(phases_raw.get("stress", {}))
        stress_keys = set(StressSettings.__dataclass_fields__)
        stress_values = {key: value for key, value in stress_raw.items() if key in stress_keys}
        objectives_raw = data.get("objectives", {})
        if not isinstance(objectives_raw, dict):
            raise ConfigurationError("[objectives] must be a table")
        latency_objective_raw = objectives_raw.get("latency", {})
        if not isinstance(latency_objective_raw, dict):
            raise ConfigurationError("[objectives.latency] must be a table")
        cached_workloads_raw = data.get("cached_workloads", {})
        if not isinstance(cached_workloads_raw, dict):
            raise ConfigurationError("[cached_workloads] must be a table")
        gpu_topology_raw = data.get("gpu_topology", {})
        if not isinstance(gpu_topology_raw, dict):
            raise ConfigurationError("[gpu_topology] must be a table")
        search_raw = data.get("search", {})
        if not isinstance(search_raw, dict):
            raise ConfigurationError("[search] must be a table")

        config = cls(
            study=StudySettings(**study_raw),
            model=ModelSettings(
                host_path=Path(str(model_raw["host_path"])),
                container_path=str(model_raw["container_path"]),
                alias=str(model_raw["alias"]),
                tokenizer=str(model_raw.get("tokenizer", "auto")),
                chat_template=ChatTemplateSettings(**template_raw),
            ),
            llama_cpp=LlamaCppSettings(**llama_raw),
            immutable=ImmutableSettings(**immutable_raw),
            container=ContainerSettings(
                devices=tuple(str(item) for item in container_raw.get("devices", [])),
                groups=tuple(str(item) for item in container_raw.get("groups", [])),
                mounts=tuple(
                    MountSettings(
                        source=Path(str(item["source"])),
                        target=str(item["target"]),
                        read_only=bool(item.get("read_only", True)),
                    )
                    for item in mounts_raw
                ),
                memory_limit=str(container_raw["memory_limit"]),
                memory_swap_limit=str(container_raw["memory_swap_limit"]),
                bind_host=str(container_raw.get("bind_host", "127.0.0.1")),
                server_port=int(container_raw.get("server_port", 8080)),
                port_start=int(container_raw.get("port_start", 18000)),
                port_end=int(container_raw.get("port_end", 18999)),
                restart_policy=str(container_raw.get("restart_policy", "no")),
            ),
            baseline=baseline,
            workloads=tuple(_parse_workload(item) for item in workloads_raw),
            benchmark=_parse_benchmark(dict(data.get("benchmark", {}))),
            safety=SafetySettings(**dict(data.get("safety", {}))),
            gpu_occupancy=GpuOccupancySettings(**dict(data.get("gpu_occupancy", {}))),
            gpu_topology=GpuTopologySettings(
                policy=str(gpu_topology_raw.get("policy", "search")),
                devices=tuple(int(item) for item in gpu_topology_raw.get("devices", [])),
                expected_physical_ids=tuple(
                    str(item) for item in gpu_topology_raw.get("expected_physical_ids", [])
                ),
                allow_reordering=bool(gpu_topology_raw.get("allow_reordering", True)),
                split_modes=tuple(str(item) for item in gpu_topology_raw.get("split_modes", [])),
                tune_tensor_split=bool(gpu_topology_raw.get("tune_tensor_split", True)),
                minimum_tensor_split_share=float(
                    gpu_topology_raw.get("minimum_tensor_split_share", 0.25)
                ),
                tune_main_gpu=bool(gpu_topology_raw.get("tune_main_gpu", True)),
                tune_mtp_draft_device=bool(
                    gpu_topology_raw.get("tune_mtp_draft_device", True)
                ),
            ),
            search=SearchSettings(
                include_parameters=tuple(
                    str(item) for item in search_raw.get("include_parameters", [])
                ),
                exclude_parameters=tuple(
                    str(item) for item in search_raw.get("exclude_parameters", [])
                ),
            ),
            optimizer=OptimizerSettings(**dict(data.get("optimizer", {}))),
            production=ProductionSettings(**dict(data.get("production", {}))),
            mtp=MtpSettings(**mtp_raw),
            warm_start=WarmStartSettings(
                enabled=bool(warm_start_raw.get("enabled", False)),
                study_dirs=tuple(Path(str(item)) for item in warm_start_raw.get("study_dirs", [])),
                max_candidates=int(warm_start_raw.get("max_candidates", 8)),
            ),
            tokenizer=_parse_tokenizer(tokenizer_raw, str(model_raw.get("tokenizer", "auto"))),
            near_full_context=NearFullContextSettings(**dict(data.get("near_full_context", {}))),
            long_context_sentinel=LongContextSentinelSettings(
                **dict(data.get("long_context_sentinel", {}))
            ),
            phases=_parse_phases(phases_raw),
            stress=StressSettings(**stress_values),
            cached_workloads=CachedWorkloadSettings(**cached_workloads_raw),
            objectives=ObjectiveSettings(latency=LatencyObjectiveSettings(**latency_objective_raw)),
            source_path=source_path,
        )
        config.validate()
        return config

    def validate(self) -> None:
        from ..benchmark.workloads import CONTENT_PROFILES

        errors: list[str] = []
        if not self.study.name or len(self.study.name) > 80:
            errors.append("study.name must contain 1–80 characters")
        if self.study.mode not in {"quick", "standard", "deep", "exhaustive"}:
            errors.append("study.mode must be quick, standard, deep, or exhaustive")
        if not _finite_positive(self.study.wall_time_budget_hours):
            errors.append("study.wall_time_budget_hours must be positive")
        if not _finite_positive(self.study.normalized_cost_budget):
            errors.append("study.normalized_cost_budget must be positive")
        if self.study.max_trials < 0:
            errors.append("study.max_trials cannot be negative")
        if self.immutable.ctx_size != 262144:
            errors.append("initial target requires immutable.ctx_size = 262144")
        if self.immutable.parallel != 1:
            errors.append("immutable.parallel must equal 1")
        if self.immutable.benchmark_concurrency != 1:
            errors.append("immutable.benchmark_concurrency must equal 1")
        if self.immutable.cache_ram_mib < 0:
            errors.append("immutable.cache_ram_mib cannot be negative")
        if self.immutable.ctx_checkpoints < 0:
            errors.append("immutable.ctx_checkpoints cannot be negative")
        if not 0.0 <= self.immutable.slot_prompt_similarity <= 1.0:
            errors.append("immutable.slot_prompt_similarity must be in [0, 1]")
        if self.immutable.sleep_idle_seconds < -1:
            errors.append("immutable.sleep_idle_seconds must be at least -1")
        if self.immutable.fit not in {"on", "off"}:
            errors.append("immutable.fit must be on or off")
        if self.container.bind_host != "127.0.0.1":
            errors.append("trial endpoints must bind to 127.0.0.1")
        if self.container.restart_policy != "no":
            errors.append('trial container restart_policy must be "no"')
        if not 1 <= self.container.server_port <= 65535:
            errors.append("container.server_port is invalid")
        if not 1 <= self.container.port_start <= self.container.port_end <= 65535:
            errors.append("container port range is invalid")
        if any(not mount.read_only for mount in self.container.mounts):
            errors.append("all trial model mounts must be read-only")
        if not self.model.host_path.is_absolute():
            errors.append("model.host_path must be absolute")
        if not self.model.container_path.startswith("/"):
            errors.append("model.container_path must be absolute")
        if not self.llama_cpp.server_binary.startswith("/"):
            errors.append("llama_cpp.server_binary must be an absolute container path")
        for mount in self.container.mounts:
            if not mount.source.is_absolute() or not mount.target.startswith("/"):
                errors.append("container mount source and target must be absolute")
            if mount.source == Path("/"):
                errors.append("refusing to mount the host filesystem root into a trial")
        if not _model_mount_matches(self.model, self.container.mounts):
            errors.append(
                "model.host_path must map exactly to model.container_path through "
                "a configured read-only mount"
            )
        if any(not device.startswith("/") for device in self.container.devices):
            errors.append("container device paths must be absolute")
        if not self.model.alias.strip():
            errors.append("model.alias must be non-empty")
        if self.model.chat_template.mode not in {
            "embedded",
            "external",
            "inspect_and_preserve",
        }:
            errors.append("model.chat_template.mode is invalid")
        if (
            self.model.chat_template.mode == "external"
            and not self.model.chat_template.external_container_path
        ):
            errors.append("external chat-template mode requires external_container_path")
        if self.mtp.policy not in {"required", "required_if_supported", "optional", "disabled"}:
            errors.append("features.mtp.policy is invalid")
        baseline_devices = self.baseline.get("llama_devices", [])
        if not isinstance(baseline_devices, (list, tuple)) or any(
            not isinstance(device, str) or not device.strip() for device in baseline_devices
        ):
            errors.append("baseline.llama_devices must be a sequence of non-empty device names")
        baseline_split_mode = self.baseline.get("split_mode", "layer")
        if baseline_split_mode not in {"none", "layer", "row", "tensor"}:
            errors.append("baseline.split_mode is invalid")
        baseline_tensor_split = self.baseline.get("tensor_split")
        if baseline_tensor_split is not None:
            if not isinstance(baseline_tensor_split, (list, tuple)) or not baseline_tensor_split:
                errors.append("baseline.tensor_split must be a non-empty sequence")
            else:
                try:
                    split_values = tuple(float(value) for value in baseline_tensor_split)
                except (TypeError, ValueError, OverflowError):
                    split_values = ()
                if not split_values or any(
                    not math.isfinite(value) or value <= 0 for value in split_values
                ):
                    errors.append("baseline.tensor_split values must be finite and positive")
                if isinstance(baseline_devices, (list, tuple)) and len(
                    baseline_tensor_split
                ) != len(baseline_devices):
                    errors.append("baseline.tensor_split length must match baseline.llama_devices")
            if baseline_split_mode == "none":
                errors.append("baseline.tensor_split is inactive when split_mode is none")
        if self.gpu_occupancy.policy not in {
            "fail",
            "wait",
            "exclude-busy-gpus",
            "allow-with-warning",
        }:
            errors.append("gpu_occupancy.policy is invalid")
        if self.gpu_occupancy.poll_interval_seconds < 1:
            errors.append("gpu_occupancy.poll_interval_seconds must be positive")
        if self.gpu_occupancy.maximum_wait_minutes < 0:
            errors.append("gpu_occupancy.maximum_wait_minutes cannot be negative")
        if self.gpu_occupancy.maximum_external_vram_mib < 0:
            errors.append("gpu_occupancy.maximum_external_vram_mib cannot be negative")
        if self.gpu_topology.policy not in {"search", "fixed"}:
            errors.append("gpu_topology.policy must be search or fixed")
        fixed_devices = self.gpu_topology.devices
        if self.gpu_topology.policy == "fixed":
            if not fixed_devices:
                errors.append("gpu_topology.devices is required when policy=fixed")
            if any(index < 0 for index in fixed_devices):
                errors.append("gpu_topology.devices cannot contain negative indices")
            if len(set(fixed_devices)) != len(fixed_devices):
                errors.append("gpu_topology.devices cannot contain duplicates")
            expected_ids = self.gpu_topology.expected_physical_ids
            if expected_ids and len(expected_ids) != len(fixed_devices):
                errors.append(
                    "gpu_topology.expected_physical_ids length must match gpu_topology.devices"
                )
            if any(not value.strip() for value in expected_ids):
                errors.append("gpu_topology.expected_physical_ids cannot contain empty values")
            baseline_visible = _parse_visible_device_indices(
                self.baseline.get("hip_visible_devices")
            )
            if fixed_devices and baseline_visible and tuple(fixed_devices) != baseline_visible:
                errors.append(
                    "fixed gpu_topology.devices must match baseline.hip_visible_devices order"
                )
            if isinstance(baseline_devices, (list, tuple)) and fixed_devices and (
                len(baseline_devices) != len(fixed_devices)
            ):
                errors.append(
                    "baseline.llama_devices length must match fixed gpu_topology.devices"
                )
            if self.gpu_occupancy.policy == "exclude-busy-gpus":
                errors.append(
                    "gpu_occupancy.policy=exclude-busy-gpus is incompatible with a fixed "
                    "GPU topology; use wait, fail, or allow-with-warning"
                )
        if self.gpu_topology.policy != "fixed" and self.gpu_topology.expected_physical_ids:
            errors.append("gpu_topology.expected_physical_ids requires policy=fixed")
        if len(fixed_devices) < 2 and self.gpu_topology.split_modes and (
            "tensor" in self.gpu_topology.split_modes
        ):
            errors.append("gpu_topology.split_modes cannot include tensor with fewer than 2 GPUs")
        valid_split_modes = {"none", "layer", "row", "tensor"}
        if any(mode not in valid_split_modes for mode in self.gpu_topology.split_modes):
            errors.append("gpu_topology.split_modes contains an invalid split mode")
        if (
            self.gpu_topology.policy == "fixed"
            and len(fixed_devices) > 1
            and "none" in self.gpu_topology.split_modes
        ):
            errors.append(
                "gpu_topology.split_modes cannot include none for a fixed multi-GPU topology"
            )
        if not _finite_between(
            self.gpu_topology.minimum_tensor_split_share, 0.0, 0.5
        ):
            errors.append(
                "gpu_topology.minimum_tensor_split_share must be finite and in (0, 0.5]"
            )
        include = self.search.include_parameters
        exclude = self.search.exclude_parameters
        if len(set(include)) != len(include) or len(set(exclude)) != len(exclude):
            errors.append("search include/exclude parameter lists cannot contain duplicates")
        overlap = sorted(set(include) & set(exclude))
        if overlap:
            errors.append(
                "search.include_parameters and search.exclude_parameters overlap: "
                + ", ".join(overlap)
            )
        if any(not name.strip() for name in (*include, *exclude)):
            errors.append("search parameter names must be non-empty")
        if not _finite_positive(self.safety.max_gpu_temperature_c):
            errors.append("safety.max_gpu_temperature_c must be finite and positive")
        if not _finite_positive(self.safety.cooldown_temperature_c):
            errors.append("safety.cooldown_temperature_c must be finite and positive")
        if (
            _finite_positive(self.safety.max_gpu_temperature_c)
            and _finite_positive(self.safety.cooldown_temperature_c)
            and self.safety.cooldown_temperature_c > self.safety.max_gpu_temperature_c
        ):
            errors.append("safety.cooldown_temperature_c cannot exceed the maximum temperature")
        thermal_pairs = (
            (
                "edge",
                self.safety.effective_max_gpu_edge_temperature_c,
                self.safety.effective_cooldown_gpu_edge_temperature_c,
            ),
            (
                "junction",
                self.safety.max_gpu_junction_temperature_c,
                self.safety.cooldown_gpu_junction_temperature_c,
            ),
            (
                "memory",
                self.safety.max_gpu_memory_temperature_c,
                self.safety.cooldown_gpu_memory_temperature_c,
            ),
        )
        for sensor, maximum, cooldown in thermal_pairs:
            if not _finite_positive(maximum):
                errors.append(f"safety maximum GPU {sensor} temperature must be positive")
            if not _finite_positive(cooldown):
                errors.append(f"safety cooldown GPU {sensor} temperature must be positive")
            if _finite_positive(maximum) and _finite_positive(cooldown) and cooldown > maximum:
                errors.append(
                    f"safety cooldown GPU {sensor} temperature cannot exceed its maximum"
                )
        if not _finite_positive(self.safety.max_host_ram_gib):
            errors.append("safety.max_host_ram_gib must be finite and positive")
        if self.safety.min_free_vram_mib < 0 or self.safety.gpu_release_tolerance_mib < 0:
            errors.append("safety VRAM thresholds cannot be negative")
        if (
            min(
                self.safety.startup_timeout_seconds,
                self.safety.request_timeout_seconds,
                self.safety.cleanup_timeout_seconds,
                self.safety.max_repeated_driver_errors,
            )
            < 1
        ):
            errors.append("safety timeouts and repeated-driver-error limit must be positive")
        if self.warm_start.max_candidates < 1:
            errors.append("warm_start.max_candidates must be positive")
        if self.optimizer.method not in {"racing", "adaptive"}:
            errors.append(
                "optimizer.method must be 'racing' (default breadth/racing policy) or "
                "'adaptive' (POST46 coarse-to-fine search policy); Optuna is an "
                "experimental ask/tell adapter and is not an authoritative lifecycle backend"
            )
        if not 1 <= self.production.host_port <= 65535:
            errors.append("production.host_port is invalid")
        if self.production.restart_policy not in {"no", "unless-stopped", "always"}:
            errors.append("production.restart_policy is invalid")
        if not 4 <= len(self.benchmark.runs_by_fidelity) <= 6:
            errors.append("benchmark.runs_by_fidelity must have four to six entries")
        if any(value < 1 for value in self.benchmark.runs_by_fidelity):
            errors.append("every runs_by_fidelity value must be at least 1")
        if any(
            right < left
            for left, right in zip(
                self.benchmark.runs_by_fidelity,
                self.benchmark.runs_by_fidelity[1:],
                strict=False,
            )
        ):
            errors.append("runs_by_fidelity must contain cumulative nondecreasing targets")
        if self.benchmark.content_probe_generation_tokens < 1:
            errors.append("benchmark.content_probe_generation_tokens must be positive")
        if self.benchmark.warmup_runs < 0:
            errors.append("benchmark.warmup_runs cannot be negative")
        if self.benchmark.content_probe_max_prompt_tokens < 1:
            errors.append("benchmark.content_probe_max_prompt_tokens must be positive")
        if self.benchmark.finalist_sustained_generation_tokens < 128:
            errors.append("benchmark.finalist_sustained_generation_tokens must be at least 128")
        if self.benchmark.maximum_dataset_bytes < 1024:
            errors.append("benchmark.maximum_dataset_bytes is unreasonably small")
        if not _finite_number(self.benchmark.telemetry_sample_interval_seconds) or (
            self.benchmark.telemetry_sample_interval_seconds < 0.1
        ):
            errors.append("benchmark.telemetry_sample_interval_seconds must be at least 0.1")
        if not _finite_between(self.benchmark.confidence_level, 0.0, 1.0, upper_open=True):
            errors.append("benchmark.confidence_level must be finite and in (0, 1)")
        if not _finite_number(self.benchmark.minimum_comparable_workload_coverage) or not (
            0.0 <= self.benchmark.minimum_comparable_workload_coverage <= 1.0
        ):
            errors.append(
                "benchmark.minimum_comparable_workload_coverage must be in [0, 1]"
            )
        if self.benchmark.outlier_policy not in {"none", "mad"}:
            errors.append("benchmark.outlier_policy must be none or mad")
        if self.cached_workloads.evidence_policy not in {
            "protocol",
            "server_metrics",
            "server_logs",
            "strict_direct",
        }:
            errors.append(
                "cached_workloads.evidence_policy must be protocol, server_metrics, "
                "server_logs, or strict_direct"
            )
        if (
            isinstance(self.cached_workloads.stop_after_explicit_fallback_repetitions, bool)
            or self.cached_workloads.stop_after_explicit_fallback_repetitions < 0
            or self.cached_workloads.stop_after_explicit_fallback_repetitions > 100
        ):
            errors.append(
                "cached_workloads.stop_after_explicit_fallback_repetitions must be an "
                "integer in [0, 100]"
            )
        if not isinstance(self.optimizer.prioritize_near_full_finalists, bool):
            errors.append("optimizer.prioritize_near_full_finalists must be a boolean")
        if self.objectives.latency.metric not in {"ttfr_ms", "e2e_ttft_ms"}:
            errors.append("objectives.latency.metric must be ttfr_ms or e2e_ttft_ms")
        if not any(
            workload.qualification_gate
            and workload.is_near_full
            and workload.min_fidelity >= Fidelity.NEAR_FULL
            for workload in self.workloads
        ):
            errors.append(
                "at least one near-full-context qualification gate at fidelity 4 "
                "or later is required"
            )
        if not any(
            workload.min_fidelity == Fidelity.SMOKE
            and 1 <= workload.effective_new_prompt_tokens <= 16384
            for workload in self.workloads
        ):
            errors.append("fidelity 0 must contain a short screening workload (<= 16384 tokens)")
        if not any(
            workload.min_fidelity >= Fidelity.EXTENDED
            and workload.prompt_tokens >= 32768
            and not workload.is_near_full
            for workload in self.workloads
        ):
            errors.append(
                "a later long-context sentinel or qualification workload "
                "(>= 32768 tokens) is required"
            )
        names = [workload.name for workload in self.workloads]
        if any(not name.strip() for name in names):
            errors.append("workload names must be non-empty")
        if len(names) != len(set(names)):
            errors.append("workload names must be unique")
        weight_sum = sum(workload.weight for workload in self.workloads)
        if not math.isfinite(weight_sum) or abs(weight_sum - 1.0) > 1e-6:
            errors.append(f"workload weights must sum to 1.0, got {weight_sum:.6f}")
        for workload in self.workloads:
            if not math.isfinite(workload.weight) or workload.weight < 0:
                errors.append(f"workload {workload.name!r} has an invalid weight")
            if workload.prompt_tokens < 0 or workload.generation_tokens < 1:
                errors.append(f"workload {workload.name!r} has invalid token counts")
            if workload.content_profile not in CONTENT_PROFILES:
                errors.append(
                    f"workload {workload.name!r} has unknown content profile "
                    f"{workload.content_profile!r}"
                )
            if workload.target_utilization is not None and not _finite_between(
                workload.target_utilization,
                0.0,
                1.0,
            ):
                errors.append(f"workload {workload.name!r} target_utilization must be in (0, 1]")
            if workload.new_prompt_tokens is not None and workload.new_prompt_tokens < 1:
                errors.append(f"workload {workload.name!r} new_prompt_tokens must be positive")
            if workload.qualification_gate and workload.min_fidelity < Fidelity.NEAR_FULL:
                errors.append(f"qualification gate {workload.name!r} must be fidelity 4 or later")
            if workload.cache_reuse_expected and workload.cached_prefix_tokens <= 0:
                errors.append(
                    f"cached workload {workload.name!r} requires cached_prefix_tokens > 0"
                )
            if workload.name == "long-sentinel" and 0 < workload.prompt_tokens < 32768:
                errors.append("configured long-context sentinel must use at least 32768 tokens")
        if not 0 < self.near_full_context.target_utilization <= 1:
            errors.append("near_full_context.target_utilization must be in (0, 1]")
        if self.near_full_context.absolute_tolerance_tokens < 0:
            errors.append("near_full_context.absolute_tolerance_tokens cannot be negative")
        if not 0 <= self.near_full_context.relative_tolerance < 1:
            errors.append("near_full_context.relative_tolerance must be in [0, 1)")
        if self.long_context_sentinel.enabled:
            if self.long_context_sentinel.prompt_tokens < 32768:
                errors.append("long_context_sentinel.prompt_tokens must be at least 32768")
            if self.long_context_sentinel.run_every_n_completed_trials < 0:
                errors.append(
                    "long_context_sentinel.run_every_n_completed_trials cannot be negative"
                )
            if not 0 <= self.long_context_sentinel.run_for_first_candidate_min_fidelity <= 5:
                errors.append(
                    "long_context_sentinel.run_for_first_candidate_min_fidelity "
                    "must be between 0 and 5"
                )
            if not _finite_positive(self.long_context_sentinel.evidence_max_age_hours):
                errors.append(
                    "long_context_sentinel.evidence_max_age_hours must be positive"
                )
        if self.optimizer.anchor_every_trials < 1:
            errors.append("optimizer.anchor_every_trials must be positive")
        if self.optimizer.minimum_repetitions_for_prune < 1:
            errors.append("optimizer.minimum_repetitions_for_prune must be positive")
        if self.optimizer.ordered_confirmation_runs < 1:
            errors.append("optimizer.ordered_confirmation_runs must be positive")
        if not _finite_nonnegative(self.optimizer.practical_improvement_percent):
            errors.append("optimizer.practical_improvement_percent must be finite and nonnegative")
        if not _finite_nonnegative(self.optimizer.max_anchor_drift_percent):
            errors.append("optimizer.max_anchor_drift_percent must be finite and nonnegative")
        for name, phase in self.phases.items():
            if name not in {"smoke", "quick", "standard", "deep", "confirmation", "stress"}:
                errors.append(f"unknown phase budget {name!r}")
            if phase.max_trials < 0 or phase.max_candidates < 0:
                errors.append(f"phases.{name} count budgets cannot be negative")
            if not _finite_nonnegative(phase.max_active_hours) or not _finite_nonnegative(
                phase.max_wall_clock_hours
            ):
                errors.append(f"phases.{name} time budgets cannot be negative")
            if not _finite_nonnegative(phase.normalized_cost_budget):
                errors.append(f"phases.{name}.normalized_cost_budget cannot be negative")
            early = phase.early_stopping
            if early.minimum_trials < 0 or early.patience_trials < 0:
                errors.append(f"phases.{name}.early_stopping counts cannot be negative")
            if not _finite_nonnegative(early.minimum_relative_improvement):
                errors.append(
                    f"phases.{name}.early_stopping improvement must be finite and nonnegative"
                )
        if self.stress.max_candidates < 1:
            errors.append("phases.stress.max_candidates must be positive")
        if not _finite_nonnegative(self.stress.max_active_hours) or not _finite_positive(
            self.stress.minimum_duration_minutes
        ):
            errors.append("phases.stress duration limits are invalid")
        if self.stress.minimum_completed_cycles < 1 or self.stress.restart_cycles < 1:
            errors.append("phases.stress cycle counts must be positive")
        for sensor, maximum in (
            ("edge", self.stress.effective_maximum_gpu_edge_temperature_c),
            ("junction", self.stress.maximum_gpu_junction_temperature_c),
            ("memory", self.stress.maximum_gpu_memory_temperature_c),
        ):
            if not _finite_positive(maximum):
                errors.append(f"phases.stress maximum GPU {sensor} temperature must be positive")
        if not _finite_positive(self.stress.minimum_clock_stability_ratio) or (
            self.stress.minimum_clock_stability_ratio > 1
        ):
            errors.append("phases.stress.minimum_clock_stability_ratio must be in (0, 1]")
        if errors:
            raise ConfigurationError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["model"]["host_path"] = str(self.model.host_path)
        for mount in result["container"]["mounts"]:
            mount["source"] = str(mount["source"])
        result["workloads"] = [
            {
                **item,
                "min_fidelity": int(item["min_fidelity"]),
            }
            for item in result["workloads"]
        ]
        result["warm_start"]["study_dirs"] = [str(path) for path in self.warm_start.study_dirs]
        result["source_path"] = str(self.source_path) if self.source_path else None
        return result


def _parse_visible_device_indices(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        parsed = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    except (TypeError, ValueError):
        return None
    return parsed or None


def _parse_workload(raw: Any) -> Workload:
    if not isinstance(raw, dict):
        raise ConfigurationError("every workload must be a table")
    legacy_cached = bool(raw.get("prefix_cached", False))
    cached_prefix_raw = raw.get(
        "cached_prefix_tokens",
        raw.get("prompt_tokens", 0) if legacy_cached else 0,
    )
    cached_prefix_tokens = int(cached_prefix_raw or 0)
    cache_reuse_expected = bool(
        raw.get("cache_reuse_expected", raw.get("prefix_cached", False))
    )
    return Workload(
        name=str(raw["name"]),
        prompt_tokens=int(raw["prompt_tokens"]),
        generation_tokens=int(raw["generation_tokens"]),
        weight=float(raw["weight"]),
        min_fidelity=Fidelity(int(raw.get("min_fidelity", 0))),
        content_profile=str(raw.get("content_profile", "english")),
        qualification_gate=bool(raw.get("qualification_gate", False)),
        target_utilization=(
            float(raw["target_utilization"]) if raw.get("target_utilization") is not None else None
        ),
        prefix_cached=bool(raw.get("prefix_cached", False)),
        workload_type=str(
            raw.get(
                "type",
                raw.get("workload_type", "cached_append" if legacy_cached else "standard"),
            )
        ),
        cached_prefix_tokens=cached_prefix_tokens,
        new_prompt_tokens=(
            int(raw["new_prompt_tokens"]) if raw.get("new_prompt_tokens") is not None else None
        ),
        cache_reuse_expected=cache_reuse_expected,
        # Cache-specific evidence is optional in the balanced objective unless
        # the configuration explicitly makes it required. Unknown/fallback
        # reuse therefore cannot invalidate ordinary objective evidence, but it
        # also cannot masquerade as a valid cache result.
        required=bool(raw.get("required", not cache_reuse_expected)),
    )


def _parse_benchmark(raw: dict[str, Any]) -> BenchmarkSettings:
    if "runs_by_fidelity" in raw:
        values = tuple(int(value) for value in raw["runs_by_fidelity"])
        raw = {**raw, "runs_by_fidelity": values}
    return BenchmarkSettings(**raw)


def _parse_tokenizer(raw: dict[str, Any], legacy: str) -> TokenizerSettings:
    if raw:
        return TokenizerSettings(**raw)
    if legacy == "auto":
        return TokenizerSettings(source="auto")
    candidate = Path(legacy).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return TokenizerSettings(source="local", path=legacy)
    repository, separator, revision = legacy.partition("@")
    return TokenizerSettings(
        source="huggingface",
        repository=repository,
        revision=revision if separator else "",
    )


def _parse_phases(raw: dict[str, Any]) -> dict[str, PhaseBudgetSettings]:
    result: dict[str, PhaseBudgetSettings] = {}
    phase_keys = set(PhaseBudgetSettings.__dataclass_fields__)
    for name, value in raw.items():
        if not isinstance(value, dict):
            continue
        early_raw = value.get("early_stopping", {})
        early = (
            EarlyStoppingSettings(**early_raw)
            if isinstance(early_raw, dict)
            else EarlyStoppingSettings()
        )
        values = {key: item for key, item in value.items() if key in phase_keys}
        values["early_stopping"] = early
        result[str(name)] = PhaseBudgetSettings(**values)
    return result


def _model_mount_matches(
    model: ModelSettings,
    mounts: tuple[MountSettings, ...],
) -> bool:
    host_model = model.host_path.resolve()
    for mount in mounts:
        target = mount.target.rstrip("/")
        if model.container_path == target or model.container_path.startswith(target + "/"):
            relative = model.container_path[len(target) :].lstrip("/")
            if (mount.source / relative).resolve() == host_model and mount.read_only:
                return True
    return False


def _finite_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _finite_nonnegative(value: Any) -> bool:
    return _finite_number(value) and float(value) >= 0


def _finite_between(
    value: Any,
    lower: float,
    upper: float,
    *,
    upper_open: bool = False,
) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    measured = float(value)
    if not math.isfinite(measured) or measured <= lower:
        return False
    return measured < upper if upper_open else measured <= upper
