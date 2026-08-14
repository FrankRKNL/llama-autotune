from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import signal
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from . import __version__
from .analysis.scoring import (
    SCORE_CONFIDENCE_PROTOCOL,
    SCORE_PROTOCOL,
    MissingBaselineEvidence,
    MissingRequiredEvidence,
    objective_summary,
    score_confidence,
    score_metrics,
    workload_score_confidence,
)
from .benchmark.benchy_adapter import (
    PARSER_VERSION,
    BenchyAdapter,
    BenchyCapabilities,
    benchmark_client_capability_model,
    validate_benchy_version,
)
from .benchmark.cache_evidence import (
    CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL,
    CacheReuseStatus,
    cache_semantic_valid,
    reclassify_cache_evidence,
)
from .benchmark.contract_resolver import (
    resolve_benchmark_protocol_contracts,
    resolve_trial_auxiliary_protocol_legs,
)
from .benchmark.datasets import DatasetServer, prepare_benchy_dataset
from .benchmark.endpoint_client import run_content_probe
from .benchmark.forensic_cost import reconstruct_historical_trial_usage
from .benchmark.workloads import (
    PHYSICAL_COST_PROTOCOL,
    build_token_sized_text,
    fidelity_cost_breakdown,
    logical_cost_baseline_tokens,
    normalized_fidelity_cost,
    normalized_workload_physical_cost,
    normalized_workload_cost,
    workload_cost_breakdown,
    workloads_for_fidelity,
)
from .config.loader import config_fingerprint
from .config.schema import StudyConfig
from .discovery.host import _normalize_gpu_uuid, _rocm_runtime_order, discover_host
from .discovery.llama_cpp import capabilities_from_inspection, inspect_llama_image
from .discovery.model import inspect_gguf
from .discovery.tokenizer import resolve_tokenizer_snapshot, verify_tokenizer_manifest
from .errors import (
    AutotuneError,
    BenchmarkError,
    CleanupError,
    CommandError,
    CorrectnessError,
    DiscoveryError,
    EffectiveStateMismatch,
    EndpointTransportError,
    EnvironmentBusy,
    EnvironmentChanged,
    RequestTimeout,
    StartupTimeout,
    UnsupportedError,
    VerificationError,
)
from .optimizer.comparison import (
    COMPARISON_RESERVATION_PROTOCOL,
    ComparisonMemberPlan,
    ComparisonSetPlan,
    comparison_key,
    reserved_pending_cost,
)
from .optimizer.racing import (
    COMPARISON_EVIDENCE_PROTOCOL,
    CONVERGENCE_EVIDENCE_PROTOCOL,
    RacingOptimizer,
    assess_promotion_eligibility,
    build_comparison_evidence,
    comparison_evidence_signature,
    convergence_evidence_marker,
    convergence_lane_statistics,
    expected_comparison_signature,
    has_current_comparison_evidence_marker,
    has_current_convergence_evidence_marker,
    has_fresh_convergence_evidence,
    select_convergence_lane,
    strategic_gpu_subsets,
    trial_comparison_signature,
)
from .optimizer.schedule import build_candidate_schedule
from .optimizer.sentinel import (
    assess_memory_boundary,
    decide_long_context_sentinel,
    material_branch_fingerprint,
    semantic_sentinel_compatibility,
    semantic_sentinel_contract,
)
from .optimizer.sequential import (
    DeferredGateDecision,
    SequentialPruneDecision,
    evaluate_deferred_gate_admission,
    evaluate_objective_lane_prune,
    evaluate_sequential_prune,
)
from .optimizer.warm_start import load_warm_start_candidates
from .phases import PHASE_POLICIES, PhaseName, default_phase_for_mode, parse_phase
from .runtime.docker_runner import DockerClient, DockerTrial, build_docker_run_args
from .runtime.endpoint import (
    EndpointClient,
    calculate_near_full_prompt,
    qualify_near_full_context,
)
from .runtime.ports import PortAllocator
from .search_space.constraints import CandidateValidator
from .search_space.schema import build_search_space
from .storage.database import StudyDatabase
from .telemetry.sampler import (
    TelemetrySampler,
    active_gpu_pids,
    assess_gpu_thermal_policy,
    capture_telemetry,
    gpu_state,
    summarize_execution_telemetry,
)
from .types import (
    Candidate,
    Fidelity,
    ProposalReason,
    QualificationState,
    RuntimeCapabilities,
    TrialOutcome,
    TrialStatus,
    Workload,
    WorkloadMetrics,
)
from .util import (
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    chunked_file_fingerprint,
    exclusive_file_lock,
    json_fingerprint,
    slugify,
    utc_now,
)
from .validation.stress import assess_stress_samples

_NON_EXECUTED_STATUSES = {
    TrialStatus.STATICALLY_INVALID,
    TrialStatus.UNSUPPORTED,
    TrialStatus.INFEASIBLE,
    TrialStatus.POLICY_INELIGIBLE,
    TrialStatus.SUPERSEDED,
}
_CONVERGENCE_EVIDENCE_STATUSES = {
    TrialStatus.COMPLETED,
    TrialStatus.PROMOTED,
    TrialStatus.PRUNED,
}
_STARTUP_CIRCUIT_BREAKER_LIMIT = 2
_STARTUP_CIRCUIT_BREAKER_STATUSES = {
    TrialStatus.STARTUP_TIMEOUT,
    TrialStatus.STARTUP_CRASH,
    TrialStatus.MODEL_LOAD_FAILURE,
    TrialStatus.DRIVER_FAILURE,
    TrialStatus.CLEANUP_FAILURE,
}
_EXECUTION_PROTOCOL_VERSION = 2
_NORMALIZED_COST_PROTOCOL = "token-equivalent-v2-includes-sentinels"
_POST42_RECONCILIATION_PROTOCOL = "post42-derived-evidence-reconciliation-v1"


@dataclass(frozen=True)
class BudgetAdmissionDecision:
    allowed: bool
    required_cost: float
    base_cost: float
    sentinel_cost: float
    phase_remaining: float | None
    study_remaining: float
    sentinel_reasons: tuple[str, ...] = ()
    reason: str | None = None
    planned_full_cost: float | None = None
    reusable_cost_avoided: float = 0.0
    phase_configured_budget: float | None = None
    phase_budget_extension: float = 0.0
    phase_recovery_allowance: float = 0.0
    phase_effective_budget: float | None = None
    study_configured_budget: float = 0.0
    study_budget_extension: float = 0.0
    study_effective_budget: float = 0.0
    comparison_reserved_cost: float = 0.0
    comparison_key: str | None = None
    comparison_role: str | None = None

_OPTIMIZER_EVIDENCE_PROTOCOL = (
    f"{SCORE_PROTOCOL}|{SCORE_CONFIDENCE_PROTOCOL}|{_NORMALIZED_COST_PROTOCOL}|"
    f"{COMPARISON_EVIDENCE_PROTOCOL}|{CONVERGENCE_EVIDENCE_PROTOCOL}|adaptive-rebuild-v8"
)

_FRESH_MEASUREMENT_REASONS = {
    ProposalReason.DRIFT_ANCHOR,
    ProposalReason.REGRESSION_VERIFICATION,
    ProposalReason.FINALIST_CONFIRMATION,
}


def _fresh_measurement_schedule_reason(reason: ProposalReason) -> str | None:
    if reason is ProposalReason.DRIFT_ANCHOR:
        return "drift-check"
    if reason is ProposalReason.REGRESSION_VERIFICATION:
        return "regression-verification"
    if reason is ProposalReason.FINALIST_CONFIRMATION:
        return "finalist-confirmation"
    return None


def _requires_fresh_measurement(reason: ProposalReason, workload_type: str) -> bool:
    return (
        reason in _FRESH_MEASUREMENT_REASONS
        and workload_type != "long_context_sentinel"
    )
_SCORE_DERIVED_PROPOSAL_REASONS = {
    ProposalReason.ADAPTIVE_REFINEMENT,
    ProposalReason.ADAPTIVE_INTERACTION,
    ProposalReason.ORDERED_NEIGHBOR,
    ProposalReason.OUTWARD_PROBE,
    ProposalReason.LOCAL_NEIGHBOR,
    ProposalReason.INTERACTION_TEST,
    ProposalReason.TENSOR_SPLIT_REFINEMENT,
    ProposalReason.RANDOM_EXPLORATION,
    ProposalReason.PROMOTION,
    ProposalReason.FINALIST_CONFIRMATION,
    ProposalReason.PARETO_DIVERSIFICATION,
    ProposalReason.PARETO_CONTINUATION,
    ProposalReason.REGRESSION_VERIFICATION,
}
_LLAMA_VERSION_DECLARATION = re.compile(
    r"^(?:(?:llama(?:\.cpp|[-_][\w.+-]+)?)\s+)?"
    r"(?:version|build(?:\s+(?:number|commit|revision|version))?|commit|revision)"
    r"\s*[:=]\s*\S",
    re.IGNORECASE,
)
_LLAMA_BUILD_TOOLCHAIN = re.compile(
    r"^built\s+with\s+\S.*\s+for\s+\S",
    re.IGNORECASE,
)


@contextmanager
def _defer_termination_signals() -> Iterator[list[int]]:
    """Record SIGINT/SIGTERM while cleanup and evidence commit are atomic."""
    pending: list[int] = []
    previous: dict[int, Any] = {}

    def defer(signum: int, _frame: Any) -> None:
        pending.append(signum)

    try:
        for name in ("SIGINT", "SIGTERM"):
            signum = getattr(signal, name, None)
            if isinstance(signum, int) and signum not in previous:
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, defer)
    except (OSError, RuntimeError, ValueError):
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        previous.clear()
    try:
        yield pending
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _normalized_sentinel_cost(config: StudyConfig, fidelity: Fidelity) -> float:
    """Return the historical logical cost for one sentinel execution.

    Live admission uses the tokenizer-resolved physical contract in
    ``_incremental_candidate_cost``. This compatibility helper remains for old
    persisted ledgers and lightweight migration fixtures only.
    """
    sentinel = Workload(
        name="long-context-sentinel",
        prompt_tokens=config.long_context_sentinel.prompt_tokens,
        generation_tokens=config.long_context_sentinel.generation_tokens,
        weight=0.0,
        min_fidelity=fidelity,
        content_profile="long-document",
        workload_type="long_context_sentinel",
    )
    return normalized_workload_cost(config, fidelity, sentinel) / max(
        1,
        config.benchmark.repetitions_for(fidelity),
    )


@dataclass(frozen=True)
class StudyPaths:
    root: Path

    @property
    def database(self) -> Path:
        return self.root / "study.sqlite3"

    @property
    def discovery(self) -> Path:
        return self.root / "discovery.json"

    @property
    def configuration(self) -> Path:
        candidates = [
            self.root / name
            for name in ("study.toml", "study.json", "study.yaml", "study.yml")
            if (self.root / name).is_file()
        ]
        if len(candidates) > 1:
            raise AutotuneError(
                "study directory contains multiple configuration sources: "
                + ", ".join(path.name for path in candidates)
            )
        return candidates[0] if candidates else self.root / "study.toml"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def trials(self) -> Path:
        return self.root / "trials"

    @property
    def port_reservations(self) -> Path:
        return self.root / "ports"

    @property
    def pause_marker(self) -> Path:
        return self.root / "pause.requested"

    @property
    def optimizer_state(self) -> Path:
        return self.root / "optimizer-state.json"

    @property
    def adaptive_search(self) -> Path:
        return self.root / "adaptive-search.json"

    @property
    def run_lock(self) -> Path:
        return self.root / "optimize.lock"


def default_study_dir(config: StudyConfig) -> Path:
    root = Path(config.study.artifact_root)
    if not root.is_absolute() and config.source_path:
        root = config.source_path.parent.parent / root
    return (root / slugify(config.study.name)).resolve()


def collect_discovery(config: StudyConfig, destination: Path) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=True)
    host = discover_host()
    image = inspect_llama_image(config, destination / "runtime")
    model = inspect_gguf(config.model.host_path, hash_file=True)
    benchy = BenchyAdapter.inspect(config.benchmark.executable)
    template = inspect_chat_template_policy(config, model)
    if template["effective_mode"] == "external" and not capabilities_from_inspection(
        image
    ).supports("--chat-template-file"):
        raise DiscoveryError(
            "external chat template is required, but the exact llama-server image "
            "does not advertise --chat-template-file"
        )
    template["server_flag_validated"] = template[
        "effective_mode"
    ] != "external" or capabilities_from_inspection(image).supports("--chat-template-file")
    tokenizer = resolve_tokenizer_snapshot(config, destination / "tokenizers")
    dataset = prepare_benchy_dataset(
        config.benchmark.book_url,
        destination / "datasets" / "benchy-source.txt",
        maximum_bytes=config.benchmark.maximum_dataset_bytes,
    )
    result = {
        "captured_at": utc_now(),
        "host": host,
        "image": image,
        "model": model,
        "llama_benchy": {
            "executable": benchy.executable,
            "version": benchy.version,
            "help": benchy.help_text,
            "flags": sorted(benchy.flags),
            "distribution_version": benchy.distribution_version,
            "package_location": benchy.package_location,
            "executable_version_output": benchy.executable_version_output,
            "help_fingerprint": benchy.help_fingerprint,
            "source_commit": benchy.source_commit,
            "capability_model": benchmark_client_capability_model(benchy),
        },
        "chat_template_policy": template,
        "tokenizer_policy": tokenizer,
        "benchmark_dataset": dataset,
    }
    result["environment_fingerprint"] = environment_fingerprint(config, result)
    atomic_write_json(destination / "discovery.json", result)
    return result


def inspect_chat_template_policy(
    config: StudyConfig, model_inspection: dict[str, Any]
) -> dict[str, Any]:
    configured = config.model.chat_template
    embedded = model_inspection.get("summary", {}).get("chat_templates") or {}
    result: dict[str, Any] = {
        "configured_mode": configured.mode,
        "effective_mode": configured.mode,
        "embedded_templates": sorted(embedded),
        "embedded_fingerprint": model_inspection.get("chat_template_fingerprint"),
        "external_container_path": configured.external_container_path,
    }
    if configured.external_container_path:
        host_path = _container_to_host_path(config, configured.external_container_path)
        result["external_host_path"] = str(host_path) if host_path else None
        if host_path and host_path.is_file():
            try:
                host_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise DiscoveryError(
                    f"external chat template is not readable UTF-8: {host_path}: {exc}"
                ) from exc
            result["external_fingerprint"] = chunked_file_fingerprint(host_path)
            result["mount_mapping_validated"] = True
        else:
            result["external_fingerprint"] = None
            result["mount_mapping_validated"] = False
    if configured.mode == "external":
        if not configured.external_container_path:
            raise DiscoveryError("external chat-template mode has no container path")
        if not result.get("mount_mapping_validated"):
            raise DiscoveryError(
                "external chat template does not exist through the configured read-only "
                f"Docker mount: {configured.external_container_path}"
            )
        result["effective_mode"] = "external"
        result["decision"] = "explicit external template; silent fallback is forbidden"
    if configured.mode == "inspect_and_preserve":
        # The supplied production command contains no --chat-template-file, so
        # preserving it means embedded metadata. The external file is recorded
        # and compared but never silently selected.
        result["effective_mode"] = "embedded"
        result["decision"] = (
            "preserved supplied production behavior: no chat-template-file flag; "
            "embedded GGUF template remains authoritative"
        )
    return result


def environment_fingerprint(config: StudyConfig, discovery: dict[str, Any]) -> str:
    return json_fingerprint(_environment_fingerprint_material(config, discovery))


def _environment_fingerprint_material(
    config: StudyConfig,
    discovery: dict[str, Any],
    *,
    include_benchy_provenance: bool = False,
    use_legacy_gpu_inventory: bool = False,
) -> dict[str, Any]:
    host = discovery["host"]
    image = discovery["image"]
    model = discovery["model"]
    benchy = discovery["llama_benchy"]
    capability_model = benchy.get("capability_model")
    if not include_benchy_provenance:
        capability_model = _stable_benchy_capability_model(capability_model)
    return {
        "config": config_fingerprint(config),
        "kernel": host.get("platform", {}).get("release"),
        "machine": host.get("platform", {}).get("machine"),
        "cpu": host.get("cpu", {}).get("topology"),
        "gpu": (
            _legacy_gpu_inventory(host.get("gpu", {}))
            if use_legacy_gpu_inventory
            else _stable_gpu_inventory(host.get("gpu", {}))
        ),
        "docker_version": host.get("docker", {}).get("version"),
        "gpu_driver": {
            "rocm": _stable_command(host, "rocm_smi_version"),
            "nvidia": _stable_command(host, "nvidia_driver"),
        },
        "image_id": image.get("image_id"),
        "image_digests": image.get("repo_digests"),
        "llama_binary": image.get("binary_sha256"),
        "llama_version": _stable_llama_version_identity(image.get("version")),
        "model": _content_identity(model.get("fingerprint")),
        "chat_template": _stable_chat_template_identity(discovery.get("chat_template_policy")),
        "tokenizer": _stable_tokenizer_policy(discovery.get("tokenizer_policy")),
        "benchy_version": benchy.get("version"),
        "benchy_help_fingerprint": benchy.get("help_fingerprint"),
        "benchy_capability_model": capability_model,
        "benchmark_dataset": _content_identity(
            discovery.get("benchmark_dataset", {}).get("fingerprint")
        ),
    }


def _stable_benchy_capability_model(value: Any) -> Any:
    """Remove installation provenance while preserving measured capabilities."""
    if not isinstance(value, dict):
        return value
    return {
        key: item for key, item in value.items() if key not in {"executable", "package_location"}
    }


def _legacy_environment_fingerprint(config: StudyConfig, discovery: dict[str, Any]) -> str:
    """Reproduce the previous fingerprint schema for authenticated migration only."""
    return json_fingerprint(
        _environment_fingerprint_material(
            config,
            discovery,
            include_benchy_provenance=True,
            use_legacy_gpu_inventory=True,
        )
    )


def _fingerprint_with_config_identity(
    config: StudyConfig,
    discovery: dict[str, Any],
    config_identity: str,
    *,
    include_benchy_provenance: bool = False,
    use_legacy_gpu_inventory: bool = False,
) -> str:
    """Hash an environment with an authenticated historical config identity.

    Configuration schema evolution can add defaulted fields to ``StudyConfig.to_dict``
    without changing the operator-supplied study semantics.  Historical studies retain
    the exact config fingerprint that was part of their original environment identity;
    this helper substitutes that identity without weakening any other environment
    component.
    """

    material = _environment_fingerprint_material(
        config,
        discovery,
        include_benchy_provenance=include_benchy_provenance,
        use_legacy_gpu_inventory=use_legacy_gpu_inventory,
    )
    material["config"] = config_identity
    return json_fingerprint(material)


def _stored_config_schema_bridge(
    config: StudyConfig,
    *,
    stored_config_fingerprint: str | None,
    stored_config_snapshot: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Authenticate additive config-schema evolution for an existing study.

    The stored JSON snapshot is parsed by the *current* schema so newly introduced
    fields receive today's defaults.  The bridge is accepted only when that upgraded
    historical configuration fingerprints exactly like the configuration currently
    loaded from ``study.toml``.  Consequently a real operator/configuration change,
    including a newly added field set to a non-default value, still fails closed.
    """

    if not isinstance(stored_config_fingerprint, str) or not stored_config_fingerprint:
        return None
    if not isinstance(stored_config_snapshot, dict):
        return None
    try:
        upgraded = StudyConfig.from_mapping(dict(stored_config_snapshot))
    except (AutotuneError, KeyError, TypeError, ValueError, OverflowError):
        return None
    upgraded_material = upgraded.to_dict()
    upgraded_material.pop("source_path", None)
    current_material = config.to_dict()
    current_material.pop("source_path", None)
    if upgraded_material != current_material:
        return None
    # Numeric TOML/JSON spelling (for example 85 versus 85.0) can change the
    # serializer hash while remaining the same typed configuration.  Preserve both
    # fingerprints as audit evidence but authenticate the bridge from the fully
    # parsed semantic structures rather than JSON number formatting.
    upgraded_fingerprint = config_fingerprint(upgraded)
    current_fingerprint = config_fingerprint(config)
    return {
        "stored_config_fingerprint": stored_config_fingerprint,
        "upgraded_stored_config_fingerprint": upgraded_fingerprint,
        "current_config_fingerprint": current_fingerprint,
        "semantic_config_match": True,
    }


def _reconcile_environment_fingerprint(
    config: StudyConfig,
    initial: dict[str, Any],
    current: dict[str, Any],
    *,
    stored_config_fingerprint: str | None = None,
    stored_config_snapshot: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate current state and retain a study's established environment ID."""
    recorded = initial.get("environment_fingerprint")
    if not isinstance(recorded, str) or not recorded:
        raise EnvironmentChanged("study has no recorded environment fingerprint")

    topology_validation = _validate_runtime_gpu_topology(initial, current)
    normalized_current = environment_fingerprint(config, current)
    if normalized_current == recorded:
        return recorded, {
            "compatibility": "exact",
            "recorded": recorded,
            "normalized_current": normalized_current,
            "runtime_gpu_topology": topology_validation,
        }

    normalized_initial = environment_fingerprint(config, initial)
    legacy_initial = _legacy_environment_fingerprint(config, initial)
    if normalized_current == normalized_initial and recorded == legacy_initial:
        return recorded, {
            "compatibility": "legacy-provenance-normalized",
            "recorded": recorded,
            "legacy_initial": legacy_initial,
            "normalized_initial": normalized_initial,
            "normalized_current": normalized_current,
            "runtime_gpu_topology": topology_validation,
        }

    # POST42 can legitimately read a study whose historical config fingerprint was
    # produced by an older serialization schema.  Authenticate that narrow case from
    # the immutable database snapshot instead of treating every unexplained mismatch
    # as compatible.  All non-config environment components must already normalize
    # identically, and the old snapshot must upgrade to the exact current config.
    schema_bridge = _stored_config_schema_bridge(
        config,
        stored_config_fingerprint=stored_config_fingerprint,
        stored_config_snapshot=stored_config_snapshot,
    )
    if normalized_current == normalized_initial and schema_bridge is not None:
        historical_config_identity = str(schema_bridge["stored_config_fingerprint"])
        schema_normalized = _fingerprint_with_config_identity(
            config,
            initial,
            historical_config_identity,
        )
        schema_legacy = _fingerprint_with_config_identity(
            config,
            initial,
            historical_config_identity,
            include_benchy_provenance=True,
            use_legacy_gpu_inventory=True,
        )
        if recorded in {schema_normalized, schema_legacy}:
            compatibility = (
                "stored-config-schema-normalized"
                if recorded == schema_normalized
                else "stored-config-schema-legacy-provenance-normalized"
            )
            return recorded, {
                "compatibility": compatibility,
                "recorded": recorded,
                "schema_normalized_initial": schema_normalized,
                "schema_legacy_initial": schema_legacy,
                "normalized_initial": normalized_initial,
                "normalized_current": normalized_current,
                "config_schema_bridge": schema_bridge,
                "runtime_gpu_topology": topology_validation,
            }

    initial_material = _environment_fingerprint_material(config, initial)
    current_material = _environment_fingerprint_material(config, current)
    changed_components = sorted(
        key
        for key in set(initial_material) | set(current_material)
        if initial_material.get(key) != current_material.get(key)
    )
    detail = ", ".join(changed_components) if changed_components else "fingerprint schema"
    raise EnvironmentChanged(
        f"environment changed in: {detail}; "
        "create a new labeled study instead of pooling incompatible evidence"
    )


def _runtime_gpu_topology_identity(discovery: dict[str, Any]) -> list[dict[str, Any]]:
    host = discovery.get("host", {}) if isinstance(discovery, dict) else {}
    gpu = host.get("gpu", {}) if isinstance(host, dict) else {}
    if not isinstance(gpu, dict):
        return []
    runtime_order = gpu.get("runtime_order")
    if not isinstance(runtime_order, list) and gpu.get("backend") == "rocm":
        rocminfo = host.get("commands", {}).get("rocminfo", {})
        stdout = rocminfo.get("stdout", "") if isinstance(rocminfo, dict) else ""
        runtime_order = _rocm_runtime_order(gpu.get("devices"), str(stdout))
    if not isinstance(runtime_order, list):
        return []
    result: list[dict[str, Any]] = []
    for item in runtime_order:
        if not isinstance(item, dict) or not isinstance(item.get("runtime_index"), int):
            continue
        stable_id = _normalize_gpu_uuid(item.get("unique_id") or item.get("uuid"))
        if not stable_id:
            continue
        result.append(
            {
                "runtime_index": int(item["runtime_index"]),
                "physical_id": stable_id,
            }
        )
    return sorted(result, key=lambda item: int(item["runtime_index"]))


def _validate_runtime_gpu_topology(
    initial: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Reject silent HIP-index-to-physical-GPU swaps without changing legacy IDs.

    Post15 studies already persisted enough rocminfo/Unique-ID material to derive
    the original mapping even though runtime_order itself was not fingerprinted.
    This lets post16 authenticate existing evidence while keeping the established
    environment fingerprint stable.
    """
    initial_order = _runtime_gpu_topology_identity(initial)
    current_order = _runtime_gpu_topology_identity(current)
    if initial_order and not current_order:
        raise EnvironmentChanged(
            "GPU runtime-to-physical mapping can no longer be authenticated; "
            "create a new labeled study rather than reusing GPU-specific evidence"
        )
    if initial_order and current_order and initial_order != current_order:
        raise EnvironmentChanged(
            "GPU runtime-to-physical mapping or GPU membership changed; create a "
            "new labeled study instead of reusing evidence measured on a different "
            "physical GPU topology"
        )
    return {
        "checked": bool(initial_order),
        "compatible": not initial_order or initial_order == current_order,
        "initial": initial_order,
        "current": current_order,
    }


def _benchy_capabilities_from_discovery(discovery: dict[str, Any]) -> BenchyCapabilities:
    benchy = discovery["llama_benchy"]
    return BenchyCapabilities(
        executable=str(benchy["executable"]),
        version=str(benchy["version"]),
        help_text=str(benchy["help"]),
        flags=frozenset(benchy["flags"]),
        distribution_version=benchy.get("distribution_version"),
        package_location=benchy.get("package_location"),
        executable_version_output=str(benchy.get("executable_version_output", "")),
        help_fingerprint=str(benchy.get("help_fingerprint", "")),
        source_commit=benchy.get("source_commit"),
    )


def create_study(
    config: StudyConfig,
    *,
    study_dir: Path | None = None,
    discovery: dict[str, Any] | None = None,
) -> StudyPaths:
    paths = StudyPaths((study_dir or default_study_dir(config)).resolve())
    if paths.database.exists():
        raise AutotuneError(f"study already exists: {paths.root}")
    paths.root.mkdir(parents=True, exist_ok=True)
    if config.source_path:
        suffix = config.source_path.suffix.lower()
        shutil.copy2(config.source_path, paths.root / f"study{suffix}")
    else:
        generated = config.to_dict()
        generated.pop("source_path", None)
        atomic_write_json(paths.root / "study.json", generated)
    resolved_discovery = discovery or collect_discovery(config, paths.root)
    if discovery is not None:
        atomic_write_json(paths.discovery, resolved_discovery)
    _verify_benchy_pin(config, resolved_discovery)
    provenance = _application_source_provenance()
    atomic_write_json(paths.root / "study-provenance.json", provenance)
    fingerprint = str(resolved_discovery["environment_fingerprint"])
    study_id = slugify(config.study.name)
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id=study_id,
            name=config.study.name,
            config=config.to_dict(),
            config_fingerprint=config_fingerprint(config),
            provenance=provenance,
        )
        database.add_environment(
            study_id,
            "initial",
            fingerprint,
            resolved_discovery,
            set_primary=True,
        )
    return paths


def _application_source_provenance() -> dict[str, Any]:
    """Fingerprint the exact installed Python source used for study decisions."""
    package_root = Path(__file__).resolve().parent
    source_files = {
        source.relative_to(package_root).as_posix(): {
            key: value
            for key, value in chunked_file_fingerprint(source).items()
            if key in {"sha256", "size_bytes"}
        }
        for source in sorted(package_root.rglob("*.py"))
    }
    return {
        "application_version": __version__,
        "source_tree_fingerprint": json_fingerprint(source_files),
        "source_file_count": len(source_files),
        "source_files": source_files,
        "declared_source_revision": os.environ.get("LLAMA_AUTOTUNE_SOURCE_REVISION"),
    }


class StudyRunner:
    def __init__(
        self,
        config: StudyConfig,
        paths: StudyPaths,
        *,
        dry_run: bool = False,
        phase: str | PhaseName | None = None,
        confirm_tokenizer_library_change: bool = False,
    ) -> None:
        self.config = config
        self.paths = paths
        self.dry_run = dry_run
        self.confirm_tokenizer_library_change = confirm_tokenizer_library_change
        self.study_id = slugify(config.study.name)
        self.phase = self._resolve_phase(phase)
        self.phase_policy = PHASE_POLICIES[self.phase]
        self.discovery = json.loads(paths.discovery.read_text(encoding="utf-8"))
        tokenizer_policy = self.discovery.get("tokenizer_policy", {})
        if not tokenizer_policy.get("resolved"):
            raise DiscoveryError(
                "llama-benchy tokenizer is unresolved; set model.tokenizer to a pinned "
                "Hugging Face repository or local tokenizer directory"
            )
        self.tokenizer = str(tokenizer_policy["value"])
        self.capabilities = capabilities_from_inspection(self.discovery["image"])
        advertised_spec_types = self.capabilities.enum_values.get("--spec-type", ())
        if self.config.mtp.policy == "required" and (
            not self.capabilities.supports("--spec-type")
            or (advertised_spec_types and "draft-mtp" not in advertised_spec_types)
        ):
            raise UnsupportedError(
                "MTP is required, but the exact llama-server does not advertise "
                "--spec-type draft-mtp"
            )
        self.benchy_capabilities = _benchy_capabilities_from_discovery(self.discovery)
        self.benchy = BenchyAdapter(
            config.benchmark,
            self.benchy_capabilities,
            cache_evidence_policy=config.cached_workloads.evidence_policy,
        )
        self.search_space = build_search_space(
            config, self.capabilities, self.discovery.get("host")
        )
        self.validator = CandidateValidator(config, self.capabilities, self.search_space)
        historical_priors: list[Candidate] = []
        if not paths.optimizer_state.is_file():
            historical_priors, warm_start_evidence = load_warm_start_candidates(
                config,
                self.discovery,
                self.validator,
            )
            atomic_write_json(paths.root / "warm-start.json", warm_start_evidence)
        if config.optimizer.method == "adaptive":
            from .optimizer.adaptive.facade import AdaptiveOptimizer

            self.optimizer = AdaptiveOptimizer.from_search_space(
                config,
                self.search_space,
                base_parameters=dict(config.baseline),
                start_parameters=dict(config.baseline),
            )
        else:
            self.optimizer = RacingOptimizer(
                config,
                self.search_space,
                self.validator,
                historical_priors=historical_priors,
            )
        if paths.optimizer_state.is_file():
            try:
                state = json.loads(paths.optimizer_state.read_text(encoding="utf-8"))
                if not isinstance(state, dict):
                    raise ValueError("optimizer state must be an object")
                self.optimizer.load_state_dict(state)
                if self.dry_run:
                    # Preview queue compaction and post19 information-priority ordering
                    # without claiming persistence.
                    self.optimizer.compact_pending_branch_seeds()
            except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
                raise DiscoveryError(f"cannot restore optimizer state: {exc}") from exc
        else:
            self.optimizer.evidence_protocol = _OPTIMIZER_EVIDENCE_PROTOCOL
        self.docker = DockerClient()
        self.ports = PortAllocator(
            paths.port_reservations,
            config.container.port_start,
            config.container.port_end,
            config.container.bind_host,
        )
        self.stop_requested = False
        self.best_score: float | None = None
        self.no_improvement = 0
        self.best_score_by_evidence: dict[str, float] = {}
        self.no_improvement_by_evidence: dict[str, int] = {}
        self.dataset_url: str | None = None
        self.current_environment: dict[str, Any] | None = None

    def run(self, *, clear_pause: bool = False) -> dict[str, Any]:
        with exclusive_file_lock(
            self.paths.run_lock,
            purpose=f"optimizer for study {self.study_id}",
        ):
            if clear_pause:
                self.paths.pause_marker.unlink(missing_ok=True)
            if self.dry_run:
                self.current_environment = self._validate_environment()
                self._activate_benchy(self.current_environment)
                with StudyDatabase(self.paths.database) as database:
                    remaining_phase_cost = self._remaining_phase_normalized_cost(database)
                    remaining_study_cost = self._remaining_study_normalized_cost(database)
                    phase_feasibility = self._phase_comparison_feasibility(database)
                    candidate = self.optimizer.propose(
                        max_fidelity=self.phase_policy.max_fidelity,
                        remaining_normalized_cost=remaining_phase_cost,
                    )
                    if candidate is None:
                        raise AutotuneError("proposal space is exhausted")
                    sentinel_decision = self._sentinel_decision(
                        database,
                        candidate,
                        candidate_fingerprint=self._candidate_fingerprint(candidate),
                    )
                    base_cost, sentinel_cost, planned_full_cost = (
                        self._incremental_candidate_cost(
                            database,
                            candidate,
                            sentinel_run=bool(sentinel_decision.run),
                        )
                    )
                    incremental_cost = float(base_cost) + float(sentinel_cost)
                return {
                    **self.preview(candidate),
                    "phase": self.phase.value,
                    "dry_run": True,
                    "environment_fingerprint_validation": self.current_environment.get(
                        "environment_fingerprint_validation"
                    ),
                    "remaining_phase_physical_cost": remaining_phase_cost,
                    "remaining_study_physical_cost": remaining_study_cost,
                    "candidate_incremental_physical_cost": incremental_cost,
                    "candidate_base_incremental_physical_cost": float(base_cost),
                    "candidate_sentinel_incremental_physical_cost": float(sentinel_cost),
                    "candidate_planned_full_physical_cost": float(planned_full_cost),
                    "candidate_sentinel_decision": {
                        "run": bool(sentinel_decision.run),
                        "reasons": list(sentinel_decision.reasons),
                    },
                    "phase_comparison_feasibility": phase_feasibility,
                }
            self._install_signal_handlers()
            self._recover_owned_containers()
            self.current_environment = self._validate_environment()
            self._activate_benchy(self.current_environment)
            dataset = Path(str(self.discovery["benchmark_dataset"]["local_path"]))
            with DatasetServer(dataset) as server:
                self.dataset_url = server.url
                return self._run_with_dataset()

    def _activate_benchy(self, discovery: dict[str, Any]) -> None:
        """Use the executable that was inspected for this resume, not its old path."""
        self.benchy_capabilities = _benchy_capabilities_from_discovery(discovery)
        self.benchy = BenchyAdapter(
            self.config.benchmark,
            self.benchy_capabilities,
            cache_evidence_policy=self.config.cached_workloads.evidence_policy,
        )

    def _resolve_phase(self, requested: str | PhaseName | None) -> PhaseName:
        if requested is not None:
            phase = parse_phase(requested)
            if phase is PhaseName.LEGACY:
                raise AutotuneError("legacy is a migration-only phase")
            return phase
        if self.paths.database.is_file():
            with StudyDatabase(self.paths.database) as database:
                row = database.get_study(self.study_id)
                if row and row.get("active_phase_id"):
                    active = parse_phase(str(row["active_phase_id"]))
                    phase_row = database.get_phase(self.study_id, active)
                    if phase_row and phase_row.get("status") == "completed":
                        later = sorted(
                            (
                                policy
                                for name, policy in PHASE_POLICIES.items()
                                if name is not PhaseName.LEGACY
                                and policy.rank > PHASE_POLICIES[active].rank
                                and (
                                    self.config.phases.get(name.value) is None
                                    or self.config.phases[name.value].enabled
                                )
                            ),
                            key=lambda policy: policy.rank,
                        )
                        if later:
                            return later[0].name
                    return active
        return default_phase_for_mode(self.config.study.mode)

    def _run_with_dataset(self) -> dict[str, Any]:
        started = time.monotonic()
        last_runtime_checkpoint = started
        cap = self._trial_cap()
        executed = 0
        campaign_executed = 0
        phase_finished = False

        # post34: make the resume critical path externally observable.  The live
        # post33 acceptance proved that a process can be alive for minutes before
        # the scheduler creates its first SQLite row.  A tiny atomic progress file
        # lets operators distinguish artifact reconciliation, optimizer replay,
        # frontier recovery, and the scheduler itself without attaching a debugger.
        startup_progress_path = self.paths.root / "resume-startup-progress.json"
        startup_started = time.monotonic()
        startup_history: list[dict[str, Any]] = []

        def _write_startup_progress(
            current_stage: str,
            state: str,
            *,
            detail: dict[str, Any] | None = None,
        ) -> None:
            atomic_write_json(
                startup_progress_path,
                {
                    "updated_at": utc_now(),
                    "phase": self.phase.value,
                    "current_stage": current_stage,
                    "state": state,
                    "elapsed_seconds": time.monotonic() - startup_started,
                    "history": startup_history,
                    "detail": detail or {},
                },
            )

        @contextmanager
        def _resume_stage(name: str) -> Iterator[None]:
            stage_started = time.monotonic()
            _write_startup_progress(name, "running")
            try:
                yield
            except BaseException as exc:
                duration = time.monotonic() - stage_started
                startup_history.append(
                    {
                        "stage": name,
                        "state": "failed",
                        "duration_seconds": duration,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                _write_startup_progress(name, "failed")
                raise
            else:
                duration = time.monotonic() - stage_started
                startup_history.append(
                    {
                        "stage": name,
                        "state": "completed",
                        "duration_seconds": duration,
                    }
                )
                _write_startup_progress(name, "completed")

        _write_startup_progress("open_database", "running")
        with StudyDatabase(self.paths.database) as database:
            resume_provenance = {
                "captured_at": utc_now(),
                **_application_source_provenance(),
            }
            atomic_write_json(
                self.paths.root / "resume-source-provenance.json",
                resume_provenance,
            )
            database.record_study_event(
                self.study_id,
                "resume_source_provenance",
                resume_provenance,
            )
            database.activate_phase(self.study_id, self.phase)
            if self.current_environment is not None:
                database.add_environment(
                    self.study_id,
                    "resume",
                    str(self.current_environment["environment_fingerprint"]),
                    self.current_environment,
                )
                tokenizer_verification = self.current_environment.get(
                    "tokenizer_resume_verification"
                )
                if isinstance(tokenizer_verification, dict):
                    database.record_tokenizer_resume_verification(
                        self.study_id,
                        tokenizer_verification,
                    )
            database.mark_running_interrupted(self.study_id)
            database.reconcile_running_workload_executions(self.study_id)
            database.reconcile_running_schedule_entries(self.study_id, self.phase.value)
            with _resume_stage("recover_clean_external_interrupts"):
                self._recover_clean_external_interrupts(database)
            with _resume_stage("reconcile_artifacts"):
                self._reconcile_artifacts(database)
            with _resume_stage("reconcile_optimizer"):
                self._reconcile_optimizer(database)
            with _resume_stage("recover_corrected_promotions"):
                recovered_corrected_promotions = self.optimizer.recover_corrected_promotions(
                    max_fidelity=self.phase_policy.max_fidelity,
                )
            if recovered_corrected_promotions:
                atomic_write_json(
                    self.paths.root / "corrected-promotion-recovery.json",
                    {
                        "recovered_at": utc_now(),
                        "optimizer_evidence_protocol": _OPTIMIZER_EVIDENCE_PROTOCOL,
                        "candidates": recovered_corrected_promotions,
                    },
                )
            with _resume_stage("recover_objective_diversity"):
                recovered_diversity = self.optimizer.recover_objective_diversity_promotions()
            if recovered_diversity:
                atomic_write_json(
                    self.paths.root / "objective-diversity-recovery.json",
                    {
                        "recovered_at": utc_now(),
                        "candidates": recovered_diversity,
                    },
                )
            blocked_continuations = {
                str(row.get("candidate_fingerprint", ""))
                for row in database.list_trials(self.study_id)
                if row.get("status") in {
                    TrialStatus.PROPOSED.value,
                    TrialStatus.RUNNING.value,
                }
                and row.get("candidate_fingerprint")
            }
            with _resume_stage("recover_diversity_continuations"):
                recovered_continuations = (
                    self.optimizer.recover_sequentially_pruned_diversity_continuations(
                        blocked_fingerprints=blocked_continuations,
                    )
                )
            if recovered_continuations:
                atomic_write_json(
                    self.paths.root / "objective-diversity-continuation-recovery.json",
                    {
                        "recovered_at": utc_now(),
                        "candidates": recovered_continuations,
                    },
                )
            with _resume_stage("recover_adaptive_frontier"):
                recovered_adaptive = self.optimizer.recover_adaptive_frontier_refinements()
            if recovered_adaptive:
                atomic_write_json(
                    self.paths.root / "adaptive-frontier-recovery.json",
                    {
                        "recovered_at": utc_now(),
                        "protocol": "adaptive-coordinate-search-v1",
                        "candidates": recovered_adaptive,
                    },
                )
            # post33: this is already a DB-aware resume path.  The durable
            # optimizer queue is pending work until the SQLite reuse/failure checks
            # below prove otherwise.  Do not let stale provisional ``seen`` marks
            # erase branch seeds during startup compaction.
            with _resume_stage("compact_pending_branch_seeds"):
                compaction = self.optimizer.compact_pending_branch_seeds(
                    durable_pending_authoritative=True,
                )
            if int(compaction.get("dropped", 0)) > 0:
                atomic_write_json(
                    self.paths.root / "optimizer-queue-compaction.json",
                    {"compacted_at": utc_now(), "persisted": True, **compaction},
                )
            with _resume_stage("restore_convergence_state"):
                self._restore_convergence_state(database)
            with _resume_stage("seed_qualification_phase"):
                self._seed_qualification_phase(database)
            pending = deque(self._pending_trials(database, phase_id=self.phase.value))
            executed = database.phase_trial_count(self.study_id, self.phase.value)
            campaign_executed = self._executed_count(database)
            normalized_cost = self._effective_normalized_cost_consumed(database)
            phase_normalized_cost = self._effective_normalized_cost_consumed(
                database, phase_id=self.phase.value
            )
            remaining_phase_cost = self._remaining_phase_normalized_cost(
                database,
                consumed=phase_normalized_cost,
            )
            # post33: the second startup priority pass must use the same durable
            # pending semantics.  post32 fixed propose_frontier(), but the default
            # compaction here could still delete stale-seen layer/row work before
            # propose_frontier ever ran.
            with _resume_stage("prioritize_queue"):
                queue_priority = self.optimizer.prioritize_queue(
                    max_fidelity=self.phase_policy.max_fidelity,
                    remaining_normalized_cost=remaining_phase_cost,
                    durable_pending_authoritative=True,
                )
            atomic_write_json(
                self.paths.root / "optimizer-queue-priority.json",
                {
                    "prioritized_at": utc_now(),
                    "phase": self.phase.value,
                    **queue_priority,
                },
            )
            reservation_reconciliation = self._reconcile_comparison_reservations(
                database
            )
            phase_feasibility = self._phase_comparison_feasibility(database)
            atomic_write_json(
                self.paths.root / "phase-comparison-feasibility.json",
                {
                    "evaluated_at": utc_now(),
                    "reservation_reconciliation": reservation_reconciliation,
                    **phase_feasibility,
                },
            )
            database.record_study_event(
                self.study_id,
                "phase_comparison_feasibility_evaluated",
                phase_feasibility,
            )
            recovery_priority = self._prioritize_recovery_queue(database)
            if recovery_priority.get("active"):
                atomic_write_json(
                    self.paths.root / "recovery-budget-priority.json",
                    {
                        "prioritized_at": utc_now(),
                        "phase": self.phase.value,
                        **recovery_priority,
                    },
                )
                self._checkpoint_optimizer()
            accumulated_runtime = database.active_runtime_seconds(self.study_id)
            phase_accumulated_runtime = database.phase_active_runtime_seconds(
                self.study_id, self.phase.value
            )
            with _resume_stage("checkpoint_optimizer"):
                self._checkpoint_optimizer()
            database.set_study_status(self.study_id, "running")
            _write_startup_progress(
                "scheduler_ready",
                "completed",
                detail={
                    "pending_trial_count": len(pending),
                    "phase_normalized_cost": phase_normalized_cost,
                    "remaining_phase_cost": remaining_phase_cost,
                    "comparison_feasibility": phase_feasibility,
                },
            )
            repeated_system_errors = self._trailing_driver_failures(database)
            repeated_startup_failures = self._trailing_startup_failures(database)
            budget_blocked_fingerprints: set[str] = set()
            prerequisite_blocked_fingerprints: set[str] = set()
            budget_blocked_pending_ids: set[int] = set()
            # post30 aggregates repeated defer observations by stable work key.
            # This keeps diagnostics bounded and makes a scheduler regression
            # visible as defer_count rather than an ever-growing JSON event list.
            budget_deferred_events: dict[str, dict[str, Any]] = {}
            try:
                while not self.stop_requested:
                    if self.paths.pause_marker.exists():
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="paused",
                            reason="pause requested",
                        )
                        phase_finished = True
                        break
                    elapsed_hours = (
                        accumulated_runtime + time.monotonic() - last_runtime_checkpoint
                    ) / 3600
                    phase_elapsed_hours = (
                        phase_accumulated_runtime + time.monotonic() - last_runtime_checkpoint
                    ) / 3600
                    phase_budget = self._phase_budget()
                    admitted_resume = self._pending_trial_was_already_admitted(
                        database,
                        pending,
                    )
                    # post40: recovery/reuse tail work can have incremental cost below
                    # the nominal F0 floor (including exactly zero). Prioritize the
                    # durable recovery target before any hard-cost completion check
                    # and remember whether such persisted work is still admissible.
                    if not admitted_resume:
                        recovery_priority = self._prioritize_recovery_queue(database)
                        if recovery_priority.get("active"):
                            self._checkpoint_optimizer()
                    if (
                        not admitted_resume
                        and elapsed_hours >= self.config.study.wall_time_budget_hours
                    ):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum wall-clock budget reached",
                        )
                        phase_finished = True
                        break
                    if (
                        not admitted_resume
                        and normalized_cost
                        >= self._effective_study_normalized_cost_budget(database)
                        and self._affordable_persisted_frontier_tail(database) is None
                    ):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum normalized fidelity-cost budget reached",
                        )
                        phase_finished = True
                        break
                    if (
                        phase_budget is not None
                        and not admitted_resume
                        and phase_budget.max_active_hours > 0
                        and phase_elapsed_hours >= phase_budget.max_active_hours
                    ):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum phase active-time budget reached",
                        )
                        phase_finished = True
                        break
                    effective_phase_budget = self._effective_phase_normalized_cost_budget(
                        database
                    )
                    if (
                        phase_budget is not None
                        and not admitted_resume
                        and effective_phase_budget is not None
                        and phase_normalized_cost >= effective_phase_budget
                        and self._affordable_persisted_frontier_tail(database) is None
                    ):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum phase normalized-cost budget reached",
                        )
                        phase_finished = True
                        break
                    if (
                        self.config.study.max_trials
                        and not admitted_resume
                        and campaign_executed >= self.config.study.max_trials
                    ):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum campaign trial budget reached",
                        )
                        phase_finished = True
                        break
                    if not admitted_resume and cap is not None and executed >= cap:
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="maximum phase trial budget reached",
                        )
                        phase_finished = True
                        break
                    if not admitted_resume and self._early_stopping_reached(database):
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason="credible convergence after no meaningful improvement",
                        )
                        phase_finished = True
                        break
                    if pending:
                        candidate, trial_id = pending.popleft()
                        if not self._trial_was_already_admitted(database, trial_id):
                            admission = self._budget_admission_decision(database, candidate)
                            if not admission.allowed:
                                # A proposed-but-not-started trial is not committed
                                # work. Rotate it out of this invocation so another
                                # cheaper pending/new candidate can use the budget.
                                budget_blocked_pending_ids.add(int(trial_id))
                                pending.append((candidate, trial_id))
                                blocked_fp = self._candidate_fingerprint(candidate)
                                defer_key = f"pending:{int(trial_id)}:{blocked_fp}"
                                previous = budget_deferred_events.get(defer_key)
                                budget_deferred_events[defer_key] = {
                                    "trial_id": int(trial_id),
                                    "candidate_fingerprint": blocked_fp,
                                    "reason": candidate.reason.value,
                                    "fidelity": int(candidate.fidelity),
                                    "required_cost": admission.required_cost,
                                    "phase_remaining": admission.phase_remaining,
                                    "study_remaining": admission.study_remaining,
                                    "detail": admission.reason,
                                    "first_seen_at": (previous or {}).get(
                                        "first_seen_at", utc_now()
                                    ),
                                    "last_seen_at": utc_now(),
                                    "defer_count": int((previous or {}).get("defer_count", 0)) + 1,
                                }
                                if pending and all(
                                    int(item_trial_id) in budget_blocked_pending_ids
                                    for _item_candidate, item_trial_id in pending
                                ):
                                    # Leave the rows PROPOSED in the database for a
                                    # later phase/invocation, but stop letting them
                                    # monopolize this local pending deque.
                                    pending.clear()
                                atomic_write_json(
                                    self.paths.root / "budget-deferred-work.json",
                                    {
                                        "updated_at": utc_now(),
                                        "phase": self.phase.value,
                                        "count": len(budget_deferred_events),
                                        "total_defer_observations": sum(
                                            int(item.get("defer_count", 1))
                                            for item in budget_deferred_events.values()
                                        ),
                                        "events": list(budget_deferred_events.values())[-100:],
                                    },
                                )
                                continue
                            database.record_trial_admission_reservation(
                                self.study_id,
                                int(trial_id),
                                required_cost=admission.required_cost,
                                base_cost=admission.base_cost,
                                sentinel_cost=admission.sentinel_cost,
                                planned_full_cost=admission.planned_full_cost,
                                reusable_cost_avoided=admission.reusable_cost_avoided,
                                phase_remaining=admission.phase_remaining,
                                study_remaining=admission.study_remaining,
                            )
                            self._bind_comparison_member(
                                database,
                                candidate,
                                int(trial_id),
                                admission.required_cost,
                            )
                    else:
                        if self.phase in {
                            PhaseName.CONFIRMATION,
                            PhaseName.STRESS,
                        }:
                            database.finish_phase(
                                self.study_id,
                                self.phase,
                                status="completed",
                                reason="scheduled finalist qualification set completed",
                            )
                            phase_finished = True
                            break
                        remaining_phase_cost = self._remaining_phase_normalized_cost(
                            database,
                            consumed=phase_normalized_cost,
                        )
                        minimum_base_cost = self._full_fidelity_physical_cost(
                            Fidelity.SMOKE
                        )
                        study_remaining_cost = self._remaining_study_normalized_cost(
                            database, consumed=normalized_cost
                        )
                        if (
                            (
                                (
                                    remaining_phase_cost is not None
                                    and remaining_phase_cost + 1e-12 < minimum_base_cost
                                )
                                or study_remaining_cost + 1e-12 < minimum_base_cost
                            )
                            and self._affordable_persisted_frontier_tail(database) is None
                        ):
                            blockers: list[str] = []
                            if (
                                remaining_phase_cost is not None
                                and remaining_phase_cost + 1e-12 < minimum_base_cost
                            ):
                                blockers.append(
                                    f"phase remaining={remaining_phase_cost:.6g}"
                                )
                            if study_remaining_cost + 1e-12 < minimum_base_cost:
                                blockers.append(
                                    f"study remaining={study_remaining_cost:.6g}"
                                )
                            database.finish_phase(
                                self.study_id,
                                self.phase,
                                status="completed",
                                reason=(
                                    "no new trial can fit the minimum normalized base cost "
                                    f"{minimum_base_cost:.6g}: " + "; ".join(blockers)
                                ),
                            )
                            phase_finished = True
                            break
                        # post39: software-recovery allowance is target-scoped. Keep
                        # its prerequisite baseline (then its salvaged candidate)
                        # ahead of unrelated breadth work.
                        recovery_priority = self._prioritize_recovery_queue(database)
                        if recovery_priority.get("active"):
                            atomic_write_json(
                                self.paths.root / "recovery-budget-priority.json",
                                {
                                    "prioritized_at": utc_now(),
                                    "phase": self.phase.value,
                                    **recovery_priority,
                                },
                            )
                            self._checkpoint_optimizer()

                        # post31: drain the persisted frontier deterministically before
                        # asking adaptive/random proposal generation for new work.  This
                        # makes budget admission work-conserving and prevents a resumed
                        # study from starving affordable queued F0 work behind expensive
                        # F1/F2 proposals.
                        proposed = self.optimizer.propose_frontier(
                            max_fidelity=self.phase_policy.max_fidelity,
                            remaining_normalized_cost=remaining_phase_cost,
                            excluded_fingerprints=(
                                budget_blocked_fingerprints
                                | prerequisite_blocked_fingerprints
                            ),
                        )
                        if proposed is None:
                            proposed = self.optimizer.propose(
                                max_fidelity=self.phase_policy.max_fidelity,
                                remaining_normalized_cost=remaining_phase_cost,
                                excluded_fingerprints=(
                                    budget_blocked_fingerprints
                                    | prerequisite_blocked_fingerprints
                                ),
                            )
                        if proposed is None:
                            if budget_blocked_fingerprints or prerequisite_blocked_fingerprints:
                                reason = (
                                    "no admissible work remains after deferring "
                                    f"{len(budget_blocked_fingerprints)} unaffordable and "
                                f"{len(prerequisite_blocked_fingerprints)} "
                                "baseline-prerequisite "
                                    "candidate(s)"
                                )
                            else:
                                reason = "phase proposal space exhausted"
                            database.finish_phase(
                                self.study_id,
                                self.phase,
                                status="completed",
                                reason=reason,
                            )
                            phase_finished = True
                            break
                        candidate = self._exclude_busy_gpus(proposed)
                        candidate_fingerprint = self._candidate_fingerprint(candidate)
                        missing_baseline = self._missing_baseline_prerequisite_workloads(
                            database, candidate
                        )
                        if missing_baseline:
                            # post38 defense-in-depth: queue ordering normally keeps the
                            # canonical baseline first, but budget deferral/exclusion can
                            # intentionally skip that expensive head.  Never let a
                            # same-fidelity non-baseline run merely because its baseline
                            # was skipped; it cannot be scored and would waste compute.
                            proposal_fingerprint = self._scheduler_exclusion_fingerprint(candidate)
                            prerequisite_blocked_fingerprints.add(proposal_fingerprint)
                            self.optimizer.recover_prerequisite_blocked(candidate)
                            atomic_write_json(
                                self.paths.root / "baseline-prerequisite-deferred.json",
                                {
                                    "updated_at": utc_now(),
                                    "phase": self.phase.value,
                                    "candidate_fingerprint": candidate_fingerprint,
                                    "proposal_fingerprint": proposal_fingerprint,
                                    "fidelity": int(candidate.fidelity),
                                    "reason": candidate.reason.value,
                                    "parent_trial_id": candidate.parent_trial_id,
                                    "missing_baseline_workloads": missing_baseline,
                                    "action": "requeued-and-excluded-for-current-invocation",
                                },
                            )
                            self._checkpoint_optimizer()
                            continue
                        environment = str(
                            self.current_environment["environment_fingerprint"]
                            if self.current_environment
                            else self.discovery["environment_fingerprint"]
                        )
                        compatible = database.find_compatible_trial(
                            self.study_id,
                            candidate_fingerprint=candidate_fingerprint,
                            environment_fingerprint=environment,
                            fidelity=int(candidate.fidelity),
                        )
                        continuation_allowed = (
                            candidate.reason == ProposalReason.PARETO_CONTINUATION
                            and compatible is not None
                            and compatible.get("status") == TrialStatus.PRUNED.value
                        )
                        if (
                            compatible is not None
                            and not continuation_allowed
                            and candidate.reason
                            not in {
                                ProposalReason.DRIFT_ANCHOR,
                                ProposalReason.REGRESSION_VERIFICATION,
                                ProposalReason.FINALIST_CONFIRMATION,
                                ProposalReason.OOM_RETRY,
                            }
                        ):
                            database.record_reuse(
                                self.study_id,
                                phase_id=self.phase.value,
                                source_trial_id=int(compatible["id"]),
                                candidate_fingerprint=candidate_fingerprint,
                                fidelity=int(candidate.fidelity),
                                kind="exact_duplicate_avoided",
                                detail={
                                    "source_phase": compatible.get("phase_id"),
                                    "source_status": compatible.get("status"),
                                },
                            )
                            self._transition_comparison_member(
                                database,
                                candidate,
                                state="completed",
                                reason="exact compatible evidence reused",
                                trial_id=int(compatible["id"]),
                            )
                            self._checkpoint_optimizer()
                            continue
                        failure = (
                            None
                            if candidate.reason == ProposalReason.OOM_RETRY
                            else database.find_reusable_failure(
                                self.study_id,
                                candidate_fingerprint=candidate_fingerprint,
                                environment_fingerprint=environment,
                                fidelity=int(candidate.fidelity),
                            )
                        )
                        if failure is not None:
                            database.record_reuse(
                                self.study_id,
                                phase_id=self.phase.value,
                                source_trial_id=int(failure["id"]),
                                candidate_fingerprint=candidate_fingerprint,
                                fidelity=int(candidate.fidelity),
                                kind="deterministic_failure_avoided",
                                detail={
                                    "status": failure.get("status"),
                                    "error_class": failure.get("error_class"),
                                },
                            )
                            self._checkpoint_optimizer()
                            continue
                        admission = self._budget_admission_decision(database, candidate)
                        if not admission.allowed:
                            # post29: one expensive queue-head must never terminate a
                            # phase while cheaper admissible evidence remains. Return
                            # the proposal to the optimizer frontier, exclude it for
                            # the rest of this phase invocation, and keep searching.
                            # post35: exclusion belongs to the optimizer proposal
                            # identity namespace, not the StudyRunner execution/DB
                            # fingerprint namespace.  post34 mixed those two hashes,
                            # so propose_frontier() never recognized its exclusion and
                            # returned the same unaffordable F1 thousands of times.
                            execution_fingerprint = self._candidate_fingerprint(candidate)
                            proposal_fingerprint = self._scheduler_exclusion_fingerprint(candidate)
                            budget_blocked_fingerprints.add(proposal_fingerprint)
                            self.optimizer.defer_budget_blocked(candidate)
                            # The same blocked fingerprint must not make
                            # scheduler progress stall.  Exclusions are expected to
                            # prevent this already; this guard turns any future
                            # proposer-contract regression into a bounded skip.
                            defer_key = f"candidate:{proposal_fingerprint}"
                            previous = budget_deferred_events.get(defer_key)
                            budget_deferred_events[defer_key] = {
                                "candidate_fingerprint": execution_fingerprint,
                                "proposal_fingerprint": proposal_fingerprint,
                                "reason": candidate.reason.value,
                                "fidelity": int(candidate.fidelity),
                                "required_cost": admission.required_cost,
                                "base_cost": admission.base_cost,
                                "sentinel_cost": admission.sentinel_cost,
                                "phase_remaining": admission.phase_remaining,
                                "study_remaining": admission.study_remaining,
                                "detail": admission.reason,
                                "first_seen_at": (previous or {}).get("first_seen_at", utc_now()),
                                "last_seen_at": utc_now(),
                                "defer_count": int((previous or {}).get("defer_count", 0)) + 1,
                            }
                            atomic_write_json(
                                self.paths.root / "budget-deferred-work.json",
                                {
                                    "updated_at": utc_now(),
                                    "phase": self.phase.value,
                                    "count": len(budget_deferred_events),
                                    "total_defer_observations": sum(
                                        int(item.get("defer_count", 1))
                                        for item in budget_deferred_events.values()
                                    ),
                                    "events": list(budget_deferred_events.values())[-100:],
                                },
                            )
                            self._checkpoint_optimizer()
                            continue
                        trial_id = database.propose_trial(
                            self.study_id,
                            candidate,
                            candidate_fingerprint,
                            phase_id=self.phase.value,
                            metadata=self._trial_metadata(
                                candidate,
                                candidate_fingerprint,
                            ),
                        )
                        database.record_trial_admission_reservation(
                            self.study_id,
                            int(trial_id),
                            required_cost=admission.required_cost,
                            base_cost=admission.base_cost,
                            sentinel_cost=admission.sentinel_cost,
                            planned_full_cost=admission.planned_full_cost,
                            reusable_cost_avoided=admission.reusable_cost_avoided,
                            phase_remaining=admission.phase_remaining,
                            study_remaining=admission.study_remaining,
                        )
                        self._bind_comparison_member(
                            database,
                            candidate,
                            int(trial_id),
                            admission.required_cost,
                        )
                        self._checkpoint_optimizer()
                    try:
                        outcome = self._execute(
                            database,
                            candidate,
                            trial_id=trial_id,
                        )
                    except EnvironmentBusy as exc:
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="paused",
                            reason=f"environment busy: {exc}",
                        )
                        phase_finished = True
                        break
                    self.optimizer.observe(candidate, outcome)
                    self._persist_candidate_lineage(
                        database,
                        candidate,
                        trial_id=outcome.trial_id,
                    )
                    self._reconcile_comparison_outcome(
                        database, candidate, outcome
                    )
                    if outcome.trial_id is not None and outcome.status in {
                        TrialStatus.COMPLETED,
                        TrialStatus.PROMOTED,
                        TrialStatus.PRUNED,
                    }:
                        database.reclassify_trial(
                            self.study_id,
                            outcome.trial_id,
                            outcome.status,
                            resource_summary=outcome.resource_summary,
                        )
                    # post40: a just-completed canonical baseline can unlock a
                    # superseded same-fidelity candidate whose expensive samples
                    # were already committed. Reopen that exact source row now and
                    # put it in the durable pending lane *before* the next budget/
                    # phase-stop checks. No extra normalized-cost admission is needed
                    # because the trial is an already-admitted resume.
                    reopened_rescores = self._reopen_ready_missing_baseline_rescores(
                        database
                    )
                    for recovered_candidate, recovered_trial_id in reversed(
                        reopened_rescores
                    ):
                        self.optimizer.reopen_persisted_trial(recovered_trial_id)
                        if all(
                            int(existing_id) != int(recovered_trial_id)
                            for _existing_candidate, existing_id in pending
                        ):
                            pending.appendleft(
                                (recovered_candidate, recovered_trial_id)
                            )
                    self._checkpoint_optimizer()
                    if outcome.status not in _NON_EXECUTED_STATUSES:
                        provisional_oom = (
                            outcome.status == TrialStatus.OOM
                            and candidate.reason != ProposalReason.OOM_RETRY
                        )
                        if not provisional_oom:
                            executed += 1
                            campaign_executed += 1
                    # post40: recompute authoritative costs from SQLite after every
                    # terminal transition. This is required for same-row recovery:
                    # SUPERSEDED -> PROPOSED temporarily removes historical cost,
                    # then the completed rescore restores it. Incrementing a local
                    # counter would double-charge that historical compute.
                    normalized_cost = self._effective_normalized_cost_consumed(database)
                    phase_normalized_cost = self._effective_normalized_cost_consumed(
                        database, phase_id=self.phase.value
                    )
                    if outcome.status == TrialStatus.DRIVER_FAILURE:
                        repeated_system_errors += 1
                        if repeated_system_errors >= self.config.safety.max_repeated_driver_errors:
                            database.finish_phase(
                                self.study_id,
                                self.phase,
                                status="paused",
                                reason="repeated driver failures reached the safety limit",
                            )
                            phase_finished = True
                            break
                    else:
                        repeated_system_errors = 0
                    if outcome.status in _STARTUP_CIRCUIT_BREAKER_STATUSES:
                        repeated_startup_failures += 1
                        if repeated_startup_failures >= _STARTUP_CIRCUIT_BREAKER_LIMIT:
                            database.finish_phase(
                                self.study_id,
                                self.phase,
                                status="paused",
                                reason=(
                                    "startup circuit breaker opened after "
                                    f"{repeated_startup_failures} consecutive failures"
                                ),
                            )
                            phase_finished = True
                            break
                    elif outcome.status not in _NON_EXECUTED_STATUSES:
                        repeated_startup_failures = 0
                    if not (
                        outcome.status == TrialStatus.OOM
                        and candidate.reason != ProposalReason.OOM_RETRY
                    ):
                        self._update_convergence(outcome)

                    # post41: a successful zero-cost same-row rescore can consume the
                    # last durable recovery obligation while the phase is already at
                    # its effective normalized-cost ceiling. Re-evaluate recovery and
                    # durable frontier state immediately so quiescence is bounded to
                    # this scheduler cycle rather than an external SIGTERM timeout.
                    quiescent_reason = self._quiescent_budget_completion_reason(
                        database,
                        phase_normalized_cost=phase_normalized_cost,
                        normalized_cost=normalized_cost,
                        has_pending=bool(pending),
                    )
                    if quiescent_reason is not None:
                        database.finish_phase(
                            self.study_id,
                            self.phase,
                            status="completed",
                            reason=quiescent_reason,
                        )
                        phase_finished = True
                        runtime_now = time.monotonic()
                        runtime_increment = runtime_now - last_runtime_checkpoint
                        database.add_active_runtime_seconds(
                            self.study_id, runtime_increment
                        )
                        accumulated_runtime += runtime_increment
                        last_runtime_checkpoint = runtime_now
                        break
                    runtime_now = time.monotonic()
                    runtime_increment = runtime_now - last_runtime_checkpoint
                    database.add_active_runtime_seconds(
                        self.study_id,
                        runtime_increment,
                    )
                    accumulated_runtime += runtime_increment
                    last_runtime_checkpoint = runtime_now
            except KeyboardInterrupt:
                self.stop_requested = True
                database.finish_phase(
                    self.study_id,
                    self.phase,
                    status="paused",
                    reason="interrupted by user",
                )
                phase_finished = True
            except Exception:
                database.finish_phase(
                    self.study_id,
                    self.phase,
                    status="failed",
                    reason="unhandled optimizer error",
                )
                phase_finished = True
                raise
            finally:
                runtime_now = time.monotonic()
                runtime_increment = runtime_now - last_runtime_checkpoint
                if runtime_increment > 0:
                    database.add_active_runtime_seconds(
                        self.study_id,
                        runtime_increment,
                    )
                if self.stop_requested and not phase_finished:
                    database.finish_phase(
                        self.study_id,
                        self.phase,
                        status="paused",
                        reason="stop requested",
                    )
            summary = database.summary(self.study_id)
            summary["current_phase"] = self.phase.value
            summary["phase_comparison_feasibility"] = (
                self._phase_comparison_feasibility(database)
            )
            summary["budget"] = self._budget_summary(
                database=database,
                normalized_cost=normalized_cost,
                active_runtime_seconds=database.active_runtime_seconds(self.study_id),
            )
            return summary

    def preview(self, candidate: Candidate) -> dict[str, Any]:
        args = build_docker_run_args(
            self.config,
            self.capabilities,
            self.search_space,
            candidate,
            study_id=self.study_id,
            trial_id="preview",
            port=self.config.container.port_start,
        )
        workloads = [
            workload.name
            for workload in workloads_for_fidelity(self.config.workloads, candidate.fidelity)
        ]
        return {
            "candidate": candidate.canonical_parameters(),
            "reason": candidate.reason.value,
            "fidelity": int(candidate.fidelity),
            "normalized_cost": normalized_fidelity_cost(
                self.config,
                candidate.fidelity,
            ),
            "docker_args": args,
            "workloads": workloads,
        }

    def _scheduler_exclusion_fingerprint(self, candidate: Candidate) -> str:
        """Return the identity used by the optimizer proposal exclusion contract.

        This must remain in the optimizer fingerprint namespace.  The execution
        fingerprint returned by ``_candidate_fingerprint`` includes immutable,
        container, model and normalized runtime state and therefore cannot be used
        with ``RacingOptimizer.propose[_frontier](excluded_fingerprints=...)``.
        """
        return self.optimizer.proposal_fingerprint(candidate)

    def _candidate_fingerprint(self, candidate: Candidate) -> str:
        # Recovery/failure-injection code can rehydrate a runner around a
        # persisted optimizer before the full StudyRunner constructor state is
        # present.  The optimizer owns the same immutable config/search-space,
        # so use those as a safe compatibility fallback.
        config = getattr(self, "config", None)
        if config is None:
            config = self.optimizer.config
        search_space = getattr(self, "search_space", None)
        if search_space is None:
            search_space = self.optimizer.search_space
        discovery = getattr(self, "discovery", {})
        base = {} if candidate.parameters.get("_runtime_defaults_control") else config.baseline
        effective = search_space.normalize({**base, **candidate.parameters})
        effective = Candidate(
            effective,
            candidate.reason,
            fidelity=candidate.fidelity,
        ).canonical_parameters()
        return json_fingerprint(
            {
                "effective_server_configuration": effective,
                "immutable": {
                    "ctx_size": config.immutable.ctx_size,
                    "parallel": config.immutable.parallel,
                    "benchmark_concurrency": config.immutable.benchmark_concurrency,
                },
                "container": {
                    "memory_limit": config.container.memory_limit,
                    "memory_swap_limit": config.container.memory_swap_limit,
                    "devices": config.container.devices,
                    "groups": config.container.groups,
                },
                "model_container_path": config.model.container_path,
                "chat_template": discovery.get("chat_template_policy"),
            }
        )

    def _benchmark_definition_fingerprint(self) -> str:
        return json_fingerprint(
            {
                "benchy": {
                    "version": self.discovery["llama_benchy"].get("version"),
                    "flags": self.discovery["llama_benchy"].get("flags"),
                },
                "settings": self.config.benchmark.__dict__,
                "workloads": [
                    {
                        "name": workload.name,
                        "prompt_tokens": workload.prompt_tokens,
                        "generation_tokens": workload.generation_tokens,
                        "content_profile": workload.content_profile,
                        "qualification_gate": workload.qualification_gate,
                        "target_utilization": workload.target_utilization,
                        "prefix_cached": workload.prefix_cached,
                        "workload_type": workload.workload_type,
                        "cached_prefix_tokens": workload.cached_prefix_tokens,
                        "new_prompt_tokens": workload.effective_new_prompt_tokens,
                        "cache_reuse_expected": workload.cache_reuse_expected,
                    }
                    for workload in self.config.workloads
                ],
                "near_full_context": self.config.near_full_context.__dict__,
                "long_context_sentinel": self.config.long_context_sentinel.__dict__,
                "tokenizer": self.discovery.get("tokenizer_policy"),
                "chat_template": self.discovery.get("chat_template_policy"),
                "immutable_concurrency": (self.config.immutable.benchmark_concurrency),
                "implementation": {
                    "parser_version": PARSER_VERSION,
                    "execution_protocol_version": _EXECUTION_PROTOCOL_VERSION,
                },
            }
        )

    def _workload_definition(self, workload: Any) -> dict[str, Any]:
        tokenizer = self.discovery.get("tokenizer_policy", {})
        benchmark_client = self.discovery.get("llama_benchy", {})
        return {
            "name": workload.name,
            "prompt_tokens": workload.prompt_tokens,
            "new_prompt_tokens": workload.effective_new_prompt_tokens,
            "generation_tokens": workload.generation_tokens,
            "content_profile": workload.content_profile,
            "min_fidelity": int(workload.min_fidelity),
            "qualification_gate": workload.qualification_gate,
            "target_utilization": workload.target_utilization,
            "workload_type": workload.workload_type,
            "cached_prefix_tokens": workload.cached_prefix_tokens,
            "cache_reuse_expected": workload.cache_reuse_expected,
            "tokenizer_manifest_fingerprint": tokenizer.get("manifest_fingerprint"),
            "chat_template": self.discovery.get("chat_template_policy"),
            "benchmark_client": {
                "distribution_version": benchmark_client.get("distribution_version"),
                "help_fingerprint": benchmark_client.get("help_fingerprint"),
            },
            "metric_schema_version": 3,
            "parser_version": PARSER_VERSION,
            "execution_protocol_version": _EXECUTION_PROTOCOL_VERSION,
            "immutable": {
                "ctx_size": self.config.immutable.ctx_size,
                "parallel": self.config.immutable.parallel,
                "benchmark_concurrency": self.config.immutable.benchmark_concurrency,
            },
            "randomization_policy": {
                "sampling_seed": self.config.benchmark.sampling_seed,
                "warmup_runs": self.config.benchmark.warmup_runs,
                "cache_policy": (
                    "verified-prefix-cache" if workload.cache_reuse_expected else "no-cache"
                ),
            },
            "near_full_policy": (
                self.config.near_full_context.__dict__ if workload.is_near_full else None
            ),
        }

    def _semantic_sentinel_evidence(
        self,
        database: StudyDatabase,
        *,
        candidate_fingerprint: str,
        candidate_fidelity: Fidelity,
        benchmark_environment_fingerprint: str | None = None,
    ) -> dict[str, Any] | None:
        current_environment = getattr(self, "current_environment", None)
        discovery = getattr(self, "discovery", {}) or {}
        environment = benchmark_environment_fingerprint or str(
            current_environment.get("environment_fingerprint")
            if isinstance(current_environment, dict)
            else discovery.get("environment_fingerprint", "")
        )
        if not environment:
            # Lightweight policy/unit-test runners deliberately omit discovery.
            # Without an exact benchmark environment there is no safe semantic
            # sentinel reuse; callers continue with normal sentinel scheduling.
            return None
        target_workload = Workload(
            name="long-context-sentinel",
            prompt_tokens=self.config.long_context_sentinel.prompt_tokens,
            generation_tokens=self.config.long_context_sentinel.generation_tokens,
            weight=0.0,
            min_fidelity=candidate_fidelity,
            content_profile="long-document",
            workload_type="long_context_sentinel",
        )
        target_definition = self._workload_definition(target_workload)
        rejected: list[dict[str, Any]] = []
        for execution in database.sentinel_evidence_candidates(
            self.study_id,
            candidate_fingerprint=candidate_fingerprint,
            benchmark_environment_fingerprint=environment,
        ):
            compatibility = semantic_sentinel_compatibility(
                target_definition,
                dict(execution.get("workload_definition") or {}),
                execution,
                target_environment_fingerprint=environment,
                allow_objective_dominance=(
                    self.config.long_context_sentinel.allow_objective_evidence_dominance
                ),
                max_age_hours=self.config.long_context_sentinel.evidence_max_age_hours,
            )
            if compatibility.compatible:
                return {
                    "execution": execution,
                    "compatibility": compatibility,
                    "target_definition": target_definition,
                }
            rejected.append(
                {
                    "execution_id": execution.get("execution_id"),
                    "reasons": list(compatibility.reasons),
                }
            )
        return None

    def _sentinel_decision(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        candidate_fingerprint: str,
    ) -> Any:
        trials = database.list_trials(self.study_id)
        successful_statuses = {
            TrialStatus.COMPLETED.value,
            TrialStatus.PROMOTED.value,
            TrialStatus.PRUNED.value,
        }
        completed = [row for row in trials if str(row.get("status")) in successful_statuses]
        branches: set[str] = set()
        for row in completed:
            try:
                branches.add(material_branch_fingerprint(self._candidate_from_row(row)))
            except (KeyError, ValueError):
                continue
        semantic_sentinel = self._semantic_sentinel_evidence(
            database,
            candidate_fingerprint=candidate_fingerprint,
            candidate_fidelity=candidate.fidelity,
        )
        sentinel_already = semantic_sentinel is not None
        parent = (
            next(
                (
                    row
                    for row in completed
                    if candidate.parent_trial_id is not None
                    and int(row["id"]) == int(candidate.parent_trial_id)
                ),
                None,
            )
            if candidate.parent_trial_id is not None
            else None
        )
        parent_lane_best = None
        if (
            parent is not None
            and isinstance(parent.get("score"), (int, float))
            and bool(parent.get("qualified"))
        ):
            parent_signature = trial_comparison_signature(self.config, parent)
            if parent_signature is not None:
                parent_lane_best = max(
                    (
                        row
                        for row in completed
                        if int(row.get("fidelity", -1)) == int(parent["fidelity"])
                        and trial_comparison_signature(self.config, row) == parent_signature
                        and isinstance(row.get("score"), (int, float))
                        and bool(row.get("qualified"))
                        and not bool(row.get("diagnostic_only"))
                        and row.get("status")
                        in {
                            TrialStatus.COMPLETED.value,
                            TrialStatus.PROMOTED.value,
                        }
                    ),
                    key=lambda row: float(row["score"]),
                    default=None,
                )
        is_incumbent_child = bool(
            parent_lane_best is not None
            and int(parent_lane_best["id"]) == int(candidate.parent_trial_id or -1)
        )
        sentinel_candidate = (
            replace(candidate, reason=ProposalReason.BASELINE)
            if self._is_canonical_baseline(candidate)
            else candidate
        )
        decision = decide_long_context_sentinel(
            self.config.long_context_sentinel,
            sentinel_candidate,
            completed_trials=len(completed),
            completed_branch_fingerprints=branches,
            sentinel_already_completed=sentinel_already,
            is_new_incumbent=False,
            is_incumbent_child=is_incumbent_child,
            near_memory_boundary=False,
        )
        pending_sentinel = next(
            (
                row
                for row in reversed(
                    database.latest_sentinel_attempt_states(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                    )
                )
                if bool(row.get("scheduled"))
                and not bool(row.get("completed"))
                and str(row.get("status")) in {"scheduled", "running"}
            ),
            None,
        )
        if pending_sentinel is not None and not sentinel_already:
            persisted_reasons = tuple(
                item
                for item in str(pending_sentinel["sentinel_reason"]).split("+")
                if item
            )
            return replace(
                decision,
                run=True,
                reasons=persisted_reasons or decision.reasons,
            )
        mandatory_reasons = {
            "baseline",
            "memory-feasibility-boundary",
            "pre-promotion-gate",
        }
        if decision.run and not (set(decision.reasons) & mandatory_reasons):
            phase_remaining = self._remaining_phase_normalized_cost(database)
            study_remaining = self._remaining_study_normalized_cost(database)
            phase_budget = self._phase_budget()
            early = phase_budget.early_stopping if phase_budget is not None else None
            minimum_trials = early.minimum_trials if early and early.enabled else 0
            meaningful_fraction = max(
                self.config.optimizer.practical_improvement_percent / 100,
                (
                    float(getattr(early, "minimum_relative_improvement", 0.0))
                    if early is not None and early.enabled
                    else 0.0
                ),
            )
            lane_statistics = convergence_lane_statistics(
                self.config,
                [
                    row
                    for row in database.list_trials(self.study_id)
                    if row.get("phase_id") == self.phase.value
                ],
                meaningful_fraction=meaningful_fraction,
            )
            candidate_signature = expected_comparison_signature(
                self.config, candidate.fidelity
            )
            candidate_lane_count = int(
                lane_statistics.get(candidate_signature, {}).get("informative", 0)
            )
            informative_after_candidate = candidate_lane_count + (
                0 if candidate.diagnostic_only else 1
            )
            reserved_trials = max(0, minimum_trials - informative_after_candidate)
            reserved_cost = reserved_trials * self._full_fidelity_physical_cost(
                Fidelity.SMOKE
            )
            # Optional sentinels must not consume the room required to execute the
            # candidate itself or the minimum evidence still owed by this phase.
            # Mandatory sentinels are handled by the hard admission gate below.
            candidate_cost, _ignored_sentinel, _full = self._incremental_candidate_cost(
                database, candidate, sentinel_run=False
            )
            required_with_optional_sentinel = (
                candidate_cost
                + self._incremental_sentinel_physical_cost(database, candidate)
                + reserved_cost
            )
            if (
                (
                    phase_remaining is not None
                    and required_with_optional_sentinel > phase_remaining + 1e-12
                )
                or required_with_optional_sentinel > study_remaining + 1e-12
            ):
                return replace(decision, run=False, reasons=())
        return decision

    def _run_post_score_sentinel(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int,
        trial: DockerTrial,
        candidate_fingerprint: str,
        benchmark_environment_fingerprint: str,
        artifact_dir: Path,
        reasons: tuple[str, ...],
        telemetry_summaries: list[dict[str, Any]],
    ) -> WorkloadMetrics:
        workload = Workload(
            name="long-context-sentinel",
            prompt_tokens=self.config.long_context_sentinel.prompt_tokens,
            generation_tokens=self.config.long_context_sentinel.generation_tokens,
            weight=0.0,
            min_fidelity=candidate.fidelity,
            content_profile="long-document",
            workload_type="long_context_sentinel",
        )
        definition = self._workload_definition(workload)
        definition_fingerprint = json_fingerprint(definition)
        database.register_workload_definition(
            self.study_id,
            name=workload.name,
            fingerprint=definition_fingerprint,
            definition=definition,
        )
        semantic_evidence = self._semantic_sentinel_evidence(
            database,
            candidate_fingerprint=candidate_fingerprint,
            candidate_fidelity=candidate.fidelity,
            benchmark_environment_fingerprint=benchmark_environment_fingerprint,
        )
        reason = "+".join(reasons)
        if semantic_evidence is not None:
            existing = dict(semantic_evidence["execution"])
            compatibility = semantic_evidence["compatibility"]
            metric = _aggregate_execution_rows(workload, [existing])
            metric.raw["_prior_trial_execution_count"] = int(
                int(existing["trial_id"]) != trial_id
            )
            metric.raw["_same_trial_resumed_execution_count"] = int(
                int(existing["trial_id"]) == trial_id
            )
            metric.raw["semantic_sentinel_reuse"] = {
                "protocol": "semantic-long-context-evidence-v1",
                "evidence_kind": compatibility.evidence_kind,
                "contract_fingerprint": compatibility.contract_fingerprint,
                "execution_id": int(existing["execution_id"]),
            }
            database.record_sentinel_event(
                self.study_id,
                trial_id=trial_id,
                candidate_fingerprint=candidate_fingerprint,
                reason=reason,
                status="reused",
                scheduled=False,
                completed=True,
                result_fingerprint=json_fingerprint(existing),
                contract_fingerprint=compatibility.contract_fingerprint,
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
                satisfying_execution_id=int(existing["execution_id"]),
                evidence={
                    "reused_execution_id": int(existing["execution_id"]),
                    "evidence_kind": compatibility.evidence_kind,
                    "semantic_contract": semantic_sentinel_contract(
                        definition,
                        benchmark_environment_fingerprint=(
                            benchmark_environment_fingerprint
                        ),
                    ),
                },
            )
            return metric
        contract = semantic_sentinel_contract(
            definition,
            benchmark_environment_fingerprint=benchmark_environment_fingerprint,
        )
        database.record_sentinel_event(
            self.study_id,
            trial_id=trial_id,
            candidate_fingerprint=candidate_fingerprint,
            reason=reason,
            status="scheduled",
            contract_fingerprint=json_fingerprint(contract),
            benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            evidence={"reasons": list(reasons), "semantic_contract": contract},
        )
        stem = (
            f"long-context-sentinel.post-score.trial{trial_id:06d}."
            f"attempt-{uuid4().hex}"
        )
        raw_relative = str(
            (artifact_dir / "benchmarks" / f"{stem}.benchy.json").relative_to(self.paths.root)
        )
        execution_id = database.start_workload_execution(
            self.study_id,
            trial_id=trial_id,
            phase_id=self.phase.value,
            candidate_fingerprint=candidate_fingerprint,
            workload_definition_fingerprint=definition_fingerprint,
            benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            fidelity_requested=int(candidate.fidelity),
            repetition_index=0,
            randomization_block=0,
            prompt_tokens_requested=workload.prompt_tokens,
            generation_tokens_requested=workload.generation_tokens,
            raw_artifact_path=raw_relative,
        )
        telemetry_path = artifact_dir / "telemetry" / f"{stem}.telemetry.jsonl"
        telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        before = capture_telemetry(trial.container_id)
        try:
            with TelemetrySampler(
                telemetry_path,
                container_id=trial.container_id,
                interval_seconds=self.config.benchmark.telemetry_sample_interval_seconds,
            ):
                sample = self.benchy.run(
                    endpoint=trial.endpoint,
                    model=self.config.model.alias,
                    workload=workload,
                    prompt_tokens=workload.prompt_tokens,
                    fidelity=candidate.fidelity,
                    artifact_dir=artifact_dir / "benchmarks",
                    timeout_seconds=self.config.safety.request_timeout_seconds,
                    tokenizer=self.tokenizer,
                    book_url=self.dataset_url,
                    runs_override=1,
                    artifact_stem=stem,
                )
            after = capture_telemetry(trial.container_id)
            telemetry = summarize_execution_telemetry(telemetry_path, before=before, after=after)
            telemetry_summaries.append(telemetry)
            sample.raw["sentinel_reason"] = list(reasons)
            database.finish_workload_execution(
                execution_id,
                sample,
                telemetry=telemetry,
                raw_telemetry_artifact=str(telemetry_path.relative_to(self.paths.root)),
                server_log_artifact=str((artifact_dir / "server.log").relative_to(self.paths.root)),
            )
            database.record_sentinel_event(
                self.study_id,
                trial_id=trial_id,
                candidate_fingerprint=candidate_fingerprint,
                reason=reason,
                status="completed" if sample.correctness_passed else "failed",
                completed=True,
                result_fingerprint=json_fingerprint(sample.raw),
                evidence={"execution_id": execution_id, "passed": sample.correctness_passed},
            )
            return sample
        except Exception as exc:
            after = capture_telemetry(trial.container_id)
            telemetry = summarize_execution_telemetry(telemetry_path, before=before, after=after)
            telemetry_summaries.append(telemetry)
            failure = f"{type(exc).__name__}: {exc}"
            database.fail_workload_execution(
                execution_id,
                status="failed",
                reason=failure,
                telemetry=telemetry,
                raw_telemetry_artifact=str(telemetry_path.relative_to(self.paths.root)),
                server_log_artifact=str((artifact_dir / "server.log").relative_to(self.paths.root)),
            )
            database.record_sentinel_event(
                self.study_id,
                trial_id=trial_id,
                candidate_fingerprint=candidate_fingerprint,
                reason=reason,
                status="failed",
                completed=True,
                result_fingerprint=json_fingerprint({"failure": failure}),
                evidence={"execution_id": execution_id, "passed": False, "failure": failure},
            )
            return WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                correctness_passed=False,
                correctness_failure_reason=failure,
                raw={
                    "sentinel_reason": list(reasons),
                    "sentinel_failure": failure,
                    "metric_schema_version": 3,
                },
            )

    def _execute_randomized_samples(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int,
        trial: DockerTrial,
        endpoint: EndpointClient,
        artifact_dir: Path,
        candidate_fingerprint: str,
        benchmark_environment_fingerprint: str,
        execution_plan: dict[str, dict[str, Any]],
        planned_workloads: list[Workload],
        trial_telemetry_path: Path,
        deferred_sentinel_reasons: tuple[str, ...] = (),
    ) -> tuple[list[dict[str, Any]], SequentialPruneDecision | None]:
        for plan in execution_plan.values():
            plan["scheduled_new_samples"] = len(plan["missing"])
            plan["executed_new_samples"] = 0
            plan["sequentially_skipped_samples"] = 0
            plan["deferred_gate_skipped_samples"] = 0
            plan["cache_fallback_suppressed_samples"] = int(
                plan.get("cache_fallback_suppressed_samples", 0)
            )
        cache_suppressed_schedule_ids: set[int] = set()
        cache_suppression_records: list[dict[str, Any]] = []
        missing_by_fingerprint = {
            str(plan["fingerprint"]): list(plan["missing"])
            for plan in execution_plan.values()
            if plan["missing"]
        }
        if candidate.reason is ProposalReason.DRIFT_ANCHOR:
            schedule_reason = "drift-check"
        elif self.phase is PhaseName.CONFIRMATION and self._is_canonical_baseline(candidate):
            schedule_reason = "baseline-anchor"
        elif self.phase is PhaseName.CONFIRMATION:
            schedule_reason = "candidate-confirmation"
        elif candidate.reason is ProposalReason.REGRESSION_VERIFICATION:
            schedule_reason = "regression-verification"
        elif candidate.reason is ProposalReason.FINALIST_CONFIRMATION:
            schedule_reason = "finalist-confirmation"
        else:
            schedule_reason = "optimizer-trial"
        deferred_fingerprints = {
            str(execution_plan[workload.name]["fingerprint"])
            for workload in planned_workloads
            if workload.workload_type == "long_context_sentinel"
        }
        schedule = build_candidate_schedule(
            candidate_fingerprint=candidate_fingerprint,
            trial_id=trial_id,
            workload_missing_indices=missing_by_fingerprint,
            seed=self.config.study.seed + trial_id,
            schedule_reason=schedule_reason,
            deferred_workload_fingerprints=deferred_fingerprints,
        )
        trial_row = database.connection.execute(
            "SELECT randomization_block FROM trials WHERE id=? AND study_id=?",
            (trial_id, self.study_id),
        ).fetchone()
        confirmation_block = trial_row["randomization_block"] if trial_row is not None else None
        if isinstance(confirmation_block, int):
            schedule = [
                replace(entry, randomization_block=confirmation_block) for entry in schedule
            ]
        database.ensure_phase_schedule(self.study_id, self.phase.value, schedule)
        entries = database.schedule_entries(
            self.study_id,
            self.phase.value,
            trial_id=trial_id,
            pending_only=True,
        )
        requested_entries = {
            (
                entry.workload_definition_fingerprint,
                entry.repetition_index,
                entry.schedule_reason,
            )
            for entry in schedule
        }
        pending_entries = {
            (
                str(entry["workload_definition_fingerprint"]),
                int(entry["repetition_index"]),
                str(entry["schedule_reason"]),
            )
            for entry in entries
        }
        unavailable = requested_entries - pending_entries
        if unavailable:
            raise VerificationError(
                "persisted phase schedule could not reserve every requested workload sample"
            )
        workload_by_fingerprint = {
            str(execution_plan[workload.name]["fingerprint"]): workload
            for workload in planned_workloads
        }
        execution_protocol_contracts = (
            resolve_benchmark_protocol_contracts(
                self.config,
                candidate.fidelity,
                discovery=self.discovery,
                benchy=self.benchy,
                tokenizer_path=self.tokenizer,
            )
            if any(workload.is_near_full for workload in planned_workloads)
            else {}
        )
        summaries: list[dict[str, Any]] = []
        sequential_prune: SequentialPruneDecision | None = None
        for entry_index, entry in enumerate(entries):
            schedule_id = int(entry["schedule_id"])
            if schedule_id in cache_suppressed_schedule_ids:
                continue
            fingerprint = str(entry["workload_definition_fingerprint"])
            workload = workload_by_fingerprint.get(fingerprint)
            if workload is None:
                raise VerificationError(
                    "persisted schedule references an unknown workload definition"
                )
            plan = execution_plan[workload.name]
            repetition_index = int(entry["repetition_index"])
            database.transition_schedule_entry(
                int(entry["schedule_id"]),
                from_status="pending",
                to_status="running",
            )
            prompt_tokens = workload.prompt_tokens
            near_full_calculation: dict[str, Any] | None = None
            if workload.is_near_full:
                tokenizer_manifest = self.discovery.get("tokenizer_policy", {})
                if (
                    not tokenizer_manifest.get("resolved")
                    or not tokenizer_manifest.get("manifest_fingerprint")
                    or not Path(str(tokenizer_manifest.get("value", ""))).is_dir()
                ):
                    raise VerificationError(
                        "near-full workload requires a verified immutable local tokenizer snapshot"
                    )
                contract = execution_protocol_contracts.get(workload.name)
                if contract is None or contract.workload_prompt_tokens is None:
                    raise VerificationError(
                        "near-full workload is missing its resolved immutable protocol contract"
                    )
                prompt_tokens = int(contract.workload_prompt_tokens)
                near_full_calculation = {
                    "protocol": PHYSICAL_COST_PROTOCOL,
                    "source": "immutable-tokenizer-template-contract",
                    "context_size": self.config.immutable.ctx_size,
                    "requested_generation_tokens": workload.generation_tokens,
                    "required_special_tokens": (
                        self.config.near_full_context.required_special_tokens
                    ),
                    "safety_margin_tokens": self.config.near_full_context.safety_margin_tokens,
                    "target_utilization": (
                        workload.target_utilization
                        or self.config.near_full_context.target_utilization
                    ),
                    "maximum_prompt_tokens": prompt_tokens,
                    "benchmark_protocol_contract": contract.to_dict(),
                }
            effective = replace(
                workload,
                prompt_tokens=prompt_tokens,
                new_prompt_tokens=(
                    workload.effective_new_prompt_tokens
                    if workload.cache_reuse_expected
                    else prompt_tokens
                ),
            )
            stem = (
                f"{workload.name}.r{repetition_index:04d}.trial{trial_id:06d}."
                f"attempt-{uuid4().hex}"
            )
            raw_relative = str(
                (artifact_dir / "benchmarks" / f"{stem}.benchy.json").relative_to(self.paths.root)
            )
            execution_id = database.start_workload_execution(
                self.study_id,
                trial_id=trial_id,
                phase_id=self.phase.value,
                candidate_fingerprint=candidate_fingerprint,
                workload_definition_fingerprint=fingerprint,
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
                fidelity_requested=int(candidate.fidelity),
                repetition_index=repetition_index,
                randomization_block=int(entry["randomization_block"]),
                prompt_tokens_requested=prompt_tokens,
                generation_tokens_requested=workload.generation_tokens,
                raw_artifact_path=raw_relative,
            )
            telemetry_path = artifact_dir / "telemetry" / f"{stem}.telemetry.jsonl"
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            before = capture_telemetry(trial.container_id)
            cache_log_before = ""
            cache_log_scope_available = False
            if workload.cache_reuse_expected and trial.container_id:
                try:
                    cache_log_before = self.docker.logs(trial.container_id)
                    cache_log_scope_available = True
                except Exception:
                    # Repeat suppression is an efficiency optimization only.
                    # Loss of live log observability must fail open and leave the
                    # normal benchmark protocol untouched.
                    cache_log_before = ""
            execution_finalized = False
            schedule_finalized = False
            try:
                with TelemetrySampler(
                    telemetry_path,
                    container_id=trial.container_id,
                    interval_seconds=(self.config.benchmark.telemetry_sample_interval_seconds),
                ):
                    sample = self.benchy.run(
                        endpoint=trial.endpoint,
                        model=self.config.model.alias,
                        workload=effective,
                        prompt_tokens=effective.effective_new_prompt_tokens,
                        fidelity=candidate.fidelity,
                        artifact_dir=artifact_dir / "benchmarks",
                        timeout_seconds=self.config.safety.request_timeout_seconds,
                        tokenizer=self.tokenizer,
                        book_url=self.dataset_url,
                        runs_override=1,
                        artifact_stem=stem,
                    )
                after = capture_telemetry(trial.container_id)
                _merge_telemetry_artifact(telemetry_path, trial_telemetry_path)
                telemetry = summarize_execution_telemetry(
                    telemetry_path, before=before, after=after
                )
                summaries.append(telemetry)
                sample.raw.update(
                    {
                        "_repetition_index": repetition_index,
                        "_execution_id": execution_id,
                        "_phase_id": self.phase.value,
                        "_fidelity_requested": int(candidate.fidelity),
                        "_schedule_id": int(entry["schedule_id"]),
                        "_randomization_block": int(entry["randomization_block"]),
                    }
                )
                if near_full_calculation is not None:
                    qualification = qualify_near_full_context(
                        context_size=self.config.immutable.ctx_size,
                        target_prompt_tokens=prompt_tokens,
                        actual_prompt_tokens=sample.prompt_tokens_actual or 0,
                        actual_generation_tokens=sample.generated_tokens or 0,
                        non_prompt_runtime_overhead=(
                            (template_overhead or 0)
                            + self.config.near_full_context.required_special_tokens
                        ),
                        absolute_tolerance_tokens=(
                            self.config.near_full_context.absolute_tolerance_tokens
                        ),
                        relative_tolerance=self.config.near_full_context.relative_tolerance,
                        prompt_truncated=_reported_truth(
                            sample.raw, "truncated", "prompt_truncated"
                        ),
                        context_shifted=_reported_truth(
                            sample.raw, "context_shift", "context_shifted"
                        ),
                    )
                    sample.raw["near_full_calculation"] = {
                        **near_full_calculation,
                        "actual_prompt_tokens": sample.prompt_tokens_actual,
                        "actual_generated_tokens": sample.generated_tokens,
                    }
                    sample.raw["near_full_qualification"] = {
                        **near_full_calculation,
                        **qualification.to_dict(),
                        "template_overhead_tokens": template_overhead,
                        "special_token_overhead": (
                            self.config.near_full_context.required_special_tokens
                        ),
                        "generation_reserve_tokens": workload.generation_tokens,
                        "safety_margin_tokens": (
                            self.config.near_full_context.safety_margin_tokens
                        ),
                    }
                    if not qualification.qualification_passed:
                        sample.correctness_passed = False
                        sample.correctness_failure_reason = "near-full-context qualification failed"
                if workload.cache_reuse_expected:
                    # Cache validity is a derived semantic classification, not
                    # request correctness. Server-log evidence becomes available
                    # only after the request has atomically committed.
                    sample.raw["cache_validation_pending"] = True
                database.finish_workload_execution(
                    execution_id,
                    sample,
                    telemetry=telemetry,
                    raw_telemetry_artifact=str(telemetry_path.relative_to(self.paths.root)),
                    server_log_artifact=str(
                        (artifact_dir / "server.log").relative_to(self.paths.root)
                    ),
                )
                execution_finalized = True
                if not sample.correctness_passed:
                    database.transition_schedule_entry(
                        int(entry["schedule_id"]),
                        from_status="running",
                        to_status="failed",
                    )
                    schedule_finalized = True
                    raise CorrectnessError(
                        sample.correctness_failure_reason
                        or f"benchmark correctness gate failed for {workload.name}"
                    )
                database.transition_schedule_entry(
                    int(entry["schedule_id"]),
                    from_status="running",
                    to_status="completed",
                )
                schedule_finalized = True
                plan["executed_new_samples"] = int(plan.get("executed_new_samples", 0)) + 1

                if workload.cache_reuse_expected:
                    cache_log_after = ""
                    if cache_log_scope_available:
                        try:
                            cache_log_after = trial.capture_logs()
                        except Exception:
                            # Same fail-open rule as the pre-sample read: never turn
                            # optional observability into a benchmark failure.
                            cache_log_after = ""
                    cache_log_delta = (
                        _appended_log_segment(cache_log_before, cache_log_after)
                        if cache_log_scope_available
                        else ""
                    )
                    raw_cache_evidence = (
                        dict(sample.raw.get("cache_evidence", {}))
                        if isinstance(sample.raw.get("cache_evidence"), dict)
                        else {}
                    )
                    if raw_cache_evidence and cache_log_delta:
                        self._record_live_cache_classification(
                            database,
                            execution_id=execution_id,
                            evidence=raw_cache_evidence,
                            workload_log_text=cache_log_delta,
                            source_artifact=str(
                                (artifact_dir / "server.log").relative_to(self.paths.root)
                            ),
                        )

                    current_rows = database.compatible_workload_executions(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                        workload_definition_fingerprint=fingerprint,
                        benchmark_environment_fingerprint=(
                            benchmark_environment_fingerprint
                        ),
                    )
                    suppression = self._cache_repeat_suppression_state(
                        workload,
                        current_rows,
                        target_repetitions=int(plan["target_repetitions"]),
                    )
                    if suppression["suppress"]:
                        newly_skipped: list[int] = []
                        for future in entries[entry_index + 1 :]:
                            if (
                                str(future["workload_definition_fingerprint"])
                                != fingerprint
                            ):
                                continue
                            future_id = int(future["schedule_id"])
                            if future_id in cache_suppressed_schedule_ids:
                                continue
                            future_repetition = int(future["repetition_index"])
                            if future_repetition not in suppression["suppressed_indices"]:
                                continue
                            database.transition_schedule_entry(
                                future_id,
                                from_status="pending",
                                to_status="skipped",
                            )
                            cache_suppressed_schedule_ids.add(future_id)
                            newly_skipped.append(future_repetition)
                        if newly_skipped:
                            plan["cache_fallback_suppressed_samples"] = int(
                                plan.get("cache_fallback_suppressed_samples", 0)
                            ) + len(newly_skipped)
                            record = {
                                "workload": workload.name,
                                "workload_definition_fingerprint": fingerprint,
                                "trigger_execution_id": execution_id,
                                "threshold": suppression["threshold"],
                                "explicit_fallback_repetitions": suppression[
                                    "explicit_fallback_repetitions"
                                ],
                                "explicit_fallback_indices": suppression[
                                    "explicit_fallback_indices"
                                ],
                                "suppressed_repetition_indices": sorted(newly_skipped),
                                "reason": (
                                    "optional cache workload repeatedly forced full "
                                    "prompt re-processing"
                                ),
                            }
                            cache_suppression_records.append(record)
                            atomic_write_json(
                                artifact_dir / "cache-repeat-suppression.json",
                                {
                                    "protocol": "cache-repeat-suppression-v1",
                                    "records": cache_suppression_records,
                                },
                            )
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                if not execution_finalized:
                    after = capture_telemetry(trial.container_id)
                    _merge_telemetry_artifact(telemetry_path, trial_telemetry_path)
                    telemetry = summarize_execution_telemetry(
                        telemetry_path, before=before, after=after
                    )
                    summaries.append(telemetry)
                    database.fail_workload_execution(
                        execution_id,
                        status="failed",
                        reason=failure,
                        telemetry=telemetry,
                        raw_telemetry_artifact=str(telemetry_path.relative_to(self.paths.root)),
                        server_log_artifact=str(
                            (artifact_dir / "server.log").relative_to(self.paths.root)
                        ),
                    )
                if not schedule_finalized:
                    database.transition_schedule_entry(
                        int(entry["schedule_id"]),
                        from_status="running",
                        to_status="failed",
                    )
                raise

            current_block = int(entry["randomization_block"])
            remaining_entries = [
                future
                for future in entries[entry_index + 1 :]
                if int(future["schedule_id"]) not in cache_suppressed_schedule_ids
            ]
            next_block = (
                int(remaining_entries[0]["randomization_block"])
                if remaining_entries
                else None
            )
            if next_block != current_block and remaining_entries:
                decision = self._sequential_prune_assessment(
                    database,
                    candidate,
                    candidate_fingerprint=candidate_fingerprint,
                    benchmark_environment_fingerprint=benchmark_environment_fingerprint,
                    execution_plan=execution_plan,
                    planned_workloads=planned_workloads,
                    trial_id=trial_id,
                )
                if decision is not None and decision.prune:
                    sequential_prune = decision
                    for future in remaining_entries:
                        database.transition_schedule_entry(
                            int(future["schedule_id"]),
                            from_status="pending",
                            to_status="skipped",
                        )
                        future_workload = workload_by_fingerprint.get(
                            str(future["workload_definition_fingerprint"])
                        )
                        if future_workload is not None:
                            future_plan = execution_plan[future_workload.name]
                            future_plan["sequentially_skipped_samples"] = (
                                int(future_plan.get("sequentially_skipped_samples", 0)) + 1
                            )
                    atomic_write_json(
                        artifact_dir / "sequential-pruning.json",
                        {
                            "pruned": True,
                            "mode": decision.mode,
                            "reason": decision.reason,
                            "after_randomization_block": current_block,
                            "candidate_confidence": (
                                decision.candidate_confidence.__dict__
                                if decision.candidate_confidence is not None
                                else None
                            ),
                            "incumbent_confidence": (
                                decision.incumbent_confidence.__dict__
                                if decision.incumbent_confidence is not None
                                else None
                            ),
                            "objective_lane": decision.objective_lane,
                            "candidate_objective": decision.candidate_objective,
                            "reference_objective": decision.reference_objective,
                            "skipped_schedule_entries": len(remaining_entries),
                        },
                    )
                    break

                future_entries = remaining_entries
                entering_deferred_gate = bool(future_entries) and all(
                    str(future["workload_definition_fingerprint"]) in deferred_fingerprints
                    for future in future_entries
                )
                if entering_deferred_gate and deferred_sentinel_reasons:
                    gate = self._deferred_sentinel_admission_assessment(
                        database,
                        candidate,
                        candidate_fingerprint=candidate_fingerprint,
                        benchmark_environment_fingerprint=(
                            benchmark_environment_fingerprint
                        ),
                        execution_plan=execution_plan,
                        planned_workloads=planned_workloads,
                        sentinel_reasons=deferred_sentinel_reasons,
                    )
                    if gate is not None and not gate.run:
                        for future in future_entries:
                            database.transition_schedule_entry(
                                int(future["schedule_id"]),
                                from_status="pending",
                                to_status="skipped",
                            )
                            future_workload = workload_by_fingerprint.get(
                                str(future["workload_definition_fingerprint"])
                            )
                            if future_workload is not None:
                                future_plan = execution_plan[future_workload.name]
                                future_plan["deferred_gate_skipped_samples"] = (
                                    int(future_plan.get("deferred_gate_skipped_samples", 0)) + 1
                                )
                        database.record_sentinel_event(
                            self.study_id,
                            trial_id=trial_id,
                            candidate_fingerprint=candidate_fingerprint,
                            reason="+".join(deferred_sentinel_reasons),
                            status="skipped",
                            scheduled=True,
                            completed=False,
                            evidence={
                                "reason": gate.reason,
                                "mode": "material-pareto-dominance",
                                "margin_fraction": gate.margin_fraction,
                            },
                        )
                        atomic_write_json(
                            artifact_dir / "deferred-sentinel-gate.json",
                            {
                                "run": False,
                                "reason": gate.reason,
                                "margin_fraction": gate.margin_fraction,
                                "sentinel_reasons": list(deferred_sentinel_reasons),
                                "skipped_schedule_entries": len(future_entries),
                            },
                        )
                        break
        for plan in execution_plan.values():
            plan["missing"] = []
        return summaries, sequential_prune

    def _sequential_prune_assessment(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        candidate_fingerprint: str,
        benchmark_environment_fingerprint: str,
        execution_plan: dict[str, dict[str, Any]],
        planned_workloads: list[Workload],
        trial_id: int,
    ) -> SequentialPruneDecision | None:
        if self.phase in {PhaseName.CONFIRMATION, PhaseName.STRESS}:
            return None
        if (
            self._is_canonical_baseline(candidate)
            or candidate.diagnostic_only
            or candidate.reason in {
                ProposalReason.BASELINE,
                ProposalReason.CONSERVATIVE_BASELINE,
                ProposalReason.DEFAULTS_CONTROL,
                ProposalReason.DIAGNOSTIC_CONTROL,
                ProposalReason.DRIFT_ANCHOR,
                ProposalReason.FINALIST_CONFIRMATION,
                ProposalReason.REGRESSION_VERIFICATION,
            }
        ):
            return None

        prior = [
            row
            for row in database.list_trials(
                self.study_id,
                statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED],
            )
            if int(row.get("fidelity", -1)) == int(candidate.fidelity)
            and isinstance(row.get("score"), (int, float))
            and not bool(row.get("diagnostic_only"))
            and str(row.get("candidate_fingerprint", "")) != candidate_fingerprint
        ]
        if not prior:
            return None
        incumbent = max(prior, key=lambda row: float(row["score"]))
        incumbent_fingerprint = str(incumbent.get("candidate_fingerprint", ""))
        if not incumbent_fingerprint:
            return None

        scored_workloads = [workload for workload in planned_workloads if workload.weight > 0]
        row_pairs: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
        for workload in scored_workloads:
            plan = execution_plan.get(workload.name)
            if plan is None:
                return None
            candidate_rows = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=candidate_fingerprint,
                workload_definition_fingerprint=str(plan["fingerprint"]),
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
            incumbent_rows = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=incumbent_fingerprint,
                workload_definition_fingerprint=str(plan["fingerprint"]),
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
            if not candidate_rows or not incumbent_rows:
                return None
            row_pairs[workload.name] = (candidate_rows, incumbent_rows)

        # Compare balanced evidence only.  Promotions accumulate repetitions, while newly
        # introduced higher-fidelity workloads start at repetition zero; truncating all
        # workloads to the same common count avoids manufacturing extra confidence by
        # cycling shorter vectors in the generic score reconstruction.
        common_repetitions = min(
            min(len(candidate_rows), len(incumbent_rows))
            for candidate_rows, incumbent_rows in row_pairs.values()
        )
        if common_repetitions < 1:
            return None
        candidate_metrics: list[WorkloadMetrics] = []
        incumbent_metrics: list[WorkloadMetrics] = []
        candidate_repetitions: dict[str, int] = {}
        incumbent_repetitions: dict[str, int] = {}
        for workload in scored_workloads:
            candidate_rows, incumbent_rows = row_pairs[workload.name]
            candidate_metrics.append(
                _aggregate_execution_rows(workload, candidate_rows[:common_repetitions])
            )
            incumbent_metrics.append(
                _aggregate_execution_rows(workload, incumbent_rows[:common_repetitions])
            )
            candidate_repetitions[workload.name] = common_repetitions
            incumbent_repetitions[workload.name] = common_repetitions

        decision = evaluate_sequential_prune(
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            workloads=scored_workloads,
            baseline=self._baseline_metrics(database, candidate=candidate),
            candidate_repetitions=candidate_repetitions,
            incumbent_repetitions=incumbent_repetitions,
            minimum_repetitions=self.config.optimizer.minimum_repetitions_for_prune,
            practical_fraction=(self.config.optimizer.practical_improvement_percent / 100),
            preserve_diversity=self.config.optimizer.preserve_diverse_finalists,
            latency_metric=self.config.objectives.latency.metric,
            seed=self.config.study.seed + trial_id + 100_000,
        )
        if decision.prune and decision.mode == "catastrophic-one-round":
            return decision

        if candidate.reason in {
            ProposalReason.PARETO_DIVERSIFICATION,
            ProposalReason.PARETO_CONTINUATION,
        }:
            candidate_objectives = objective_summary(
                candidate_metrics,
                tuple(scored_workloads),
                latency_metric=self.config.objectives.latency.metric,
            )
            frontier: dict[str, float] = {}
            latency_axis = self.config.objectives.latency.metric
            for row in prior:
                resource = row.get("resource", {})
                objectives = (
                    resource.get("objective_summary", {})
                    if isinstance(resource, dict)
                    else {}
                )
                if not isinstance(objectives, dict):
                    continue
                for axis in ("generation_tps", "prompt_tps", latency_axis):
                    value = objectives.get(axis)
                    if not isinstance(value, (int, float)) or float(value) <= 0:
                        continue
                    value = float(value)
                    if axis == latency_axis or axis.endswith("_ms"):
                        frontier[axis] = min(frontier.get(axis, value), value)
                    else:
                        frontier[axis] = max(frontier.get(axis, value), value)
            if frontier:
                lane_decision = evaluate_objective_lane_prune(
                    candidate_objectives=candidate_objectives,
                    frontier_objectives=frontier,
                    repetitions=common_repetitions,
                    minimum_repetitions=(
                        self.config.optimizer.minimum_repetitions_for_prune
                    ),
                    practical_fraction=(
                        self.config.optimizer.practical_improvement_percent / 100
                    ),
                    latency_metric=latency_axis,
                )
                if lane_decision.prune:
                    return lane_decision
                # A protected Pareto candidate is deliberately *not* sent through
                # the balanced confidence gate while it retains its best specialist
                # lane.  The final RacingOptimizer.observe() decision mirrors this.
                return None

        if decision.prune:
            return decision
        return None

    def _deferred_sentinel_admission_assessment(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        candidate_fingerprint: str,
        benchmark_environment_fingerprint: str,
        execution_plan: dict[str, dict[str, Any]],
        planned_workloads: list[Workload],
        sentinel_reasons: tuple[str, ...],
    ) -> DeferredGateDecision | None:
        # Baseline/cadence/promotion/memory/incumbent safety gates remain mandatory.
        # Only a branch-discovery-only sentinel may be skipped on cheap dominance.
        if set(sentinel_reasons) - {"first-candidate-in-branch"}:
            return None
        if candidate.diagnostic_only or candidate.reason in {
            ProposalReason.BASELINE,
            ProposalReason.CONSERVATIVE_BASELINE,
            ProposalReason.DEFAULTS_CONTROL,
            ProposalReason.DIAGNOSTIC_CONTROL,
            ProposalReason.DRIFT_ANCHOR,
            ProposalReason.FINALIST_CONFIRMATION,
            ProposalReason.REGRESSION_VERIFICATION,
        }:
            return None
        prior = [
            row
            for row in database.list_trials(
                self.study_id,
                statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED],
            )
            if int(row.get("fidelity", -1)) == int(candidate.fidelity)
            and isinstance(row.get("score"), (int, float))
            and not bool(row.get("diagnostic_only"))
            and str(row.get("candidate_fingerprint", "")) != candidate_fingerprint
        ]
        if not prior:
            return None
        incumbent = max(prior, key=lambda row: float(row["score"]))
        incumbent_fingerprint = str(incumbent.get("candidate_fingerprint", ""))
        if not incumbent_fingerprint:
            return None
        scored = [workload for workload in planned_workloads if workload.weight > 0]
        candidate_metrics: list[WorkloadMetrics] = []
        incumbent_metrics: list[WorkloadMetrics] = []
        for workload in scored:
            plan = execution_plan.get(workload.name)
            if plan is None:
                return None
            candidate_rows = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=candidate_fingerprint,
                workload_definition_fingerprint=str(plan["fingerprint"]),
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
            incumbent_rows = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=incumbent_fingerprint,
                workload_definition_fingerprint=str(plan["fingerprint"]),
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
            if not candidate_rows or not incumbent_rows:
                return None
            candidate_metrics.append(_aggregate_execution_rows(workload, candidate_rows[:1]))
            incumbent_metrics.append(_aggregate_execution_rows(workload, incumbent_rows[:1]))
        return evaluate_deferred_gate_admission(
            candidate_metrics=candidate_metrics,
            incumbent_metrics=incumbent_metrics,
            workloads=scored,
            practical_fraction=(self.config.optimizer.practical_improvement_percent / 100),
            latency_metric=self.config.objectives.latency.metric,
        )

    def _trial_metadata(
        self,
        candidate: Candidate,
        candidate_fingerprint: str,
    ) -> dict[str, Any]:
        image = self.discovery.get("image", {})
        model = self.discovery.get("model", {})
        environment = (self.current_environment or self.discovery).get("environment_fingerprint")
        lineage = self.optimizer.strategic_lineage(candidate)
        return {
            "candidate_fingerprint": candidate_fingerprint,
            "configuration_fingerprint": candidate_fingerprint,
            "environment_fingerprint": environment,
            "model_fingerprint": json_fingerprint(_content_identity(model.get("fingerprint"))),
            "llama_cpp_fingerprint": image.get("binary_sha256"),
            "docker_image_fingerprint": json_fingerprint(
                {
                    "id": image.get("image_id"),
                    "digests": image.get("repo_digests"),
                }
            ),
            "benchmark_definition_fingerprint": (self._benchmark_definition_fingerprint()),
            "promotion_status": ("pending" if candidate.parent_trial_id is not None else "none"),
            "source_of_suggestion": candidate.reason.value,
            "optimizer_generation": len(self.optimizer.completed),
            "strategic_lineage": lineage,
        }

    def _persist_candidate_lineage(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int | None,
    ) -> None:
        lineage = self.optimizer.strategic_lineage(candidate)
        method = getattr(database, "record_candidate_lineage", None)
        if lineage is None or not callable(method):
            return
        method(
            self.study_id,
            candidate_fingerprint=self._candidate_fingerprint(candidate),
            branch_id=str(lineage["branch_id"]),
            lane=str(lineage.get("lane") or "strategic_branch"),
            root_trial_id=(
                int(lineage["root_trial_id"])
                if lineage.get("root_trial_id") is not None
                else None
            ),
            source_trial_id=(
                int(lineage["source_trial_id"])
                if lineage.get("source_trial_id") is not None
                else None
            ),
            generation=int(lineage.get("generation", 0)),
            protected=bool(lineage.get("protected", False)),
            protocol=str(lineage.get("protocol") or "strategic-lineage-v1"),
            trial_id=trial_id,
            evidence={
                "protection_basis": lineage.get("protection_basis"),
                "proposal_reason": candidate.reason.value,
                "optimizer_fingerprint": self.optimizer.proposal_fingerprint(candidate),
            },
        )

    def _recover_owned_containers(self) -> int:
        """Remove containers left by a dead optimizer after exact ownership checks."""

        recovered = 0
        for container_id in self.docker.list_owned(self.study_id):
            inspected = self.docker.inspect(container_id)
            labels = (
                inspected.get("Config", {}).get("Labels") or {}
                if isinstance(inspected, dict)
                else {}
            )
            trial_label = labels.get("ai.llama-autotune.trial")
            if (
                not isinstance(inspected, dict)
                or inspected.get("Id") != container_id
                or labels.get("ai.llama-autotune.managed") != "true"
                or labels.get("ai.llama-autotune.study") != self.study_id
                or not isinstance(trial_label, str)
                or not trial_label
            ):
                raise CleanupError(
                    "refusing orphan recovery without an exact ID and ownership labels"
                )
            numeric = re.fullmatch(r"(\d+)(?:-restart)?", trial_label)
            if numeric:
                evidence_dir = self.paths.trials / f"trial-{int(numeric.group(1)):06d}" / "recovery"
            else:
                evidence_dir = self.paths.root / "recovery" / f"container-{container_id[:12]}"
            evidence_dir.mkdir(parents=True, exist_ok=True)
            suffix = container_id[:12]
            atomic_write_json(
                evidence_dir / f"orphan-container-inspect-{suffix}.json",
                inspected,
            )
            try:
                atomic_write_text(
                    evidence_dir / f"orphan-server-{suffix}.log",
                    self.docker.logs(container_id),
                )
            except Exception as exc:
                atomic_write_json(
                    evidence_dir / f"orphan-log-error-{suffix}.json",
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
            try:
                self.docker.stop_and_remove(
                    container_id,
                    study_id=self.study_id,
                    trial_id=trial_label,
                    grace_seconds=min(30, self.config.safety.cleanup_timeout_seconds),
                )
            except Exception as exc:
                atomic_write_json(
                    evidence_dir / f"orphan-cleanup-{suffix}.json",
                    {
                        "captured_at": utc_now(),
                        "container_id": container_id,
                        "removed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                raise CleanupError(f"cannot recover owned container {container_id}") from exc
            atomic_write_json(
                evidence_dir / f"orphan-cleanup-{suffix}.json",
                {
                    "captured_at": utc_now(),
                    "container_id": container_id,
                    "removed": True,
                    "error": None,
                },
            )
            recovered += 1
        return recovered

    def _cache_repeat_suppression_state(
        self,
        workload: Workload,
        rows: list[dict[str, Any]],
        *,
        target_repetitions: int,
    ) -> dict[str, Any]:
        """Return conservative repeat-suppression state for optional cache probes.

        Suppression is allowed only after multiple *explicit* full-reprocessing
        fallbacks for the same candidate/workload/environment identity.  A single
        transient failure, unconfirmed evidence, or an explicitly required cache
        workload never suppresses future repetitions.
        """
        threshold = int(
            self.config.cached_workloads.stop_after_explicit_fallback_repetitions
        )
        enabled = bool(
            workload.cache_reuse_expected
            and not workload.required
            and threshold > 0
        )
        occupied_indices = {
            int(row["repetition_index"])
            for row in rows
            if isinstance(row.get("repetition_index"), (int, float))
            and 0 <= int(row["repetition_index"]) < int(target_repetitions)
        }
        fallback_indices: set[int] = set()
        if enabled:
            for row in rows:
                evidence = _effective_cache_evidence_for_row(row)
                if not isinstance(evidence, dict):
                    continue
                if (
                    str(evidence.get("cache_reuse_status")) == "fallback"
                    and evidence.get("fallback_full_reprocessing_detected") is True
                ):
                    repetition_index = row.get("repetition_index")
                    if isinstance(repetition_index, (int, float)):
                        index = int(repetition_index)
                        if 0 <= index < int(target_repetitions):
                            fallback_indices.add(index)
        suppress = enabled and len(fallback_indices) >= threshold
        remaining_indices = [
            index
            for index in range(int(target_repetitions))
            if index not in occupied_indices
        ]
        return {
            "enabled": enabled,
            "threshold": threshold,
            "explicit_fallback_repetitions": len(fallback_indices),
            "explicit_fallback_indices": sorted(fallback_indices),
            "occupied_indices": sorted(occupied_indices),
            "suppress": suppress,
            "suppressed_indices": remaining_indices if suppress else [],
        }

    def _record_live_cache_classification(
        self,
        database: StudyDatabase,
        *,
        execution_id: int,
        evidence: dict[str, Any],
        workload_log_text: str,
        source_artifact: str | None,
    ) -> dict[str, Any]:
        """Persist a workload-scoped cache classification immediately.

        The final whole-trial classifier remains authoritative/auditable and may
        append a later overlay.  This live overlay exists so the scheduler can stop
        provably useless repetitions without waiting for trial teardown.
        """
        derived = reclassify_cache_evidence(
            evidence,
            server_log_text=workload_log_text,
            log_scope_is_workload=True,
            policy=self.config.cached_workloads.evidence_policy,
        )
        source_fingerprint = json_fingerprint(
            {
                "execution_id": int(execution_id),
                "input_evidence": evidence,
                "classification_provenance": derived.get(
                    "classification_provenance"
                ),
                "scope": "post45-live-workload-log-delta",
            }
        )
        return database.record_workload_evidence_classification(
            self.study_id,
            execution_id=int(execution_id),
            protocol=CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL,
            source_fingerprint=source_fingerprint,
            classification=str(derived["cache_reuse_status"]),
            semantic_valid=cache_semantic_valid(derived),
            evidence=derived,
            source_artifact=source_artifact,
        )

    def _classify_trial_cache_evidence(
        self,
        database: StudyDatabase,
        *,
        trial_id: int,
        server_log_text: str,
        source_artifact: str | None,
    ) -> list[dict[str, Any]]:
        """Append cache-semantic overlays after the server log is durable."""

        rows = database.connection.execute(
            """
            SELECT execution.execution_id, execution.cache_evidence_json,
                   execution.raw_json, definition.definition_json
            FROM workload_executions AS execution
            JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=? AND execution.trial_id=?
              AND execution.status='completed'
            ORDER BY execution.execution_id
            """,
            (self.study_id, int(trial_id)),
        ).fetchall()
        classified: list[dict[str, Any]] = []
        for raw_row in rows:
            try:
                definition = json.loads(str(raw_row["definition_json"] or "{}"))
            except json.JSONDecodeError:
                definition = {}
            if not bool(definition.get("cache_reuse_expected")):
                continue
            try:
                evidence = json.loads(str(raw_row["cache_evidence_json"] or "{}"))
            except json.JSONDecodeError:
                evidence = {}
            if not evidence:
                try:
                    raw_metric = json.loads(str(raw_row["raw_json"] or "{}"))
                except json.JSONDecodeError:
                    raw_metric = {}
                evidence = (
                    dict(raw_metric.get("cache_evidence", {}))
                    if isinstance(raw_metric.get("cache_evidence"), dict)
                    else {}
                )
            derived = reclassify_cache_evidence(
                evidence,
                server_log_text=server_log_text,
                log_scope_is_workload=False,
                policy=self.config.cached_workloads.evidence_policy,
            )
            source_fingerprint = json_fingerprint(
                {
                    "execution_id": int(raw_row["execution_id"]),
                    "input_evidence": evidence,
                    "classification_provenance": derived.get(
                        "classification_provenance"
                    ),
                }
            )
            row = database.record_workload_evidence_classification(
                self.study_id,
                execution_id=int(raw_row["execution_id"]),
                protocol=CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL,
                source_fingerprint=source_fingerprint,
                classification=str(derived["cache_reuse_status"]),
                semantic_valid=cache_semantic_valid(derived),
                evidence=derived,
                source_artifact=source_artifact,
            )
            classified.append(row)
        return classified

    def _persisted_candidate_metrics(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> list[WorkloadMetrics]:
        """Rebuild a score input only from clean compatible execution rows."""

        environment = str(
            self.current_environment.get("environment_fingerprint")
            if isinstance(getattr(self, "current_environment", None), dict)
            else self.discovery.get("environment_fingerprint", "")
        )
        if not environment:
            raise MissingRequiredEvidence("benchmark environment is unavailable")
        fingerprint = self._candidate_fingerprint(candidate)
        target = self.config.benchmark.repetitions_for(candidate.fidelity)
        metrics: list[WorkloadMetrics] = []
        for workload in workloads_for_fidelity(
            self.config.workloads, candidate.fidelity
        ):
            definition_fingerprint = json_fingerprint(
                self._workload_definition(workload)
            )
            rows = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=fingerprint,
                workload_definition_fingerprint=definition_fingerprint,
                benchmark_environment_fingerprint=environment,
            )
            # Repetitions are durable identities. Never modulo-cycle or fabricate
            # a missing row; required-evidence validation below fails closed.
            by_repetition: dict[int, dict[str, Any]] = {}
            for row in rows:
                repetition = int(row["repetition_index"])
                if repetition < target:
                    by_repetition[repetition] = row
            selected = [by_repetition[index] for index in sorted(by_repetition)]
            if not selected:
                continue
            metric = _aggregate_execution_rows(workload, selected)
            metric.raw["_measurement_runs"] = len(selected)
            metric.raw["_database_only_reconstruction"] = True
            metric.raw["_benchmark_definition_fingerprint"] = (
                self._benchmark_definition_fingerprint()
            )
            metrics.append(metric)
        return metrics

    def _execute_database_only_rescore(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int,
        persisted_resource: dict[str, Any],
        recovery: dict[str, Any],
    ) -> TrialOutcome:
        """Score an already-complete evidence carrier without any inference."""

        database.start_trial(self.study_id, trial_id)
        metrics = self._persisted_candidate_metrics(database, candidate)
        baseline_candidate = Candidate(
            parameters=dict(self.config.baseline),
            reason=ProposalReason.BASELINE,
            fidelity=candidate.fidelity,
        )
        baseline_metrics = {
            metric.workload: metric
            for metric in self._persisted_candidate_metrics(
                database, baseline_candidate
            )
        }
        persisted_components = dict(persisted_resource.get("score_components", {}))
        resource_factors = {
            name.removeprefix("factor:"): float(value)
            for name, value in persisted_components.items()
            if name.startswith("factor:") and isinstance(value, (int, float))
        }
        scored = score_metrics(
            metrics,
            self.config.workloads,
            baseline=baseline_metrics,
            finalist=candidate.fidelity >= Fidelity.FINALIST,
            resource_factors=resource_factors,
            latency_metric=self.config.objectives.latency.metric,
            fidelity=int(candidate.fidelity),
            outlier_policy=self.config.benchmark.outlier_policy,
            minimum_workload_coverage=(
                self.config.benchmark.minimum_comparable_workload_coverage
            ),
        )
        confidence = score_confidence(
            metrics,
            self.config.workloads,
            baseline=baseline_metrics,
            resource_factors=resource_factors,
            seed=self.config.study.seed + trial_id,
            latency_metric=self.config.objectives.latency.metric,
            confidence_level=self.config.benchmark.confidence_level,
            fidelity=int(candidate.fidelity),
            outlier_policy=self.config.benchmark.outlier_policy,
            minimum_workload_coverage=(
                self.config.benchmark.minimum_comparable_workload_coverage
            ),
        )
        workload_confidence = workload_score_confidence(
            metrics,
            self.config.workloads,
            baseline=baseline_metrics,
            seed=self.config.study.seed + trial_id,
            latency_metric=self.config.objectives.latency.metric,
            confidence_level=self.config.benchmark.confidence_level,
            fidelity=int(candidate.fidelity),
            outlier_policy=self.config.benchmark.outlier_policy,
            minimum_workload_coverage=(
                self.config.benchmark.minimum_comparable_workload_coverage
            ),
        )
        environment = str(
            self.current_environment.get("environment_fingerprint")
            if isinstance(getattr(self, "current_environment", None), dict)
            else self.discovery.get("environment_fingerprint", "")
        )
        fingerprint = self._candidate_fingerprint(candidate)
        sentinel = self._semantic_sentinel_evidence(
            database,
            candidate_fingerprint=fingerprint,
            candidate_fidelity=candidate.fidelity,
            benchmark_environment_fingerprint=environment,
        )
        disqualifications = list(scored.disqualifications)
        pending_sentinel = sentinel is None
        if pending_sentinel:
            disqualifications.append(
                "required long-context qualification has no compatible persisted evidence"
            )
        qualified = scored.qualified and not pending_sentinel
        comparison = build_comparison_evidence(
            self.config, candidate.fidelity, metrics
        )
        convergence = self._reconstruct_convergence_evidence(
            database, trial_id, persisted_resource
        )
        convergence.update(
            {
                "source": "post42-database-only-rescore",
                "new_executions_during_rescore": 0,
                "evidence_transferred_from_superseded_state": True,
            }
        )
        satisfying_execution = (
            int(sentinel["execution"]["execution_id"])
            if sentinel is not None
            else None
        )
        resource = {
            **persisted_resource,
            "score_protocol": SCORE_PROTOCOL,
            "score_reference": {
                "baseline_fingerprint": self._canonical_baseline_fingerprint(),
                "baseline_fidelity": int(candidate.fidelity),
                "comparison_signature": expected_comparison_signature(
                    self.config, candidate.fidelity
                ),
                "candidate_is_canonical_baseline": self._is_canonical_baseline(
                    candidate
                ),
            },
            "score_components": scored.components,
            "score_diagnostics": {
                "required_workload_coverage": scored.required_workload_coverage,
                "outlier_policy": scored.outlier_policy,
                "excluded_outliers": scored.excluded_outliers,
            },
            "score_confidence": {
                "estimate": confidence.estimate,
                "median": confidence.median,
                "low": confidence.low,
                "high": confidence.high,
                "repetitions": confidence.repetitions,
                "protocol": confidence.protocol or SCORE_CONFIDENCE_PROTOCOL,
                "uncertainty_kind": confidence.uncertainty_kind,
                "coverage_claim": confidence.coverage_claim,
                "confidence_level": confidence.confidence_level,
            },
            "workload_score_confidence": {
                name: {
                    "estimate": value.estimate,
                    "median": value.median,
                    "low": value.low,
                    "high": value.high,
                    "repetitions": value.repetitions,
                    "protocol": value.protocol,
                    "uncertainty_kind": value.uncertainty_kind,
                    "coverage_claim": value.coverage_claim,
                    "confidence_level": value.confidence_level,
                }
                for name, value in workload_confidence.items()
            },
            "objective_summary": objective_summary(
                metrics,
                self.config.workloads,
                latency_metric=self.config.objectives.latency.metric,
            ),
            "comparison_evidence": comparison,
            "convergence_evidence": convergence,
            "disqualifications": disqualifications,
            "long_context_sentinel": {
                **dict(persisted_resource.get("long_context_sentinel", {})),
                "incumbent_pending_sentinel": pending_sentinel,
                "qualification_exclusion": (
                    None
                    if not pending_sentinel
                    else "no compatible persisted long-context evidence"
                ),
                "semantic_evidence_reused": sentinel is not None,
                "satisfying_execution_id": satisfying_execution,
            },
            "zero_cost_rescore_recovery": {
                **recovery,
                "status": "completed",
                "completed_at": utc_now(),
                "new_workload_executions": 0,
                "new_objective_executions": 0,
                "physical_inference_cost": 0.0,
                "server_started": False,
                "artifacts_modified": False,
                "same_trial_evidence_recredited": True,
            },
        }
        outcome = TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=trial_id,
            # The original aggregates already belong to this same trial. A
            # database-only rescore must not append duplicate workload rows.
            metrics=[],
            score=scored.score,
            qualified=qualified,
            resource_summary=resource,
        )
        database.finish_trial(self.study_id, trial_id, outcome)
        database.record_qualification(
            self.study_id,
            trial_id=trial_id,
            candidate_fingerprint=fingerprint,
            state=(
                QualificationState.LONG_CONTEXT.value
                if qualified
                else QualificationState.EXPERIMENTAL.value
            ),
            passed=qualified,
            evidence={
                "protocol": "post42-database-only-rescore-v1",
                "satisfying_execution_id": satisfying_execution,
                "no_inference": True,
                "disqualifications": disqualifications,
            },
        )
        return outcome

    def _execute(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int,
    ) -> TrialOutcome:
        outcome: TrialOutcome
        validation = self.validator.validate(candidate)
        if not validation.valid:
            status = TrialStatus(validation.classification or "statically_invalid")
            outcome = TrialOutcome(
                status=status,
                trial_id=trial_id,
                error_class=validation.classification,
                error_message="; ".join(validation.reasons),
            )
            database.finish_trial(self.study_id, trial_id, outcome)
            return outcome
        memory_validation = self.validator.memory_precheck(
            candidate,
            self.optimizer.empirical_memory_model,
        )
        if not memory_validation.valid:
            outcome = TrialOutcome(
                status=TrialStatus.INFEASIBLE,
                trial_id=trial_id,
                error_class=memory_validation.classification,
                error_message="; ".join(memory_validation.reasons),
            )
            database.finish_trial(self.study_id, trial_id, outcome)
            return outcome
        reusable_metrics = self._reusable_metrics(database, candidate)
        persisted_before_execute = database.get_trial(trial_id) or {}
        persisted_resource = dict(persisted_before_execute.get("resource", {}))
        zero_cost_rescore = dict(
            persisted_resource.get("zero_cost_rescore_recovery", {})
        )
        zero_cost_rescore_active = (
            str(zero_cost_rescore.get("protocol") or "")
            == "post40-same-row-zero-cost-rescore-v1"
            and str(zero_cost_rescore.get("status") or "") == "pending"
        )
        if zero_cost_rescore_active:
            return self._execute_database_only_rescore(
                database,
                candidate,
                trial_id=trial_id,
                persisted_resource=persisted_resource,
                recovery=zero_cost_rescore,
            )
        artifact_dir = self.paths.trials / f"trial-{trial_id:06d}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        before = self._wait_for_safe_environment(candidate)
        atomic_write_json(artifact_dir / "telemetry-before.json", before)
        contamination = self._environment_rejection(before, candidate)
        if contamination:
            atomic_write_json(
                artifact_dir / "environment-blocked.json",
                {
                    "captured_at": utc_now(),
                    "reasons": contamination,
                    "retry_same_trial_id": True,
                },
            )
            database.register_artifacts(trial_id, artifact_dir)
            raise EnvironmentBusy("; ".join(contamination))
        candidate_fingerprint = self._candidate_fingerprint(candidate)
        prior_confirmation_qualified = database.has_qualification_state(
            self.study_id,
            candidate_fingerprint=candidate_fingerprint,
            states={
                QualificationState.CONFIRMATION.value,
                QualificationState.PRODUCTION.value,
            },
        )
        benchmark_environment_fingerprint = str(
            self.current_environment["environment_fingerprint"]
            if self.current_environment
            else self.discovery["environment_fingerprint"]
        )
        execution_plan: dict[str, dict[str, Any]] = {}
        trial_schedule = database.connection.execute(
            """
            SELECT schedule_target_repetitions
            FROM trials WHERE study_id=? AND id=?
            """,
            (self.study_id, trial_id),
        ).fetchone()
        scheduled_target = (
            trial_schedule["schedule_target_repetitions"] if trial_schedule is not None else None
        )
        target_repetitions = (
            int(scheduled_target)
            if isinstance(scheduled_target, int) and scheduled_target > 0
            else self.config.benchmark.repetitions_for(candidate.fidelity)
        )
        planned_workloads = list(workloads_for_fidelity(self.config.workloads, candidate.fidelity))
        sentinel_decision = self._sentinel_decision(
            database,
            candidate,
            candidate_fingerprint=candidate_fingerprint,
        )
        if sentinel_decision.run:
            database.record_sentinel_event(
                self.study_id,
                trial_id=trial_id,
                candidate_fingerprint=candidate_fingerprint,
                reason="+".join(sentinel_decision.reasons),
                status="scheduled",
                evidence={"reasons": list(sentinel_decision.reasons)},
            )
            planned_workloads.append(
                Workload(
                    name="long-context-sentinel",
                    prompt_tokens=self.config.long_context_sentinel.prompt_tokens,
                    generation_tokens=(self.config.long_context_sentinel.generation_tokens),
                    weight=0.0,
                    min_fidelity=candidate.fidelity,
                    content_profile="long-document",
                    workload_type="long_context_sentinel",
                )
            )
        for workload in planned_workloads:
            definition = self._workload_definition(workload)
            definition_fingerprint = json_fingerprint(definition)
            database.register_workload_definition(
                self.study_id,
                name=workload.name,
                fingerprint=definition_fingerprint,
                definition=definition,
            )
            existing = database.compatible_workload_executions(
                self.study_id,
                candidate_fingerprint=candidate_fingerprint,
                workload_definition_fingerprint=definition_fingerprint,
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
            fresh_schedule_reason = _fresh_measurement_schedule_reason(candidate.reason)
            if (
                candidate.reason is ProposalReason.FINALIST_CONFIRMATION
                and self.phase is PhaseName.CONFIRMATION
            ):
                fresh_schedule_reason = (
                    "baseline-anchor"
                    if self._is_canonical_baseline(candidate)
                    else "candidate-confirmation"
                )
            fresh_only = _requires_fresh_measurement(
                candidate.reason,
                workload.workload_type,
            )
            workload_target_repetitions = (
                1 if workload.workload_type == "long_context_sentinel" else target_repetitions
            )
            if fresh_only:
                persisted_schedule = [
                    row
                    for row in database.schedule_entries(
                        self.study_id,
                        self.phase.value,
                        trial_id=trial_id,
                    )
                    if str(row["workload_definition_fingerprint"]) == definition_fingerprint
                    and str(row["schedule_reason"]) == str(fresh_schedule_reason)
                ]
                pending_indices = [
                    int(row["repetition_index"])
                    for row in persisted_schedule
                    if str(row["status"]) in {"pending", "running"}
                ]
                completed_current = any(int(row["trial_id"]) == trial_id for row in existing)
                missing = (
                    pending_indices
                    if persisted_schedule
                    else [
                        database.next_workload_repetition_index(
                            self.study_id,
                            candidate_fingerprint=candidate_fingerprint,
                            workload_definition_fingerprint=definition_fingerprint,
                            benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                        )
                    ]
                )
                if completed_current:
                    missing = []
                workload_target_repetitions = 1
            else:
                missing = database.missing_repetition_indices(
                    self.study_id,
                    candidate_fingerprint=candidate_fingerprint,
                    workload_definition_fingerprint=definition_fingerprint,
                    benchmark_environment_fingerprint=benchmark_environment_fingerprint,
                    target_repetitions=workload_target_repetitions,
                )
            cache_suppression = self._cache_repeat_suppression_state(
                workload,
                existing,
                target_repetitions=workload_target_repetitions,
            )
            suppressed_missing = (
                [index for index in missing if index in cache_suppression["suppressed_indices"]]
                if cache_suppression["suppress"]
                else []
            )
            if suppressed_missing:
                missing = [index for index in missing if index not in suppressed_missing]
            execution_plan[workload.name] = {
                "definition": definition,
                "fingerprint": definition_fingerprint,
                "existing": existing,
                "same_trial_existing": [
                    row for row in existing if int(row["trial_id"]) == trial_id
                ],
                "prior_trial_existing": [
                    row for row in existing if int(row["trial_id"]) != trial_id
                ],
                "missing": missing,
                "target_repetitions": workload_target_repetitions,
                "fresh_only": fresh_only,
                "fresh_schedule_reason": fresh_schedule_reason,
                "cache_suppression": cache_suppression,
                "cache_fallback_suppressed_samples": len(suppressed_missing),
                "cache_fallback_suppressed_indices": suppressed_missing,
            }
        atomic_write_json(
            artifact_dir / "candidate.json",
            {
                "parameters": candidate.canonical_parameters(),
                "reason": candidate.reason.value,
                "fidelity": int(candidate.fidelity),
                "phase": getattr(self, "phase", PhaseName.LEGACY).value,
                "reused_workloads": {
                    name: metric.raw.get("_source_trial_id")
                    for name, metric in reusable_metrics.items()
                },
                "sample_plan": {
                    name: {
                        "compatible_existing_samples": len(plan["existing"]),
                        "same_trial_resumed_samples": len(plan["same_trial_existing"]),
                        "prior_trial_reused_samples": len(plan["prior_trial_existing"]),
                        "new_samples_required": len(plan["missing"]),
                        "target_repetitions": int(plan["target_repetitions"]),
                        "cache_fallback_suppressed_samples": int(
                            plan.get("cache_fallback_suppressed_samples", 0)
                        ),
                        "cache_fallback_suppressed_indices": list(
                            plan.get("cache_fallback_suppressed_indices", [])
                        ),
                    }
                    for name, plan in execution_plan.items()
                },
            },
        )

        reservation = None
        trial: DockerTrial | None = None
        cleanup_error: Exception | None = None
        interrupted: KeyboardInterrupt | None = None
        fatal_error: BaseException | None = None
        logs = ""
        owned_host_pid: int | None = None
        try:
            with _defer_termination_signals() as startup_signals:
                database.start_trial(self.study_id, trial_id)
                reservation = self.ports.reserve()
                trial = DockerTrial(
                    client=self.docker,
                    config=self.config,
                    capabilities=self.capabilities,
                    search_space=self.search_space,
                    study_id=self.study_id,
                    trial_id=str(trial_id),
                    candidate=candidate,
                    reservation=reservation,
                    artifact_dir=artifact_dir,
                )
            if startup_signals:
                raise KeyboardInterrupt(
                    "termination signal received while activating trial resources"
                )
            assert trial is not None
            trial.start()
            if trial.container_id:
                inspected = self.docker.inspect(trial.container_id) or {}
                raw_pid = inspected.get("State", {}).get("Pid")
                if isinstance(raw_pid, int) and raw_pid > 0:
                    owned_host_pid = raw_pid
            endpoint = EndpointClient(
                trial.endpoint, timeout=self.config.safety.startup_timeout_seconds
            )
            verification = endpoint.verify(
                alias=self.config.model.alias,
                context_size=self.config.immutable.ctx_size,
                liveness_check=trial.assert_running,
            )
            atomic_write_json(
                artifact_dir / "endpoint-verification.json",
                {
                    "model_alias": verification.model_alias,
                    "slot_count": verification.slot_count,
                    "context_size": verification.context_size,
                    "slots": verification.slots,
                    "health": verification.health,
                    "models": verification.models,
                },
            )
            metrics: list[WorkloadMetrics] = []
            telemetry_path = artifact_dir / "telemetry.jsonl"
            execution_telemetry_summaries: list[dict[str, Any]] = []
            with nullcontext():
                sentinel = endpoint.correctness_sentinel(
                    model=self.config.model.alias,
                    seed=self.config.benchmark.sampling_seed,
                    structured=False,
                )
                atomic_write_json(artifact_dir / "correctness-sentinel.json", sentinel)
                randomized_summaries, sequential_prune = self._execute_randomized_samples(
                    database,
                    candidate,
                    trial_id=trial_id,
                    trial=trial,
                    endpoint=endpoint,
                    artifact_dir=artifact_dir,
                    candidate_fingerprint=candidate_fingerprint,
                    benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                    execution_plan=execution_plan,
                    planned_workloads=planned_workloads,
                    trial_telemetry_path=telemetry_path,
                    deferred_sentinel_reasons=sentinel_decision.reasons,
                )
                execution_telemetry_summaries.extend(randomized_summaries)
                sentinel_deferred_skipped = any(
                    workload.workload_type == "long_context_sentinel"
                    and int(
                        execution_plan[workload.name].get(
                            "deferred_gate_skipped_samples", 0
                        )
                    )
                    > 0
                    for workload in planned_workloads
                )
                if (
                    sequential_prune is not None
                    and sequential_prune.prune
                    and sentinel_decision.run
                ):
                    database.record_sentinel_event(
                        self.study_id,
                        trial_id=trial_id,
                        candidate_fingerprint=candidate_fingerprint,
                        reason="+".join(sentinel_decision.reasons),
                        status="skipped",
                        scheduled=True,
                        completed=False,
                        evidence={
                            "reason": "candidate sequentially pruned before deferred sentinel",
                            "prune_mode": sequential_prune.mode,
                            "prune_reason": sequential_prune.reason,
                        },
                    )
                execution_protocol_contracts = (
                    resolve_benchmark_protocol_contracts(
                        self.config,
                        candidate.fidelity,
                        discovery=self.discovery,
                        benchy=self.benchy,
                        tokenizer_path=self.tokenizer,
                    )
                    if any(workload.is_near_full for workload in planned_workloads)
                    else {}
                )
                for workload in planned_workloads:
                    plan = execution_plan[workload.name]
                    existing_rows = list(plan["existing"])
                    missing_indices = list(plan["missing"])
                    reused = reusable_metrics.get(workload.name)
                    if reused is not None and not existing_rows:
                        metrics.append(reused)
                        continue
                    prompt_tokens = workload.prompt_tokens
                    near_full_calculation: dict[str, Any] | None = None
                    if workload.is_near_full:
                        tokenizer_manifest = self.discovery.get("tokenizer_policy", {})
                        if (
                            not tokenizer_manifest.get("resolved")
                            or not tokenizer_manifest.get("manifest_fingerprint")
                            or not Path(str(tokenizer_manifest.get("value", ""))).is_dir()
                        ):
                            raise VerificationError(
                                "near-full workload requires a verified immutable local "
                                "tokenizer snapshot"
                            )
                        contract = execution_protocol_contracts.get(workload.name)
                        if contract is None or contract.workload_prompt_tokens is None:
                            raise VerificationError(
                                "near-full workload is missing its resolved immutable protocol contract"
                            )
                        prompt_tokens = int(contract.workload_prompt_tokens)
                        near_full_calculation = {
                            "protocol": PHYSICAL_COST_PROTOCOL,
                            "source": "immutable-tokenizer-template-contract",
                            "context_size": self.config.immutable.ctx_size,
                            "requested_generation_tokens": workload.generation_tokens,
                            "required_special_tokens": (
                                self.config.near_full_context.required_special_tokens
                            ),
                            "safety_margin_tokens": (
                                self.config.near_full_context.safety_margin_tokens
                            ),
                            "target_utilization": (
                                workload.target_utilization
                                or self.config.near_full_context.target_utilization
                            ),
                            "maximum_prompt_tokens": prompt_tokens,
                            "benchmark_protocol_contract": contract.to_dict(),
                        }
                    effective = replace(
                        workload,
                        prompt_tokens=prompt_tokens,
                        new_prompt_tokens=(
                            workload.effective_new_prompt_tokens
                            if workload.cache_reuse_expected
                            else prompt_tokens
                        ),
                    )
                    effective_prompt_tokens = effective.effective_new_prompt_tokens
                    for repetition_index in missing_indices:
                        stem = (
                            f"{workload.name}.r{repetition_index:04d}.trial{trial_id:06d}."
                            f"attempt-{uuid4().hex}"
                        )
                        raw_relative = str(
                            (artifact_dir / "benchmarks" / f"{stem}.benchy.json").relative_to(
                                self.paths.root
                            )
                        )
                        execution_id = database.start_workload_execution(
                            self.study_id,
                            trial_id=trial_id,
                            phase_id=self.phase.value,
                            candidate_fingerprint=candidate_fingerprint,
                            workload_definition_fingerprint=str(plan["fingerprint"]),
                            benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                            fidelity_requested=int(candidate.fidelity),
                            repetition_index=repetition_index,
                            randomization_block=(repetition_index // max(1, target_repetitions)),
                            prompt_tokens_requested=prompt_tokens,
                            generation_tokens_requested=workload.generation_tokens,
                            raw_artifact_path=raw_relative,
                        )
                        sample_telemetry_path = (
                            artifact_dir / "telemetry" / f"{stem}.telemetry.jsonl"
                        )
                        sample_telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                        sample_before = capture_telemetry(trial.container_id)
                        fallback_execution_finalized = False
                        try:
                            with TelemetrySampler(
                                sample_telemetry_path,
                                container_id=trial.container_id,
                                interval_seconds=(
                                    self.config.benchmark.telemetry_sample_interval_seconds
                                ),
                            ):
                                sample = self.benchy.run(
                                    endpoint=trial.endpoint,
                                    model=self.config.model.alias,
                                    workload=effective,
                                    prompt_tokens=effective_prompt_tokens,
                                    fidelity=candidate.fidelity,
                                    artifact_dir=artifact_dir / "benchmarks",
                                    timeout_seconds=(self.config.safety.request_timeout_seconds),
                                    tokenizer=self.tokenizer,
                                    book_url=self.dataset_url,
                                    runs_override=1,
                                    artifact_stem=stem,
                                )
                            sample_after = capture_telemetry(trial.container_id)
                            _merge_telemetry_artifact(sample_telemetry_path, telemetry_path)
                            sample_telemetry = summarize_execution_telemetry(
                                sample_telemetry_path,
                                before=sample_before,
                                after=sample_after,
                            )
                            execution_telemetry_summaries.append(sample_telemetry)
                            sample.raw["_repetition_index"] = repetition_index
                            sample.raw["_execution_id"] = execution_id
                            sample.raw["_phase_id"] = self.phase.value
                            sample.raw["_fidelity_requested"] = int(candidate.fidelity)
                            if near_full_calculation is not None:
                                qualification = qualify_near_full_context(
                                    context_size=self.config.immutable.ctx_size,
                                    target_prompt_tokens=prompt_tokens,
                                    actual_prompt_tokens=sample.prompt_tokens_actual or 0,
                                    actual_generation_tokens=sample.generated_tokens or 0,
                                    non_prompt_runtime_overhead=(
                                        (template_overhead or 0)
                                        + self.config.near_full_context.required_special_tokens
                                    ),
                                    absolute_tolerance_tokens=(
                                        self.config.near_full_context.absolute_tolerance_tokens
                                    ),
                                    relative_tolerance=(
                                        self.config.near_full_context.relative_tolerance
                                    ),
                                    prompt_truncated=_reported_truth(
                                        sample.raw, "truncated", "prompt_truncated"
                                    ),
                                    context_shifted=_reported_truth(
                                        sample.raw, "context_shift", "context_shifted"
                                    ),
                                )
                                sample.raw["near_full_calculation"] = {
                                    **near_full_calculation,
                                    "actual_prompt_tokens": sample.prompt_tokens_actual,
                                    "actual_generated_tokens": sample.generated_tokens,
                                }
                                sample.raw["near_full_qualification"] = {
                                    **near_full_calculation,
                                    **qualification.to_dict(),
                                    "template_overhead_tokens": template_overhead,
                                    "special_token_overhead": (
                                        self.config.near_full_context.required_special_tokens
                                    ),
                                    "generation_reserve_tokens": (workload.generation_tokens),
                                    "safety_margin_tokens": (
                                        self.config.near_full_context.safety_margin_tokens
                                    ),
                                }
                                if not qualification.qualification_passed:
                                    sample.correctness_passed = False
                                    sample.correctness_failure_reason = (
                                        "near-full-context qualification failed"
                                    )
                            if workload.cache_reuse_expected:
                                sample.raw["cache_validation_pending"] = True
                                sample.raw["cache_validation_failure"] = (
                                    "workload requested prefix-cache reuse, but the "
                                    "configured evidence policy was not satisfied"
                                )
                            database.finish_workload_execution(
                                execution_id,
                                sample,
                                telemetry=sample_telemetry,
                                raw_telemetry_artifact=str(
                                    sample_telemetry_path.relative_to(self.paths.root)
                                ),
                                server_log_artifact=str(
                                    (artifact_dir / "server.log").relative_to(self.paths.root)
                                ),
                            )
                            fallback_execution_finalized = True
                            if not sample.correctness_passed:
                                raise CorrectnessError(
                                    sample.correctness_failure_reason
                                    or f"benchmark correctness gate failed for {workload.name}"
                                )
                        except Exception as exc:
                            if not fallback_execution_finalized:
                                sample_after = capture_telemetry(trial.container_id)
                                _merge_telemetry_artifact(sample_telemetry_path, telemetry_path)
                                sample_telemetry = summarize_execution_telemetry(
                                    sample_telemetry_path,
                                    before=sample_before,
                                    after=sample_after,
                                )
                                execution_telemetry_summaries.append(sample_telemetry)
                                database.fail_workload_execution(
                                    execution_id,
                                    status="failed",
                                    reason=f"{type(exc).__name__}: {exc}",
                                    telemetry=sample_telemetry,
                                    raw_telemetry_artifact=str(
                                        sample_telemetry_path.relative_to(self.paths.root)
                                    ),
                                    server_log_artifact=str(
                                        (artifact_dir / "server.log").relative_to(self.paths.root)
                                    ),
                                )
                            raise
                    rows = database.compatible_workload_executions(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                        workload_definition_fingerprint=str(plan["fingerprint"]),
                        benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                    )
                    if (
                        not rows
                        and (
                            int(plan.get("sequentially_skipped_samples", 0)) > 0
                            or int(plan.get("deferred_gate_skipped_samples", 0)) > 0
                        )
                        and workload.workload_type == "long_context_sentinel"
                    ):
                        # The sentinel is a zero-weight gate.  A sequentially pruned
                        # candidate must not be forced to execute it later through the
                        # fallback path, and no empty aggregate should be fabricated.
                        continue
                    scoring_rows = (
                        [row for row in rows if int(row["trial_id"]) == trial_id]
                        if plan.get("fresh_only")
                        else rows
                    )
                    metric = _aggregate_execution_rows(workload, scoring_rows)
                    metric.raw["_measurement_runs"] = len(scoring_rows)
                    prior_existing_rows = [
                        row for row in existing_rows if int(row["trial_id"]) != trial_id
                    ]
                    same_trial_existing_rows = [
                        row for row in existing_rows if int(row["trial_id"]) == trial_id
                    ]
                    metric.raw["_prior_trial_execution_count"] = len(
                        prior_existing_rows
                    )
                    metric.raw["_same_trial_resumed_execution_count"] = len(
                        same_trial_existing_rows
                    )
                    metric.raw["_benchmark_definition_fingerprint"] = (
                        self._benchmark_definition_fingerprint()
                    )
                    database.recompute_workload_aggregate(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                        workload_definition_fingerprint=str(plan["fingerprint"]),
                        benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                        confidence=self.config.benchmark.confidence_level,
                        outlier_policy=self.config.benchmark.outlier_policy,
                    )
                    if prior_existing_rows and not plan.get("fresh_only"):
                        database.record_reuse(
                            self.study_id,
                            phase_id=self.phase.value,
                            source_trial_id=int(prior_existing_rows[-1]["trial_id"]),
                            candidate_fingerprint=candidate_fingerprint,
                            fidelity=int(candidate.fidelity),
                            kind="execution_reused",
                            target_trial_id=trial_id,
                            detail={
                                "workload": workload.name,
                                "executions_reused": len(prior_existing_rows),
                                "same_trial_executions_resumed": len(
                                    same_trial_existing_rows
                                ),
                                "new_executions_added": int(
                                    plan.get(
                                        "executed_new_samples",
                                        plan.get("scheduled_new_samples", len(missing_indices)),
                                    )
                                ),
                                "target_repetitions": target_repetitions,
                            },
                        )
                    if (
                        self.config.benchmark.run_content_probes
                        and prompt_tokens <= self.config.benchmark.content_probe_max_prompt_tokens
                    ):
                        probe_prompt, probe_tokens = build_token_sized_text(
                            endpoint,
                            workload.content_profile,
                            prompt_tokens,
                        )
                        probe = run_content_probe(
                            endpoint=trial.endpoint,
                            model=self.config.model.alias,
                            prompt=probe_prompt,
                            generation_tokens=min(
                                workload.generation_tokens,
                                self.config.benchmark.content_probe_generation_tokens,
                            ),
                            seed=self.config.benchmark.sampling_seed,
                            timeout_seconds=self.config.safety.request_timeout_seconds,
                        )
                        metric.raw["content_probe"] = {
                            **probe.to_dict(),
                            "source_profile": workload.content_profile,
                            "server_tokenized_prompt": probe_tokens,
                        }
                        proposed, accepted = _speculation_counts(probe.timings)
                        metric.mtp_proposed = proposed
                        metric.mtp_accepted = accepted
                    metrics.append(metric)
                    if workload.name == "long-context-sentinel":
                        database.record_sentinel_event(
                            self.study_id,
                            trial_id=trial_id,
                            candidate_fingerprint=candidate_fingerprint,
                            reason="+".join(sentinel_decision.reasons),
                            status=("completed" if metric.correctness_passed else "failed"),
                            completed=True,
                            result_fingerprint=json_fingerprint(metric.raw),
                            evidence={
                                "passed": metric.correctness_passed,
                                "execution_ids": metric.raw.get("execution_ids", []),
                            },
                        )
                    if workload.content_profile == "code-json":
                        endpoint.correctness_sentinel(
                            model=self.config.model.alias,
                            seed=self.config.benchmark.sampling_seed,
                            structured=True,
                        )
            provisional_baseline = self._baseline_metrics(
                database,
                candidate=candidate,
                current_metrics=metrics,
            )
            provisional_score = score_metrics(
                metrics,
                self.config.workloads,
                baseline=provisional_baseline,
                finalist=candidate.fidelity >= Fidelity.FINALIST,
                latency_metric=self.config.objectives.latency.metric,
                fidelity=int(candidate.fidelity),
                outlier_policy=self.config.benchmark.outlier_policy,
                minimum_workload_coverage=(
                    self.config.benchmark.minimum_comparable_workload_coverage
                ),
            )
            provisional_comparison_signature = expected_comparison_signature(
                self.config,
                candidate.fidelity,
            )
            prior_scores = [
                float(row["score"])
                for row in database.list_trials(
                    self.study_id,
                    statuses=[
                        TrialStatus.COMPLETED,
                        TrialStatus.PROMOTED,
                    ],
                )
                if int(row.get("fidelity", -1)) == int(candidate.fidelity)
                and isinstance(row.get("score"), (int, float))
                and math.isfinite(float(row["score"]))
                and not bool(row.get("diagnostic_only"))
                and trial_comparison_signature(self.config, row)
                == provisional_comparison_signature
            ]
            incumbent_threshold = 1 + (
                self.config.optimizer.practical_improvement_percent / 100
            )
            became_new_incumbent = (
                False
                if sequential_prune is not None and sequential_prune.prune
                else (
                    provisional_score.score > max(prior_scores) * incumbent_threshold
                    if prior_scores
                    else bool(metrics)
                )
            )
            telemetry_summary = _aggregate_execution_telemetry(execution_telemetry_summaries)
            memory_boundary = assess_memory_boundary(
                telemetry_summary,
                vram_headroom_threshold_mib=(
                    self.config.long_context_sentinel.memory_boundary_headroom_mib
                ),
                maximum_host_ram_gib=self.config.safety.max_host_ram_gib,
            )
            post_score_reasons: list[str] = []
            if (
                self.config.long_context_sentinel.enabled
                and self.config.long_context_sentinel.run_for_new_incumbent
                and became_new_incumbent
                and (not sentinel_decision.run or sentinel_deferred_skipped)
            ):
                post_score_reasons.append("new-incumbent")
            if (
                self.config.long_context_sentinel.enabled
                and memory_boundary.near_memory_boundary
                and (not sentinel_decision.run or sentinel_deferred_skipped)
                and not (sequential_prune is not None and sequential_prune.prune)
            ):
                post_score_reasons.append("memory-feasibility-boundary")
            incumbent_pending_sentinel = bool(post_score_reasons)
            post_score_sentinel: WorkloadMetrics | None = None
            post_score_sentinel_budget: dict[str, Any] | None = None
            if post_score_reasons:
                reusable_post_score_sentinel = self._semantic_sentinel_evidence(
                    database,
                    candidate_fingerprint=candidate_fingerprint,
                    candidate_fidelity=candidate.fidelity,
                    benchmark_environment_fingerprint=(
                        benchmark_environment_fingerprint
                    ),
                )
                post_score_cost = (
                    0.0
                    if reusable_post_score_sentinel is not None
                    else self._incremental_sentinel_physical_cost(database, candidate)
                )
                sentinel_fits, post_score_sentinel_budget = self._additional_cost_fits_budget(
                    database,
                    post_score_cost,
                    candidate=candidate,
                )
                if sentinel_fits:
                    post_score_sentinel = self._run_post_score_sentinel(
                        database,
                        candidate,
                        trial_id=trial_id,
                        trial=trial,
                        candidate_fingerprint=candidate_fingerprint,
                        benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                        artifact_dir=artifact_dir,
                        reasons=tuple(post_score_reasons),
                        telemetry_summaries=execution_telemetry_summaries,
                    )
                    metrics.append(post_score_sentinel)
                    incumbent_pending_sentinel = False
                else:
                    database.record_sentinel_event(
                        self.study_id,
                        trial_id=trial_id,
                        candidate_fingerprint=candidate_fingerprint,
                        reason="+".join(post_score_reasons),
                        status="deferred-budget",
                        scheduled=False,
                        completed=False,
                        evidence={
                            "reasons": list(post_score_reasons),
                            "budget": post_score_sentinel_budget,
                            "hard_cap": True,
                        },
                    )
            logs = trial.capture_logs()
            self._classify_trial_cache_evidence(
                database,
                trial_id=trial_id,
                server_log_text=logs,
                source_artifact=str(
                    (artifact_dir / "server.log").relative_to(self.paths.root)
                ),
            )
            # Replace only the in-memory cache-specific aggregate. Raw execution
            # rows stay immutable; the attached v2 overlay controls scoring.
            for index, metric in enumerate(metrics):
                workload = next(
                    (
                        item
                        for item in planned_workloads
                        if item.name == metric.workload
                    ),
                    None,
                )
                plan = execution_plan.get(metric.workload)
                if (
                    workload is None
                    or plan is None
                    or not workload.cache_reuse_expected
                ):
                    continue
                rows = database.compatible_workload_executions(
                    self.study_id,
                    candidate_fingerprint=candidate_fingerprint,
                    workload_definition_fingerprint=str(plan["fingerprint"]),
                    benchmark_environment_fingerprint=(
                        benchmark_environment_fingerprint
                    ),
                )
                scoring_rows = (
                    [row for row in rows if int(row["trial_id"]) == trial_id]
                    if plan.get("fresh_only")
                    else rows
                )
                refreshed = _aggregate_execution_rows(workload, scoring_rows)
                refreshed.raw["_measurement_runs"] = len(scoring_rows)
                refreshed.raw["_benchmark_definition_fingerprint"] = (
                    self._benchmark_definition_fingerprint()
                )
                metrics[index] = refreshed
            restart_validation: dict[str, Any] = {"required": False, "passed": None}
            stress_validation: dict[str, Any] = {"required": False, "passed": None}
            if self.phase in {PhaseName.CONFIRMATION, PhaseName.STRESS}:
                trial.cleanup()
                released = capture_telemetry()
                release_error = self._gpu_release_error(before, released, candidate)
                if release_error:
                    raise CleanupError(
                        "primary finalist container did not release VRAM before restart: "
                        + release_error
                    )
                if self.phase is PhaseName.STRESS:
                    stress_validation, restart_logs = self._run_stress_validation(
                        database,
                        candidate,
                        trial_id=trial_id,
                        candidate_fingerprint=candidate_fingerprint,
                        baseline_telemetry=before,
                        artifact_dir=artifact_dir / "stress-validation",
                    )
                    restart_validation = {
                        "required": True,
                        "passed": stress_validation.get("restart_reproduction_passed"),
                        "restart_cycles": stress_validation.get("restart_cycles"),
                    }
                else:
                    restart_validation, restart_logs = self._run_restart_validation(
                        candidate,
                        trial_id=trial_id,
                        artifact_dir=artifact_dir / "restart-validation",
                    )
                logs += "\n" + restart_logs
            mtp_evidence = _mtp_evidence(candidate, verification.slots, logs, metrics)
            baseline_metrics = self._baseline_metrics(
                database,
                candidate=candidate,
                current_metrics=metrics,
            )
            telemetry_summary = _aggregate_execution_telemetry(execution_telemetry_summaries)
            gpu_interference = self._trial_gpu_interference(
                telemetry_path,
                before=before,
                candidate=candidate,
                owned_host_pid=owned_host_pid,
            )
            resource_factors, resource_violations = self._resource_assessment(
                telemetry_summary,
                candidate,
                before=before,
            )
            if gpu_interference["contaminated"]:
                contamination_reason = (
                    "external GPU process appeared during the benchmark: "
                    + canonical_json(gpu_interference.get("unexpected_pids", {}))
                )
                invalidated = 0
                affected_workloads: set[str] = set()
                per_execution: list[dict[str, Any]] = []
                for execution in database.trial_workload_executions(self.study_id, trial_id):
                    if execution.get("status") != "completed":
                        continue
                    artifact = execution.get("raw_telemetry_artifact")
                    if not isinstance(artifact, str) or not artifact:
                        continue
                    execution_path = self.paths.root / artifact
                    detail = self._trial_gpu_interference(
                        execution_path,
                        before=before,
                        candidate=candidate,
                        owned_host_pid=owned_host_pid,
                    )
                    if not detail["contaminated"]:
                        continue
                    execution_reason = (
                        "external GPU process appeared during this workload execution: "
                        + canonical_json(detail.get("unexpected_pids", {}))
                    )
                    if database.invalidate_workload_execution_for_contamination(
                        self.study_id,
                        int(execution["execution_id"]),
                        reason=execution_reason,
                    ):
                        invalidated += 1
                        affected_workloads.add(
                            str(execution["workload_definition_fingerprint"])
                        )
                        per_execution.append(
                            {
                                "execution_id": int(execution["execution_id"]),
                                "workload_definition_fingerprint": str(
                                    execution["workload_definition_fingerprint"]
                                ),
                                "repetition_index": int(execution["repetition_index"]),
                                "unexpected_pids": detail.get("unexpected_pids", {}),
                            }
                        )
                gpu_interference["invalidated_execution_count"] = invalidated
                gpu_interference["contaminated_executions"] = per_execution
                for fingerprint in affected_workloads:
                    database.recompute_workload_aggregate(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                        workload_definition_fingerprint=fingerprint,
                        benchmark_environment_fingerprint=(benchmark_environment_fingerprint),
                        confidence=self.config.benchmark.confidence_level,
                        outlier_policy=self.config.benchmark.outlier_policy,
                    )
                # Even when the process appeared only between atomic executions, the
                # trial is resource-contaminated, but clean executions remain reusable.
                resource_violations.append(contamination_reason)
            scored = score_metrics(
                metrics,
                self.config.workloads,
                baseline=baseline_metrics,
                finalist=candidate.fidelity >= Fidelity.FINALIST,
                resource_factors=resource_factors,
                latency_metric=self.config.objectives.latency.metric,
                fidelity=int(candidate.fidelity),
                outlier_policy=self.config.benchmark.outlier_policy,
                minimum_workload_coverage=(
                    self.config.benchmark.minimum_comparable_workload_coverage
                ),
            )
            confidence = score_confidence(
                metrics,
                self.config.workloads,
                baseline=baseline_metrics,
                resource_factors=resource_factors,
                seed=self.config.study.seed + trial_id,
                latency_metric=self.config.objectives.latency.metric,
                confidence_level=self.config.benchmark.confidence_level,
                fidelity=int(candidate.fidelity),
                outlier_policy=self.config.benchmark.outlier_policy,
                minimum_workload_coverage=(
                    self.config.benchmark.minimum_comparable_workload_coverage
                ),
            )
            workload_confidence = workload_score_confidence(
                metrics,
                self.config.workloads,
                baseline=baseline_metrics,
                seed=self.config.study.seed + trial_id,
                latency_metric=self.config.objectives.latency.metric,
                confidence_level=self.config.benchmark.confidence_level,
                fidelity=int(candidate.fidelity),
                outlier_policy=self.config.benchmark.outlier_policy,
                minimum_workload_coverage=(
                    self.config.benchmark.minimum_comparable_workload_coverage
                ),
            )
            objectives = objective_summary(
                metrics,
                self.config.workloads,
                latency_metric=self.config.objectives.latency.metric,
            )
            qualified = scored.qualified
            disqualifications = [*scored.disqualifications, *resource_violations]
            if incumbent_pending_sentinel:
                qualified = False
                disqualifications.append(
                    "required post-score long-context sentinel deferred by normalized-cost hard cap"
                )
            if sequential_prune is not None and sequential_prune.prune:
                qualified = False
                disqualifications.append(
                    f"sequential pruning: {sequential_prune.reason or sequential_prune.mode}"
                )
            if post_score_sentinel is not None and not post_score_sentinel.correctness_passed:
                qualified = False
                disqualifications.append(
                    "post-score long-context sentinel failed; provisional incumbent revoked"
                )
            if (
                candidate.fidelity >= Fidelity.FINALIST
                and _mtp_is_required(self.config, self.capabilities)
                and not mtp_evidence["verified"]
            ):
                qualified = False
                disqualifications.append(
                    "required MTP could not be verified from persisted evidence"
                )
            if self.phase is PhaseName.STRESS and not bool(stress_validation.get("passed")):
                qualified = False
                disqualifications.append("configured sustained stress policy did not pass")
            terminal_status = (
                TrialStatus.PRUNED
                if (
                    (sequential_prune is not None and sequential_prune.prune)
                    or (
                        post_score_sentinel is not None
                        and not post_score_sentinel.correctness_passed
                    )
                )
                else TrialStatus.COMPLETED
            )
            if any("temperature" in item for item in resource_violations):
                terminal_status = TrialStatus.THERMAL_VIOLATION
                qualified = False
            elif resource_violations:
                terminal_status = TrialStatus.RESOURCE_VIOLATION
                qualified = False
            completed_sentinel_count = sum(
                1 for metric in metrics if metric.workload == "long-context-sentinel"
            )
            sentinel_normalized_cost = (
                completed_sentinel_count
                * _normalized_sentinel_cost(self.config, candidate.fidelity)
            )
            sentinel_avoided_cost = sum(
                _normalized_sentinel_cost(self.config, candidate.fidelity)
                for metric in metrics
                if metric.workload == "long-context-sentinel"
                and int(metric.raw.get("_prior_trial_execution_count", 0)) > 0
            )
            sequentially_skipped_executions = sum(
                int(plan.get("sequentially_skipped_samples", 0))
                for plan in execution_plan.values()
            )
            comparison_evidence = build_comparison_evidence(
                self.config,
                candidate.fidelity,
                metrics,
                sequentially_pruned=(
                    sequential_prune is not None and sequential_prune.prune
                ),
                executions_skipped=sequentially_skipped_executions,
            )
            fresh_total_executions = sum(
                int(
                    execution_plan[workload.name].get(
                        "executed_new_samples",
                        execution_plan[workload.name].get(
                            "scheduled_new_samples",
                            len(execution_plan[workload.name]["missing"]),
                        ),
                    )
                )
                for workload in planned_workloads
            )
            fresh_objective_executions = sum(
                int(
                    execution_plan[workload.name].get(
                        "executed_new_samples",
                        execution_plan[workload.name].get(
                            "scheduled_new_samples",
                            len(execution_plan[workload.name]["missing"]),
                        ),
                    )
                )
                for workload in planned_workloads
                if workload.workload_type != "long_context_sentinel"
                and float(workload.weight) > 0.0
            )
            convergence_evidence = {
                "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
                "fresh_objective_executions": fresh_objective_executions,
                "fresh_total_executions": fresh_total_executions,
                "eligible": fresh_objective_executions > 0,
                "source": "trial-execution-plan",
            }
            if zero_cost_rescore_active:
                # The source row owns the original fresh executions.  They were
                # never admitted as convergence/racing evidence because scoring
                # failed before a baseline existed.  Re-credit those *same-row*
                # executions exactly once now; do not pretend the rescore created
                # new samples.
                convergence_evidence = self._reconstruct_convergence_evidence(
                    database, trial_id, persisted_resource
                )
                convergence_evidence.update(
                    {
                        "source": "post40-same-row-zero-cost-rescore",
                        "new_executions_during_rescore": fresh_total_executions,
                        "evidence_transferred_from_superseded_state": True,
                    }
                )
            outcome = TrialOutcome(
                status=terminal_status,
                trial_id=trial_id,
                metrics=metrics,
                score=scored.score,
                qualified=qualified,
                resource_summary={
                    "score_protocol": SCORE_PROTOCOL,
                    "comparison_evidence": comparison_evidence,
                    "convergence_evidence": convergence_evidence,
                    "zero_cost_rescore_recovery": (
                        {
                            **zero_cost_rescore,
                            "status": "completed",
                            "completed_at": utc_now(),
                            "new_workload_executions": fresh_total_executions,
                            "new_objective_executions": fresh_objective_executions,
                            "same_trial_evidence_recredited": True,
                            "original_failure_cost_accounting": persisted_resource.get(
                                "failure_cost_accounting"
                            ),
                            "original_baseline_prerequisite_recovery": persisted_resource.get(
                                "baseline_prerequisite_recovery"
                            ),
                        }
                        if zero_cost_rescore_active
                        else None
                    ),
                    "score_reference": {
                        "baseline_fingerprint": self._canonical_baseline_fingerprint(),
                        "baseline_fidelity": int(candidate.fidelity),
                        "comparison_signature": expected_comparison_signature(
                            self.config, candidate.fidelity
                        ),
                        "candidate_is_canonical_baseline": self._is_canonical_baseline(candidate),
                    },
                    "score_components": scored.components,
                    "score_confidence": {
                        "estimate": confidence.estimate,
                        "median": confidence.median,
                        "low": confidence.low,
                        "high": confidence.high,
                        "repetitions": confidence.repetitions,
                        "protocol": confidence.protocol or SCORE_CONFIDENCE_PROTOCOL,
                        "uncertainty_kind": confidence.uncertainty_kind,
                        "coverage_claim": confidence.coverage_claim,
                        "confidence_level": confidence.confidence_level,
                    },
                    "objective_summary": objectives,
                    "workload_score_confidence": {
                        name: {
                            "median": value.median,
                            "low": value.low,
                            "high": value.high,
                            "repetitions": value.repetitions,
                            "estimate": value.estimate,
                            "protocol": value.protocol,
                            "uncertainty_kind": value.uncertainty_kind,
                            "coverage_claim": value.coverage_claim,
                            "confidence_level": value.confidence_level,
                        }
                        for name, value in workload_confidence.items()
                    },
                    "disqualifications": disqualifications,
                    "mtp_evidence": mtp_evidence,
                    "restart_validation": restart_validation,
                    "stress_validation": stress_validation,
                    "telemetry": telemetry_summary,
                    "gpu_interference": gpu_interference,
                    "sequential_pruning": (
                        {
                            "pruned": sequential_prune.prune,
                            "mode": sequential_prune.mode,
                            "reason": sequential_prune.reason,
                            "candidate_confidence": (
                                sequential_prune.candidate_confidence.__dict__
                                if sequential_prune.candidate_confidence is not None
                                else None
                            ),
                            "incumbent_confidence": (
                                sequential_prune.incumbent_confidence.__dict__
                                if sequential_prune.incumbent_confidence is not None
                                else None
                            ),
                            "objective_lane": sequential_prune.objective_lane,
                            "candidate_objective": sequential_prune.candidate_objective,
                            "reference_objective": sequential_prune.reference_objective,
                            "executions_skipped": sum(
                                int(plan.get("sequentially_skipped_samples", 0))
                                for plan in execution_plan.values()
                            ),
                        }
                        if sequential_prune is not None
                        else {
                            "pruned": False,
                            "mode": None,
                            "reason": None,
                            "candidate_confidence": None,
                            "incumbent_confidence": None,
                            "objective_lane": None,
                            "candidate_objective": None,
                            "reference_objective": None,
                            "executions_skipped": 0,
                        }
                    ),
                    "environment_wait_seconds": float(before.get("environment_wait_seconds", 0.0)),
                    "cooldown_seconds": (
                        float(before.get("cooldown_seconds", 0.0))
                        + float(stress_validation.get("cooldown_seconds", 0.0))
                    ),
                    "workload_reuse": {
                        "reused": len(reusable_metrics),
                        "measured": len(metrics) - len(reusable_metrics),
                        "executions_reused": sum(
                            len(plan["prior_trial_existing"])
                            for plan in execution_plan.values()
                            if not plan.get("fresh_only")
                        ),
                        "executions_resumed": sum(
                            len(plan["same_trial_existing"])
                            for plan in execution_plan.values()
                            if not plan.get("fresh_only")
                        ),
                        "new_executions_added": sum(
                            int(
                                plan.get(
                                    "executed_new_samples",
                                    plan.get("scheduled_new_samples", len(plan["missing"])),
                                )
                            )
                            for plan in execution_plan.values()
                        ),
                        "new_objective_executions_added": fresh_objective_executions,
                        "duplicate_executions_avoided": sum(
                            len(plan["prior_trial_existing"])
                            for plan in execution_plan.values()
                            if not plan.get("fresh_only")
                        ),
                        "sources": {
                            name: metric.raw.get("_source_trial_id")
                            for name, metric in reusable_metrics.items()
                        },
                    },
                    "long_context_sentinel": {
                        "scheduled": sentinel_decision.run,
                        "deferred_and_skipped": bool(
                            sentinel_decision.run
                            and (
                                sentinel_deferred_skipped
                                or (sequential_prune is not None and sequential_prune.prune)
                            )
                        ),
                        "deferred_gate_skipped": sentinel_deferred_skipped,
                        "reasons": list(sentinel_decision.reasons),
                        "branch_fingerprint": sentinel_decision.branch_fingerprint,
                        "post_score_reasons": post_score_reasons,
                        "post_score_completed": post_score_sentinel is not None,
                        "post_score_passed": (
                            post_score_sentinel.correctness_passed
                            if post_score_sentinel is not None
                            else None
                        ),
                        "qualification_exclusion": (
                            "long-context sentinel failed"
                            if post_score_sentinel is not None
                            and not post_score_sentinel.correctness_passed
                            else (
                                "long-context sentinel deferred by normalized-cost hard cap"
                                if incumbent_pending_sentinel
                                else None
                            )
                        ),
                        "post_score_budget": post_score_sentinel_budget,
                        "incumbent_pending_sentinel": incumbent_pending_sentinel,
                        "candidate_became_apparent_incumbent": became_new_incumbent,
                        "candidate_became_meaningful_incumbent": became_new_incumbent,
                        "meaningful_improvement_fraction": incumbent_threshold - 1,
                        "memory_boundary": memory_boundary.__dict__,
                    },
                    "normalized_cost_planned": normalized_fidelity_cost(
                        self.config,
                        candidate.fidelity,
                    )
                    + sentinel_normalized_cost,
                    "normalized_cost_protocol": _NORMALIZED_COST_PROTOCOL,
                    "normalized_cost_long_context_sentinel": sentinel_normalized_cost,
                    "normalized_cost_long_context_sentinel_avoided": (
                        sentinel_avoided_cost
                    ),
                    "normalized_cost_avoided": sum(
                        normalized_workload_cost(
                            self.config,
                            candidate.fidelity,
                            workload,
                        )
                        for workload in self.config.workloads
                        if workload.name in reusable_metrics
                    )
                    + sum(
                        normalized_workload_cost(
                            self.config,
                            candidate.fidelity,
                            workload,
                        )
                        * min(
                            target_repetitions,
                            len(execution_plan[workload.name]["prior_trial_existing"]),
                        )
                        / target_repetitions
                        for workload in self.config.workloads
                        if workload.name in execution_plan
                        and workload.name not in reusable_metrics
                        and not execution_plan[workload.name].get("fresh_only")
                    )
                    + sum(
                        normalized_workload_cost(
                            self.config,
                            candidate.fidelity,
                            workload,
                        )
                        * min(
                            target_repetitions,
                            int(
                                execution_plan[workload.name].get(
                                    "sequentially_skipped_samples", 0
                                )
                            ),
                        )
                        / target_repetitions
                        for workload in self.config.workloads
                        if workload.name in execution_plan
                        and workload.name not in reusable_metrics
                    )
                    + sentinel_avoided_cost,
                },
            )
            outcome.resource_summary["normalized_cost_actual"] = max(
                0.0,
                float(outcome.resource_summary["normalized_cost_planned"])
                - float(outcome.resource_summary["normalized_cost_avoided"]),
            )
            if zero_cost_rescore_active:
                historical_actual = persisted_resource.get("normalized_cost_actual")
                if isinstance(historical_actual, (int, float)):
                    outcome.resource_summary["normalized_cost_actual"] = float(
                        historical_actual
                    )
                    outcome.resource_summary["normalized_cost_avoided"] = max(
                        0.0,
                        float(outcome.resource_summary["normalized_cost_planned"])
                        - float(historical_actual),
                    )
            qualification_state = _qualification_state(
                candidate,
                metrics,
                phase=self.phase,
                restart_validation=restart_validation,
                stress_passed=bool(stress_validation.get("passed")),
                prior_confirmation_qualified=prior_confirmation_qualified,
                unresolved_failures=bool(disqualifications),
            )
            outcome.resource_summary["qualification_state"] = qualification_state.value
            outcome.resource_summary["prior_confirmation_qualified"] = prior_confirmation_qualified
            database.record_qualification(
                self.study_id,
                trial_id=trial_id,
                candidate_fingerprint=candidate_fingerprint,
                state=qualification_state.value,
                passed=qualification_state is not QualificationState.EXPERIMENTAL,
                evidence={
                    "fidelity": int(candidate.fidelity),
                    "phase": self.phase.value,
                    "restart_validation": restart_validation,
                    "disqualifications": disqualifications,
                },
            )
        except KeyboardInterrupt as exc:
            if trial is not None and not logs:
                try:
                    logs = trial.capture_logs()
                except Exception:
                    logs = ""
            outcome = TrialOutcome(
                status=TrialStatus.EXTERNALLY_INTERRUPTED,
                trial_id=trial_id,
                error_class="KeyboardInterrupt",
                error_message="trial interrupted by user or termination signal",
            )
            interrupted = exc
        except Exception as exc:
            if trial is not None and not logs:
                try:
                    logs = trial.capture_logs()
                except Exception:
                    logs = ""
            outcome = _failure_outcome(exc, logs)
            # post38: scoring/qualification happens after atomic benchmark commits.
            # If a late exception occurs, charge the executions that actually ran
            # instead of falling back to the full fidelity cost.  This also makes
            # those measurements auditable/recoverable on the next resume.
            failure_cost = self._trial_execution_cost_summary(
                database, candidate, trial_id
            )
            if int(failure_cost.get("completed_execution_count", 0)) > 0:
                planned = normalized_fidelity_cost(self.config, candidate.fidelity)
                actual = float(failure_cost["normalized_cost_actual"])
                outcome.resource_summary.update(failure_cost)
                outcome.resource_summary.update(
                    {
                        "normalized_cost_planned": planned,
                        "normalized_cost_avoided": max(0.0, planned - actual),
                        "failure_cost_accounting": {
                            "protocol": "post38-committed-execution-cost-v1",
                            "error_class": type(exc).__name__,
                            "late_failure": True,
                        },
                    }
                )
            if outcome.status is TrialStatus.INTERNAL_ERROR:
                fatal_error = exc
        except BaseException as exc:
            outcome = TrialOutcome(
                status=TrialStatus.INTERNAL_ERROR,
                trial_id=trial_id,
                error_class=type(exc).__name__,
                error_message=str(exc),
                qualified=False,
            )
            failure_cost = self._trial_execution_cost_summary(
                database, candidate, trial_id
            )
            if int(failure_cost.get("completed_execution_count", 0)) > 0:
                planned = normalized_fidelity_cost(self.config, candidate.fidelity)
                actual = float(failure_cost["normalized_cost_actual"])
                outcome.resource_summary.update(failure_cost)
                outcome.resource_summary.update(
                    {
                        "normalized_cost_planned": planned,
                        "normalized_cost_avoided": max(0.0, planned - actual),
                        "failure_cost_accounting": {
                            "protocol": "post38-committed-execution-cost-v1",
                            "error_class": type(exc).__name__,
                            "late_failure": True,
                        },
                    }
                )
            fatal_error = exc
        cleanup_failure = ""
        originally_interrupted = interrupted is not None
        with _defer_termination_signals() as deferred_signals:
            try:
                if trial is not None:
                    trial.cleanup()
                elif reservation is not None:
                    reservation.release()
            except KeyboardInterrupt as exc:
                interrupted = interrupted or exc
                try:
                    if trial is not None:
                        trial.cleanup()
                    elif reservation is not None:
                        reservation.release()
                except Exception as retry_exc:
                    cleanup_error = retry_exc
            except Exception as exc:
                cleanup_error = exc
            telemetry_error: Exception | None = None
            try:
                after = capture_telemetry()
            except KeyboardInterrupt as exc:
                interrupted = interrupted or exc
                try:
                    after = capture_telemetry()
                except Exception as retry_exc:
                    telemetry_error = retry_exc
                    after = {
                        "captured_at": utc_now(),
                        "capture_error": f"{type(retry_exc).__name__}: {retry_exc}",
                    }
            except Exception as exc:
                telemetry_error = exc
                after = {
                    "captured_at": utc_now(),
                    "capture_error": f"{type(exc).__name__}: {exc}",
                }
            atomic_write_json(artifact_dir / "telemetry-after.json", after)
            release_error = (
                f"post-cleanup telemetry unavailable: {type(telemetry_error).__name__}: "
                f"{telemetry_error}"
                if telemetry_error is not None
                else self._gpu_release_error(before, after, candidate)
            )
            cleanup_failure = "; ".join(
                item
                for item in (
                    str(cleanup_error) if cleanup_error else "",
                    release_error or "",
                )
                if item
            )
            if cleanup_failure:
                primary_status = outcome.status
                outcome.qualified = False
                outcome.resource_summary["cleanup_failure"] = {
                    "message": cleanup_failure,
                    "primary_status": primary_status.value,
                    "performance_evidence_preserved": outcome.score is not None,
                }
                if primary_status in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                    TrialStatus.EXTERNALLY_INTERRUPTED,
                }:
                    outcome.status = TrialStatus.CLEANUP_FAILURE
                    outcome.error_class = "cleanup_failure"
                    outcome.error_message = cleanup_failure
            outcome.resource_summary["after"] = after
            outcome.trial_id = trial_id

            # POST42: the physical-compute ledger is part of the terminal commit,
            # not optional reporting. Re-run cache classification here so late
            # failures/interruptions that captured a server log cannot retain the
            # old protocol-only interpretation. Then append the cost overlay before
            # the scheduler recomputes remaining budgets. Raw execution/trial
            # history remains untouched.
            try:
                if logs:
                    self._classify_trial_cache_evidence(
                        database,
                        trial_id=trial_id,
                        server_log_text=logs,
                        source_artifact=(
                            str((artifact_dir / "server.log").relative_to(self.paths.root))
                            if (artifact_dir / "server.log").is_file()
                            else None
                        ),
                    )
                physical_accounting = self._record_trial_physical_cost_accounting(
                    database, candidate, trial_id
                )
                if physical_accounting is not None:
                    outcome.resource_summary["physical_cost_accounting"] = {
                        "protocol": physical_accounting.get("protocol"),
                        "basis": physical_accounting.get("basis"),
                        "logical_evidence_cost": physical_accounting.get(
                            "logical_evidence_cost"
                        ),
                        "physical_compute_cost": physical_accounting.get(
                            "physical_compute_cost"
                        ),
                        "avoided_compute_cost": physical_accounting.get(
                            "avoided_compute_cost"
                        ),
                        "observed": bool(physical_accounting.get("observed")),
                    }
            except Exception as accounting_exc:
                # A completed benchmark whose physical work cannot be accounted is
                # not safe evidence for further budget admission. Preserve the
                # measurements, but fail closed and surface the defect.
                outcome.qualified = False
                outcome.resource_summary["physical_cost_accounting_failure"] = {
                    "error_class": type(accounting_exc).__name__,
                    "message": str(accounting_exc),
                    "performance_evidence_preserved": outcome.score is not None,
                }
                if outcome.status in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                }:
                    outcome.status = TrialStatus.INTERNAL_ERROR
                    outcome.error_class = "physical_cost_accounting_failure"
                    outcome.error_message = str(accounting_exc)
                if fatal_error is None:
                    fatal_error = accounting_exc

            if interrupted is not None and not cleanup_failure:
                pause_detail = database.pause_trial_at_sample_boundary(
                    self.study_id,
                    trial_id,
                    reason="user interruption before atomic sample commit",
                )
                atomic_write_json(
                    artifact_dir / "pause.json",
                    {
                        "paused_at": utc_now(),
                        "reason": "user interruption",
                        "trial_resumable": True,
                        **pause_detail,
                    },
                )
            else:
                database.finish_trial(self.study_id, trial_id, outcome)
            database.register_artifacts(trial_id, artifact_dir)

        if deferred_signals and interrupted is None:
            interrupted = KeyboardInterrupt(
                "termination signal deferred until cleanup and evidence commit completed"
            )
        if cleanup_failure and not originally_interrupted:
            raise CleanupError(
                "trial evidence was committed, but cleanup verification failed: "
                + cleanup_failure
            )
        if interrupted is not None:
            raise interrupted
        if fatal_error is not None:
            raise fatal_error
        return outcome

    def _run_restart_validation(
        self,
        candidate: Candidate,
        *,
        trial_id: int,
        artifact_dir: Path,
    ) -> tuple[dict[str, Any], str]:
        """Reload a finalist in a fresh container and run a sustained sentinel."""
        reservation = self.ports.reserve()
        restarted = DockerTrial(
            client=self.docker,
            config=self.config,
            capabilities=self.capabilities,
            search_space=self.search_space,
            study_id=self.study_id,
            trial_id=f"{trial_id}-restart",
            candidate=candidate,
            reservation=reservation,
            artifact_dir=artifact_dir,
        )
        logs = ""
        cleanup_error: Exception | None = None
        try:
            restarted.start()
            endpoint = EndpointClient(
                restarted.endpoint,
                timeout=self.config.safety.startup_timeout_seconds,
            )
            verification = endpoint.verify(
                alias=self.config.model.alias,
                context_size=self.config.immutable.ctx_size,
                liveness_check=restarted.assert_running,
            )
            endpoint.correctness_sentinel(
                model=self.config.model.alias,
                seed=self.config.benchmark.sampling_seed,
                structured=False,
            )
            prompt, prompt_tokens = build_token_sized_text(
                endpoint,
                "english",
                1024,
            )
            sustained = run_content_probe(
                endpoint=restarted.endpoint,
                model=self.config.model.alias,
                prompt=prompt,
                generation_tokens=self.config.benchmark.finalist_sustained_generation_tokens,
                seed=self.config.benchmark.sampling_seed,
                timeout_seconds=self.config.safety.request_timeout_seconds,
            )
            if sustained.generated_tokens is None or sustained.generated_tokens < 128:
                raise CorrectnessError(
                    "finalist sustained probe generated fewer than 128 accounted tokens"
                )
            evidence = {
                "required": True,
                "passed": True,
                "slot_count": verification.slot_count,
                "context_size": verification.context_size,
                "server_tokenized_prompt": prompt_tokens,
                "sustained_probe": sustained.to_dict(),
            }
            atomic_write_json(artifact_dir / "result.json", evidence)
            logs = restarted.capture_logs()
            return evidence, logs
        finally:
            if not logs:
                try:
                    logs = restarted.capture_logs()
                except Exception:
                    logs = ""
            try:
                restarted.cleanup()
            except Exception as exc:
                cleanup_error = exc
            if cleanup_error:
                raise cleanup_error

    def _run_stress_validation(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        trial_id: int,
        candidate_fingerprint: str,
        baseline_telemetry: dict[str, Any],
        artifact_dir: Path,
    ) -> tuple[dict[str, Any], str]:
        settings = self.config.stress
        artifact_dir.mkdir(parents=True, exist_ok=True)
        report_relative = str((artifact_dir / "stress-report.json").relative_to(self.paths.root))
        stress_run_id = database.start_stress_run(
            self.study_id,
            trial_id=trial_id,
            candidate_fingerprint=candidate_fingerprint,
            report_path=report_relative,
        )
        started = time.monotonic()
        prior_cycles = database.stress_cycle_results(stress_run_id)
        completed_cycles = sum(
            1
            for row in prior_cycles
            if bool(row.get("request_succeeded"))
            and bool(row.get("correctness_passed"))
            and str(row.get("contamination_status")) == "clean"
        )
        near_full_attempted = sum(
            1 for row in prior_cycles if str(row.get("cycle_type")) == "near-full"
        )
        near_full_request_succeeded = sum(
            1
            for row in prior_cycles
            if str(row.get("cycle_type")) == "near-full" and bool(row.get("request_succeeded"))
        )
        near_full_correctness_passed = sum(
            1
            for row in prior_cycles
            if str(row.get("cycle_type")) == "near-full" and bool(row.get("correctness_passed"))
        )
        near_full_qualification_passed = sum(
            1
            for row in prior_cycles
            if str(row.get("cycle_type")) == "near-full"
            and bool(row.get("near_full_qualification_passed"))
        )
        near_full_completed_successfully = sum(
            1
            for row in prior_cycles
            if str(row.get("cycle_type")) == "near-full"
            and bool(row.get("request_succeeded"))
            and bool(row.get("correctness_passed"))
            and bool(row.get("near_full_qualification_passed"))
            and str(row.get("contamination_status")) == "clean"
        )
        completed_cycle_keys = {
            (int(row["restart_index"]), int(row["cycle_index"])) for row in prior_cycles
        }
        request_failures = 0
        unexpected_restarts = 0
        all_logs: list[str] = []
        samples: list[dict[str, Any]] = []
        memory_reclaimed = True
        restart_reproduction = True
        error_markers: list[str] = []
        cooldown_seconds = 0.0
        cycles_per_restart = max(
            1,
            (settings.minimum_completed_cycles + settings.restart_cycles - 1)
            // settings.restart_cycles,
        )
        try:
            for restart_cycle in range(settings.restart_cycles):
                reservation = self.ports.reserve()
                stress_trial = DockerTrial(
                    client=self.docker,
                    config=self.config,
                    capabilities=self.capabilities,
                    search_space=self.search_space,
                    study_id=self.study_id,
                    trial_id=f"{trial_id}-stress-{restart_cycle}",
                    candidate=candidate,
                    reservation=reservation,
                    artifact_dir=artifact_dir / f"restart-{restart_cycle:02d}",
                )
                try:
                    stress_trial.start()
                    endpoint = EndpointClient(
                        stress_trial.endpoint,
                        timeout=self.config.safety.startup_timeout_seconds,
                    )
                    endpoint.verify(
                        alias=self.config.model.alias,
                        context_size=self.config.immutable.ctx_size,
                        liveness_check=stress_trial.assert_running,
                    )
                    endpoint.correctness_sentinel(
                        model=self.config.model.alias,
                        seed=self.config.benchmark.sampling_seed,
                    )
                    request_cycle = 0
                    while True:
                        elapsed_minutes = (time.monotonic() - started) / 60
                        minimum_for_restart = request_cycle < cycles_per_restart
                        final_needs_more = restart_cycle == settings.restart_cycles - 1 and (
                            completed_cycles < settings.minimum_completed_cycles
                            or elapsed_minutes < settings.minimum_duration_minutes
                        )
                        if not minimum_for_restart and not final_needs_more:
                            break
                        use_near_full = (
                            near_full_completed_successfully < settings.near_full_cycles
                            and (
                                restart_cycle == settings.restart_cycles - 1
                                or request_cycle == cycles_per_restart - 1
                            )
                        )
                        try:
                            if (restart_cycle, request_cycle) in completed_cycle_keys:
                                request_cycle += 1
                                continue
                            near_full_target: int | None = None
                            if use_near_full:
                                overhead = endpoint.measure_chat_template_overhead(
                                    model=self.config.model.alias
                                )
                                target = calculate_near_full_prompt(
                                    context_size=self.config.immutable.ctx_size,
                                    generation_tokens=(settings.near_full_generation_tokens),
                                    template_overhead=overhead,
                                    special_tokens=(
                                        self.config.near_full_context.required_special_tokens
                                    ),
                                    safety_margin=(
                                        self.config.near_full_context.safety_margin_tokens
                                    ),
                                    target_utilization=(
                                        self.config.near_full_context.target_utilization
                                    ),
                                )
                                near_full_target = target
                                prompt, token_count = build_token_sized_text(
                                    endpoint,
                                    "long-document",
                                    target,
                                    tolerance=(
                                        self.config.near_full_context.absolute_tolerance_tokens
                                    ),
                                )
                                generation_tokens = settings.near_full_generation_tokens
                            else:
                                target = 1024 if request_cycle % 2 == 0 else 8192
                                prompt, token_count = build_token_sized_text(
                                    endpoint,
                                    "english",
                                    target,
                                )
                                generation_tokens = settings.short_generation_tokens_per_cycle
                            probe = run_content_probe(
                                endpoint=stress_trial.endpoint,
                                model=self.config.model.alias,
                                prompt=prompt,
                                generation_tokens=generation_tokens,
                                seed=(
                                    self.config.benchmark.sampling_seed
                                    + restart_cycle * 10_000
                                    + request_cycle
                                ),
                                timeout_seconds=(self.config.safety.request_timeout_seconds),
                            )
                            request_succeeded = bool(
                                probe.generated_tokens and probe.generated_tokens > 0
                            )
                            generation_completed = probe.finish_reason in {
                                "stop",
                                "length",
                            }
                            cycle_correctness_passed = request_succeeded and generation_completed
                            correctness_passed = cycle_correctness_passed
                            near_full_passed = False
                            failure_reason: str | None = (
                                None
                                if cycle_correctness_passed
                                else "request did not complete a valid generation"
                            )
                            if not request_succeeded:
                                request_failures += 1
                            if use_near_full:
                                near_full_attempted += 1
                                if request_succeeded:
                                    near_full_request_succeeded += 1
                                qualification = qualify_near_full_context(
                                    context_size=self.config.immutable.ctx_size,
                                    target_prompt_tokens=near_full_target or 0,
                                    actual_prompt_tokens=probe.prompt_tokens or 0,
                                    actual_generation_tokens=probe.generated_tokens or 0,
                                    non_prompt_runtime_overhead=(
                                        overhead
                                        + self.config.near_full_context.required_special_tokens
                                    ),
                                    absolute_tolerance_tokens=(
                                        self.config.near_full_context.absolute_tolerance_tokens
                                    ),
                                    relative_tolerance=(
                                        self.config.near_full_context.relative_tolerance
                                    ),
                                    prompt_truncated=_reported_truth(
                                        probe.timings,
                                        "truncated",
                                        "prompt_truncated",
                                    ),
                                    context_shifted=_reported_truth(
                                        probe.timings,
                                        "context_shift",
                                        "context_shifted",
                                    ),
                                )
                                near_full_passed = qualification.qualification_passed
                                if cycle_correctness_passed:
                                    near_full_correctness_passed += 1
                                if near_full_passed:
                                    near_full_qualification_passed += 1
                                if (
                                    request_succeeded
                                    and cycle_correctness_passed
                                    and near_full_passed
                                ):
                                    near_full_completed_successfully += 1
                                else:
                                    failure_reason = (
                                        "; ".join(qualification.reasons)
                                        or "near-full cycle did not qualify"
                                    )
                        except Exception as exc:
                            request_failures += 1
                            request_succeeded = False
                            correctness_passed = False
                            near_full_passed = False
                            failure_reason = f"{type(exc).__name__}: {exc}"
                            probe = None
                            token_count = 0
                            near_full_target = None
                            if use_near_full:
                                near_full_attempted += 1
                            error_markers.append(f"{type(exc).__name__}: {exc}")
                        if settings.cooldown_between_cycles_seconds:
                            time.sleep(settings.cooldown_between_cycles_seconds)
                            cooldown_seconds += settings.cooldown_between_cycles_seconds
                        snapshot = capture_telemetry(stress_trial.container_id)
                        sample = _stress_sample(
                            snapshot,
                            elapsed_seconds=time.monotonic() - started,
                            probe=probe,
                            stable_checkpoint=True,
                            requested_prompt_tokens=token_count,
                            request_succeeded=request_succeeded,
                        )
                        samples.append(sample)
                        cycle_telemetry_path = (
                            artifact_dir
                            / f"restart-{restart_cycle:02d}"
                            / f"cycle-{request_cycle:04d}.telemetry.json"
                        )
                        atomic_write_json(cycle_telemetry_path, sample)
                        database.add_stress_sample(
                            stress_run_id,
                            restart_cycle=restart_cycle,
                            request_cycle=request_cycle,
                            stable_checkpoint=True,
                            ram_mib=sample.get("ram_mib"),
                            vram_by_gpu=dict(sample.get("vram_by_gpu", {})),
                            temperature_by_gpu=dict(sample.get("temperature_by_gpu", {})),
                            clocks_by_gpu=dict(sample.get("clocks_by_gpu", {})),
                            throughput=sample.get("throughput"),
                            request_succeeded=request_succeeded,
                            evidence=sample,
                        )
                        database.add_stress_cycle_result(
                            stress_run_id,
                            restart_index=restart_cycle,
                            cycle_index=request_cycle,
                            cycle_type=("near-full" if use_near_full else "ordinary"),
                            attempted=True,
                            request_succeeded=request_succeeded,
                            correctness_passed=correctness_passed,
                            target_prompt_tokens=near_full_target,
                            actual_prompt_tokens=(
                                probe.prompt_tokens if probe is not None else None
                            ),
                            generation_tokens=(
                                probe.generated_tokens if probe is not None else None
                            ),
                            near_full_qualification_passed=near_full_passed,
                            contamination_status="clean",
                            failure_reason=failure_reason,
                            telemetry_artifact=str(
                                cycle_telemetry_path.relative_to(self.paths.root)
                            ),
                            server_log_artifact=str(
                                (
                                    artifact_dir / f"restart-{restart_cycle:02d}" / "server.log"
                                ).relative_to(self.paths.root)
                            ),
                            evidence=sample,
                        )
                        if request_succeeded and correctness_passed:
                            completed_cycles += 1
                        request_cycle += 1
                        if request_failures > settings.maximum_request_failures:
                            break
                    logs = stress_trial.capture_logs()
                    all_logs.append(logs)
                    lowered = logs.lower()
                    for marker in (
                        "gpu reset",
                        "amdgpu: gpu fault",
                        "xgmi error",
                        "ring timeout",
                        "rocm error",
                        "segmentation fault",
                    ):
                        if marker in lowered:
                            error_markers.append(marker)
                except Exception as exc:
                    restart_reproduction = False
                    request_failures += 1
                    error_markers.append(f"{type(exc).__name__}: {exc}")
                finally:
                    try:
                        stress_trial.cleanup()
                    except Exception as exc:
                        restart_reproduction = False
                        error_markers.append(f"cleanup: {exc}")
                released = capture_telemetry()
                if self._gpu_release_error(
                    baseline_telemetry,
                    released,
                    candidate,
                ):
                    memory_reclaimed = False
                if request_failures > settings.maximum_request_failures:
                    break
            duration_minutes = (time.monotonic() - started) / 60
            assessment = assess_stress_samples(
                samples,
                settings,
                completed_cycles=completed_cycles,
                restart_cycles=(settings.restart_cycles if restart_reproduction else 0),
                duration_minutes=duration_minutes,
                request_failures=request_failures,
                unexpected_server_restarts=unexpected_restarts,
                memory_reclaimed_after_restart=memory_reclaimed,
                near_full_attempted=near_full_attempted,
                near_full_request_succeeded=near_full_request_succeeded,
                near_full_correctness_passed=near_full_correctness_passed,
                near_full_qualification_passed=near_full_qualification_passed,
                near_full_completed_successfully=(near_full_completed_successfully),
                error_markers=error_markers,
            )
            assessment.update(
                {
                    "required": True,
                    "stress_run_id": stress_run_id,
                    "near_full_cycles_completed": (near_full_completed_successfully),
                    "restart_reproduction_passed": restart_reproduction,
                    "configured_policy": settings.__dict__,
                    "cooldown_seconds": cooldown_seconds,
                    "simulator_evidence": False,
                }
            )
            atomic_write_json(artifact_dir / "stress-report.json", assessment)
            database.finish_stress_run(
                stress_run_id,
                passed=bool(assessment["passed"]),
                summary=assessment,
            )
            return assessment, "\n".join(all_logs)
        except Exception as exc:
            failed = {
                "required": True,
                "passed": False,
                "failure": f"{type(exc).__name__}: {exc}",
                "completed_cycles": completed_cycles,
                "restart_cycles": 0,
            }
            atomic_write_json(artifact_dir / "stress-report.json", failed)
            database.finish_stress_run(
                stress_run_id,
                passed=False,
                summary=failed,
            )
            return failed, "\n".join(all_logs)

    def _canonical_baseline_fingerprint(self) -> str:
        # A few recovery/failure-injection paths construct a lightweight runner
        # around an already restored optimizer rather than going through the full
        # StudyRunner constructor.  The optimizer owns the same immutable study
        # configuration, so use it as the compatibility source when ``config`` has
        # not yet been attached to the runner.  Production runners still take the
        # normal ``self.config`` path.
        config = getattr(self, "config", None)
        if config is None:
            config = self.optimizer.config
        return self._candidate_fingerprint(
            Candidate(
                parameters=dict(config.baseline),
                reason=ProposalReason.BASELINE,
                fidelity=Fidelity.SMOKE,
            )
        )

    def _is_canonical_baseline(self, candidate: Candidate) -> bool:
        return self._candidate_fingerprint(candidate) == self._canonical_baseline_fingerprint()

    def _missing_baseline_prerequisite_workloads(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> list[str]:
        """Return scored workloads lacking a canonical same-fidelity baseline.

        This is an execution prerequisite, not merely a scoring preference.  A
        non-baseline candidate whose exact fidelity has no comparable canonical
        baseline can only end in ``MissingBaselineEvidence`` after wasting compute.
        Keep it on the durable frontier until that reference exists.
        """
        if self._is_canonical_baseline(candidate):
            return []
        baseline = self._baseline_metrics(database, candidate=candidate) or {}
        required = [
            workload.name
            for workload in workloads_for_fidelity(self.config.workloads, candidate.fidelity)
            if float(workload.weight) > 0.0
        ]
        return sorted(name for name in required if name not in baseline)

    def _baseline_metrics(
        self,
        database: StudyDatabase,
        *,
        candidate: Candidate | None = None,
        current_metrics: list[WorkloadMetrics] | None = None,
    ) -> dict[str, WorkloadMetrics] | None:
        """Resolve baseline evidence by effective runtime identity.

        Proposal reasons describe why work entered the queue; they are not a
        configuration identity.  A branch seed can be byte-for-byte equivalent to
        the declared baseline and must establish the same reference.  Conversely,
        a mislabeled candidate must not become a baseline merely because its reason
        says so.

        While the canonical baseline itself is running, its own measurements are an
        explicit reference for workloads that have no earlier persisted baseline.
        Other candidates are never allowed to self-normalize.
        """
        fingerprint = self._canonical_baseline_fingerprint()

        def is_baseline_row(row: dict[str, Any]) -> bool:
            if str(row.get("candidate_fingerprint", "")) == fingerprint:
                return True
            # Candidate fingerprints are intentionally protocol-sensitive.  Rebuild
            # the effective identity from persisted parameters so a healthy baseline
            # measured before alias normalization (for example hip_visible_devices
            # without an explicit gpu_subset) remains valid reference evidence.
            try:
                return (
                    self._candidate_fingerprint(self._candidate_from_row(row))
                    == fingerprint
                )
            except (KeyError, TypeError, ValueError):
                return False

        trials = [
            row
            for row in database.list_trials(
                self.study_id,
                statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED],
            )
            if is_baseline_row(row)
            and row.get("proposal_reason")
            not in {
                ProposalReason.DRIFT_ANCHOR.value,
                ProposalReason.REGRESSION_VERIFICATION.value,
                ProposalReason.FINALIST_CONFIRMATION.value,
            }
        ]

        # Baseline normalization is part of the comparison lane.  A promoted
        # baseline may contain more repetitions and/or additional workloads than
        # its lower-fidelity parent, so allowing that later aggregate to overwrite
        # the F0 reference silently compares evidence from different fidelities.
        # Resolve the reference from the exact candidate fidelity instead.
        target_fidelity: int | None = (
            int(candidate.fidelity) if candidate is not None else None
        )
        if target_fidelity is None:
            fidelities = {int(row["fidelity"]) for row in trials}
            if len(fidelities) > 1:
                raise MissingBaselineEvidence(
                    "baseline fidelity is ambiguous; provide a candidate/comparison lane"
                )
            if fidelities:
                target_fidelity = next(iter(fidelities))

        if target_fidelity is not None:
            trials = [
                row for row in trials if int(row["fidelity"]) == target_fidelity
            ]

        result: dict[str, WorkloadMetrics] = {}
        for trial_row in sorted(trials, key=lambda row: int(row["id"])):
            for metric_row in database.workload_metrics(int(trial_row["id"])):
                metric = _workload_metric_from_database_row(metric_row)
                result[metric.workload] = metric
        if candidate is not None and self._is_canonical_baseline(candidate):
            for metric in current_metrics or []:
                result.setdefault(metric.workload, metric)
        return result or None

    def _reusable_metrics(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> dict[str, WorkloadMetrics]:
        if candidate.fidelity == Fidelity.SMOKE or candidate.reason in {
            ProposalReason.DRIFT_ANCHOR,
            ProposalReason.REGRESSION_VERIFICATION,
            ProposalReason.FINALIST_CONFIRMATION,
        }:
            return {}
        environment = str(
            self.current_environment["environment_fingerprint"]
            if self.current_environment
            else self.discovery["environment_fingerprint"]
        )
        candidate_fingerprint = self._candidate_fingerprint(candidate)
        definition = self._benchmark_definition_fingerprint()
        required_runs = self.config.benchmark.repetitions_for(candidate.fidelity)
        rows = database.reusable_workload_metrics(
            self.study_id,
            candidate_fingerprint=candidate_fingerprint,
            environment_fingerprint=environment,
            benchmark_definition_fingerprint=definition,
            required_runs=required_runs,
        )
        desired = {
            workload.name
            for workload in workloads_for_fidelity(
                self.config.workloads,
                candidate.fidelity,
            )
        }
        workload_by_name = {
            workload.name: workload
            for workload in workloads_for_fidelity(
                self.config.workloads, candidate.fidelity
            )
        }
        # Legacy workload_metrics aggregates predate the POST42 derived cache
        # classification ledger.  They must never become a side door by which a
        # cache-followup that was later proven to have fallen back to full prompt
        # processing is reused as successful cache evidence.  Rebuild cache
        # aggregates from execution rows, where derived evidence is authoritative.
        persisted_cache_metrics = {
            metric.workload: metric
            for metric in self._persisted_candidate_metrics(database, candidate)
            if workload_by_name.get(metric.workload) is not None
            and workload_by_name[metric.workload].cache_reuse_expected
        }

        result: dict[str, WorkloadMetrics] = {}
        for name, row in rows.items():
            if name not in desired:
                continue
            workload = workload_by_name.get(name)
            source_trial_id = int(row["trial_id"])
            if workload is not None and workload.cache_reuse_expected:
                reconstructed = persisted_cache_metrics.get(name)
                evidence = (
                    reconstructed.raw.get("cache_evidence")
                    if reconstructed is not None
                    and isinstance(reconstructed.raw, dict)
                    else None
                )
                if reconstructed is None or not cache_semantic_valid(
                    evidence if isinstance(evidence, dict) else None
                ):
                    # Preserve the historical aggregate in storage, but do not
                    # advertise it to execution planning as reusable cache evidence.
                    continue
                raw = dict(reconstructed.raw)
                raw.update(
                    {
                        "_measurement_reused": True,
                        "_source_trial_id": source_trial_id,
                        "_measurement_runs": int(
                            reconstructed.raw.get(
                                "_measurement_runs", row.get("measurement_runs", 1)
                            )
                        ),
                        "_benchmark_definition_fingerprint": definition,
                    }
                )
                result[name] = replace(reconstructed, raw=raw)
            else:
                raw = dict(row.get("raw", {}))
                raw.update(
                    {
                        "_measurement_reused": True,
                        "_source_trial_id": source_trial_id,
                        "_measurement_runs": int(row.get("measurement_runs", 1)),
                        "_benchmark_definition_fingerprint": definition,
                    }
                )
                result[name] = WorkloadMetrics(
                    workload=name,
                    prompt_tokens_requested=int(row["prompt_tokens_requested"]),
                    prompt_tokens_actual=row.get("prompt_tokens_actual"),
                    generated_tokens=row.get("generated_tokens"),
                    prompt_tps=row.get("prompt_tps"),
                    generation_tps=row.get("generation_tps"),
                    ttfr_ms=row.get("ttfr_ms"),
                    estimated_prompt_processing_ms=row.get("estimated_prompt_processing_ms"),
                    ttft_ms=row.get("ttft_ms"),
                    e2e_ttft_ms=row.get("e2e_ttft_ms"),
                    prompt_processing_ms=row.get("prompt_processing_ms"),
                    generation_duration_ms=row.get("generation_duration_ms"),
                    total_request_latency_ms=row.get("total_request_latency_ms"),
                    inter_token_latency_mean_ms=row.get("inter_token_latency_mean_ms"),
                    inter_token_latency_p50_ms=row.get("inter_token_latency_p50_ms"),
                    inter_token_latency_p95_ms=row.get("inter_token_latency_p95_ms"),
                    total_tokens_per_second=row.get("total_tokens_per_second"),
                    e2e_ms=row.get("e2e_ms"),
                    inter_token_ms=row.get("inter_token_ms"),
                    mtp_proposed=row.get("mtp_proposed"),
                    mtp_accepted=row.get("mtp_accepted"),
                    correctness_passed=bool(row.get("correctness_passed")),
                    raw=raw,
                )
            database.record_reuse(
                self.study_id,
                phase_id=self.phase.value,
                source_trial_id=source_trial_id,
                candidate_fingerprint=candidate_fingerprint,
                fidelity=int(candidate.fidelity),
                kind="workload_reused",
                detail={"workload": name, "required_runs": required_runs},
            )
        return result

    def _checkpoint_optimizer(self) -> None:
        atomic_write_json(self.paths.optimizer_state, self.optimizer.state_dict())
        atomic_write_json(self.paths.adaptive_search, self.optimizer.adaptive_search_summary())

    def _seed_qualification_phase(self, database: StudyDatabase) -> int:
        """Persist a bounded, diverse finalist set before confirmation or stress.

        Persisting proposals before execution makes the qualification set stable
        across SIGTERM, crashes, and host reboots.  These phases intentionally do
        not fall through to fresh random exploration after the set is exhausted.
        """
        if self.phase not in {PhaseName.CONFIRMATION, PhaseName.STRESS}:
            return 0
        if database.phase_has_trials(self.study_id, self.phase.value):
            return 0
        rows = [
            row
            for row in database.list_trials(
                self.study_id,
                statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED],
            )
            if row.get("score") is not None and not bool(row.get("diagnostic_only"))
        ]
        if self.phase is PhaseName.STRESS:
            qualified = [
                row
                for row in rows
                if bool(row.get("qualified"))
                and database.has_qualification_state(
                    self.study_id,
                    candidate_fingerprint=str(row.get("candidate_fingerprint", "")),
                    states={
                        QualificationState.CONFIRMATION.value,
                        QualificationState.PRODUCTION.value,
                    },
                )
            ]
            rows = qualified
        phase_budget = self._phase_budget()
        limit = (
            phase_budget.max_candidates
            if phase_budget is not None and phase_budget.max_candidates > 0
            else (self.config.stress.max_candidates if self.phase is PhaseName.STRESS else 5)
        )
        selected = self._diverse_finalist_rows(rows, limit=limit)
        if self.phase is PhaseName.CONFIRMATION:
            baseline_rows = [
                row
                for row in rows
                if self._is_canonical_baseline(self._candidate_from_row(row))
            ]
            if baseline_rows:
                baseline = max(
                    baseline_rows,
                    key=lambda row: (
                        int(row.get("fidelity", 0)),
                        int(row["id"]),
                    ),
                )
                selected_fingerprints = {str(row.get("candidate_fingerprint")) for row in selected}
                if str(baseline.get("candidate_fingerprint")) not in selected_fingerprints:
                    if len(selected) >= limit:
                        selected[-1] = baseline
                    else:
                        selected.append(baseline)
        if not selected:
            raise AutotuneError(
                f"{self.phase.value} requires at least one successful candidate "
                "from an earlier phase"
            )
        reason = (
            ProposalReason.FINALIST_CONFIRMATION
            if self.phase is PhaseName.CONFIRMATION
            else ProposalReason.REGRESSION_VERIFICATION
        )
        created = 0
        rounds = (
            self.config.optimizer.ordered_confirmation_runs
            if self.phase is PhaseName.CONFIRMATION
            else 1
        )
        rng = random.Random(self.config.study.seed + 50_000)
        previous_first: str | None = None
        base_repetitions = {
            str(row.get("candidate_fingerprint")): (
                database.next_candidate_repetition_index(
                    self.study_id,
                    str(row.get("candidate_fingerprint")),
                )
            )
            for row in selected
        }
        for block in range(rounds):
            ordered = sorted(
                selected,
                key=lambda row: str(row.get("candidate_fingerprint")),
            )
            rng.shuffle(ordered)
            if len(ordered) > 1 and str(ordered[0].get("candidate_fingerprint")) == previous_first:
                ordered = [*ordered[1:], ordered[0]]
            previous_first = str(ordered[0].get("candidate_fingerprint")) if ordered else None
            for row in ordered:
                candidate = Candidate(
                    parameters=dict(row["parameters"]),
                    reason=reason,
                    parent_trial_id=int(row["id"]),
                    fidelity=Fidelity.CONFIRMATION,
                    diagnostic_only=False,
                )
                fingerprint = self._candidate_fingerprint(candidate)
                metadata = self._trial_metadata(candidate, fingerprint)
                metadata.update(
                    {
                        "schedule_target_repetitions": (base_repetitions[fingerprint] + block + 1),
                        "randomization_block": block,
                    }
                )
                database.propose_trial(
                    self.study_id,
                    candidate,
                    fingerprint,
                    phase_id=self.phase.value,
                    metadata=metadata,
                )
                created += 1
        return created

    @staticmethod
    def _diverse_finalist_rows(
        rows: list[dict[str, Any]],
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        ordered = sorted(
            rows,
            key=lambda row: (float(row.get("score") or float("-inf")), int(row["id"])),
            reverse=True,
        )
        chosen: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(row: dict[str, Any]) -> None:
            fingerprint = str(
                row.get("candidate_fingerprint") or row.get("parameters_fingerprint") or row["id"]
            )
            if fingerprint not in seen and len(chosen) < limit:
                seen.add(fingerprint)
                chosen.append(row)

        if ordered:
            add(ordered[0])
        component_names = sorted(
            {
                name
                for row in ordered
                for name, value in dict(row.get("resource", {})).get("score_components", {}).items()
                if isinstance(value, (int, float)) and not name.startswith("factor:")
            }
        )
        for name in component_names:
            candidates = [
                row
                for row in ordered
                if isinstance(
                    dict(row.get("resource", {})).get("score_components", {}).get(name),
                    (int, float),
                )
            ]
            if candidates:
                add(
                    max(
                        candidates,
                        key=lambda row: float(
                            dict(row.get("resource", {}))["score_components"][name]
                        ),
                    )
                )
        for row in ordered:
            add(row)
        return chosen

    def _reconcile_artifacts(self, database: StudyDatabase) -> int:
        registered = 0
        for row in database.list_trials(self.study_id):
            directory = self.paths.trials / f"trial-{int(row['id']):06d}"
            registered += database.register_artifacts(
                int(row["id"]),
                directory,
                verify_existing=False,
            )
        return registered

    def _recover_clean_external_interrupts(self, database: StudyDatabase) -> list[int]:
        """Reopen legacy terminal interrupts only when cleanup is proven complete."""

        recovered: list[int] = []
        for row in database.list_trials(
            self.study_id,
            statuses=[TrialStatus.EXTERNALLY_INTERRUPTED],
        ):
            if str(row.get("phase_id")) != self.phase.value:
                continue
            trial_id = int(row["id"])
            artifact_dir = self.paths.trials / f"trial-{trial_id:06d}"
            cleanup_path = artifact_dir / "cleanup.json"
            try:
                cleanup = json.loads(cleanup_path.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError):
                continue
            if not (
                cleanup.get("state") == "cleanup-complete"
                and cleanup.get("container_removed") is True
                and cleanup.get("port_released") is True
                and cleanup.get("error") is None
            ):
                continue
            detail = database.reopen_cleanly_interrupted_trial(
                self.study_id,
                trial_id,
                reason="legacy terminal interrupt with verified cleanup artifact",
            )
            atomic_write_json(
                artifact_dir / "resume-recovery.json",
                {
                    "recovered_at": utc_now(),
                    "source_status": TrialStatus.EXTERNALLY_INTERRUPTED.value,
                    "status": TrialStatus.PROPOSED.value,
                    "cleanup_artifact": str(cleanup_path.relative_to(self.paths.root)),
                    "completed_samples_preserved": True,
                    **detail,
                },
            )
            recovered.append(trial_id)
        return recovered

    def _pending_trials(
        self,
        database: StudyDatabase,
        *,
        phase_id: str | None = None,
    ) -> list[tuple[Candidate, int]]:
        rows = database.list_trials(
            self.study_id,
            statuses=[TrialStatus.PROPOSED],
        )
        return [
            (self._candidate_from_row(row), int(row["id"]))
            for row in rows
            if phase_id is None
            or (
                row.get("phase_id") == phase_id
                and int(row["fidelity"]) <= int(self.phase_policy.max_fidelity)
            )
        ]

    def _effective_normalized_cost_consumed(
        self,
        database: StudyDatabase,
        *,
        phase_id: str | None = None,
    ) -> float:
        """Return the authoritative physical-compute budget consumption.

        Schema-v9 accounting rows are append-only overlays. Trials that predate
        reconciliation deliberately fall back to their legacy persisted cost so
        opening an old study never rewrites history implicitly.
        """

        effective = getattr(database, "effective_cost_breakdown", None)
        if callable(effective):
            return float(
                effective(
                    self.study_id,
                    self.config,
                    phase_id=phase_id,
                )["physical_compute_cost"]
            )

        # Narrow compatibility boundary for in-memory policy doubles used by the
        # scheduler regression suite. Production StudyDatabase always exposes the
        # schema-v9 ledger API, so this cannot silently downgrade live admission.
        from .benchmark.workloads import normalized_cost_consumed as _legacy_consumed

        rows = [
            row
            for row in database.list_trials(self.study_id)
            if phase_id is None or str(row.get("phase_id")) == phase_id
        ]
        return float(_legacy_consumed(self.config, rows))

    def _record_trial_physical_cost_accounting(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        trial_id: int,
        *,
        basis: str = "modelled-from-committed-executions",
    ) -> dict[str, Any] | None:
        """Append a physical-compute overlay for committed atomic executions.

        The legacy resource JSON remains untouched.  Every completed atomic
        llama-benchy invocation is reconstructed with the exact tokenizer/template
        protocol contract; cache fallback/reuse classification determines whether
        the cached prefix is charged again. Reused executions owned by older
        trials are never charged to this trial.
        """

        if basis.startswith("post42-historical-reconciliation"):
            historical = reconstruct_historical_trial_usage(
                trials_root=self.paths.trials,
                database=database,
                study_id=self.study_id,
                trial_id=int(trial_id),
                fidelity=int(candidate.fidelity),
            )
            if historical is not None:
                trial_row = database.get_trial(int(trial_id)) or {}
                resource = trial_row.get("resource") if isinstance(trial_row, dict) else {}
                resource = resource if isinstance(resource, dict) else {}
                logical = resource.get("normalized_cost_actual")
                if not isinstance(logical, (int, float)):
                    logical = 0.0
                legacy_avoided = resource.get("normalized_cost_avoided")
                if not isinstance(legacy_avoided, (int, float)):
                    legacy_avoided = 0.0
                baseline_tokens = logical_cost_baseline_tokens(self.config)
                physical = historical.total_tokens / baseline_tokens
                source_fingerprint = json_fingerprint(
                    {
                        "protocol": PHYSICAL_COST_PROTOCOL,
                        "trial_id": int(trial_id),
                        "candidate_fingerprint": self._candidate_fingerprint(candidate),
                        "historical_usage": historical.evidence,
                        "historical_basis": historical.basis,
                        "total_tokens": historical.total_tokens,
                    }
                )
                return database.record_trial_cost_accounting(
                    self.study_id,
                    trial_id=int(trial_id),
                    phase_id=str(trial_row.get("phase_id") or self.phase.value),
                    protocol=PHYSICAL_COST_PROTOCOL,
                    event_key=f"trial-physical-cost:{trial_id}:{source_fingerprint}",
                    basis=f"{basis}:{historical.basis}",
                    logical_evidence_cost=float(logical),
                    physical_compute_cost=float(physical),
                    avoided_compute_cost=0.0,
                    observed=bool(historical.observed),
                    evidence={
                        "source_fingerprint": source_fingerprint,
                        "candidate_fingerprint": self._candidate_fingerprint(candidate),
                        "fidelity": int(candidate.fidelity),
                        "baseline_tokens": baseline_tokens,
                        "historical_physical_usage": {
                            "prompt_tokens": historical.prompt_tokens,
                            "generation_tokens": historical.generation_tokens,
                            "total_tokens": historical.total_tokens,
                            "request_count": historical.request_count,
                            "basis": historical.basis,
                            "observed": historical.observed,
                            "evidence": historical.evidence,
                        },
                        "legacy_logical_cost_preserved": float(logical),
                        "legacy_avoided_cost_reference": float(legacy_avoided),
                        "legacy_resource_preserved": True,
                    },
                )

        rows = database.connection.execute(
            """
            SELECT execution.execution_id, execution.workload_definition_fingerprint,
                   execution.prompt_tokens_actual, execution.generation_tokens_actual,
                   definition.name, definition.definition_json
            FROM workload_executions AS execution
            JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=? AND execution.trial_id=?
              AND execution.status='completed'
            ORDER BY execution.execution_id
            """,
            (self.study_id, int(trial_id)),
        ).fetchall()
        if not rows:
            return database.latest_trial_cost_accounting(self.study_id).get(int(trial_id))

        configured = {workload.name: workload for workload in self.config.workloads}
        grouped: dict[str, list[Any]] = {}
        definitions: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = str(row["name"])
            grouped.setdefault(name, []).append(row)
            try:
                definitions[name] = json.loads(str(row["definition_json"] or "{}"))
            except json.JSONDecodeError:
                definitions[name] = {}

        contracts = resolve_benchmark_protocol_contracts(
            self.config,
            candidate.fidelity,
            discovery=self.discovery,
            benchy=self.benchy,
            tokenizer_path=self.tokenizer,
        )
        classifications = database.latest_workload_evidence_classifications(self.study_id)
        repetitions = max(1, self.config.benchmark.repetitions_for(candidate.fidelity))
        logical = 0.0
        physical = 0.0
        avoided = 0.0
        workload_detail: dict[str, Any] = {}

        for name, owned_rows in grouped.items():
            if name == "long-context-sentinel":
                definition = definitions.get(name, {})
                workload = Workload(
                    name=name,
                    prompt_tokens=int(
                        definition.get("prompt_tokens")
                        or self.config.long_context_sentinel.prompt_tokens
                    ),
                    generation_tokens=int(
                        definition.get("generation_tokens")
                        or self.config.long_context_sentinel.generation_tokens
                    ),
                    weight=0.0,
                    min_fidelity=candidate.fidelity,
                    content_profile=str(definition.get("content_profile") or "long-document"),
                    workload_type="long_context_sentinel",
                )
                sentinel_config = replace(self.config, workloads=(workload,))
                contract = resolve_benchmark_protocol_contracts(
                    sentinel_config,
                    candidate.fidelity,
                    discovery=self.discovery,
                    benchy=self.benchy,
                    tokenizer_path=self.tokenizer,
                    include_content_probes=False,
                )[name]
            else:
                workload = configured.get(name)
                if workload is None:
                    # Unknown historical definitions are preserved but cannot be
                    # converted into a trustworthy physical cost silently.
                    raise MissingRequiredEvidence(
                        f"cannot reconcile physical cost for unknown workload {name!r}"
                    )
                contract = contracts[name]

            cache_status: CacheReuseStatus | None = None
            if workload.cache_reuse_expected:
                statuses: list[CacheReuseStatus] = []
                for owned in owned_rows:
                    classification = classifications.get(int(owned["execution_id"]))
                    evidence = (classification or {}).get("evidence")
                    raw_status = (
                        evidence.get("cache_reuse_status")
                        if isinstance(evidence, dict)
                        else None
                    )
                    try:
                        statuses.append(CacheReuseStatus(str(raw_status)))
                    except (TypeError, ValueError):
                        statuses.append(CacheReuseStatus.UNCONFIRMED)
                if CacheReuseStatus.FALLBACK in statuses:
                    cache_status = CacheReuseStatus.FALLBACK
                elif statuses and all(item is CacheReuseStatus.CONFIRMED for item in statuses):
                    cache_status = CacheReuseStatus.CONFIRMED
                elif statuses and all(
                    item in {CacheReuseStatus.CONFIRMED, CacheReuseStatus.INFERRED}
                    for item in statuses
                ):
                    cache_status = CacheReuseStatus.INFERRED
                else:
                    cache_status = CacheReuseStatus.UNCONFIRMED

            owned_count = min(repetitions, len(owned_rows))
            breakdown = workload_cost_breakdown(
                self.config,
                candidate.fidelity,
                workload,
                protocol_contract=contract,
                reused_repetitions=max(0, repetitions - owned_count),
                cache_status=cache_status,
                reused_cache_status=cache_status,
            )
            logical += breakdown.normalized_logical_cost_to_run
            physical += breakdown.normalized_physical_cost_reserved
            avoided += breakdown.normalized_reuse_avoided_physical_cost
            workload_detail[name] = {
                **breakdown.to_dict(),
                "owned_execution_ids": [int(row["execution_id"]) for row in owned_rows],
            }

        include_structured_sentinel = any(
            configured.get(name) is not None
            and configured[name].content_profile == "code-json"
            for name in grouped
        )
        trial_auxiliary_legs = resolve_trial_auxiliary_protocol_legs(
            self.config,
            discovery=self.discovery,
            tokenizer_path=self.tokenizer,
            include_structured_sentinel=include_structured_sentinel,
        )
        # Historical rows do not preserve the structured-sentinel response, so its
        # bounded fallback remains a conservative modelled reserve.  The startup
        # sentinel does persist attempt diagnostics; when those are available we
        # charge only the request(s) that actually occurred.
        startup_artifact = self.paths.trials / f"trial-{trial_id:06d}" / "correctness-sentinel.json"
        startup_attempt_count: int | None = None
        if startup_artifact.is_file():
            try:
                startup_payload = json.loads(startup_artifact.read_text(encoding="utf-8"))
                attempts = startup_payload.get("attempts")
                if isinstance(attempts, list):
                    startup_attempt_count = max(1, len(attempts))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                startup_attempt_count = None
        charged_auxiliary_legs = []
        for leg in trial_auxiliary_legs:
            if leg.name.startswith("correctness_sentinel.fallback_retry"):
                if startup_attempt_count == 1:
                    continue
            charged_auxiliary_legs.append(leg)
        baseline_tokens = max(
            1,
            next(
                (int(detail["baseline_tokens"]) for detail in workload_detail.values()),
                sum(
                    (workload.prompt_tokens or workload.effective_new_prompt_tokens)
                    + workload.generation_tokens
                    for workload in workloads_for_fidelity(self.config.workloads, Fidelity.SMOKE)
                ),
            ),
        )
        auxiliary_tokens = sum(leg.total_tokens for leg in charged_auxiliary_legs)
        physical += auxiliary_tokens / baseline_tokens
        auxiliary_detail = {
            "protocol": "trial-auxiliary-inference-v1",
            "startup_attempt_count": startup_attempt_count,
            "structured_sentinel_modelled": include_structured_sentinel,
            "physical_tokens": auxiliary_tokens,
            "normalized_physical_cost": auxiliary_tokens / baseline_tokens,
            "legs": [leg.to_dict() for leg in charged_auxiliary_legs],
        }

        source_fingerprint = json_fingerprint(
            {
                "protocol": PHYSICAL_COST_PROTOCOL,
                "trial_id": int(trial_id),
                "candidate_fingerprint": self._candidate_fingerprint(candidate),
                "workloads": {
                    name: {
                        "execution_ids": detail["owned_execution_ids"],
                        "cache_status": detail["cache_status"],
                        "physical_tokens_reserved": detail["physical_tokens_reserved"],
                    }
                    for name, detail in workload_detail.items()
                },
                "trial_auxiliary": auxiliary_detail,
            }
        )
        return database.record_trial_cost_accounting(
            self.study_id,
            trial_id=int(trial_id),
            phase_id=str(
                (database.get_trial(int(trial_id)) or {}).get("phase_id")
                or self.phase.value
            ),
            protocol=PHYSICAL_COST_PROTOCOL,
            event_key=f"trial-physical-cost:{trial_id}:{source_fingerprint}",
            basis=basis,
            logical_evidence_cost=logical,
            physical_compute_cost=physical,
            avoided_compute_cost=avoided,
            observed=False,
            evidence={
                "source_fingerprint": source_fingerprint,
                "candidate_fingerprint": self._candidate_fingerprint(candidate),
                "fidelity": int(candidate.fidelity),
                "workloads": workload_detail,
                "trial_auxiliary": auxiliary_detail,
                "legacy_resource_preserved": True,
            },
        )

    def _reconciliation_source_fingerprint(
        self,
        database: StudyDatabase,
    ) -> str:
        """Fingerprint immutable/raw study evidence, excluding POST42 overlays."""

        trial_rows = [
            dict(row)
            for row in database.connection.execute(
                """
                SELECT id, phase_id, status, fidelity, proposal_reason, parent_trial_id,
                       diagnostic_only, parameters_json, parameters_fingerprint,
                       candidate_fingerprint, configuration_fingerprint,
                       environment_fingerprint, model_fingerprint, llama_cpp_fingerprint,
                       docker_image_fingerprint, benchmark_definition_fingerprint,
                       proposed_at, started_at, ended_at
                FROM trials WHERE study_id=? ORDER BY id
                """,
                (self.study_id,),
            ).fetchall()
        ]
        execution_rows = [
            dict(row)
            for row in database.connection.execute(
                """
                SELECT execution_id, trial_id, candidate_fingerprint,
                       workload_definition_fingerprint,
                       benchmark_environment_fingerprint, repetition_index,
                       status, correctness_passed, contamination_status,
                       excluded_sample_reason, prompt_tokens_requested,
                       generation_tokens_requested, prompt_tokens_actual,
                       generation_tokens_actual, prompt_tps, generation_tps,
                       ttfr_ms, estimated_prompt_processing_ms, ttft_ms,
                       e2e_ttft_ms, prompt_processing_ms, generation_duration_ms,
                       total_request_latency_ms, inter_token_latency_mean_ms,
                       inter_token_latency_p50_ms, inter_token_latency_p95_ms,
                       total_tokens_per_second, cache_evidence_json, raw_json
                FROM workload_executions WHERE study_id=? ORDER BY execution_id
                """,
                (self.study_id,),
            ).fetchall()
        ]
        logs: dict[str, Any] = {}
        for trial in trial_rows:
            path = self.paths.trials / f"trial-{int(trial['id']):06d}" / "server.log"
            if path.is_file():
                logs[str(trial["id"])] = chunked_file_fingerprint(path)
        return json_fingerprint(
            {
                "protocol": _POST42_RECONCILIATION_PROTOCOL,
                "config_fingerprint": config_fingerprint(self.config),
                "trials": trial_rows,
                "workload_executions": execution_rows,
                "server_logs": logs,
            }
        )

    def reconcile_derived_state(
        self,
        database: StudyDatabase,
    ) -> dict[str, Any]:
        """Append POST42 interpretations without rewriting historical evidence.

        The source fingerprint deliberately excludes every schema-v9 derived table,
        so repeating reconciliation against unchanged raw evidence returns the same
        completed run. Cache classifications, physical cost overlays and promotion
        assessments are append-only/idempotent; trial/workload source rows are not
        modified by this method.
        """

        source_fingerprint = self._reconciliation_source_fingerprint(database)
        run = database.begin_reconciliation(
            self.study_id,
            protocol=_POST42_RECONCILIATION_PROTOCOL,
            source_fingerprint=source_fingerprint,
        )
        if str(run.get("status")) == "completed":
            report = dict(run.get("report") or {})
            return {
                **report,
                "reconciliation_id": int(run["id"]),
                "idempotent_replay": True,
            }

        before_cost = database.effective_cost_breakdown(self.study_id, self.config)
        before_classifications = database.latest_workload_evidence_classifications(
            self.study_id
        )
        report: dict[str, Any] = {
            "protocol": _POST42_RECONCILIATION_PROTOCOL,
            "source_fingerprint": source_fingerprint,
            "reconciliation_id": int(run["id"]),
            "idempotent_replay": False,
            "raw_rows_modified": False,
            "trials": [],
        }
        try:
            for row in database.list_trials(self.study_id):
                trial_id = int(row["id"])
                candidate = self._candidate_from_row(row)
                server_log = self.paths.trials / f"trial-{trial_id:06d}" / "server.log"
                server_log_text = (
                    server_log.read_text(encoding="utf-8", errors="replace")
                    if server_log.is_file()
                    else ""
                )
                classifications = self._classify_trial_cache_evidence(
                    database,
                    trial_id=trial_id,
                    server_log_text=server_log_text,
                    source_artifact=(
                        str(server_log.relative_to(self.paths.root))
                        if server_log.is_file()
                        else None
                    ),
                )
                accounting = self._record_trial_physical_cost_accounting(
                    database,
                    candidate,
                    trial_id,
                    basis="post42-historical-reconciliation",
                )

                effective_score: float | None = None
                effective_qualified = bool(row.get("qualified"))
                assessment_reasons: list[str] = []
                resource_overlay: dict[str, Any] = {}
                assessment_error: str | None = None
                status = TrialStatus(str(row["status"]))
                if status.terminal and row.get("score") is not None:
                    try:
                        metrics = self._persisted_candidate_metrics(database, candidate)
                        baseline_candidate = Candidate(
                            parameters=dict(self.config.baseline),
                            reason=ProposalReason.BASELINE,
                            fidelity=candidate.fidelity,
                        )
                        baseline = {
                            metric.workload: metric
                            for metric in self._persisted_candidate_metrics(
                                database, baseline_candidate
                            )
                        }
                        scored = score_metrics(
                            metrics,
                            self.config.workloads,
                            baseline=baseline,
                            finalist=candidate.fidelity >= Fidelity.FINALIST,
                            latency_metric=self.config.objectives.latency.metric,
                            fidelity=int(candidate.fidelity),
                            outlier_policy=self.config.benchmark.outlier_policy,
                            minimum_workload_coverage=(
                                self.config.benchmark.minimum_comparable_workload_coverage
                            ),
                        )
                        effective_score = float(scored.score)
                        comparison = build_comparison_evidence(
                            self.config, candidate.fidelity, metrics
                        )
                        convergence = self._reconstruct_convergence_evidence(
                            database, trial_id, dict(row.get("resource", {}))
                        )
                        resource_overlay = {
                            "score_protocol": SCORE_PROTOCOL,
                            "comparison_evidence": comparison,
                            "convergence_evidence": convergence,
                            "disqualifications": list(scored.disqualifications),
                            "derived_reconciliation": {
                                "protocol": _POST42_RECONCILIATION_PROTOCOL,
                                "source_fingerprint": source_fingerprint,
                                "historical_score": row.get("score"),
                                "raw_measurements_changed": False,
                            },
                        }
                        environment = str(
                            (getattr(self, "current_environment", {}) or {}).get(
                                "environment_fingerprint"
                            )
                            or self.discovery.get("environment_fingerprint")
                            or row.get("environment_fingerprint")
                            or ""
                        )
                        if self.config.long_context_sentinel.enabled and environment:
                            semantic = self._semantic_sentinel_evidence(
                                database,
                                candidate_fingerprint=self._candidate_fingerprint(candidate),
                                candidate_fidelity=candidate.fidelity,
                                benchmark_environment_fingerprint=environment,
                            )
                            existing_sentinel = dict(
                                (row.get("resource") or {}).get(
                                    "long_context_sentinel", {}
                                )
                            )
                            pending_sentinel_was_required = bool(
                                existing_sentinel.get("incumbent_pending_sentinel", False)
                            )
                            if pending_sentinel_was_required:
                                # Reconciliation must not create the historical recovery
                                # loophole again: if this trial had an explicit pending
                                # qualification gate, every promotion path must enforce it.
                                # A semantically compatible execution can satisfy the gate,
                                # but the derived assessment records the exact evidence that
                                # did so rather than silently ignoring qualified=0 in v8.
                                resource_overlay["promotion_policy"] = {
                                    "qualification_required": True,
                                    "source": "post42-historical-pending-sentinel",
                                }
                            if semantic is not None:
                                satisfying_execution_id = int(
                                    semantic["execution"]["execution_id"]
                                )
                                existing_sentinel.update(
                                    {
                                        "incumbent_pending_sentinel": False,
                                        "semantic_evidence_reused": True,
                                        "satisfying_execution_id": satisfying_execution_id,
                                    }
                                )
                                if pending_sentinel_was_required:
                                    # F0-F3 do not use ScoreResult.qualified (that bit is
                                    # deliberately reserved for the F4 near-full gate).
                                    # Their long-context qualification is satisfied by the
                                    # semantic sentinel contract itself.
                                    effective_qualified = True
                                    resource_overlay["derived_qualification"] = {
                                        "qualified": effective_qualified,
                                        "protocol": "post42-semantic-sentinel-qualification-v1",
                                        "satisfying_execution_id": satisfying_execution_id,
                                        "raw_trial_qualified_unchanged": bool(row.get("qualified")),
                                    }
                            resource_overlay["long_context_sentinel"] = existing_sentinel

                        assessment_resource = {
                            **dict(row.get("resource", {})),
                            **resource_overlay,
                        }
                        provisional = TrialOutcome(
                            status=status,
                            trial_id=trial_id,
                            score=effective_score,
                            qualified=effective_qualified,
                            resource_summary=assessment_resource,
                        )
                        eligibility = assess_promotion_eligibility(
                            self.config, candidate, provisional
                        )
                        assessment_reasons = list(eligibility.reasons)
                        promotion_eligible = eligibility.eligible
                    except (MissingRequiredEvidence, MissingBaselineEvidence) as exc:
                        assessment_error = str(exc)
                        assessment_reasons = [str(exc)]
                        promotion_eligible = False
                        resource_overlay = {
                            "promotion_excluded": True,
                            "derived_reconciliation": {
                                "protocol": _POST42_RECONCILIATION_PROTOCOL,
                                "source_fingerprint": source_fingerprint,
                                "historical_score": row.get("score"),
                                "raw_measurements_changed": False,
                                "status": "incomplete-required-evidence",
                                "reason": str(exc),
                            },
                        }
                    assessment_evidence = {
                        "source_fingerprint": source_fingerprint,
                        "historical_score": row.get("score"),
                        "effective_score": effective_score,
                        "effective_qualified": effective_qualified,
                        "resource_overlay": resource_overlay,
                        "error": assessment_error,
                        "cache_classification_ids": [
                            int(item["id"]) for item in classifications
                        ],
                        "cost_accounting_id": (
                            int(accounting["id"]) if accounting is not None else None
                        ),
                    }
                    database.record_trial_assessment(
                        self.study_id,
                        trial_id=trial_id,
                        protocol=_POST42_RECONCILIATION_PROTOCOL,
                        evidence_fingerprint=json_fingerprint(assessment_evidence),
                        score=effective_score,
                        score_kind=(
                            "corrected-derived-score"
                            if effective_score is not None
                            else "incomplete-required-evidence"
                        ),
                        qualified=effective_qualified,
                        promotion_eligible=promotion_eligible,
                        reasons=assessment_reasons,
                        evidence=assessment_evidence,
                    )
                else:
                    promotion_eligible = False

                report["trials"].append(
                    {
                        "trial_id": trial_id,
                        "status": status.value,
                        "historical_score": row.get("score"),
                        "effective_score": effective_score,
                        "cache_classifications": len(classifications),
                        "physical_cost": (
                            float(accounting["physical_compute_cost"])
                            if accounting is not None
                            else None
                        ),
                        "promotion_eligible": promotion_eligible,
                        "assessment_reasons": assessment_reasons,
                    }
                )

            after_classifications = database.latest_workload_evidence_classifications(
                self.study_id
            )
            after_cost = database.effective_cost_breakdown(self.study_id, self.config)
            counts: dict[str, int] = {}
            for item in after_classifications.values():
                key = str(item.get("classification") or "unknown")
                counts[key] = counts.get(key, 0) + 1
            report.update(
                {
                    "status": "completed",
                    "before": {
                        "derived_cache_classifications": len(before_classifications),
                        "physical_compute_cost": float(
                            before_cost["physical_compute_cost"]
                        ),
                        "derived_cost_trials": int(before_cost["derived_trial_count"]),
                    },
                    "after": {
                        "derived_cache_classifications": len(after_classifications),
                        "cache_classification_counts": counts,
                        "physical_compute_cost": float(
                            after_cost["physical_compute_cost"]
                        ),
                        "derived_cost_trials": int(after_cost["derived_trial_count"]),
                    },
                    "promotion_frontier": [
                        item["trial_id"]
                        for item in report["trials"]
                        if item["promotion_eligible"]
                    ],
                }
            )
            database.finish_reconciliation(
                self.study_id,
                int(run["id"]),
                report=report,
                status="completed",
            )
            return report
        except Exception as exc:
            failure = {
                **report,
                "status": "failed",
                "error_class": type(exc).__name__,
                "error": str(exc),
            }
            database.finish_reconciliation(
                self.study_id,
                int(run["id"]),
                report=failure,
                status="failed",
            )
            raise

    def _trial_execution_cost_summary(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        trial_id: int,
    ) -> dict[str, Any]:
        """Reconstruct actual token-equivalent cost from committed executions.

        This is intentionally independent of trial terminal status.  A benchmark can
        finish all atomic workload executions and fail later during scoring; the
        compute already happened and must be durably charged exactly once.
        """
        configured = {workload.name: workload for workload in self.config.workloads}
        rows = database.connection.execute(
            """
            SELECT execution.status, definition.name
            FROM workload_executions AS execution
            JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=? AND execution.trial_id=?
            ORDER BY execution.execution_id
            """,
            (self.study_id, int(trial_id)),
        ).fetchall()
        completed_names = [
            str(row["name"]) for row in rows if str(row["status"]) == "completed"
        ]
        actual = 0.0
        objective_completed = 0
        sentinel_completed = 0
        repetitions = max(1, self.config.benchmark.repetitions_for(candidate.fidelity))
        unknown: list[str] = []
        for name in completed_names:
            if name == "long-context-sentinel":
                actual += _normalized_sentinel_cost(self.config, candidate.fidelity)
                sentinel_completed += 1
                continue
            workload = configured.get(name)
            if workload is None:
                unknown.append(name)
                continue
            actual += normalized_workload_cost(
                self.config, candidate.fidelity, workload
            ) / repetitions
            if float(workload.weight) > 0.0:
                objective_completed += 1
        return {
            "normalized_cost_actual": float(actual),
            "normalized_cost_protocol": _NORMALIZED_COST_PROTOCOL,
            "completed_execution_count": len(completed_names),
            "completed_objective_execution_count": objective_completed,
            "completed_sentinel_execution_count": sentinel_completed,
            "unknown_workload_names": sorted(set(unknown)),
        }

    def _recover_missing_baseline_failures(
        self,
        database: StudyDatabase,
    ) -> list[Candidate]:
        """Salvage POST37 late baseline failures without discarding raw evidence."""
        recovered: list[Candidate] = []
        for row in database.list_trials(
            self.study_id, statuses=[TrialStatus.INTERNAL_ERROR]
        ):
            if str(row.get("error_class") or "") != "MissingBaselineEvidence":
                continue
            candidate = self._candidate_from_row(row)
            if self._is_canonical_baseline(candidate):
                continue
            trial_id = int(row["id"])
            cost = self._trial_execution_cost_summary(database, candidate, trial_id)
            if int(cost.get("completed_execution_count", 0)) <= 0:
                continue
            resource = dict(row.get("resource", {}))
            planned = float(
                resource.get(
                    "normalized_cost_planned",
                    normalized_fidelity_cost(self.config, candidate.fidelity),
                )
            )
            actual = float(cost["normalized_cost_actual"])
            resource.update(cost)
            resource["normalized_cost_planned"] = planned
            resource["normalized_cost_avoided"] = max(0.0, planned - actual)
            resource["failure_cost_accounting"] = {
                "protocol": "post38-committed-execution-cost-v1",
                "source_status": TrialStatus.INTERNAL_ERROR.value,
                "source_error_class": "MissingBaselineEvidence",
                "raw_measurements_preserved": True,
            }
            resource["baseline_prerequisite_recovery"] = {
                "protocol": "same-fidelity-baseline-prerequisite-v1",
                "requeue_after_baseline": True,
                "source_trial_id": trial_id,
            }
            database.supersede_missing_baseline_failure(
                self.study_id, trial_id, resource_summary=resource
            )
            recovered.append(candidate)
        return recovered

    def _reopen_ready_missing_baseline_rescores(
        self,
        database: StudyDatabase,
    ) -> list[tuple[Candidate, int]]:
        """Reopen salvaged rows once their exact-fidelity baseline exists.

        POST39 preserved valid executions in a SUPERSEDED source row.  Creating a
        second trial to consume those rows would make the evidence look reused and
        would either lose its one legitimate fresh-evidence credit or double count
        compute.  POST40 therefore reopens the *same* source row only when:

        * its same-fidelity baseline is now scoreable;
        * every required workload repetition is already committed and clean; and
        * no additional sentinel/workload cost is required.

        The normal execution path then aggregates the existing rows, performs no
        new llama-benchy executions, and writes the score back to the original id.
        """
        reopened: list[tuple[Candidate, int]] = []
        for row in database.list_trials(
            self.study_id, statuses=[TrialStatus.SUPERSEDED]
        ):
            if str(row.get("phase_id") or "") != self.phase.value:
                continue
            resource = dict(row.get("resource", {}))
            accounting = dict(resource.get("failure_cost_accounting", {}))
            recovery = dict(resource.get("baseline_prerequisite_recovery", {}))
            if (
                str(accounting.get("source_error_class") or "")
                != "MissingBaselineEvidence"
                or not bool(recovery.get("requeue_after_baseline"))
            ):
                continue
            candidate = self._candidate_from_row(row)
            if self._is_canonical_baseline(candidate):
                continue
            if self._missing_baseline_prerequisite_workloads(database, candidate):
                continue
            sentinel = self._sentinel_decision(
                database,
                candidate,
                candidate_fingerprint=self._candidate_fingerprint(candidate),
            )
            base_cost, sentinel_cost, planned_full = self._incremental_candidate_cost(
                database, candidate, sentinel_run=bool(sentinel.run)
            )
            required = float(base_cost) + float(sentinel_cost)
            if required > 1e-12:
                continue
            trial_id = int(row["id"])
            owned = self._trial_execution_cost_summary(database, candidate, trial_id)
            if int(owned.get("completed_objective_execution_count", 0)) <= 0:
                continue
            database.reopen_superseded_missing_baseline_for_rescore(
                self.study_id,
                trial_id,
                recovery_detail={
                    "protocol": "post40-same-row-zero-cost-rescore-v1",
                    "incremental_required_cost": required,
                    "planned_full_cost": float(planned_full),
                    "owned_completed_executions": int(
                        owned.get("completed_execution_count", 0)
                    ),
                    "owned_objective_executions": int(
                        owned.get("completed_objective_execution_count", 0)
                    ),
                    "baseline_fidelity": int(candidate.fidelity),
                },
            )
            reopened.append((candidate, trial_id))
        if reopened:
            atomic_write_json(
                self.paths.root / "zero-cost-rescore-recovery.json",
                {
                    "reopened_at": utc_now(),
                    "phase": self.phase.value,
                    "protocol": "post40-same-row-zero-cost-rescore-v1",
                    "trials": [
                        {
                            "trial_id": trial_id,
                            "fidelity": int(candidate.fidelity),
                            "reason": candidate.reason.value,
                            "parent_trial_id": candidate.parent_trial_id,
                            "candidate_fingerprint": self._candidate_fingerprint(candidate),
                        }
                        for candidate, trial_id in reopened
                    ],
                },
            )
        return reopened

    def _reconstruct_convergence_evidence(
        self,
        database: StudyDatabase,
        trial_id: int,
        resource_summary: dict[str, Any],
    ) -> dict[str, Any]:
        """Rebuild POST36 fresh-objective evidence from durable execution rows.

        This is intentionally DB-backed for migrated studies: a trial that only ran
        a zero-weight long-context sentinel must not become a new convergence
        observation, while a resumed trial that really completed objective workload
        executions in its own row remains informative.
        """

        rows = database.connection.execute(
            """
            SELECT execution.status, definition.name
            FROM workload_executions AS execution
            JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=? AND execution.trial_id=?
            """,
            (self.study_id, int(trial_id)),
        ).fetchall()
        completed_names = [
            str(row["name"])
            for row in rows
            if str(row["status"]) == "completed"
        ]
        if rows:
            objective_names = {
                workload.name
                for workload in self.config.workloads
                if float(workload.weight) > 0.0
            }
            fresh_objective = sum(name in objective_names for name in completed_names)
            fresh_total = len(completed_names)
            return {
                "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
                "fresh_objective_executions": int(fresh_objective),
                "fresh_total_executions": int(fresh_total),
                "eligible": fresh_objective > 0,
                "source": "database-workload-executions-migration",
            }

        # A POST35 reuse-only trial has no executions owned by the trial itself and
        # explicitly records zero new executions.  Keep that zero durable.
        fallback = convergence_evidence_marker(resource_summary)
        return {
            **fallback,
            "source": str(fallback.get("source") or "resource-summary-migration"),
        }

    def _reconcile_optimizer(self, database: StudyDatabase) -> None:
        """Replay committed evidence missing from the last optimizer checkpoint."""
        # Reconciliation is also used by crash-recovery/failure-injection paths
        # that can rehydrate a minimal runner around a persisted optimizer.  The
        # optimizer carries the authoritative immutable study config, so make it
        # available before any protocol/comparability checks run.
        if not hasattr(self, "config"):
            self.config = self.optimizer.config
        if not hasattr(self, "search_space"):
            self.search_space = self.optimizer.search_space
        if not hasattr(self, "phase"):
            self.phase = default_phase_for_mode(self.config.study.mode)
        if not hasattr(self, "phase_policy"):
            self.phase_policy = PHASE_POLICIES[self.phase]
        if not hasattr(self, "paths"):
            self.paths = StudyPaths(database.path.parent)
        confidence_protocol = SCORE_CONFIDENCE_PROTOCOL
        previous_optimizer_protocol = self.optimizer.evidence_protocol
        optimizer_migration_required = (
            previous_optimizer_protocol != _OPTIMIZER_EVIDENCE_PROTOCOL
        )
        # post38: POST37 could execute a promoted F2 candidate before its exact
        # same-fidelity baseline existed, then fail only during scoring.  Convert
        # that terminal internal error into a superseded evidence carrier, preserve
        # its raw executions/cost, and requeue the candidate after reconciliation.
        prerequisite_recovery = self._recover_missing_baseline_failures(database)
        # post40: if the prerequisite baseline has since completed, recover the
        # same salvaged trial id as an already-admitted score-only resume.  This is
        # intentionally done before optimizer replay so the old SUPERSEDED outcome
        # is removed from observed state and cannot block the rescore.
        ready_rescores = self._reopen_ready_missing_baseline_rescores(database)
        trial_rows = database.list_trials(self.study_id)
        derived_db_migration_required = any(
            TrialStatus(str(row["status"]))
            in {
                TrialStatus.COMPLETED,
                TrialStatus.PROMOTED,
                TrialStatus.PRUNED,
            }
            and row.get("score") is not None
            and (
                row.get("resource", {}).get("score_protocol") != SCORE_PROTOCOL
                or not isinstance(
                    row.get("resource", {}).get("score_confidence"), dict
                )
                or row.get("resource", {})
                .get("score_confidence", {})
                .get("protocol")
                != confidence_protocol
                or row.get("resource", {}).get("normalized_cost_protocol")
                != _NORMALIZED_COST_PROTOCOL
                or not has_current_comparison_evidence_marker(
                    self.config,
                    int(row["fidelity"]),
                    dict(row.get("resource", {})),
                )
                or not has_current_convergence_evidence_marker(
                    dict(row.get("resource", {}))
                )
            )
            for row in trial_rows
        )
        migration_backup: Path | None = None
        if derived_db_migration_required or optimizer_migration_required:
            migration_backup = database.create_online_backup("derived-score")
        rescored_any = False
        migrations: list[dict[str, Any]] = []
        for row in trial_rows:
            candidate = self._candidate_from_row(row)
            trial_id = int(row["id"])
            status = TrialStatus(str(row["status"]))
            if status is not TrialStatus.SUPERSEDED:
                self.optimizer.register_persisted(candidate)
            resource = dict(row.get("resource", {}))
            if not status.terminal:
                self.optimizer.reopen_persisted_trial(trial_id)
            confidence_raw = resource.get("score_confidence")
            needs_comparison_marker = (
                status in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                }
                and row.get("score") is not None
                and not has_current_comparison_evidence_marker(
                    self.config,
                    candidate.fidelity,
                    resource,
                )
            )
            needs_convergence_marker = (
                status
                in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                }
                and row.get("score") is not None
                and not has_current_convergence_evidence_marker(resource)
            )
            needs_rescore = (
                status in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                }
                and row.get("score") is not None
                and (
                    resource.get("score_protocol") != SCORE_PROTOCOL
                    or not isinstance(confidence_raw, dict)
                    or confidence_raw.get("protocol") != confidence_protocol
                    or resource.get("normalized_cost_protocol")
                    != _NORMALIZED_COST_PROTOCOL
                )
            )
            migrated_metrics: list[WorkloadMetrics] | None = None
            if needs_rescore:
                metrics = [
                    _workload_metric_from_database_row(item)
                    for item in database.workload_metrics(trial_id)
                ]
                migrated_metrics = metrics
                if metrics:
                    persisted_components = dict(resource.get("score_components", {}))
                    persisted_factors = {
                        name.removeprefix("factor:"): float(value)
                        for name, value in persisted_components.items()
                        if name.startswith("factor:") and isinstance(value, (int, float))
                    }
                    baseline_metrics = self._baseline_metrics(
                        database,
                        candidate=candidate,
                    )
                    try:
                        scored = score_metrics(
                            metrics,
                            self.config.workloads,
                            baseline=baseline_metrics,
                            finalist=candidate.fidelity >= Fidelity.FINALIST,
                            resource_factors=persisted_factors,
                            latency_metric=self.config.objectives.latency.metric,
                            fidelity=int(candidate.fidelity),
                            outlier_policy=self.config.benchmark.outlier_policy,
                            minimum_workload_coverage=(
                                self.config.benchmark.minimum_comparable_workload_coverage
                            ),
                        )
                    except MissingRequiredEvidence as exc:
                        # Historical partial-axis fixtures and legacy studies are
                        # evidence, not a license to synthesize missing objective
                        # values. Preserve the original row and append an explicit
                        # ineligible assessment; normal optimizer replay can still
                        # observe its historical outcome without a migration crash.
                        evidence = {
                            "trial_id": trial_id,
                            "fidelity": int(candidate.fidelity),
                            "reason": str(exc),
                            "historical_score": row.get("score"),
                            "raw_measurements_changed": False,
                        }
                        database.record_trial_assessment(
                            self.study_id,
                            trial_id=trial_id,
                            protocol=SCORE_PROTOCOL,
                            evidence_fingerprint=json_fingerprint(evidence),
                            score=None,
                            score_kind="incomplete-evidence",
                            qualified=False,
                            promotion_eligible=False,
                            reasons=[str(exc)],
                            evidence=evidence,
                        )
                        migrations.append({**evidence, "assessment_only": True})
                        resource["promotion_excluded"] = True
                        resource["derived_assessment"] = {
                            "protocol": SCORE_PROTOCOL,
                            "status": "incomplete-evidence",
                            "reason": str(exc),
                        }
                        incomplete_outcome = TrialOutcome(
                            status=status,
                            trial_id=trial_id,
                            score=(
                                float(row["score"])
                                if isinstance(row.get("score"), (int, float))
                                else None
                            ),
                            qualified=False,
                            resource_summary=resource,
                        )
                        self.optimizer.observe(candidate, incomplete_outcome)
                        continue
                    confidence = score_confidence(
                        metrics,
                        self.config.workloads,
                        baseline=baseline_metrics,
                        resource_factors=persisted_factors,
                        seed=self.config.study.seed + trial_id,
                        latency_metric=self.config.objectives.latency.metric,
                        confidence_level=self.config.benchmark.confidence_level,
                        fidelity=int(candidate.fidelity),
                        outlier_policy=self.config.benchmark.outlier_policy,
                        minimum_workload_coverage=(
                            self.config.benchmark.minimum_comparable_workload_coverage
                        ),
                    )
                    workload_confidence = workload_score_confidence(
                        metrics,
                        self.config.workloads,
                        baseline=baseline_metrics,
                        seed=self.config.study.seed + trial_id,
                        latency_metric=self.config.objectives.latency.metric,
                        confidence_level=self.config.benchmark.confidence_level,
                        fidelity=int(candidate.fidelity),
                        outlier_policy=self.config.benchmark.outlier_policy,
                        minimum_workload_coverage=(
                            self.config.benchmark.minimum_comparable_workload_coverage
                        ),
                    )
                    objectives = objective_summary(
                        metrics,
                        self.config.workloads,
                        latency_metric=self.config.objectives.latency.metric,
                    )
                    completed_sentinel_count = sum(
                        1
                        for metric in metrics
                        if metric.workload == "long-context-sentinel"
                    )
                    expected_sentinel_cost = (
                        completed_sentinel_count
                        * _normalized_sentinel_cost(self.config, candidate.fidelity)
                    )
                    try:
                        recorded_sentinel_cost = max(
                            0.0,
                            float(
                                resource.get(
                                    "normalized_cost_long_context_sentinel",
                                    0.0,
                                )
                            ),
                        )
                    except (TypeError, ValueError):
                        recorded_sentinel_cost = 0.0
                    missing_sentinel_cost = max(
                        0.0,
                        expected_sentinel_cost - recorded_sentinel_cost,
                    )
                    planned_cost = float(
                        resource.get(
                            "normalized_cost_planned",
                            normalized_fidelity_cost(self.config, candidate.fidelity),
                        )
                    )
                    avoided_cost = float(resource.get("normalized_cost_avoided", 0.0))
                    actual_cost = float(
                        resource.get(
                            "normalized_cost_actual",
                            max(0.0, planned_cost - avoided_cost),
                        )
                    )
                    resource["normalized_cost_planned"] = (
                        planned_cost + missing_sentinel_cost
                    )
                    resource["normalized_cost_actual"] = actual_cost + missing_sentinel_cost
                    resource["normalized_cost_long_context_sentinel"] = (
                        expected_sentinel_cost
                    )
                    resource["normalized_cost_protocol"] = _NORMALIZED_COST_PROTOCOL
                    previous_score = float(row["score"])
                    migrated_score = float(scored.score)
                    resource["score_protocol"] = SCORE_PROTOCOL
                    resource["score_reference"] = {
                        "baseline_fingerprint": self._canonical_baseline_fingerprint(),
                        "baseline_fidelity": int(candidate.fidelity),
                        "comparison_signature": expected_comparison_signature(
                            self.config, candidate.fidelity
                        ),
                        "candidate_is_canonical_baseline": self._is_canonical_baseline(candidate),
                    }
                    resource["score_components"] = scored.components
                    resource["score_confidence"] = {
                        "estimate": confidence.estimate,
                        "median": confidence.median,
                        "low": confidence.low,
                        "high": confidence.high,
                        "repetitions": confidence.repetitions,
                        "protocol": confidence.protocol or confidence_protocol,
                        "uncertainty_kind": confidence.uncertainty_kind,
                        "coverage_claim": confidence.coverage_claim,
                        "confidence_level": confidence.confidence_level,
                        "derived_score_migrated": True,
                        "previous_persisted_score": previous_score,
                    }
                    resource["objective_summary"] = objectives
                    resource["workload_score_confidence"] = {
                        name: {
                            "median": value.median,
                            "low": value.low,
                            "high": value.high,
                            "repetitions": value.repetitions,
                            "estimate": value.estimate,
                            "protocol": value.protocol,
                            "uncertainty_kind": value.uncertainty_kind,
                            "coverage_claim": value.coverage_claim,
                            "confidence_level": value.confidence_level,
                        }
                        for name, value in workload_confidence.items()
                    }
                    database.update_trial_derived_evidence(
                        self.study_id,
                        trial_id,
                        score=migrated_score,
                        resource_summary=resource,
                    )
                    row["score"] = migrated_score
                    rescored_any = True
                    migrations.append(
                        {
                            "trial_id": trial_id,
                            "previous_score": previous_score,
                            "score": migrated_score,
                            "proposal_reason": candidate.reason.value,
                            "fidelity": int(candidate.fidelity),
                        }
                    )
            if needs_comparison_marker:
                if migrated_metrics is None:
                    migrated_metrics = [
                        _workload_metric_from_database_row(item)
                        for item in database.workload_metrics(trial_id)
                    ]
                sequential = resource.get("sequential_pruning", {})
                sequentially_pruned = (
                    isinstance(sequential, dict) and bool(sequential.get("pruned"))
                )
                skipped = (
                    int(sequential.get("executions_skipped", 0))
                    if isinstance(sequential, dict)
                    and isinstance(sequential.get("executions_skipped", 0), int)
                    else 0
                )
                resource["comparison_evidence"] = build_comparison_evidence(
                    self.config,
                    candidate.fidelity,
                    migrated_metrics,
                    sequentially_pruned=sequentially_pruned,
                    executions_skipped=skipped,
                )
                database.update_trial_derived_evidence(
                    self.study_id,
                    trial_id,
                    score=float(row["score"]),
                    resource_summary=resource,
                )
                rescored_any = True
                migrations.append(
                    {
                        "trial_id": trial_id,
                        "score": float(row["score"]),
                        "proposal_reason": candidate.reason.value,
                        "fidelity": int(candidate.fidelity),
                        "comparison_evidence_migrated": True,
                        "comparable": bool(
                            resource["comparison_evidence"]["comparable"]
                        ),
                    }
                )
            if needs_convergence_marker:
                marker = self._reconstruct_convergence_evidence(
                    database,
                    trial_id,
                    resource,
                )
                resource["convergence_evidence"] = marker
                workload_reuse = resource.get("workload_reuse")
                if isinstance(workload_reuse, dict):
                    workload_reuse["new_objective_executions_added"] = int(
                        marker.get("fresh_objective_executions", 0)
                    )
                database.update_trial_derived_evidence(
                    self.study_id,
                    trial_id,
                    score=float(row["score"]),
                    resource_summary=resource,
                )
                rescored_any = True
                migrations.append(
                    {
                        "trial_id": trial_id,
                        "score": float(row["score"]),
                        "proposal_reason": candidate.reason.value,
                        "fidelity": int(candidate.fidelity),
                        "convergence_evidence_migrated": True,
                        "fresh_objective_executions": int(
                            marker.get("fresh_objective_executions", 0)
                        ),
                        "convergence_eligible": bool(marker.get("eligible")),
                    }
                )
                if (
                    candidate.reason
                    in {
                        ProposalReason.REGRESSION_VERIFICATION,
                        ProposalReason.FINALIST_CONFIRMATION,
                    }
                    and not bool(marker.get("eligible"))
                ):
                    previous_status = status
                    was_qualified = bool(row.get("qualified"))
                    if status in {TrialStatus.PROMOTED, TrialStatus.PRUNED}:
                        resource["convergence_evidence"][
                            "historical_status_corrected_from"
                        ] = status.value
                        status = TrialStatus.COMPLETED
                        row["status"] = status.value
                        database.reclassify_trial(
                            self.study_id,
                            trial_id,
                            status,
                            resource_summary=resource,
                        )
                    if was_qualified:
                        row["qualified"] = False
                        with database.connection:
                            database.connection.execute(
                                "UPDATE trials SET qualified=0 WHERE study_id=? AND id=?",
                                (self.study_id, trial_id),
                            )
                            database.connection.execute(
                                """
                                UPDATE qualification_results
                                SET historical=1
                                WHERE study_id=? AND trial_id=? AND historical=0
                                """,
                                (self.study_id, trial_id),
                            )
                    if previous_status != status or was_qualified:
                        migrations.append(
                            {
                                "trial_id": trial_id,
                                "reuse_only_confirmation_invalidated": True,
                                "previous_status": previous_status.value,
                                "status": status.value,
                            }
                        )
            # POST42 reconciliation is an append-only interpretation layer. Use
            # its effective score/resource view for optimizer replay without
            # rewriting the historical trial score or raw workload rows.
            effective_score = row.get("score")
            effective_qualified = bool(row.get("qualified"))
            latest_assessment = database.latest_trial_assessment(
                self.study_id, trial_id
            )
            if (
                isinstance(latest_assessment, dict)
                and latest_assessment.get("protocol")
                == _POST42_RECONCILIATION_PROTOCOL
            ):
                evidence = latest_assessment.get("evidence")
                if isinstance(evidence, dict):
                    overlay = evidence.get("resource_overlay")
                    if isinstance(overlay, dict):
                        resource = {**resource, **overlay}
                    assessed_score = evidence.get("effective_score")
                    if isinstance(assessed_score, (int, float)) and not isinstance(
                        assessed_score, bool
                    ):
                        effective_score = float(assessed_score)
                    assessed_qualified = evidence.get("effective_qualified")
                    if isinstance(assessed_qualified, bool):
                        effective_qualified = assessed_qualified
                if not bool(latest_assessment.get("promotion_eligible")):
                    resource["promotion_excluded"] = True
                    resource["promotion_exclusion_reason"] = (
                        "POST42 reconciliation did not establish complete, safe "
                        "promotion evidence"
                    )
                resource["post42_trial_assessment"] = {
                    "id": int(latest_assessment["id"]),
                    "protocol": _POST42_RECONCILIATION_PROTOCOL,
                    "promotion_eligible": bool(
                        latest_assessment.get("promotion_eligible")
                    ),
                    "reasons": list(latest_assessment.get("reasons") or []),
                }

            self.optimizer.refresh_persisted_outcome(
                trial_id,
                resource_summary=resource,
                score=effective_score,
                status=status,
                qualified=effective_qualified,
            )
            self._persist_candidate_lineage(
                database,
                candidate,
                trial_id=trial_id,
            )
            if trial_id in self.optimizer.observed_trial_ids:
                continue
            if not status.terminal:
                continue
            outcome = TrialOutcome(
                status=status,
                trial_id=trial_id,
                score=(
                    float(effective_score)
                    if isinstance(effective_score, (int, float))
                    and not isinstance(effective_score, bool)
                    else None
                ),
                qualified=effective_qualified,
                error_class=row.get("error_class"),
                error_message=row.get("error_message"),
                resource_summary=resource,
            )
            original_status = outcome.status
            self.optimizer.observe(candidate, outcome)
            self._persist_candidate_lineage(
                database,
                candidate,
                trial_id=trial_id,
            )
            if original_status in {
                TrialStatus.COMPLETED,
                TrialStatus.PROMOTED,
                TrialStatus.PRUNED,
            } and outcome.status != original_status:
                database.reclassify_trial(
                    self.study_id,
                    trial_id,
                    outcome.status,
                    resource_summary=outcome.resource_summary,
                )
        if rescored_any or optimizer_migration_required:
            superseded_proposals: list[dict[str, Any]] = []
            superseded_candidates: list[Candidate] = []
            for row in database.list_trials(
                self.study_id,
                statuses=[TrialStatus.PROPOSED],
            ):
                reason = ProposalReason(str(row["proposal_reason"]))
                if reason not in _SCORE_DERIVED_PROPOSAL_REASONS:
                    continue
                trial_id = int(row["id"])
                has_attempt_history = (
                    database.connection.execute(
                        """
                        SELECT 1 FROM workload_executions WHERE trial_id=?
                        UNION ALL
                        SELECT 1 FROM phase_schedules WHERE trial_id=?
                        LIMIT 1
                        """,
                        (trial_id, trial_id),
                    ).fetchone()
                    is not None
                )
                if has_attempt_history:
                    continue
                stale_candidate = self._candidate_from_row(row)
                database.finish_trial(
                    self.study_id,
                    trial_id,
                    TrialOutcome(
                        status=TrialStatus.SUPERSEDED,
                        trial_id=trial_id,
                        qualified=False,
                        error_class="derived_score_protocol_migration",
                        error_message=(
                            "proposal was derived from incompatible score evidence"
                        ),
                        resource_summary={
                            "superseded_proposal": {
                                "proposal_reason": reason.value,
                                "score_protocol": SCORE_PROTOCOL,
                                "raw_measurements_changed": False,
                            }
                        },
                    ),
                )
                superseded_proposals.append(
                    {
                        "trial_id": trial_id,
                        "proposal_reason": reason.value,
                        "candidate_fingerprint": row.get("candidate_fingerprint"),
                    }
                )
                superseded_candidates.append(stale_candidate)
            rebuild = self.optimizer.rebuild_adaptive_evidence(discard_stale_queue=True)
            released_identities = sum(
                int(self.optimizer.release_persisted_candidate(candidate))
                for candidate in superseded_candidates
            )
            rebuild["released_superseded_identities"] = released_identities
            corrected_promotions = self.optimizer.recover_corrected_promotions(
                max_fidelity=self.phase_policy.max_fidelity,
            )
            rebuild["corrected_promotions"] = len(corrected_promotions)
            self.optimizer.evidence_protocol = _OPTIMIZER_EVIDENCE_PROTOCOL
            atomic_write_json(
                self.paths.root / "derived-score-migration.json",
                {
                    "migrated_at": utc_now(),
                    "score_protocol": SCORE_PROTOCOL,
                    "confidence_protocol": confidence_protocol,
                    "optimizer_evidence_protocol": _OPTIMIZER_EVIDENCE_PROTOCOL,
                    "previous_optimizer_evidence_protocol": previous_optimizer_protocol,
                    "baseline_fingerprint": self._canonical_baseline_fingerprint(),
                    "sqlite_online_backup": (
                        Path(
                            os.path.relpath(migration_backup, self.paths.root)
                        ).as_posix()
                        if migration_backup is not None
                        else None
                    ),
                    "migration_application_provenance": (
                        _application_source_provenance()
                    ),
                    "trials": migrations,
                    "superseded_proposals": superseded_proposals,
                    "corrected_promotions": corrected_promotions,
                    "adaptive_rebuild": rebuild,
                },
            )

        recovered_prerequisites: list[dict[str, Any]] = []
        for candidate in prerequisite_recovery:
            if self.optimizer.recover_prerequisite_blocked(candidate):
                recovered_prerequisites.append(
                    {
                        "fidelity": int(candidate.fidelity),
                        "reason": candidate.reason.value,
                        "parent_trial_id": candidate.parent_trial_id,
                        "candidate_fingerprint": self._candidate_fingerprint(candidate),
                    }
                )
        if prerequisite_recovery:
            atomic_write_json(
                self.paths.root / "baseline-prerequisite-recovery.json",
                {
                    "recovered_at": utc_now(),
                    "protocol": "same-fidelity-baseline-prerequisite-v1",
                    "requeued": recovered_prerequisites,
                    "recovered_failure_count": len(prerequisite_recovery),
                },
            )

    @staticmethod
    def _candidate_from_row(row: dict[str, Any]) -> Candidate:
        return Candidate(
            parameters=dict(row["parameters"]),
            reason=ProposalReason(str(row["proposal_reason"])),
            parent_trial_id=(
                int(row["parent_trial_id"]) if row.get("parent_trial_id") is not None else None
            ),
            fidelity=Fidelity(int(row["fidelity"])),
            diagnostic_only=bool(row.get("diagnostic_only")),
        )

    def _restore_convergence_state(self, database: StudyDatabase | None = None) -> None:
        self.best_score = None
        self.no_improvement = 0
        self.best_score_by_evidence = {}
        self.no_improvement_by_evidence = {}
        if database is None:
            ordered = sorted(
                self.optimizer.completed,
                key=lambda item: item[1].trial_id if item[1].trial_id is not None else -1,
            )
            for _candidate, outcome in ordered:
                self._update_convergence(outcome)
            return
        for row in database.list_trials(self.study_id):
            if row.get("phase_id") != self.phase.value:
                continue
            status = TrialStatus(str(row["status"]))
            if bool(row.get("diagnostic_only")):
                continue
            if not status.terminal:
                continue
            if (
                status == TrialStatus.OOM
                and row.get("proposal_reason") != ProposalReason.OOM_RETRY.value
            ):
                continue
            self._update_convergence(
                TrialOutcome(
                    status=status,
                    trial_id=int(row["id"]),
                    score=(float(row["score"]) if row.get("score") is not None else None),
                    resource_summary=dict(row.get("resource", {})),
                )
            )

    def _update_convergence(self, outcome: TrialOutcome) -> None:
        signature = self._convergence_evidence_signature(outcome)
        if signature is None:
            return
        phase_budget = self._phase_budget()
        early_fraction = (
            phase_budget.early_stopping.minimum_relative_improvement
            if phase_budget is not None and phase_budget.early_stopping.enabled
            else 0.0
        )
        threshold = 1 + max(
            self.config.optimizer.practical_improvement_percent / 100,
            early_fraction,
        )
        score = float(outcome.score)
        best_by_evidence = getattr(self, "best_score_by_evidence", {})
        no_improvement_by_evidence = getattr(self, "no_improvement_by_evidence", {})
        prior = best_by_evidence.get(signature)
        if prior is None or score > prior * threshold:
            best_by_evidence[signature] = score
            no_improvement_by_evidence[signature] = 0
        else:
            no_improvement_by_evidence[signature] = (
                no_improvement_by_evidence.get(signature, 0) + 1
            )
        self.best_score_by_evidence = best_by_evidence
        self.no_improvement_by_evidence = no_improvement_by_evidence
        # Backward-compatible scalar diagnostics only. Phase stopping is rebuilt
        # from durable lane-local statistics and never uses this cross-lane maximum.
        self.best_score = max(best_by_evidence.values(), default=None)
        self.no_improvement = max(no_improvement_by_evidence.values(), default=0)

    def _convergence_evidence_signature(self, outcome: TrialOutcome) -> str | None:
        if (
            outcome.status not in _CONVERGENCE_EVIDENCE_STATUSES
            or not isinstance(outcome.score, (int, float))
            or not math.isfinite(float(outcome.score))
        ):
            return None
        return comparison_evidence_signature(
            self.config,
            None,
            outcome.resource_summary,
            status=outcome.status,
        )

    def _is_convergence_evidence(self, outcome: TrialOutcome) -> bool:
        return (
            self._convergence_evidence_signature(outcome) is not None
        )

    def _phase_informative_count(self, database: StudyDatabase) -> int:
        return sum(
            1
            for row in database.list_trials(self.study_id)
            if row.get("phase_id") == self.phase.value
            and not bool(row.get("diagnostic_only"))
            and str(row.get("status"))
            in {status.value for status in _CONVERGENCE_EVIDENCE_STATUSES}
            and isinstance(row.get("score"), (int, float))
            and math.isfinite(float(row["score"]))
            and trial_comparison_signature(self.config, row) is not None
            and has_fresh_convergence_evidence(dict(row.get("resource", {})))
        )

    def _trailing_driver_failures(self, database: StudyDatabase) -> int:
        count = 0
        for row in reversed(database.list_trials(self.study_id)):
            status = TrialStatus(str(row["status"]))
            if status in _NON_EXECUTED_STATUSES or status == TrialStatus.PROPOSED:
                continue
            if status == TrialStatus.DRIVER_FAILURE:
                count += 1
                continue
            break
        return count

    def _executed_count(self, database: StudyDatabase) -> int:
        nonexecuted = {
            *(status.value for status in _NON_EXECUTED_STATUSES),
            TrialStatus.PROPOSED.value,
        }
        return sum(
            1
            for row in database.list_trials(self.study_id)
            if str(row["status"]) not in nonexecuted
            and not (
                str(row["status"]) == TrialStatus.OOM.value
                and row.get("proposal_reason") != ProposalReason.OOM_RETRY.value
            )
        )

    def _trial_cap(self) -> int | None:
        configured = self._phase_budget()
        if configured is not None and configured.max_trials > 0:
            return int(configured.max_trials)
        return self.phase_policy.default_trial_cap

    @staticmethod
    def _trial_was_already_admitted(
        database: StudyDatabase,
        trial_id: int,
    ) -> bool:
        return (
            database.connection.execute(
                """
                SELECT 1 FROM workload_executions WHERE trial_id=?
                UNION ALL
                SELECT 1 FROM phase_schedules WHERE trial_id=?
                UNION ALL
                SELECT 1 FROM sentinel_attempts
                 WHERE trial_id=? AND scheduled=1
                LIMIT 1
                """,
                (int(trial_id), int(trial_id), int(trial_id)),
            ).fetchone()
            is not None
        )

    @classmethod
    def _pending_trial_was_already_admitted(
        cls,
        database: StudyDatabase,
        pending: deque[tuple[Candidate, int]],
    ) -> bool:
        """Let one already-started trial reach its next atomic sample boundary.

        Trial/cost/time limits govern admission of new work. A cleanly paused trial
        may exceed a subsequently corrected accounting budget; abandoning it before
        its remaining sample would strand committed evidence and violate resume
        semantics. A pause marker still takes precedence.
        """
        if not pending:
            return False
        return cls._trial_was_already_admitted(database, int(pending[0][1]))

    def _phase_budget(self) -> Any:
        return self.config.phases.get(self.phase.value)

    def _budget_extension_total(
        self,
        database: StudyDatabase | None,
        *,
        scope: str,
        phase_id: str | None = None,
    ) -> float:
        """Read an append-only operator grant without making it configuration state.

        The feature check preserves compatibility with lightweight test doubles and
        pre-extension databases.  Production ``StudyDatabase`` exposes the durable
        v9 API; a missing API means no grant, never an inferred grant.
        """

        def read(reader: StudyDatabase) -> float:
            method = getattr(reader, "budget_extension_total", None)
            if not callable(method):
                return 0.0
            value = method(
                self.study_id,
                scope=scope,
                phase_id=(phase_id if scope == "phase" else None),
            )
            return max(0.0, float(value))

        if database is not None:
            return read(database)
        if not self.paths.database.is_file():
            return 0.0
        with StudyDatabase(self.paths.database) as reader:
            return read(reader)

    def _study_budget_extension(
        self,
        database: StudyDatabase | None = None,
    ) -> float:
        return self._budget_extension_total(database, scope="study")

    def _phase_budget_extension(
        self,
        database: StudyDatabase | None = None,
    ) -> float:
        return self._budget_extension_total(
            database,
            scope="phase",
            phase_id=self.phase.value,
        )

    def _active_budget_extensions(
        self,
        database: StudyDatabase,
    ) -> list[dict[str, Any]]:
        method = getattr(database, "budget_extensions", None)
        if not callable(method):
            return []
        return list(method(self.study_id))

    def _effective_study_normalized_cost_budget(
        self,
        database: StudyDatabase | None = None,
    ) -> float:
        return float(self.config.study.normalized_cost_budget) + self._study_budget_extension(
            database
        )

    def _phase_recovery_budget_allowance(
        self,
        database: StudyDatabase | None = None,
    ) -> float:
        if database is not None:
            return database.recovery_budget_allowance_total(
                self.study_id, self.phase.value
            )
        if not self.paths.database.is_file():
            return 0.0
        with StudyDatabase(self.paths.database) as reader:
            return reader.recovery_budget_allowance_total(
                self.study_id, self.phase.value
            )

    def _effective_phase_normalized_cost_budget(
        self,
        database: StudyDatabase | None = None,
    ) -> float | None:
        configured = self._phase_budget()
        if configured is None or configured.normalized_cost_budget <= 0:
            return None
        return (
            float(configured.normalized_cost_budget)
            + self._phase_budget_extension(database)
            + self._phase_recovery_budget_allowance(database)
        )

    def _active_recovery_allowances(
        self,
        database: StudyDatabase,
    ) -> list[dict[str, Any]]:
        return database.recovery_budget_allowances(
            self.study_id, self.phase.value
        )

    def _candidate_recovery_allowance(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> float:
        """Return only allowance explicitly scoped to this candidate/fidelity."""
        fingerprint = self._candidate_fingerprint(candidate)
        fidelity = int(candidate.fidelity)
        total = 0.0
        for row in self._active_recovery_allowances(database):
            evidence = dict(row.get("evidence", {}))
            target_fp = str(evidence.get("target_candidate_fingerprint") or "")
            target_fidelity = evidence.get("target_fidelity")
            if target_fp != fingerprint or target_fidelity is None:
                continue
            if int(target_fidelity) != fidelity:
                continue
            total += float(row.get("amount") or 0.0)
        return total

    def _retire_satisfied_recovery_allowances(
        self,
        database: StudyDatabase,
    ) -> int:
        """Consume recovery allowances once their scoped recovery contract is done.

        The allowance is an admission exception, not permanent study budget.  It
        remains active only until the exact baseline/recovery identities recorded
        in its evidence have durable successful evidence.
        """
        successful = database.list_trials(
            self.study_id,
            statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED],
        )
        retired = 0
        for allowance in list(self._active_recovery_allowances(database)):
            evidence = dict(allowance.get("evidence", {}))
            target_fp = str(evidence.get("target_candidate_fingerprint") or "")
            target_fidelity_raw = evidence.get("target_fidelity")
            if not target_fp or target_fidelity_raw is None:
                continue
            target_fidelity = int(target_fidelity_raw)
            target_rows = [
                row
                for row in successful
                if int(row.get("fidelity", -1)) == target_fidelity
                and str(row.get("candidate_fingerprint") or "") == target_fp
            ]
            if not target_rows:
                continue

            completion_trial_id = int(target_rows[-1]["id"])
            recovery_fp = str(evidence.get("recovery_candidate_fingerprint") or "")
            if recovery_fp:
                source_id = int(allowance.get("source_trial_id") or 0)
                source = database.get_trial(source_id) if source_id else None
                same_row_recovered = False
                if source is not None:
                    marker = dict(
                        dict(source.get("resource", {})).get(
                            "zero_cost_rescore_recovery", {}
                        )
                    )
                    same_row_recovered = (
                        str(source.get("status") or "")
                        in {
                            TrialStatus.COMPLETED.value,
                            TrialStatus.PROMOTED.value,
                            TrialStatus.PRUNED.value,
                        }
                        and source.get("score") is not None
                        and int(source.get("fidelity", -1)) == target_fidelity
                        and str(source.get("candidate_fingerprint") or "") == recovery_fp
                        and str(marker.get("protocol") or "")
                        == "post40-same-row-zero-cost-rescore-v1"
                        and str(marker.get("status") or "") == "completed"
                        and int(marker.get("new_workload_executions", -1)) == 0
                        and int(marker.get("new_objective_executions", -1)) == 0
                    )
                recovery_rows = [
                    row
                    for row in successful
                    if int(row.get("fidelity", -1)) == target_fidelity
                    and str(row.get("candidate_fingerprint") or "") == recovery_fp
                    and int(row.get("id", 0)) > source_id
                ]
                if same_row_recovered:
                    completion_trial_id = source_id
                elif recovery_rows:
                    completion_trial_id = int(recovery_rows[-1]["id"])
                else:
                    continue

            if database.consume_recovery_budget_allowance(
                self.study_id,
                int(allowance["id"]),
                trial_id=completion_trial_id,
            ):
                retired += 1
        return retired

    def _recovery_priority_specs(
        self,
        database: StudyDatabase,
    ) -> list[tuple[int, str]]:
        """Return candidate identities that must be drained before normal work."""
        specs: list[tuple[int, str]] = []
        successful = database.list_trials(
            self.study_id,
            statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED],
        )
        for allowance in self._active_recovery_allowances(database):
            evidence = dict(allowance.get("evidence", {}))
            target_fp = str(evidence.get("target_candidate_fingerprint") or "")
            recovery_fp = str(evidence.get("recovery_candidate_fingerprint") or "")
            target_fidelity_raw = evidence.get("target_fidelity")
            if not target_fp or target_fidelity_raw is None:
                continue
            target_fidelity = int(target_fidelity_raw)
            baseline_ready = any(
                int(row.get("fidelity", -1)) == target_fidelity
                and str(row.get("candidate_fingerprint") or "") == target_fp
                and self._is_canonical_baseline(self._candidate_from_row(row))
                for row in successful
            )
            if not baseline_ready:
                specs.append((target_fidelity, target_fp))
                continue
            if recovery_fp:
                source_id = int(allowance.get("source_trial_id") or 0)
                # post41: POST40 deliberately rescored the salvaged evidence in the
                # *same* durable trial row.  The older recovery contract expected a
                # later trial id (the abandoned trial-18 design), so a successfully
                # rescored source row was incorrectly treated as perpetually pending.
                # That kept re-materializing the already-completed recovery candidate
                # and prevented a budget-exhausted phase from becoming quiescent.
                source = database.get_trial(source_id)
                same_row_recovered = False
                if source is not None:
                    source_resource = dict(source.get("resource", {}))
                    marker = dict(
                        source_resource.get("zero_cost_rescore_recovery", {})
                    )
                    same_row_recovered = (
                        str(source.get("status") or "")
                        in {
                            TrialStatus.COMPLETED.value,
                            TrialStatus.PROMOTED.value,
                            TrialStatus.PRUNED.value,
                        }
                        and source.get("score") is not None
                        and int(source.get("fidelity", -1)) == target_fidelity
                        and str(source.get("candidate_fingerprint") or "") == recovery_fp
                        and str(marker.get("protocol") or "")
                        == "post40-same-row-zero-cost-rescore-v1"
                        and str(marker.get("status") or "") == "completed"
                        and int(marker.get("new_workload_executions", -1)) == 0
                        and int(marker.get("new_objective_executions", -1)) == 0
                    )
                recovered_after_source = same_row_recovered or any(
                    int(row.get("fidelity", -1)) == target_fidelity
                    and str(row.get("candidate_fingerprint") or "") == recovery_fp
                    and int(row.get("id", 0)) > source_id
                    for row in successful
                )
                if not recovered_after_source:
                    specs.append((target_fidelity, recovery_fp))
        return specs

    def _prioritize_recovery_queue(
        self,
        database: StudyDatabase,
    ) -> dict[str, Any]:
        self._retire_satisfied_recovery_allowances(database)
        specs = self._recovery_priority_specs(database)
        if not specs:
            return {"active": False, "moved": 0, "ensured": 0, "targets": []}

        # post40: the recovery contract is durable in SQLite, so optimizer-state
        # loss/rebuild must not make its target disappear. Materialize a missing
        # target from the allowance itself: canonical baseline from config, or the
        # salvaged source candidate for the recovery fingerprint.
        ensured = 0
        enqueue = getattr(self.optimizer, "recover_prerequisite_blocked", None)
        if callable(enqueue):
            represented = {
                (int(item.fidelity), self._candidate_fingerprint(item))
                for item in self.optimizer.queue
            }
            allowances = self._active_recovery_allowances(database)
            for spec in specs:
                if spec in represented:
                    continue
                fidelity, fingerprint = spec
                materialized: Candidate | None = None
                for allowance in allowances:
                    evidence = dict(allowance.get("evidence", {}))
                    if (
                        int(evidence.get("target_fidelity", -1)) != int(fidelity)
                    ):
                        continue
                    target_fp = str(
                        evidence.get("target_candidate_fingerprint") or ""
                    )
                    recovery_fp = str(
                        evidence.get("recovery_candidate_fingerprint") or ""
                    )
                    if fingerprint == target_fp:
                        candidate = Candidate(
                            parameters=dict(self.config.baseline),
                            reason=ProposalReason.BASELINE,
                            fidelity=Fidelity(int(fidelity)),
                        )
                        if self._candidate_fingerprint(candidate) == fingerprint:
                            materialized = candidate
                            break
                    if fingerprint == recovery_fp:
                        source_id = int(allowance.get("source_trial_id") or 0)
                        source = database.get_trial(source_id)
                        if source is not None:
                            candidate = self._candidate_from_row(source)
                            if (
                                int(candidate.fidelity) == int(fidelity)
                                and self._candidate_fingerprint(candidate) == fingerprint
                            ):
                                materialized = candidate
                                break
                if materialized is not None and bool(enqueue(materialized)):
                    ensured += 1
                    represented.add(spec)

        if not self.optimizer.queue:
            return {
                "active": True,
                "moved": 0,
                "ensured": ensured,
                "targets": specs,
                "front": [],
            }
        order = {spec: index for index, spec in enumerate(specs)}
        before = list(self.optimizer.queue)

        def key(item: tuple[int, Candidate]) -> tuple[int, int, int]:
            index, candidate = item
            spec = (int(candidate.fidelity), self._candidate_fingerprint(candidate))
            if spec in order:
                return (0, order[spec], index)
            return (1, 0, index)

        after = [candidate for _, candidate in sorted(enumerate(before), key=key)]
        self.optimizer.queue = deque(after)
        moved = sum(
            1 for index, candidate in enumerate(after)
            if candidate is not before[index]
        )
        return {
            "active": True,
            "moved": moved,
            "ensured": ensured,
            "targets": [
                {"fidelity": fidelity, "candidate_fingerprint": fingerprint}
                for fidelity, fingerprint in specs
            ],
            "front": [
                {
                    "fidelity": int(candidate.fidelity),
                    "reason": candidate.reason.value,
                    "parent_trial_id": candidate.parent_trial_id,
                    "candidate_fingerprint": self._candidate_fingerprint(candidate),
                }
                for candidate in after[:5]
            ],
        }

    def _missing_baseline_recovery_budget_plan(
        self,
        database: StudyDatabase,
        source_trial_id: int,
    ) -> dict[str, Any]:
        row = database.get_trial(int(source_trial_id))
        if row is None or str(row.get("study_id")) != self.study_id:
            raise KeyError(f"source trial {source_trial_id} not found in study {self.study_id}")
        if str(row.get("phase_id") or "") != self.phase.value:
            raise ValueError(
                f"source trial {source_trial_id} belongs to phase {row.get('phase_id')!r}, "
                f"not {self.phase.value!r}"
            )
        resource = dict(row.get("resource", {}))
        recoverable = (
            str(row.get("error_class") or "") == "MissingBaselineEvidence"
            or (
                str(row.get("status")) == TrialStatus.SUPERSEDED.value
                and str(
                    dict(resource.get("failure_cost_accounting", {})).get(
                        "source_error_class"
                    )
                    or ""
                )
                == "MissingBaselineEvidence"
            )
        )
        if not recoverable:
            raise ValueError(
                f"trial {source_trial_id} is not a MissingBaselineEvidence recovery source"
            )
        source_candidate = self._candidate_from_row(row)
        source_fidelity = source_candidate.fidelity
        source_cost = self._trial_execution_cost_summary(
            database, source_candidate, int(source_trial_id)
        )
        if int(source_cost.get("completed_execution_count", 0)) <= 0:
            raise ValueError(
                f"trial {source_trial_id} has no committed executions to compensate"
            )
        actual_source = float(source_cost["normalized_cost_actual"])
        phase_trials = [
            trial
            for trial in database.list_trials(self.study_id)
            if str(trial.get("phase_id")) == self.phase.value
        ]
        observed_phase_cost = self._effective_normalized_cost_consumed(
            database, phase_id=self.phase.value
        )
        current_source_charge = (
            float(resource.get("normalized_cost_actual"))
            if isinstance(resource.get("normalized_cost_actual"), (int, float))
            else normalized_fidelity_cost(self.config, source_fidelity)
        )
        corrected_phase_cost = max(
            0.0, observed_phase_cost - current_source_charge + actual_source
        )
        baseline_candidate = Candidate(
            parameters=dict(self.config.baseline),
            reason=ProposalReason.BASELINE,
            fidelity=source_fidelity,
        )
        sentinel = self._sentinel_decision(
            database,
            baseline_candidate,
            candidate_fingerprint=self._candidate_fingerprint(baseline_candidate),
        )
        base_incremental, sentinel_incremental, planned_full = (
            self._incremental_candidate_cost(
                database,
                baseline_candidate,
                sentinel_run=bool(sentinel.run),
            )
        )
        required_incremental = base_incremental + sentinel_incremental
        configured = self._phase_budget()
        if configured is None or configured.normalized_cost_budget <= 0:
            raise ValueError("phase has no normalized-cost budget to recover")
        configured_budget = float(configured.normalized_cost_budget)
        phase_budget_extension = self._phase_budget_extension(database)
        operator_extended_budget = configured_budget + phase_budget_extension
        deficit = max(
            0.0,
            corrected_phase_cost + required_incremental - operator_extended_budget,
        )
        if deficit > actual_source + 1e-9:
            raise ValueError(
                "required recovery allowance exceeds compute attributable to the "
                f"source software failure: required={deficit:.12g}, "
                f"source_actual={actual_source:.12g}"
            )
        allowance = deficit + (1e-9 if deficit > 0 else 0.0)
        return {
            "protocol": "post39-missing-baseline-recovery-budget-v1",
            "phase": self.phase.value,
            "source_trial_id": int(source_trial_id),
            "source_status": str(row.get("status")),
            "source_error_class": str(row.get("error_class") or ""),
            "source_fidelity": int(source_fidelity),
            "source_actual_cost": actual_source,
            "phase_cost_before_correction": float(observed_phase_cost),
            "phase_cost_corrected": float(corrected_phase_cost),
            "configured_phase_budget": configured_budget,
            "phase_budget_extension": phase_budget_extension,
            "operator_extended_phase_budget": operator_extended_budget,
            "target_candidate_fingerprint": self._candidate_fingerprint(baseline_candidate),
            "target_fidelity": int(source_fidelity),
            "target_reason": ProposalReason.BASELINE.value,
            "target_incremental_base_cost": float(base_incremental),
            "target_incremental_sentinel_cost": float(sentinel_incremental),
            "target_incremental_required_cost": float(required_incremental),
            "target_planned_full_cost": float(planned_full),
            "target_reuse_avoided_cost": max(0.0, planned_full - required_incremental),
            "recovery_candidate_fingerprint": self._candidate_fingerprint(source_candidate),
            "recovery_allowance_required": float(allowance),
            "effective_phase_budget_after_grant": float(
                operator_extended_budget + allowance
            ),
        }

    def _full_fidelity_physical_cost(self, fidelity: Fidelity) -> float:
        """Return the no-reuse physical reserve for a normal trial at fidelity."""

        try:
            contracts = resolve_benchmark_protocol_contracts(
                self.config,
                fidelity,
                discovery=self.discovery,
                benchy=self.benchy,
                tokenizer_path=self.tokenizer,
            )
            selected = workloads_for_fidelity(self.config.workloads, fidelity)
            trial_auxiliary = resolve_trial_auxiliary_protocol_legs(
                self.config,
                discovery=self.discovery,
                tokenizer_path=self.tokenizer,
                include_structured_sentinel=any(
                    workload.content_profile == "code-json" for workload in selected
                ),
            )
            return float(
                fidelity_cost_breakdown(
                    self.config,
                    fidelity,
                    protocol_contracts=contracts,
                    trial_auxiliary_legs=trial_auxiliary,
                ).normalized_physical_cost_reserved
            )
        except (KeyError, TypeError, ValueError, AttributeError, DiscoveryError):
            if hasattr(self, "benchy") and getattr(self, "tokenizer", None):
                raise
            return normalized_fidelity_cost(self.config, fidelity)

    def _incremental_sentinel_physical_cost(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> float:
        """Return the exact new physical reserve for one long-context sentinel.

        Live scheduling must never use the pre-POST42 logical sentinel estimate.
        Reuse is checked against the same immutable execution identity used by the
        workload planner, and the returned value includes benchy protocol overhead.
        """

        try:
            environment_value = (
                self.current_environment.get("environment_fingerprint")
                if getattr(self, "current_environment", None)
                else self.discovery.get("environment_fingerprint")
            )
            if not environment_value:
                row = database.connection.execute(
                    """
                    SELECT fingerprint FROM environment_snapshots
                    WHERE study_id=? ORDER BY id DESC LIMIT 1
                    """,
                    (self.study_id,),
                ).fetchone()
                environment_value = row["fingerprint"] if row else None
            if not environment_value:
                raise KeyError("benchmark environment fingerprint unavailable")
            environment = str(environment_value)
            sentinel = Workload(
                name="long-context-sentinel",
                prompt_tokens=self.config.long_context_sentinel.prompt_tokens,
                generation_tokens=self.config.long_context_sentinel.generation_tokens,
                weight=0.0,
                min_fidelity=candidate.fidelity,
                content_profile="long-document",
                workload_type="long_context_sentinel",
            )
            sentinel_fp = json_fingerprint(self._workload_definition(sentinel))
            missing = database.missing_repetition_indices(
                self.study_id,
                candidate_fingerprint=self._candidate_fingerprint(candidate),
                workload_definition_fingerprint=sentinel_fp,
                benchmark_environment_fingerprint=environment,
                target_repetitions=1,
            )
            if not missing:
                return 0.0
            sentinel_contract = resolve_benchmark_protocol_contracts(
                replace(self.config, workloads=(sentinel,)),
                candidate.fidelity,
                discovery=self.discovery,
                benchy=self.benchy,
                tokenizer_path=self.tokenizer,
                include_content_probes=False,
            )[sentinel.name]
            repetitions = max(
                1, self.config.benchmark.repetitions_for(candidate.fidelity)
            )
            return float(
                normalized_workload_physical_cost(
                    self.config,
                    candidate.fidelity,
                    sentinel,
                    protocol_contract=sentinel_contract,
                    reused_repetitions=max(0, repetitions - 1),
                )
            )
        except (KeyError, TypeError, ValueError, AttributeError, DiscoveryError):
            if hasattr(self, "benchy") and getattr(self, "tokenizer", None):
                raise
            # Policy-only unit doubles do not carry a tokenizer snapshot. Keep the
            # historical estimate there; a production runner above fails closed.
            return _normalized_sentinel_cost(self.config, candidate.fidelity)

    def _incremental_candidate_cost(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        sentinel_run: bool,
    ) -> tuple[float, float, float]:
        """Estimate *new* benchmark cost after compatible durable reuse.

        POST27 intentionally admitted against full planned fidelity cost.  Once the
        execution ledger became authoritative, that was unnecessarily conservative:
        a promoted candidate can already own lower-fidelity repetitions and a
        recovered evidence carrier can own every required F2 repetition.  Admission
        now mirrors the execution planner and reserves only missing atomic samples.

        If immutable execution identity cannot be reconstructed (mainly lightweight
        unit-test runners), fail closed to the historical full-cost estimate.
        """
        logical_full_base = normalized_fidelity_cost(
            self.config, candidate.fidelity
        )
        logical_full_sentinel = (
            _normalized_sentinel_cost(self.config, candidate.fidelity)
            if sentinel_run
            else 0.0
        )
        try:
            discovery_benchy = self.discovery.get("llama_benchy", {})
            if not discovery_benchy:
                raise KeyError("llama_benchy discovery unavailable")
            environment_value = (
                self.current_environment.get("environment_fingerprint")
                if getattr(self, "current_environment", None)
                else self.discovery.get("environment_fingerprint")
            )
            if not environment_value:
                env_row = database.connection.execute(
                    """
                    SELECT fingerprint FROM environment_snapshots
                    WHERE study_id=?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (self.study_id,),
                ).fetchone()
                environment_value = env_row["fingerprint"] if env_row else None
            if not environment_value:
                raise KeyError("benchmark environment fingerprint unavailable")
            environment = str(environment_value)
            candidate_fingerprint = self._candidate_fingerprint(candidate)
            repetitions = max(1, self.config.benchmark.repetitions_for(candidate.fidelity))
            selected_workloads = workloads_for_fidelity(
                self.config.workloads, candidate.fidelity
            )
            contracts = resolve_benchmark_protocol_contracts(
                self.config,
                candidate.fidelity,
                discovery=self.discovery,
                benchy=self.benchy,
                tokenizer_path=self.tokenizer,
            )
            reused_repetitions: dict[str, int] = {}
            occupied_unusable_repetitions: dict[str, int] = {}
            suppressed_repetitions: dict[str, int] = {}
            reused_cache_statuses: dict[str, str] = {}
            for workload in selected_workloads:
                definition_fingerprint = json_fingerprint(
                    self._workload_definition(workload)
                )
                if _requires_fresh_measurement(
                    candidate.reason, workload.workload_type
                ):
                    reused_repetitions[workload.name] = max(0, repetitions - 1)
                else:
                    rows = database.compatible_workload_executions(
                        self.study_id,
                        candidate_fingerprint=candidate_fingerprint,
                        workload_definition_fingerprint=definition_fingerprint,
                        benchmark_environment_fingerprint=environment,
                    )
                    by_repetition = {
                        int(row["repetition_index"]): row
                        for row in rows
                        if int(row["repetition_index"]) < repetitions
                    }
                    if workload.cache_reuse_expected:
                        valid = {
                            index: row
                            for index, row in by_repetition.items()
                            if cache_semantic_valid(
                                _effective_cache_evidence_for_row(row)
                            )
                        }
                        invalid_occupied = {
                            index: row
                            for index, row in by_repetition.items()
                            if index not in valid
                        }
                        reused_repetitions[workload.name] = len(valid)
                        occupied_unusable_repetitions[workload.name] = len(
                            invalid_occupied
                        )
                        suppression = self._cache_repeat_suppression_state(
                            workload,
                            list(by_repetition.values()),
                            target_repetitions=repetitions,
                        )
                        if suppression["suppress"]:
                            suppressed_repetitions[workload.name] = len(
                                suppression["suppressed_indices"]
                            )
                        if valid:
                            statuses = {
                                str(
                                    _effective_cache_evidence_for_row(row).get(
                                        "cache_reuse_status"
                                    )
                                )
                                for row in valid.values()
                                if _effective_cache_evidence_for_row(row) is not None
                            }
                            reused_cache_statuses[workload.name] = (
                                "confirmed" if statuses == {"confirmed"} else "inferred"
                            )
                    else:
                        reused_repetitions[workload.name] = len(by_repetition)
            include_structured_sentinel = any(
                workload.content_profile == "code-json"
                and int(reused_repetitions.get(workload.name, 0)) < repetitions
                for workload in selected_workloads
            )
            trial_auxiliary_legs = resolve_trial_auxiliary_protocol_legs(
                self.config,
                discovery=self.discovery,
                tokenizer_path=self.tokenizer,
                include_structured_sentinel=include_structured_sentinel,
            )
            cost = fidelity_cost_breakdown(
                self.config,
                candidate.fidelity,
                protocol_contracts=contracts,
                reused_repetitions=reused_repetitions,
                occupied_unusable_repetitions=occupied_unusable_repetitions,
                suppressed_repetitions=suppressed_repetitions,
                reused_cache_statuses=reused_cache_statuses,
                trial_auxiliary_legs=trial_auxiliary_legs,
            )
            incremental = cost.normalized_physical_cost_reserved
            full_base = cost.normalized_physical_cost_full

            sentinel_incremental = (
                self._incremental_sentinel_physical_cost(database, candidate)
                if sentinel_run
                else 0.0
            )
            return float(incremental), float(sentinel_incremental), float(
                full_base + sentinel_incremental
            )
        except (KeyError, TypeError, ValueError, AttributeError, DiscoveryError):
            # Lightweight policy tests intentionally omit immutable tokenizer
            # state. Production admission is not allowed to regress to a known
            # undercounted logical reserve.
            if hasattr(self, "benchy") and getattr(self, "tokenizer", None):
                raise
            # Lightweight policy tests intentionally omit executable/tokenizer
            # discovery.  Preserve the historical *reuse-aware* logical model
            # there so tests exercise scheduler policy rather than protocol
            # resolution.  A production runner above remains fail-closed.
            discovery = getattr(self, "discovery", {}) or {}
            environment = str(
                (getattr(self, "current_environment", {}) or {}).get(
                    "environment_fingerprint"
                )
                or discovery.get("environment_fingerprint")
                or ""
            )
            repetitions = max(
                1, self.config.benchmark.repetitions_for(candidate.fidelity)
            )
            candidate_fingerprint = self._candidate_fingerprint(candidate)
            logical_incremental = 0.0
            for workload in workloads_for_fidelity(
                self.config.workloads, candidate.fidelity
            ):
                if _requires_fresh_measurement(
                    candidate.reason, workload.workload_type
                ):
                    missing_count = 1
                elif environment:
                    missing_count = len(
                        database.missing_repetition_indices(
                            self.study_id,
                            candidate_fingerprint=candidate_fingerprint,
                            workload_definition_fingerprint=json_fingerprint(
                                self._workload_definition(workload)
                            ),
                            benchmark_environment_fingerprint=environment,
                            target_repetitions=repetitions,
                        )
                    )
                else:
                    missing_count = repetitions
                logical_incremental += (
                    normalized_workload_cost(
                        self.config, candidate.fidelity, workload
                    )
                    * missing_count
                    / repetitions
                )

            logical_sentinel_incremental = logical_full_sentinel
            if sentinel_run and environment:
                sentinel = Workload(
                    name="long-context-sentinel",
                    prompt_tokens=self.config.long_context_sentinel.prompt_tokens,
                    generation_tokens=self.config.long_context_sentinel.generation_tokens,
                    weight=0.0,
                    min_fidelity=candidate.fidelity,
                    content_profile="long-document",
                    workload_type="long_context_sentinel",
                )
                if not database.missing_repetition_indices(
                    self.study_id,
                    candidate_fingerprint=candidate_fingerprint,
                    workload_definition_fingerprint=json_fingerprint(
                        self._workload_definition(sentinel)
                    ),
                    benchmark_environment_fingerprint=environment,
                    target_repetitions=1,
                ):
                    logical_sentinel_incremental = 0.0
            return (
                float(logical_incremental),
                float(logical_sentinel_incremental),
                float(logical_full_base + logical_full_sentinel),
            )

    def _quiescent_budget_completion_reason(
        self,
        database: StudyDatabase,
        *,
        phase_normalized_cost: float,
        normalized_cost: float,
        has_pending: bool,
    ) -> str | None:
        """Return a terminal reason when a hard-capped phase is truly quiescent.

        POST40 made fully reused recovery work executable below the nominal F0
        floor. POST41 closes the complementary liveness contract: once that durable
        work has been drained, no stale duplicate or already-satisfied allowance may
        keep the scheduler alive at an exhausted normalized-cost ceiling.
        """
        if has_pending:
            return None
        effective_phase_budget = self._effective_phase_normalized_cost_budget(database)
        study_remaining = self._remaining_study_normalized_cost(
            database, consumed=normalized_cost
        )
        phase_at_ceiling = (
            effective_phase_budget is not None
            and phase_normalized_cost + 1e-12 >= float(effective_phase_budget)
        )
        study_at_ceiling = study_remaining <= 1e-12
        if not (phase_at_ceiling or study_at_ceiling):
            return None

        recovery = self._prioritize_recovery_queue(database)
        if recovery.get("active"):
            return None
        if self._affordable_persisted_frontier_tail(database) is not None:
            return None

        blockers: list[str] = []
        if phase_at_ceiling:
            blockers.append("effective phase normalized-cost budget exhausted")
        if study_at_ceiling:
            blockers.append("study normalized-cost budget exhausted")
        return "quiescent after draining zero-cost recovery work: " + "; ".join(blockers)

    def _affordable_persisted_frontier_tail(
        self,
        database: StudyDatabase,
    ) -> dict[str, Any] | None:
        """Return queued work that can still run below the nominal F0 floor.

        Full-fidelity cost is only a planning upper bound.  Reuse can make a
        persisted candidate partially or completely free.  Phase completion must
        therefore not fire merely because remaining budget is below the nominal F0
        cost while an already-persisted candidate has a smaller incremental cost.
        This helper is intentionally limited to the durable frontier; it does not
        synthesize new random/adaptive work after a hard cap has effectively closed.
        """
        for candidate in list(getattr(self.optimizer, "queue", ())):
            if candidate.fidelity > self.phase_policy.max_fidelity:
                continue
            if not self.validator.validate(candidate).valid:
                continue
            if self._missing_baseline_prerequisite_workloads(database, candidate):
                continue

            # post41: the tail guard asks whether *executable* affordable work
            # remains. A stale durable queue entry whose exact candidate already has
            # a successful compatible trial is not executable work: the main
            # scheduler would only record `exact_duplicate_avoided` and continue.
            # Treating that stale entry as an affordable tail can otherwise keep a
            # hard-capped phase alive forever after same-row recovery.
            candidate_fingerprint = self._candidate_fingerprint(candidate)
            environment = str(
                self.current_environment["environment_fingerprint"]
                if self.current_environment
                else self.discovery["environment_fingerprint"]
            )
            compatible = database.find_compatible_trial(
                self.study_id,
                candidate_fingerprint=candidate_fingerprint,
                environment_fingerprint=environment,
                fidelity=int(candidate.fidelity),
            )
            continuation_allowed = (
                candidate.reason == ProposalReason.PARETO_CONTINUATION
                and compatible is not None
                and compatible.get("status") == TrialStatus.PRUNED.value
            )
            if (
                compatible is not None
                and not continuation_allowed
                and candidate.reason
                not in {
                    ProposalReason.DRIFT_ANCHOR,
                    ProposalReason.REGRESSION_VERIFICATION,
                    ProposalReason.FINALIST_CONFIRMATION,
                    ProposalReason.OOM_RETRY,
                }
            ):
                continue

            admission = self._budget_admission_decision(database, candidate)
            if not admission.allowed:
                continue
            return {
                "candidate": candidate,
                "candidate_fingerprint": self._candidate_fingerprint(candidate),
                "fidelity": int(candidate.fidelity),
                "reason": candidate.reason.value,
                "parent_trial_id": candidate.parent_trial_id,
                "required_cost": float(admission.required_cost),
                "phase_remaining": admission.phase_remaining,
                "study_remaining": admission.study_remaining,
                "reusable_cost_avoided": float(admission.reusable_cost_avoided),
            }
        return None

    def _remaining_study_normalized_cost(
        self,
        database: StudyDatabase,
        *,
        consumed: float | None = None,
    ) -> float:
        if consumed is None:
            consumed = self._effective_normalized_cost_consumed(database)
        return max(
            0.0,
            self._effective_study_normalized_cost_budget(database) - float(consumed),
        )

    def _active_comparison_reservations(
        self,
        database: StudyDatabase,
        *,
        phase_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Read durable comparison reserves through the storage policy boundary."""

        method = getattr(database, "list_comparison_reservations", None)
        if not callable(method):
            # Compatibility for lightweight test doubles.  Production
            # StudyDatabase implements the durable table-backed API.
            rows = list(getattr(self, "_ephemeral_comparison_reservations", []))
            return [
                row
                for row in rows
                if row.get("state") == "active"
                and (not phase_only or row.get("phase_id") == self.phase.value)
            ]
        return list(
            method(
                self.study_id,
                phase_id=(self.phase.value if phase_only else None),
                states={"active"},
            )
        )

    def _all_comparison_reservations(
        self,
        database: StudyDatabase,
        *,
        phase_only: bool = False,
    ) -> list[dict[str, Any]]:
        method = getattr(database, "list_comparison_reservations", None)
        if not callable(method):
            rows = list(getattr(self, "_ephemeral_comparison_reservations", []))
            return [
                row
                for row in rows
                if not phase_only or row.get("phase_id") == self.phase.value
            ]
        return list(
            method(
                self.study_id,
                phase_id=(self.phase.value if phase_only else None),
            )
        )

    def _create_comparison_reservation(
        self,
        database: StudyDatabase,
        plan: ComparisonSetPlan,
    ) -> dict[str, Any]:
        payload = plan.to_dict()
        members = [member.to_dict() for member in plan.members]
        method = getattr(database, "create_comparison_reservation", None)
        if callable(method):
            return dict(
                method(
                    self.study_id,
                    phase_id=plan.phase_id,
                    comparison_key=plan.comparison_key,
                    fidelity=int(plan.fidelity),
                    reserved_cost=plan.required_cost,
                    protocol=COMPARISON_RESERVATION_PROTOCOL,
                    plan=payload,
                    members=members,
                )
            )
        rows = getattr(self, "_ephemeral_comparison_reservations", None)
        if rows is None:
            rows = []
            self._ephemeral_comparison_reservations = rows
        existing = next(
            (row for row in rows if row.get("comparison_key") == plan.comparison_key),
            None,
        )
        if existing is not None:
            return existing
        row = {
            "id": len(rows) + 1,
            "study_id": self.study_id,
            "phase_id": plan.phase_id,
            "comparison_key": plan.comparison_key,
            "fidelity": int(plan.fidelity),
            "state": "active",
            "reserved_cost": plan.required_cost,
            "protocol": COMPARISON_RESERVATION_PROTOCOL,
            "plan": payload,
            "members": [{**member, "state": "pending", "trial_id": None} for member in members],
        }
        rows.append(row)
        return row

    def _comparison_membership(
        self,
        reservations: list[dict[str, Any]],
        candidate: Candidate,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        fingerprint = self._candidate_fingerprint(candidate)
        for reservation in reservations:
            if int(reservation.get("fidelity", -1)) != int(candidate.fidelity):
                continue
            for member in reservation.get("members", []):
                if (
                    isinstance(member, dict)
                    and str(member.get("state")) in {"pending", "admitted"}
                    and member.get("candidate_fingerprint") == fingerprint
                    and int(member.get("fidelity", int(candidate.fidelity)))
                    == int(candidate.fidelity)
                ):
                    return reservation, member
        return None

    def _minimum_useful_comparison_plan(
        self,
        database: StudyDatabase,
        baseline: Candidate,
    ) -> ComparisonSetPlan | None:
        """Plan baseline + balanced/Pareto challengers before any member starts."""

        if (
            baseline.fidelity < Fidelity.FINALIST
            or not self._is_canonical_baseline(baseline)
        ):
            return None
        frontier = self.optimizer.protected_comparison_frontier(baseline.fidelity)
        raw_members: list[tuple[str, Candidate]] = [("baseline", baseline), *frontier]
        member_plans: list[ComparisonMemberPlan] = []
        for role, candidate in raw_members:
            sentinel = self._sentinel_decision(
                database,
                candidate,
                candidate_fingerprint=self._candidate_fingerprint(candidate),
            )
            base_cost, sentinel_cost, _planned_full = self._incremental_candidate_cost(
                database,
                candidate,
                sentinel_run=bool(sentinel.run),
            )
            if (
                not sentinel.run
                and self.config.long_context_sentinel.enabled
                and self.config.long_context_sentinel.run_for_new_incumbent
            ):
                # Winner-capable reserve: which member becomes incumbent is only
                # known after scoring, but the comparison must remain completable
                # in either outcome.
                sentinel_cost += self._incremental_sentinel_physical_cost(
                    database, candidate
                )
            member_plans.append(
                ComparisonMemberPlan(
                    role=role,
                    candidate=candidate,
                    candidate_fingerprint=self._candidate_fingerprint(candidate),
                    required_cost=base_cost + sentinel_cost,
                    base_cost=base_cost,
                    sentinel_cost=sentinel_cost,
                )
            )

        phase_remaining = self._remaining_phase_normalized_cost(database)
        study_remaining = self._remaining_study_normalized_cost(database)
        phase_reservations = self._active_comparison_reservations(
            database, phase_only=True
        )
        study_reservations = self._active_comparison_reservations(database)
        phase_available = (
            None
            if phase_remaining is None
            else max(
                0.0,
                phase_remaining - reserved_pending_cost(phase_reservations),
            )
        )
        study_available = max(
            0.0,
            study_remaining - reserved_pending_cost(study_reservations),
        )
        required = sum(member.required_cost for member in member_plans)
        reasons: list[str] = []
        if not frontier:
            reasons.append("no protected comparable challenger is pending")
        if phase_available is not None and required > phase_available + 1e-12:
            reasons.append(
                f"phase available after existing reserves={phase_available:.6g} "
                f"< comparison required={required:.6g}"
            )
        if required > study_available + 1e-12:
            reasons.append(
                f"study available after existing reserves={study_available:.6g} "
                f"< comparison required={required:.6g}"
            )
        key = comparison_key(
            phase_id=self.phase.value,
            fidelity=baseline.fidelity,
            members=member_plans,
            comparison_signature=expected_comparison_signature(
                self.config, baseline.fidelity
            ),
        )
        return ComparisonSetPlan(
            comparison_key=key,
            phase_id=self.phase.value,
            fidelity=baseline.fidelity,
            members=tuple(member_plans),
            required_cost=required,
            phase_remaining=phase_available,
            study_remaining=study_available,
            feasible=not reasons,
            reasons=tuple(reasons),
        )

    def _ensure_comparison_reservation(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> tuple[dict[str, Any] | None, ComparisonSetPlan | None]:
        active = self._active_comparison_reservations(database)
        membership = self._comparison_membership(active, candidate)
        if membership is not None:
            return membership[0], None
        plan = self._minimum_useful_comparison_plan(database, candidate)
        if plan is None:
            return None, plan
        prior = next(
            (
                row
                for row in self._all_comparison_reservations(database)
                if row.get("comparison_key") == plan.comparison_key
            ),
            None,
        )
        if prior is not None:
            terminal_state = str(prior.get("state"))
            return None, replace(
                plan,
                feasible=False,
                reasons=(
                    *plan.reasons,
                    "the identical comparison contract already has terminal "
                    f"reservation state={terminal_state}; evidence reuse or an "
                    "explicitly revised comparison set is required",
                ),
            )
        if not plan.feasible:
            return None, plan
        return self._create_comparison_reservation(database, plan), plan

    def _bind_comparison_member(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        trial_id: int,
        required_cost: float,
    ) -> None:
        active = self._active_comparison_reservations(database)
        membership = self._comparison_membership(active, candidate)
        if membership is None:
            return
        reservation, member = membership
        method = getattr(database, "bind_comparison_reservation_member", None)
        if callable(method):
            method(
                self.study_id,
                int(reservation["id"]),
                candidate_fingerprint=self._candidate_fingerprint(candidate),
                trial_id=int(trial_id),
                required_cost=float(required_cost),
            )
            return
        member.update(
            {
                "state": "admitted",
                "trial_id": int(trial_id),
                "required_cost": float(required_cost),
            }
        )

    def _transition_comparison_member(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        *,
        state: str,
        reason: str,
        trial_id: int | None = None,
    ) -> None:
        active = self._active_comparison_reservations(database)
        membership = self._comparison_membership(active, candidate)
        if membership is None:
            return
        reservation, member = membership
        method = getattr(database, "transition_comparison_reservation_member", None)
        if callable(method):
            if trial_id is not None and str(member.get("state")) == "pending":
                bind = getattr(
                    database, "bind_comparison_reservation_member", None
                )
                if callable(bind):
                    bind(
                        self.study_id,
                        int(reservation["id"]),
                        candidate_fingerprint=self._candidate_fingerprint(candidate),
                        trial_id=int(trial_id),
                        required_cost=float(member.get("required_cost", 0.0)),
                    )
            method(
                self.study_id,
                int(reservation["id"]),
                candidate_fingerprint=self._candidate_fingerprint(candidate),
                state=state,
                reason=reason,
            )
            return
        member.update({"state": state, "state_reason": reason})
        if trial_id is not None:
            member["trial_id"] = int(trial_id)
        if all(
            str(item.get("state")) in {"completed", "released"}
            for item in reservation.get("members", [])
        ):
            reservation["state"] = "completed"

    def _release_comparison_reservation(
        self,
        database: StudyDatabase,
        reservation: dict[str, Any],
        *,
        reason: str,
    ) -> None:
        method = getattr(database, "release_comparison_reservation", None)
        if callable(method):
            method(self.study_id, int(reservation["id"]), reason=reason)
            return
        reservation["state"] = "released"
        reservation["release_reason"] = reason
        for member in reservation.get("members", []):
            if member.get("state") == "pending":
                member["state"] = "released"

    def _reconcile_comparison_reservations(
        self,
        database: StudyDatabase,
    ) -> dict[str, int]:
        """Repair reservation state from durable trials/frontier after a restart.

        SQLite trial evidence is authoritative.  A crash between ``finish_trial``
        and the member transition must not strand budget, while a missing/invalid
        pending member must release the entire minimum-useful set rather than leave
        permanently dead reserve.
        """

        active = self._active_comparison_reservations(database)
        if not active:
            return {"examined": 0, "completed_members": 0, "released": 0}
        trial_rows = database.list_trials(self.study_id)
        by_id = {int(row["id"]): row for row in trial_rows}
        pending_frontier = {
            (
                self._candidate_fingerprint(candidate),
                int(candidate.fidelity),
            )
            for candidate in [*self.optimizer.queue, *self.optimizer.finalist_pool]
        }
        completed_members = 0
        released = 0

        def usable_trial(row: dict[str, Any]) -> bool:
            status = TrialStatus(str(row["status"]))
            resource = dict(row.get("resource", {}))
            return (
                status
                in {
                    TrialStatus.COMPLETED,
                    TrialStatus.PROMOTED,
                    TrialStatus.PRUNED,
                }
                and isinstance(row.get("score"), (int, float))
                and trial_comparison_signature(self.config, row) is not None
                and has_fresh_convergence_evidence(resource)
                and not bool(
                    resource.get("long_context_sentinel", {}).get(
                        "incumbent_pending_sentinel", False
                    )
                )
                and not resource.get("disqualifications")
            )

        for reservation in active:
            plan = (
                reservation.get("plan")
                if isinstance(reservation.get("plan"), dict)
                else {}
            )
            plan_members = {
                (
                    str(item.get("candidate_fingerprint")),
                    int(item.get("fidelity", reservation.get("fidelity", -1))),
                ): item
                for item in plan.get("members", [])
                if isinstance(item, dict) and item.get("candidate_fingerprint")
            }
            release_reason: str | None = None
            for member in reservation.get("members", []):
                state = str(member.get("state"))
                if state not in {"pending", "admitted"}:
                    continue
                fingerprint = str(member.get("candidate_fingerprint"))
                fidelity = int(reservation.get("fidelity", -1))
                trial = (
                    by_id.get(int(member["trial_id"]))
                    if member.get("trial_id") is not None
                    else None
                )
                if trial is None:
                    compatible = sorted(
                        [
                        row
                        for row in trial_rows
                        if str(row.get("candidate_fingerprint")) == fingerprint
                        and int(row.get("fidelity", -1)) == fidelity
                        ],
                        key=lambda row: int(row.get("id", -1)),
                        reverse=True,
                    )
                    trial = next(
                        (row for row in compatible if usable_trial(row)),
                        compatible[0] if compatible else None,
                    )
                if trial is not None:
                    status = TrialStatus(str(trial["status"]))
                    if usable_trial(trial):
                        if state == "pending":
                            bind = getattr(
                                database,
                                "bind_comparison_reservation_member",
                                None,
                            )
                            if callable(bind):
                                bind(
                                    self.study_id,
                                    int(reservation["id"]),
                                    fingerprint,
                                    int(trial["id"]),
                                    float(member.get("required_cost", 0.0)),
                                )
                        transition = getattr(
                            database,
                            "transition_comparison_reservation_member",
                            None,
                        )
                        if callable(transition):
                            transition(
                                self.study_id,
                                int(reservation["id"]),
                                fingerprint,
                                "completed",
                                "resume reconciliation found usable comparable evidence",
                            )
                        else:
                            member["state"] = "completed"
                        completed_members += 1
                        continue
                    if status.terminal and status is not TrialStatus.SUPERSEDED:
                        release_reason = (
                            "terminal comparison member has no usable comparable evidence: "
                            f"trial={trial['id']} status={status.value}"
                        )
                        break

                planned = plan_members.get((fingerprint, fidelity))
                if planned is None:
                    release_reason = (
                        "reservation member is absent from its immutable plan: "
                        f"{fingerprint}"
                    )
                    break
                candidate = Candidate(
                    parameters=dict(planned.get("parameters", {})),
                    reason=ProposalReason(str(planned.get("reason"))),
                    parent_trial_id=(
                        int(planned["parent_trial_id"])
                        if planned.get("parent_trial_id") is not None
                        else None
                    ),
                    fidelity=Fidelity(int(planned.get("fidelity", fidelity))),
                    diagnostic_only=bool(planned.get("diagnostic_only", False)),
                )
                if not self.validator.validate(candidate).valid:
                    release_reason = (
                        "comparison member is no longer valid under the active "
                        f"candidate contract: {fingerprint}"
                    )
                    break
                if (fingerprint, fidelity) not in pending_frontier and trial is None:
                    release_reason = (
                        "comparison member is absent from durable trials and the "
                        f"restored optimizer frontier: {fingerprint}"
                    )
                    break
            if release_reason is None:
                continue
            transition = getattr(
                database, "transition_comparison_reservation_member", None
            )
            if callable(transition):
                # Mark the first still-open implicated member invalid before
                # releasing its siblings. This leaves an auditable failure cause.
                implicated = next(
                    (
                        item
                        for item in reservation.get("members", [])
                        if str(item.get("state")) in {"pending", "admitted"}
                    ),
                    None,
                )
                if implicated is not None:
                    transition(
                        self.study_id,
                        int(reservation["id"]),
                        str(implicated["candidate_fingerprint"]),
                        "invalid",
                        release_reason,
                    )
            self._release_comparison_reservation(
                database, reservation, reason=release_reason
            )
            released += 1
        return {
            "examined": len(active),
            "completed_members": completed_members,
            "released": released,
        }

    def _reconcile_comparison_outcome(
        self,
        database: StudyDatabase,
        candidate: Candidate,
        outcome: TrialOutcome,
    ) -> None:
        active = self._active_comparison_reservations(database)
        membership = self._comparison_membership(active, candidate)
        if membership is None:
            return
        reservation, _member = membership
        comparable = comparison_evidence_signature(
            self.config,
            candidate.fidelity,
            outcome.resource_summary,
            status=outcome.status,
        ) is not None
        completed = (
            outcome.status
            in {TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED}
            and outcome.score is not None
            and comparable
            and not bool(
                outcome.resource_summary.get("long_context_sentinel", {}).get(
                    "incumbent_pending_sentinel", False
                )
            )
        )
        if completed:
            self._transition_comparison_member(
                database,
                candidate,
                state="completed",
                reason="comparable terminal evidence committed",
                trial_id=outcome.trial_id,
            )
            return
        reason = (
            f"comparison member ended without usable comparable evidence: "
            f"status={outcome.status.value}"
        )
        self._transition_comparison_member(
            database,
            candidate,
            state="invalid",
            reason=reason,
            trial_id=outcome.trial_id,
        )
        self._release_comparison_reservation(database, reservation, reason=reason)

    def _phase_comparison_feasibility(
        self,
        database: StudyDatabase,
    ) -> dict[str, Any]:
        """Machine-readable answer to whether this phase can make a comparison."""

        max_fidelity = self.phase_policy.max_fidelity
        baseline = next(
            iter(
                sorted(
                    (
                        candidate
                        for candidate in [
                            *self.optimizer.queue,
                            *self.optimizer.finalist_pool,
                        ]
                        if Fidelity.FINALIST <= candidate.fidelity <= max_fidelity
                        and self._is_canonical_baseline(candidate)
                    ),
                    key=lambda candidate: int(candidate.fidelity),
                    reverse=True,
                )
            ),
            None,
        )
        active_reservations = self._active_comparison_reservations(
            database, phase_only=True
        )
        active_reservation = max(
            active_reservations,
            key=lambda row: (int(row.get("fidelity", -1)), int(row.get("id", 0))),
            default=None,
        )
        plan = None
        if active_reservation is None and baseline is not None:
            plan = self._minimum_useful_comparison_plan(database, baseline)
        active_plan = (
            active_reservation.get("plan")
            if isinstance(active_reservation, dict)
            and isinstance(active_reservation.get("plan"), dict)
            else None
        )
        reserved_baseline_pending = bool(
            active_reservation is not None
            and any(
                member.get("role") == "baseline"
                and member.get("state") in {"pending", "admitted"}
                for member in active_reservation.get("members", [])
                if isinstance(member, dict)
            )
        )
        configured = self._phase_budget()
        configured_phase_budget = (
            float(configured.normalized_cost_budget)
            if configured is not None and configured.normalized_cost_budget > 0
            else None
        )
        phase_budget_extension = self._phase_budget_extension(database)
        phase_recovery_allowance = self._phase_recovery_budget_allowance(database)
        study_configured_budget = float(self.config.study.normalized_cost_budget)
        study_budget_extension = self._study_budget_extension(database)
        consumed = self._effective_normalized_cost_consumed(
            database, phase_id=self.phase.value
        )
        result = {
            "protocol": COMPARISON_RESERVATION_PROTOCOL,
            "phase": self.phase.value,
            "max_fidelity": int(max_fidelity),
            "configured_budget": configured_phase_budget,
            "phase_budget_extension": phase_budget_extension,
            "phase_recovery_budget_allowance": phase_recovery_allowance,
            "effective_phase_budget": (
                configured_phase_budget
                + phase_budget_extension
                + phase_recovery_allowance
                if configured_phase_budget is not None
                else None
            ),
            "study_configured_budget": study_configured_budget,
            "study_budget_extension": study_budget_extension,
            "effective_study_budget": (
                study_configured_budget + study_budget_extension
            ),
            "consumed_cost": consumed,
            "phase_remaining": self._remaining_phase_normalized_cost(database),
            "study_remaining": self._remaining_study_normalized_cost(database),
            "baseline_pending": baseline is not None or reserved_baseline_pending,
            "comparison_fidelity": (
                int(active_reservation["fidelity"])
                if active_reservation is not None
                else (int(baseline.fidelity) if baseline is not None else None)
            ),
            "minimum_comparison": (
                active_plan
                if active_plan is not None
                else (plan.to_dict() if plan is not None else None)
            ),
            "feasibility_source": (
                "active_reservation"
                if active_reservation is not None
                else ("planned" if plan is not None else "not_applicable")
            ),
            "scientific_purpose_feasible": (
                True
                if active_reservation is not None
                else (
                    plan.feasible
                    if plan is not None
                    else max_fidelity < Fidelity.FINALIST
                )
            ),
            "active_reservations": active_reservations,
            "active_budget_extensions": [
                row
                for row in self._active_budget_extensions(database)
                if row.get("scope") == "study"
                or (
                    row.get("scope") == "phase"
                    and row.get("phase_id") == self.phase.value
                )
            ],
        }
        return result

    def _budget_admission_decision(
        self,
        database: StudyDatabase,
        candidate: Candidate,
    ) -> BudgetAdmissionDecision:
        """Fail closed before starting work that cannot fit inside hard cost caps.

        The base candidate cost is known at admission. Pre-score sentinel triggers are
        also known at admission; mandatory ones are therefore reserved here. Optional
        pre-score sentinels may already have been suppressed by ``_sentinel_decision``
        when budget room is tight. Post-score sentinels are conditionally triggered
        and are separately checked immediately before execution.
        """
        candidate_fingerprint = self._candidate_fingerprint(candidate)
        sentinel_decision = self._sentinel_decision(
            database,
            candidate,
            candidate_fingerprint=candidate_fingerprint,
        )
        base_cost, sentinel_cost, planned_full_cost = self._incremental_candidate_cost(
            database,
            candidate,
            sentinel_run=bool(sentinel_decision.run),
        )
        required = base_cost + sentinel_cost
        comparison_reservation, comparison_plan = self._ensure_comparison_reservation(
            database, candidate
        )
        active_phase_reservations = self._active_comparison_reservations(
            database, phase_only=True
        )
        active_study_reservations = self._active_comparison_reservations(database)
        comparison_membership = self._comparison_membership(
            active_study_reservations, candidate
        )
        comparison_key_value: str | None = None
        comparison_role: str | None = None
        if comparison_membership is not None:
            reservation, member = comparison_membership
            comparison_key_value = str(reservation.get("comparison_key"))
            comparison_role = str(member.get("role"))
            # The immutable plan includes possible winner-only sentinel overhead.
            # Admit against that winner-capable amount rather than hoping a later
            # post-score task still fits.
            planned_required = member.get("required_cost")
            member_detail = (
                member.get("detail")
                if isinstance(member.get("detail"), dict)
                else {}
            )
            planned_base = member.get("base_cost", member_detail.get("base_cost"))
            planned_sentinel = member.get(
                "sentinel_cost", member_detail.get("sentinel_cost")
            )
            if isinstance(planned_required, (int, float)):
                required = max(required, float(planned_required))
            if isinstance(planned_base, (int, float)):
                base_cost = max(base_cost, float(planned_base))
            if isinstance(planned_sentinel, (int, float)):
                sentinel_cost = max(sentinel_cost, float(planned_sentinel))
        configured_phase = self._phase_budget()
        phase_budget_extension = self._phase_budget_extension(database)
        total_allowance = self._phase_recovery_budget_allowance(database)
        globally_effective_remaining = self._remaining_phase_normalized_cost(database)
        operator_extended_remaining = (
            max(0.0, float(globally_effective_remaining) - total_allowance)
            if globally_effective_remaining is not None
            else None
        )
        candidate_allowance = self._candidate_recovery_allowance(database, candidate)
        phase_remaining = (
            operator_extended_remaining + candidate_allowance
            if operator_extended_remaining is not None
            else None
        )
        study_remaining = self._remaining_study_normalized_cost(database)
        study_configured_budget = float(self.config.study.normalized_cost_budget)
        study_budget_extension = self._study_budget_extension(database)
        study_effective_budget = study_configured_budget + study_budget_extension
        phase_reserved_for_other_members = reserved_pending_cost(
            active_phase_reservations,
            excluding_candidate_fingerprint=candidate_fingerprint,
        )
        study_reserved_for_other_members = reserved_pending_cost(
            active_study_reservations,
            excluding_candidate_fingerprint=candidate_fingerprint,
        )
        if phase_remaining is not None:
            phase_remaining = max(
                0.0, phase_remaining - phase_reserved_for_other_members
            )
        study_remaining = max(
            0.0, study_remaining - study_reserved_for_other_members
        )
        configured_phase_budget = (
            float(configured_phase.normalized_cost_budget)
            if configured_phase is not None
            and configured_phase.normalized_cost_budget > 0
            else None
        )
        effective_phase_budget = (
            configured_phase_budget + phase_budget_extension + candidate_allowance
            if configured_phase_budget is not None
            else None
        )

        blockers: list[str] = []
        if comparison_plan is not None and not comparison_plan.feasible:
            blockers.append(
                "minimum useful high-fidelity comparison is infeasible: "
                + "; ".join(comparison_plan.reasons)
            )
        if phase_remaining is not None and required > phase_remaining + 1e-12:
            blockers.append(
                f"phase remaining={phase_remaining:.6g} < required={required:.6g}"
            )
        if required > study_remaining + 1e-12:
            blockers.append(
                f"study remaining={study_remaining:.6g} < required={required:.6g}"
            )
        allowed = not blockers
        reason = None
        if blockers:
            reason = (
                "insufficient remaining normalized-cost budget for next admitted work: "
                + "; ".join(blockers)
            )
            if sentinel_decision.run:
                reason += (
                    "; includes required pre-score sentinel reasons="
                    + "+".join(sentinel_decision.reasons)
                )
        return BudgetAdmissionDecision(
            allowed=allowed,
            required_cost=required,
            base_cost=base_cost,
            sentinel_cost=sentinel_cost,
            phase_remaining=phase_remaining,
            study_remaining=study_remaining,
            sentinel_reasons=tuple(sentinel_decision.reasons),
            reason=reason,
            planned_full_cost=planned_full_cost,
            reusable_cost_avoided=max(0.0, planned_full_cost - required),
            phase_configured_budget=configured_phase_budget,
            phase_budget_extension=phase_budget_extension,
            phase_recovery_allowance=candidate_allowance,
            phase_effective_budget=effective_phase_budget,
            study_configured_budget=study_configured_budget,
            study_budget_extension=study_budget_extension,
            study_effective_budget=study_effective_budget,
            comparison_reserved_cost=max(
                phase_reserved_for_other_members,
                study_reserved_for_other_members,
            ),
            comparison_key=comparison_key_value,
            comparison_role=comparison_role,
        )

    def _additional_cost_fits_budget(
        self,
        database: StudyDatabase,
        additional_cost: float,
        *,
        candidate: Candidate | None = None,
    ) -> tuple[bool, dict[str, float | None]]:
        if candidate is not None:
            membership = self._comparison_membership(
                self._active_comparison_reservations(database), candidate
            )
            if membership is not None:
                _reservation, member = membership
                member_detail = (
                    member.get("detail")
                    if isinstance(member.get("detail"), dict)
                    else {}
                )
                reserved_sentinel = member.get(
                    "sentinel_cost", member_detail.get("sentinel_cost")
                )
                if (
                    isinstance(reserved_sentinel, (int, float))
                    and additional_cost <= float(reserved_sentinel) + 1e-12
                ):
                    return True, {
                        "additional_cost": float(additional_cost),
                        "phase_remaining": self._remaining_phase_normalized_cost(database),
                        "study_remaining": self._remaining_study_normalized_cost(database),
                        "comparison_reservation_covered": float(reserved_sentinel),
                    }
        if candidate is None:
            phase_remaining = self._remaining_phase_normalized_cost(database)
        else:
            total_allowance = self._phase_recovery_budget_allowance(database)
            globally_effective_remaining = self._remaining_phase_normalized_cost(database)
            normal_remaining = (
                max(0.0, float(globally_effective_remaining) - total_allowance)
                if globally_effective_remaining is not None
                else None
            )
            allowance = self._candidate_recovery_allowance(database, candidate)
            phase_remaining = (
                normal_remaining + allowance
                if normal_remaining is not None
                else None
            )
        study_remaining = self._remaining_study_normalized_cost(database)
        fits = (
            (phase_remaining is None or additional_cost <= phase_remaining + 1e-12)
            and additional_cost <= study_remaining + 1e-12
        )
        return fits, {
            "additional_cost": float(additional_cost),
            "phase_remaining": phase_remaining,
            "study_remaining": study_remaining,
        }

    def _remaining_phase_normalized_cost(
        self,
        database: StudyDatabase | None = None,
        *,
        consumed: float | None = None,
    ) -> float | None:
        configured = self._phase_budget()
        if configured is None or configured.normalized_cost_budget <= 0:
            return None
        if consumed is None:
            if not self.paths.database.is_file():
                consumed = 0.0
            elif database is not None:
                consumed = self._effective_normalized_cost_consumed(
                    database, phase_id=self.phase.value
                )
            else:
                with StudyDatabase(self.paths.database) as reader:
                    consumed = self._effective_normalized_cost_consumed(
                        reader, phase_id=self.phase.value
                    )
        effective_budget = self._effective_phase_normalized_cost_budget(database)
        if effective_budget is None:
            return None
        return max(0.0, float(effective_budget) - float(consumed))

    def _early_stopping_reached(
        self,
        database: StudyDatabase,
    ) -> bool:
        configured = self._phase_budget()
        early = configured.early_stopping if configured is not None else None
        minimum_trials = early.minimum_trials if early and early.enabled else 0
        patience = (
            early.patience_trials
            if early and early.enabled and early.patience_trials > 0
            else self.config.optimizer.max_no_improvement_trials
        )
        meaningful_fraction = max(
            self.config.optimizer.practical_improvement_percent / 100,
            (
                float(getattr(early, "minimum_relative_improvement", 0.0))
                if early is not None and early.enabled
                else 0.0
            ),
        )
        phase_trials = [
            row
            for row in database.list_trials(self.study_id)
            if row.get("phase_id") == self.phase.value
        ]
        lane_statistics = convergence_lane_statistics(
            self.config,
            phase_trials,
            meaningful_fraction=meaningful_fraction,
        )
        convergence_lane = select_convergence_lane(
            lane_statistics,
            minimum_trials=minimum_trials,
        )
        if convergence_lane is None:
            return False
        if int(convergence_lane.get("without_improvement", 0)) < patience:
            return False
        return not self._important_branches_unexplored(database)

    def _important_branches_unexplored(self, database: StudyDatabase) -> bool:
        # A branch is "explored" once it has produced durable evidence, including a
        # deterministic failure. OOM/infeasible is useful topology evidence and must
        # not keep phase convergence blocked forever. Transient lifecycle failures are
        # deliberately excluded because they do not characterize the branch itself.
        branch_evidence_statuses = {
            TrialStatus.COMPLETED.value,
            TrialStatus.PROMOTED.value,
            TrialStatus.PRUNED.value,
            TrialStatus.STATICALLY_INVALID.value,
            TrialStatus.UNSUPPORTED.value,
            TrialStatus.INFEASIBLE.value,
            TrialStatus.POLICY_INELIGIBLE.value,
            TrialStatus.OOM.value,
            TrialStatus.THERMAL_VIOLATION.value,
            TrialStatus.RESOURCE_VIOLATION.value,
            TrialStatus.CORRECTNESS_FAILURE.value,
        }
        # Branch coverage is study-level evidence, not phase-local evidence.  A
        # topology or categorical mode that was already deterministically explored
        # in QUICK remains explored in STANDARD/DEEP as long as the environment and
        # configuration fingerprint are unchanged.  This is one of the core reasons
        # progressive studies can reuse evidence instead of rediscovering branches.
        attempted = [
            row
            for row in database.list_trials(self.study_id)
            if row.get("status") in branch_evidence_statuses
            and not (
                row.get("status") == TrialStatus.OOM.value
                and row.get("proposal_reason") != ProposalReason.OOM_RETRY.value
            )
        ]
        # Only categorical dimensions with explicit mandatory branch seeding may
        # block convergence. Flash/KV cache values are normal optimization choices,
        # not a checklist that must be exhausted before patience can fire.
        for spec in self.search_space.parameters:
            if spec.name not in {"split_mode", "gpu_subset"}:
                continue
            observed = {
                canonical_json(row.get("parameters", {}).get(spec.name))
                for row in attempted
                if spec.name in row.get("parameters", {})
            }
            values = spec.values
            if spec.name == "gpu_subset":
                values = strategic_gpu_subsets(
                    spec.values, self.config.baseline.get("hip_visible_devices")
                )
            required = {canonical_json(value) for value in values}
            if required - observed:
                return True
        return False

    def _budget_summary(
        self,
        *,
        database: StudyDatabase | None = None,
        normalized_cost: float,
        active_runtime_seconds: float,
    ) -> dict[str, Any]:
        study_configured_budget = float(self.config.study.normalized_cost_budget)
        study_budget_extension = self._study_budget_extension(database)
        study_effective_budget = study_configured_budget + study_budget_extension
        configured_phase = self._phase_budget()
        phase_configured_budget = (
            float(configured_phase.normalized_cost_budget)
            if configured_phase is not None
            and configured_phase.normalized_cost_budget > 0
            else None
        )
        phase_budget_extension = self._phase_budget_extension(database)
        phase_recovery_allowance = self._phase_recovery_budget_allowance(database)
        return {
            "normalized_cost_consumed": normalized_cost,
            "normalized_cost_budget": study_configured_budget,
            "normalized_cost_budget_extension": study_budget_extension,
            "effective_normalized_cost_budget": study_effective_budget,
            "normalized_cost_remaining": max(
                0.0, study_effective_budget - normalized_cost
            ),
            "active_runtime_seconds": active_runtime_seconds,
            "wall_time_budget_hours": self.config.study.wall_time_budget_hours,
            "phase": self.phase.value,
            "phase_trial_cap": self._trial_cap(),
            "phase_budget": (self.config.to_dict().get("phases", {}).get(self.phase.value)),
            "phase_normalized_cost_budget": phase_configured_budget,
            "phase_normalized_cost_budget_extension": phase_budget_extension,
            "phase_recovery_budget_allowance": phase_recovery_allowance,
            "phase_effective_normalized_cost_budget": (
                phase_configured_budget
                + phase_budget_extension
                + phase_recovery_allowance
                if phase_configured_budget is not None
                else None
            ),
            "budget_extensions": (
                self._active_budget_extensions(database) if database is not None else []
            ),
            "campaign_trial_cap": self.config.study.max_trials or None,
            "budget_is_maximum": True,
        }

    def _selected_gpu_runtime_map(self, candidate: Candidate) -> list[dict[str, Any]]:
        """Resolve candidate HIP indices to physical telemetry-card identities."""
        selected = _ordered_selected_gpu_indices(self.config, candidate)
        environment = getattr(self, "current_environment", None) or getattr(self, "discovery", {})
        gpu = environment.get("host", {}).get("gpu", {}) if isinstance(environment, dict) else {}
        runtime_order = gpu.get("runtime_order", []) if isinstance(gpu, dict) else []
        by_index = {
            int(item["runtime_index"]): item
            for item in runtime_order
            if isinstance(item, dict)
            and isinstance(item.get("runtime_index"), int)
        }
        result: list[dict[str, Any]] = []
        for llama_index, runtime_index in enumerate(selected):
            identity = dict(by_index.get(runtime_index, {}))
            identity.setdefault("runtime_index", runtime_index)
            if not identity.get("runtime_key"):
                identity["runtime_key"] = f"card{runtime_index}"
                identity["mapping_fallback"] = True
            identity["llama_device"] = f"ROCm{llama_index}"
            identity["visibility_position"] = llama_index
            result.append(identity)
        return result

    def _selected_gpu_cards(self, candidate: Candidate) -> set[str]:
        return {
            str(item["runtime_key"])
            for item in self._selected_gpu_runtime_map(candidate)
            if item.get("runtime_key")
        }

    def _environment_rejection(self, snapshot: dict[str, Any], candidate: Candidate) -> list[str]:
        reasons: list[str] = []
        selected_cards = self._selected_gpu_cards(candidate)
        states = {
            str(card): values
            for card, values in gpu_state(snapshot).items()
            if not selected_cards or str(card) in selected_cards
        }
        thermal = assess_gpu_thermal_policy(
            states,
            self.config.safety.maximum_thermal_thresholds(),
        )
        reasons.extend(thermal.violations)
        for card, values in states.items():
            free_vram = values.get("vram_free_mib")
            if free_vram is not None and free_vram < self.config.safety.min_free_vram_mib:
                reasons.append(
                    f"{card} has only {free_vram:.0f} MiB free VRAM; "
                    f"{self.config.safety.min_free_vram_mib} MiB is required"
                )
            used_vram = values.get("vram_used_mib")
            if (
                used_vram is not None
                and used_vram > self.config.gpu_occupancy.maximum_external_vram_mib
                and not snapshot.get("gpu_occupancy_allowed")
            ):
                reasons.append(
                    f"{card} external VRAM use {used_vram:.0f} MiB exceeds "
                    f"{self.config.gpu_occupancy.maximum_external_vram_mib} MiB"
                )
        for card, pids in active_gpu_pids(snapshot).items():
            if selected_cards and str(card) not in selected_cards:
                continue
            if not snapshot.get("gpu_occupancy_allowed"):
                reasons.append(f"{card} has unrelated active GPU process IDs {pids}")
        memory = snapshot.get("memory", {})
        total = memory.get("MemTotal")
        available = memory.get("MemAvailable")
        if isinstance(total, int) and isinstance(available, int):
            used_gib = (total - available) / (1024**3)
            if used_gib > self.config.safety.max_host_ram_gib:
                reasons.append(
                    f"host RAM use {used_gib:.1f} GiB exceeds "
                    f"{self.config.safety.max_host_ram_gib:.1f} GiB"
                )
        if snapshot.get("cooldown_timeout"):
            reasons.append("selected GPUs did not cool below the configured threshold")
        return reasons

    def _wait_for_safe_environment(self, candidate: Candidate) -> dict[str, Any]:
        occupancy = self.config.gpu_occupancy
        started = time.monotonic()
        occupancy_wait = 0.0
        cooldown_wait = 0.0

        def finalize(snapshot: dict[str, Any]) -> dict[str, Any]:
            snapshot["environment_wait_seconds"] = occupancy_wait
            snapshot["cooldown_seconds"] = cooldown_wait
            snapshot["total_pretrial_wait_seconds"] = time.monotonic() - started
            return snapshot

        wait_seconds = occupancy.maximum_wait_minutes * 60
        deadline = time.monotonic() + (wait_seconds if occupancy.policy == "wait" else 0)
        thermal_deadline = time.monotonic() + min(
            300,
            self.config.safety.startup_timeout_seconds,
        )
        while True:
            snapshot = capture_telemetry()
            reasons = self._environment_rejection(snapshot, candidate)
            occupancy_reasons = [
                reason
                for reason in reasons
                if ("GPU process" in reason or "free VRAM" in reason or "external VRAM" in reason)
            ]
            if occupancy_reasons and occupancy.policy == "allow-with-warning":
                snapshot["gpu_occupancy_allowed"] = True
                snapshot["gpu_occupancy_warning"] = occupancy_reasons
                reasons = self._environment_rejection(snapshot, candidate)
            if occupancy_reasons and occupancy.policy in {
                "fail",
                "exclude-busy-gpus",
            }:
                snapshot["gpu_occupancy_policy"] = occupancy.policy
                return finalize(snapshot)
            nonthermal = [reason for reason in reasons if "temperature" not in reason]
            if nonthermal:
                if occupancy.policy != "wait" or time.monotonic() >= deadline:
                    if occupancy.policy == "wait":
                        snapshot["gpu_occupancy_wait_timeout"] = True
                    return finalize(snapshot)
                delay = float(occupancy.poll_interval_seconds)
                time.sleep(delay)
                occupancy_wait += delay
                continue
            selected_cards = self._selected_gpu_cards(candidate)
            selected_states = {
                str(card): values
                for card, values in gpu_state(snapshot).items()
                if not selected_cards or str(card) in selected_cards
            }
            cooldown_assessment = assess_gpu_thermal_policy(
                selected_states,
                self.config.safety.cooldown_thermal_thresholds(),
            )
            snapshot["cooldown_thermal_assessment"] = cooldown_assessment.to_dict()
            if cooldown_assessment.passed:
                return finalize(snapshot)
            if time.monotonic() >= thermal_deadline:
                snapshot["cooldown_timeout"] = True
                return finalize(snapshot)
            delay = min(5.0, float(occupancy.poll_interval_seconds))
            time.sleep(delay)
            cooldown_wait += delay

    def _exclude_busy_gpus(self, candidate: Candidate) -> Candidate:
        """Rewrite a new proposal onto its free selected GPUs when requested.

        Durable proposals are never mutated during resume. This method runs
        before a new proposal is fingerprinted and inserted, so the persisted
        candidate identity always describes the configuration that is actually
        executed.
        """
        if self.config.gpu_occupancy.policy != "exclude-busy-gpus":
            return candidate
        snapshot = capture_telemetry()
        selected = _ordered_selected_gpu_indices(self.config, candidate)
        if not selected:
            return candidate
        runtime_map = self._selected_gpu_runtime_map(candidate)
        card_to_runtime_index = {
            str(item["runtime_key"]): int(item["runtime_index"])
            for item in runtime_map
            if item.get("runtime_key") is not None
        }
        busy: set[int] = set()
        for card, values in gpu_state(snapshot).items():
            runtime_index = card_to_runtime_index.get(str(card))
            if runtime_index is None:
                continue
            used = values.get("vram_used_mib")
            free = values.get("vram_free_mib")
            if (
                used is not None and used > self.config.gpu_occupancy.maximum_external_vram_mib
            ) or (free is not None and free < self.config.safety.min_free_vram_mib):
                busy.add(runtime_index)
        for card, pids in active_gpu_pids(snapshot).items():
            runtime_index = card_to_runtime_index.get(str(card))
            if runtime_index is not None and pids:
                busy.add(runtime_index)
        remaining = tuple(index for index in selected if index not in busy)
        if not busy or not remaining:
            return candidate
        parameters = dict(candidate.parameters)
        parameters["gpu_subset"] = remaining
        original_split = parameters.get("tensor_split")
        if isinstance(original_split, (list, tuple)) and len(original_split) == len(selected):
            parameters["tensor_split"] = [
                original_split[position]
                for position, index in enumerate(selected)
                if index in remaining
            ]
        original_main = parameters.get("main_gpu")
        if isinstance(original_main, int) and 0 <= original_main < len(selected):
            main_physical = selected[original_main]
            parameters["main_gpu"] = (
                remaining.index(main_physical) if main_physical in remaining else 0
            )
        if parameters.get("split_mode") == "tensor" and len(remaining) < 2:
            split_modes = self.search_space.get("split_mode").values
            parameters["split_mode"] = "layer" if "layer" in split_modes else "none"
            parameters.pop("tensor_split", None)
        return replace(
            candidate,
            parameters=self.search_space.normalize(parameters),
        )

    def _trial_gpu_interference(
        self,
        telemetry_path: Path,
        *,
        before: dict[str, Any],
        candidate: Candidate,
        owned_host_pid: int | None,
    ) -> dict[str, Any]:
        selected_cards = self._selected_gpu_cards(candidate)
        initial = {
            pid
            for card, pids in active_gpu_pids(before).items()
            if (not selected_cards or str(card) in selected_cards)
            for pid in pids
        }
        allowed = set(initial)
        if owned_host_pid is not None:
            allowed.add(owned_host_pid)
        unexpected: dict[str, set[int]] = {}
        samples = 0
        try:
            lines = telemetry_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                snapshot = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(snapshot, dict):
                continue
            samples += 1
            for card, pids in active_gpu_pids(snapshot).items():
                if selected_cards and str(card) not in selected_cards:
                    continue
                additions = set(pids) - allowed
                if additions:
                    unexpected.setdefault(card, set()).update(additions)
        return {
            "contaminated": bool(unexpected),
            "samples_checked": samples,
            "owned_host_pid": owned_host_pid,
            "initial_external_pids": sorted(initial),
            "unexpected_pids": {card: sorted(pids) for card, pids in unexpected.items()},
            "policy": self.config.gpu_occupancy.policy,
        }

    def _gpu_release_error(
        self,
        before: dict[str, Any],
        after: dict[str, Any],
        candidate: Candidate,
    ) -> str | None:
        initial, final = gpu_state(before), gpu_state(after)
        selected_cards = self._selected_gpu_cards(candidate)
        tolerance = self.config.safety.gpu_release_tolerance_mib
        for card, values in initial.items():
            if selected_cards and str(card) not in selected_cards:
                continue
            if card not in final:
                continue
            left = values.get("vram_used_mib")
            right = final[card].get("vram_used_mib")
            if left is not None and right is not None and right - left > tolerance:
                return (
                    f"{card} retained {right - left:.0f} MiB above pre-trial VRAM "
                    f"(tolerance {tolerance} MiB)"
                )
        return None

    def _resource_assessment(
        self,
        summary: dict[str, Any],
        candidate: Candidate,
        *,
        before: dict[str, Any],
    ) -> tuple[dict[str, float], list[str]]:
        factors = {"stability": 1.0, "correctness": 1.0, "memory_headroom": 1.0, "thermal": 1.0}
        violations: list[str] = []
        runtime_map = self._selected_gpu_runtime_map(candidate)
        mapped_cards = {
            str(item["runtime_key"]) for item in runtime_map if item.get("runtime_key")
        }
        gpu = summary.get("gpu", {})
        initial_gpu = gpu_state(before)
        observed_active: set[str] = set()
        if isinstance(gpu, dict):
            for card, values in gpu.items():
                if not isinstance(values, dict):
                    continue
                peak = values.get("peak_vram_used_mib")
                initial = initial_gpu.get(str(card), {}).get("vram_used_mib")
                if (
                    isinstance(peak, (int, float))
                    and isinstance(initial, (int, float))
                    and float(peak) - float(initial) >= 64.0
                ):
                    observed_active.add(str(card))
        selected_labels = {
            str(card)
            for card in (gpu.keys() if isinstance(gpu, dict) else ())
            if str(card) in mapped_cards
        }
        assessed_cards = observed_active or selected_labels
        if not assessed_cards and isinstance(gpu, dict):
            assessed_cards = {str(card) for card in gpu}
        summary["gpu_selection"] = {
            "logical_selected_indices": list(_ordered_selected_gpu_indices(self.config, candidate)),
            "runtime_to_physical": runtime_map,
            "mapped_physical_cards": sorted(mapped_cards),
            "observed_active_cards": sorted(observed_active),
            "mapping_validated_by_vram_delta": bool(
                observed_active and mapped_cards and observed_active == mapped_cards
            ),
            "assessment_cards": sorted(assessed_cards),
            "method": (
                "pretrial-vram-delta"
                if observed_active
                else "rocminfo-uuid-map"
                if selected_labels
                else "all-observed-cards-fallback"
            ),
            "activation_threshold_mib": 64.0,
        }
        minimum_free: list[float] = []
        thermal_states: dict[str, dict[str, float]] = {}
        if isinstance(gpu, dict):
            for card, values in gpu.items():
                if str(card) not in assessed_cards:
                    continue
                if not isinstance(values, dict):
                    continue
                free = values.get("minimum_free_vram_mib")
                if isinstance(free, (int, float)):
                    minimum_free.append(float(free))
                    if free < self.config.safety.min_free_vram_mib:
                        violations.append(
                            f"{card} minimum free VRAM {float(free):.0f} MiB is below "
                            f"{self.config.safety.min_free_vram_mib} MiB"
                        )
                thermal_state: dict[str, float] = {}
                for sensor in ("edge", "junction", "memory"):
                    temperature = values.get(f"peak_temperature_{sensor}_c")
                    if isinstance(temperature, (int, float)):
                        thermal_state[f"temperature_{sensor}_c"] = float(temperature)
                thermal_states[str(card)] = thermal_state
        if minimum_free:
            threshold = max(1.0, float(self.config.safety.min_free_vram_mib))
            factors["memory_headroom"] = min(
                1.0,
                max(0.5, min(minimum_free) / (4 * threshold)),
            )
        maximum_thresholds = self.config.safety.maximum_thermal_thresholds()
        cooldown_thresholds = self.config.safety.cooldown_thermal_thresholds()
        thermal_assessment = assess_gpu_thermal_policy(
            thermal_states,
            maximum_thresholds,
        )
        violations.extend(thermal_assessment.violations)
        summary["thermal_policy_assessment"] = {
            **thermal_assessment.to_dict(),
            "maximum_thresholds_c": {
                "edge": maximum_thresholds.edge_c,
                "junction": maximum_thresholds.junction_c,
                "memory": maximum_thresholds.memory_c,
            },
            "cooldown_thresholds_c": {
                "edge": cooldown_thresholds.edge_c,
                "junction": cooldown_thresholds.junction_c,
                "memory": cooldown_thresholds.memory_c,
            },
        }
        thermal_pressure: list[float] = []
        for observed in thermal_assessment.observed_by_gpu.values():
            for sensor, temperature in observed.items():
                cooldown = float(getattr(cooldown_thresholds, f"{sensor}_c"))
                maximum = float(getattr(maximum_thresholds, f"{sensor}_c"))
                if maximum <= cooldown:
                    pressure = 1.0 if temperature > maximum else 0.0
                else:
                    pressure = (temperature - cooldown) / (maximum - cooldown)
                thermal_pressure.append(min(1.0, max(0.0, pressure)))
        if thermal_pressure:
            factors["thermal"] = 1.0 - 0.2 * max(thermal_pressure)
        host_ram = summary.get("peak_host_ram_used_gib")
        if isinstance(host_ram, (int, float)) and host_ram > self.config.safety.max_host_ram_gib:
            violations.append(
                f"peak host RAM {float(host_ram):.1f} GiB exceeds "
                f"{self.config.safety.max_host_ram_gib:.1f} GiB"
            )
        return factors, violations

    def _install_signal_handlers(self) -> None:
        def request_stop(_signum: int, _frame: object) -> None:
            self.stop_requested = True
            raise KeyboardInterrupt

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

    def _trailing_startup_failures(self, database: StudyDatabase) -> int:
        count = 0
        for row in reversed(database.list_trials(self.study_id)):
            status = TrialStatus(str(row["status"]))
            if status in _NON_EXECUTED_STATUSES or status == TrialStatus.PROPOSED:
                continue
            if status in _STARTUP_CIRCUIT_BREAKER_STATUSES:
                count += 1
                continue
            break
        return count

    def _validate_environment(self) -> dict[str, Any]:
        """Reconcile material state before resuming without mixing studies."""
        initial = self.discovery
        host = discover_host()
        check_dir = self.paths.root / "environment-check"
        image = inspect_llama_image(self.config, check_dir / "runtime")
        model = inspect_gguf(self.config.model.host_path, hash_file=False)
        old_fingerprint = initial["model"].get("fingerprint", {})
        current_stat = model.get("fingerprint", {})
        if (
            old_fingerprint.get("size_bytes") == current_stat.get("size_bytes")
            and old_fingerprint.get("mtime_ns") == current_stat.get("mtime_ns")
            and old_fingerprint.get("sha256")
        ):
            model["fingerprint"] = old_fingerprint
        else:
            model = inspect_gguf(self.config.model.host_path, hash_file=True)
        benchy = BenchyAdapter.inspect(self.config.benchmark.executable)
        tokenizer_policy = initial.get("tokenizer_policy")
        if not isinstance(tokenizer_policy, dict):
            raise EnvironmentChanged("study has no persisted tokenizer manifest")
        tokenizer_manifest = tokenizer_policy.get("manifest")
        if not isinstance(tokenizer_manifest, dict):
            raise EnvironmentChanged("study tokenizer manifest is unavailable")
        if tokenizer_manifest.get("tokenizer_source") != self.config.tokenizer.source:
            raise EnvironmentChanged("tokenizer source changed after discovery")
        if bool(tokenizer_manifest.get("trust_remote_code")) != bool(
            self.config.tokenizer.trust_remote_code
        ):
            raise EnvironmentChanged(
                "tokenizer trust_remote_code loading option changed after discovery"
            )
        if (
            self.config.tokenizer.source == "huggingface"
            and tokenizer_manifest.get("repository") != self.config.tokenizer.repository
        ):
            raise EnvironmentChanged("tokenizer repository changed after discovery")
        tokenizer_resume_verification = verify_tokenizer_manifest(
            tokenizer_policy,
            allow_library_version_change_with_identical_self_test=(
                self.config.tokenizer.allow_library_version_change_with_identical_self_test
                or self.confirm_tokenizer_library_change
            ),
        )
        current = {
            "captured_at": utc_now(),
            "host": host,
            "image": image,
            "model": model,
            "llama_benchy": {
                "executable": benchy.executable,
                "version": benchy.version,
                "help": benchy.help_text,
                "flags": sorted(benchy.flags),
                "distribution_version": benchy.distribution_version,
                "package_location": benchy.package_location,
                "executable_version_output": benchy.executable_version_output,
                "help_fingerprint": benchy.help_fingerprint,
                "source_commit": benchy.source_commit,
                "capability_model": benchmark_client_capability_model(benchy),
            },
            "chat_template_policy": inspect_chat_template_policy(self.config, model),
            "tokenizer_policy": tokenizer_policy,
            "tokenizer_resume_verification": tokenizer_resume_verification,
            "benchmark_dataset": _current_dataset(initial.get("benchmark_dataset")),
        }
        stored_config_fingerprint: str | None = None
        stored_config_snapshot: dict[str, Any] | None = None
        if self.paths.database.is_file():
            with StudyDatabase(self.paths.database) as database:
                stored_study = database.get_study(self.study_id) or {}
            raw_stored_fingerprint = stored_study.get("config_fingerprint")
            if isinstance(raw_stored_fingerprint, str) and raw_stored_fingerprint:
                stored_config_fingerprint = raw_stored_fingerprint
            raw_stored_config = stored_study.get("config_json")
            if isinstance(raw_stored_config, str):
                try:
                    parsed_stored_config = json.loads(raw_stored_config)
                except json.JSONDecodeError:
                    parsed_stored_config = None
                if isinstance(parsed_stored_config, dict):
                    stored_config_snapshot = parsed_stored_config

        try:
            fingerprint, validation = _reconcile_environment_fingerprint(
                self.config,
                initial,
                current,
                stored_config_fingerprint=stored_config_fingerprint,
                stored_config_snapshot=stored_config_snapshot,
            )
        except EnvironmentChanged:
            current["environment_fingerprint"] = environment_fingerprint(
                self.config,
                current,
            )
            atomic_write_json(check_dir / "current.json", current)
            raise
        current["environment_fingerprint"] = fingerprint
        current["environment_fingerprint_validation"] = validation
        atomic_write_json(check_dir / "current.json", current)
        return current


def _failure_outcome(exc: Exception, logs: str) -> TrialOutcome:
    combined = f"{exc}\n{logs}".lower()
    if _is_capacity_oom(combined):
        status = TrialStatus.OOM
    elif any(
        marker in combined
        for marker in ("gpu reset", "amdgpu: gpu fault", "xgmi error", "ring timeout")
    ):
        status = TrialStatus.DRIVER_FAILURE
    elif isinstance(exc, StartupTimeout):
        status = TrialStatus.STARTUP_TIMEOUT
    elif isinstance(exc, EffectiveStateMismatch):
        status = TrialStatus.POLICY_INELIGIBLE
    elif isinstance(exc, VerificationError):
        status = TrialStatus.INTERNAL_ERROR
    elif "failed to remove sequence" in combined or isinstance(exc, CorrectnessError):
        status = TrialStatus.CORRECTNESS_FAILURE
    elif isinstance(exc, RequestTimeout):
        status = TrialStatus.REQUEST_TIMEOUT
    elif isinstance(exc, EndpointTransportError):
        status = TrialStatus.HTTP_FAILURE
    elif isinstance(exc, BenchmarkError):
        status = TrialStatus.BENCHMARK_TOOL_FAILURE
    elif isinstance(exc, UnsupportedError):
        status = TrialStatus.UNSUPPORTED
    elif isinstance(exc, CleanupError):
        status = TrialStatus.CLEANUP_FAILURE
    elif isinstance(exc, CommandError):
        status = TrialStatus.STARTUP_CRASH
    else:
        status = TrialStatus.INTERNAL_ERROR
    return TrialOutcome(
        status=status,
        error_class=type(exc).__name__,
        error_message=str(exc),
        qualified=False,
    )


def _is_capacity_oom(text: str) -> bool:
    """Recognize explicit accelerator/capacity OOM evidence only.

    The old bare substring check matched unrelated words such as ``room``,
    ``zoom`` and ``bloom``.  Standalone OOM remains accepted because several
    runtimes emit exactly that token; obvious HIP/CUDA allocation signatures are
    accepted as well.
    """
    patterns = (
        r"\bout of memory\b",
        r"\boom\b",
        r"hip[_ ](?:error[_ ]?)?out[_ ]of[_ ]memory",
        r"hiperroroutofmemory",
        r"cuda[_ ](?:error[_ ]?)?out[_ ]of[_ ]memory",
        r"cudaerroroutofmemory",
        r"failed to allocate[^\n]{0,120}(?:gpu|device|vram|hip|cuda)",
        r"(?:gpu|device|vram|hip|cuda)[^\n]{0,120}allocation failed",
    )
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _mtp_evidence(
    candidate: Candidate,
    slots: tuple[dict[str, Any], ...],
    logs: str,
    metrics: list[WorkloadMetrics],
) -> dict[str, Any]:
    explicit = candidate.parameters.get("spec_type")
    slot_values = [
        slot.get("speculative")
        for slot in slots
        if isinstance(slot, dict) and "speculative" in slot
    ]
    lowered = logs.lower()
    log_markers = [
        marker
        for marker in ("draft-mtp", "mtp", "speculative decoding", "draft tokens")
        if marker in lowered
    ]
    log_proposed_values = [
        int(value) for value in re.findall(r"\bn_draft(?:ed)?\s*=\s*(\d+)", lowered)
    ]
    log_accepted_values = [
        int(value) for value in re.findall(r"\bn_accept(?:ed)?\s*=\s*(\d+)", lowered)
    ]
    metric_proposed_values = [
        metric.mtp_proposed for metric in metrics if metric.mtp_proposed is not None
    ]
    metric_accepted_values = [
        metric.mtp_accepted for metric in metrics if metric.mtp_accepted is not None
    ]
    proposed_values = metric_proposed_values or log_proposed_values
    accepted_values = metric_accepted_values or log_accepted_values
    proposed = sum(proposed_values)
    accepted = sum(accepted_values)
    enabled = explicit == "draft-mtp" or True in slot_values or bool(log_markers)
    counters_observed = bool(proposed_values) and bool(accepted_values)
    return {
        "verified": bool(enabled and counters_observed and proposed > 0),
        "enabled_evidence": enabled,
        "counters_observed": counters_observed,
        "explicit_parameter": explicit,
        "slot_values": slot_values,
        "log_markers": log_markers,
        "proposed_tokens": proposed,
        "accepted_tokens": accepted,
        "rejected_tokens": max(0, proposed - accepted),
        "acceptance_ratio": accepted / proposed if proposed else None,
    }


def _mtp_is_required(
    config: StudyConfig,
    capabilities: RuntimeCapabilities,
) -> bool:
    if config.mtp.policy == "required":
        return True
    if config.mtp.policy != "required_if_supported":
        return False
    values = capabilities.enum_values.get("--spec-type", ())
    return capabilities.supports("--spec-type") and (not values or "draft-mtp" in values)


def _speculation_counts(value: Any) -> tuple[int | None, int | None]:
    proposed: list[int] = []
    accepted: list[int] = []

    def visit(item: Any) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                lowered = str(key).lower().replace("-", "_")
                if isinstance(child, (int, float)):
                    if lowered in {
                        "n_draft",
                        "n_drafted",
                        "draft_n",
                        "drafted_tokens",
                        "tokens_drafted",
                        "speculative_tokens",
                    }:
                        proposed.append(int(child))
                    elif lowered in {
                        "n_accept",
                        "n_accepted",
                        "draft_n_accepted",
                        "accepted_tokens",
                        "tokens_accepted",
                    }:
                        accepted.append(int(child))
                else:
                    visit(child)
        elif isinstance(item, list):
            for child in item:
                visit(child)

    visit(value)
    return (
        sum(proposed) if proposed else None,
        sum(accepted) if accepted else None,
    )


def _appended_log_segment(before: str, after: str) -> str:
    """Return only newly appended Docker log text, failing closed on rotation.

    Cache repeat suppression must never classify an unrelated earlier request as
    belonging to the current workload. Docker logs are normally append-only; if
    the prefix no longer matches (rotation/truncation), return an empty segment so
    no live suppression decision can be made.
    """
    if not after:
        return ""
    if not before:
        return after
    if after.startswith(before):
        return after[len(before):]
    return ""


def _effective_cache_evidence_for_row(
    row: dict[str, Any],
) -> dict[str, Any] | None:
    derived = row.get("derived_evidence_classification")
    if isinstance(derived, dict) and isinstance(derived.get("evidence"), dict):
        return dict(derived["evidence"])
    raw = row.get("raw")
    if isinstance(raw, dict) and isinstance(raw.get("cache_evidence"), dict):
        return dict(raw["cache_evidence"])
    evidence = row.get("cache_evidence")
    return dict(evidence) if isinstance(evidence, dict) else None


def _aggregate_execution_rows(
    workload: Any,
    rows: list[dict[str, Any]],
) -> WorkloadMetrics:
    if not rows:
        raise BenchmarkError(f"no compatible samples exist for workload {workload.name}")

    def mean(name: str) -> float | None:
        values = [float(row[name]) for row in rows if isinstance(row.get(name), (int, float))]
        return sum(values) / len(values) if values else None

    def integer(name: str, *, minimum: bool = False) -> int | None:
        values = [int(row[name]) for row in rows if isinstance(row.get(name), (int, float))]
        if not values:
            return None
        return min(values) if minimum else round(sum(values) / len(values))

    qualification_rows = [
        row.get("raw", {}).get("near_full_qualification")
        for row in rows
        if isinstance(row.get("raw"), dict)
        and isinstance(row["raw"].get("near_full_qualification"), dict)
    ]
    cache_rows = [
        evidence
        for row in rows
        if (evidence := _effective_cache_evidence_for_row(row)) is not None
    ]
    selected: dict[str, Any] = {}
    for source, output in (
        ("pp_req_throughput", "prompt_tps"),
        ("tg_req_throughput", "generation_tps"),
        ("ttfr", "ttfr_ms"),
        ("est_ppt", "estimated_prompt_processing_ms"),
        ("e2e_ttft", "e2e_ttft_ms"),
    ):
        values = [float(row[output]) for row in rows if isinstance(row.get(output), (int, float))]
        if values:
            selected[source] = {
                "mean": sum(values) / len(values),
                "values": values,
                "unit": "ms" if output.endswith("_ms") else "tokens/s",
            }
    qualification = None
    if qualification_rows:
        qualification = {
            **qualification_rows[-1],
            "qualification_passed": all(
                bool(item.get("qualification_passed")) for item in qualification_rows
            ),
            "near_full_actual_tokens": min(
                int(item.get("near_full_actual_tokens", 0)) for item in qualification_rows
            ),
            "sample_count": len(qualification_rows),
        }
    cache_evidence = None
    if cache_rows:
        cache_evidence = {
            **cache_rows[-1],
            "cached_prefix_tokens_requested": workload.cached_prefix_tokens,
            "direct_cache_hit_tokens": (
                min(
                    int(item["direct_cache_hit_tokens"])
                    for item in cache_rows
                    if isinstance(item.get("direct_cache_hit_tokens"), (int, float))
                )
                if any(
                    isinstance(item.get("direct_cache_hit_tokens"), (int, float))
                    for item in cache_rows
                )
                else None
            ),
            "newly_processed_prompt_tokens": (
                round(
                    sum(
                        int(item["newly_processed_prompt_tokens"])
                        for item in cache_rows
                        if isinstance(item.get("newly_processed_prompt_tokens"), (int, float))
                    )
                    / sum(
                        1
                        for item in cache_rows
                        if isinstance(item.get("newly_processed_prompt_tokens"), (int, float))
                    )
                )
                if any(
                    isinstance(item.get("newly_processed_prompt_tokens"), (int, float))
                    for item in cache_rows
                )
                else None
            ),
            "cache_reuse_expected": workload.cache_reuse_expected,
            "prefix_cache_protocol_completed": all(
                bool(item.get("prefix_cache_protocol_completed")) for item in cache_rows
            ),
            "cache_reuse_inferred": all(
                bool(item.get("cache_reuse_inferred")) for item in cache_rows
            ),
            "cache_reuse_confirmed": all(
                bool(item.get("cache_reuse_confirmed")) for item in cache_rows
            ),
            "cache_reuse_status": (
                cache_rows[-1].get("cache_reuse_status")
                if all(
                    item.get("cache_reuse_status")
                    == cache_rows[-1].get("cache_reuse_status")
                    for item in cache_rows
                )
                else "mixed"
            ),
            "cache_semantic_valid": all(
                cache_semantic_valid(item) for item in cache_rows
            ),
            "ordinary_full_context_semantic_valid": all(
                bool(item.get("ordinary_full_context_semantic_valid"))
                for item in cache_rows
            ),
            "classification_protocol": (
                CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL
                if all(
                    item.get("classification_protocol")
                    == CACHE_EVIDENCE_CLASSIFICATION_PROTOCOL
                    for item in cache_rows
                )
                else cache_rows[-1].get("classification_protocol")
            ),
            "evidence_policy_satisfied": all(
                bool(item.get("evidence_policy_satisfied")) for item in cache_rows
            ),
            "sample_count": len(cache_rows),
        }
    return WorkloadMetrics(
        workload=workload.name,
        prompt_tokens_requested=int(rows[-1]["prompt_tokens_requested"]),
        prompt_tokens_actual=integer("prompt_tokens_actual", minimum=workload.is_near_full),
        generated_tokens=integer("generation_tokens_actual", minimum=True),
        prompt_tps=mean("prompt_tps"),
        generation_tps=mean("generation_tps"),
        ttfr_ms=mean("ttfr_ms"),
        estimated_prompt_processing_ms=mean("estimated_prompt_processing_ms"),
        ttft_ms=mean("ttft_ms"),
        e2e_ttft_ms=mean("e2e_ttft_ms"),
        prompt_processing_ms=mean("prompt_processing_ms"),
        generation_duration_ms=mean("generation_duration_ms"),
        total_request_latency_ms=mean("total_request_latency_ms"),
        inter_token_latency_mean_ms=mean("inter_token_latency_mean_ms"),
        inter_token_latency_p50_ms=mean("inter_token_latency_p50_ms"),
        inter_token_latency_p95_ms=mean("inter_token_latency_p95_ms"),
        total_tokens_per_second=mean("total_tokens_per_second"),
        correctness_passed=all(bool(row.get("correctness_passed")) for row in rows)
        and (qualification is None or bool(qualification["qualification_passed"])),
        correctness_failure_reason=next(
            (
                str(row["correctness_failure_reason"])
                for row in rows
                if row.get("correctness_failure_reason")
            ),
            None,
        ),
        metric_schema_version=3,
        parser_version=PARSER_VERSION,
        source_metric_name="aggregated-workload-executions",
        raw={
            "selected_benchmark": selected,
            "execution_ids": [int(row["execution_id"]) for row in rows],
            "repetition_indices": [int(row["repetition_index"]) for row in rows],
            "near_full_qualification": qualification,
            "cache_evidence": cache_evidence,
            "metric_schema_version": 3,
            "parser_version": PARSER_VERSION,
        },
    )


def _workload_metric_from_database_row(row: dict[str, Any]) -> WorkloadMetrics:
    return WorkloadMetrics(
        workload=str(row["workload"]),
        prompt_tokens_requested=int(row["prompt_tokens_requested"]),
        prompt_tokens_actual=row.get("prompt_tokens_actual"),
        generated_tokens=row.get("generated_tokens"),
        prompt_tps=row.get("prompt_tps"),
        generation_tps=row.get("generation_tps"),
        ttfr_ms=row.get("ttfr_ms"),
        estimated_prompt_processing_ms=row.get("estimated_prompt_processing_ms"),
        e2e_ttft_ms=row.get("e2e_ttft_ms"),
        ttft_ms=row.get("ttft_ms"),
        prompt_processing_ms=row.get("prompt_processing_ms"),
        generation_duration_ms=row.get("generation_duration_ms"),
        total_request_latency_ms=row.get("total_request_latency_ms"),
        inter_token_latency_mean_ms=row.get("inter_token_latency_mean_ms"),
        inter_token_latency_p50_ms=row.get("inter_token_latency_p50_ms"),
        inter_token_latency_p95_ms=row.get("inter_token_latency_p95_ms"),
        total_tokens_per_second=row.get("total_tokens_per_second"),
        e2e_ms=row.get("e2e_ms"),
        inter_token_ms=row.get("inter_token_ms"),
        mtp_proposed=row.get("mtp_proposed"),
        mtp_accepted=row.get("mtp_accepted"),
        correctness_passed=bool(row.get("correctness_passed")),
        correctness_failure_reason=row.get("correctness_failure_reason"),
        metric_schema_version=int(row.get("metric_schema_version") or 3),
        parser_version=str(row.get("parser_version") or PARSER_VERSION),
        source_metric_name=row.get("source_metric_name"),
        raw=dict(row.get("raw", {})),
    )


def _reported_truth(raw: dict[str, Any], *names: str) -> bool:
    selected = raw.get("selected_benchmark")
    sources: list[dict[str, Any]] = [raw]
    if isinstance(selected, dict):
        sources.append(selected)
    for source in sources:
        for name in names:
            value = source.get(name)
            if value is True:
                return True
            if isinstance(value, str) and value.lower() in {"true", "yes", "1", "enabled"}:
                return True
    return False


def _cache_evidence_satisfied(workload: Workload, evidence: Any) -> bool:
    if not workload.cache_reuse_expected:
        return True
    return isinstance(evidence, dict) and bool(evidence.get("evidence_policy_satisfied"))


def _qualification_state(
    candidate: Candidate,
    metrics: list[WorkloadMetrics],
    *,
    phase: PhaseName,
    restart_validation: dict[str, Any],
    stress_passed: bool,
    prior_confirmation_qualified: bool,
    unresolved_failures: bool,
) -> QualificationState:
    if unresolved_failures or not metrics:
        return QualificationState.EXPERIMENTAL
    near_full_passed = any(
        isinstance(metric.raw.get("near_full_qualification"), dict)
        and bool(metric.raw["near_full_qualification"].get("qualification_passed"))
        for metric in metrics
    )
    long_context_passed = any(
        (metric.prompt_tokens_actual or 0) >= 32768
        and metric.correctness_passed
        and not (
            isinstance(metric.raw.get("cache_evidence"), dict)
            and bool(
                metric.raw["cache_evidence"].get(
                    "prefix_cache_protocol_requested",
                    metric.raw["cache_evidence"].get("cache_reuse_expected", False),
                )
            )
        )
        for metric in metrics
    )
    if (
        stress_passed
        and prior_confirmation_qualified
        and near_full_passed
        and bool(restart_validation.get("passed"))
    ):
        return QualificationState.PRODUCTION
    if stress_passed:
        return QualificationState.STRESS
    if (
        phase is PhaseName.CONFIRMATION
        and near_full_passed
        and bool(restart_validation.get("passed"))
    ):
        return QualificationState.CONFIRMATION
    if near_full_passed:
        return QualificationState.NEAR_FULL
    if long_context_passed:
        return QualificationState.LONG_CONTEXT
    if candidate.fidelity >= Fidelity.SMOKE:
        return QualificationState.SHORT_CONTEXT
    return QualificationState.EXPERIMENTAL


def _stress_sample(
    snapshot: dict[str, Any],
    *,
    elapsed_seconds: float,
    probe: Any,
    stable_checkpoint: bool,
    requested_prompt_tokens: int,
    request_succeeded: bool,
) -> dict[str, Any]:
    states = gpu_state(snapshot)
    memory = snapshot.get("memory", {})
    ram_mib = None
    if isinstance(memory, dict):
        total = memory.get("MemTotal")
        available = memory.get("MemAvailable")
        if isinstance(total, int) and isinstance(available, int):
            ram_mib = (total - available) / (1024 * 1024)
    clocks = {
        card: values["clock_mhz"]
        for card, values in states.items()
        if isinstance(values.get("clock_mhz"), (int, float))
    }
    return {
        "elapsed_seconds": elapsed_seconds,
        "stable_checkpoint": stable_checkpoint,
        "ram_mib": ram_mib,
        "vram_by_gpu": {
            card: values["vram_used_mib"]
            for card, values in states.items()
            if isinstance(values.get("vram_used_mib"), (int, float))
        },
        "temperature_by_gpu": {
            card: values["temperature_c"]
            for card, values in states.items()
            if isinstance(values.get("temperature_c"), (int, float))
        },
        "temperature_edge_by_gpu": {
            card: values["temperature_edge_c"]
            for card, values in states.items()
            if isinstance(values.get("temperature_edge_c"), (int, float))
        },
        "temperature_junction_by_gpu": {
            card: values["temperature_junction_c"]
            for card, values in states.items()
            if isinstance(values.get("temperature_junction_c"), (int, float))
        },
        "temperature_memory_by_gpu": {
            card: values["temperature_memory_c"]
            for card, values in states.items()
            if isinstance(values.get("temperature_memory_c"), (int, float))
        },
        "clocks_by_gpu": clocks,
        "clock_stability_ratio": None,
        "throughput": (
            probe.generation_tps
            if probe is not None and isinstance(probe.generation_tps, (int, float))
            else None
        ),
        "request_succeeded": request_succeeded,
        "requested_prompt_tokens": requested_prompt_tokens,
        "actual_prompt_tokens": (probe.prompt_tokens if probe is not None else None),
        "actual_generated_tokens": (probe.generated_tokens if probe is not None else None),
        "total_latency_ms": probe.total_ms if probe is not None else None,
    }


def _aggregate_execution_telemetry(
    summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    cards = sorted(
        {
            str(card)
            for summary in summaries
            for field in (
                "peak_vram_by_gpu",
                "peak_temperature_by_gpu",
                "peak_temperature_edge_by_gpu",
                "peak_temperature_junction_by_gpu",
                "peak_temperature_memory_by_gpu",
                "minimum_clock_by_gpu",
                "vram_headroom_by_gpu",
            )
            for card in (
                summary.get(field, {}).keys() if isinstance(summary.get(field), dict) else ()
            )
        }
    )
    gpu: dict[str, dict[str, float]] = {}
    for card in cards:
        values: dict[str, float] = {}
        mappings = (
            ("peak_vram_by_gpu", "peak_vram_used_mib", max),
            ("peak_temperature_by_gpu", "peak_temperature_c", max),
            ("peak_temperature_edge_by_gpu", "peak_temperature_edge_c", max),
            ("peak_temperature_junction_by_gpu", "peak_temperature_junction_c", max),
            ("peak_temperature_memory_by_gpu", "peak_temperature_memory_c", max),
            ("minimum_clock_by_gpu", "minimum_clock_mhz", min),
            ("vram_headroom_by_gpu", "minimum_free_vram_mib", min),
        )
        for source, target, reducer in mappings:
            observed = [
                float(summary[source][card])
                for summary in summaries
                if isinstance(summary.get(source), dict)
                and isinstance(summary[source].get(card), (int, float))
            ]
            if observed:
                values[target] = reducer(observed)
        gpu[card] = values
    peak_ram = [
        float(summary["peak_ram_mib"])
        for summary in summaries
        if isinstance(summary.get("peak_ram_mib"), (int, float))
    ]
    return {
        "samples": sum(int(item.get("raw_sample_count", 0)) for item in summaries),
        "executions": len(summaries),
        "gpu": gpu,
        "peak_host_ram_used_gib": max(peak_ram) / 1024 if peak_ram else None,
    }


def _merge_telemetry_artifact(source: Path, destination: Path) -> None:
    try:
        payload = source.read_text(encoding="utf-8")
    except OSError:
        return
    if not payload:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(payload)
        if not payload.endswith("\n"):
            stream.write("\n")


def _selected_gpu_indices(config: StudyConfig, candidate: Candidate) -> set[int]:
    return set(_ordered_selected_gpu_indices(config, candidate))


def _ordered_selected_gpu_indices(
    config: StudyConfig,
    candidate: Candidate,
) -> tuple[int, ...]:
    subset = candidate.parameters.get("gpu_subset")
    if isinstance(subset, (list, tuple)):
        return tuple(int(value) for value in subset)
    value = candidate.parameters.get(
        "hip_visible_devices", config.baseline.get("hip_visible_devices", "")
    )
    try:
        return tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    except ValueError:
        return ()


def _card_index(value: str) -> int | None:
    digits = "".join(char for char in value if char.isdigit())
    return int(digits) if digits else None


def _container_to_host_path(config: StudyConfig, container_path: str) -> Path | None:
    for mount in config.container.mounts:
        target = mount.target.rstrip("/")
        if container_path == target or container_path.startswith(target + "/"):
            relative = container_path[len(target) :].lstrip("/")
            return mount.source / relative
    return None


def inspect_tokenizer_policy(config: StudyConfig) -> dict[str, Any]:
    configured = config.model.tokenizer
    if configured != "auto":
        candidate = Path(configured).expanduser()
        fingerprint = _tokenizer_fingerprint(candidate) if candidate.is_dir() else None
        kind = "local" if candidate.exists() else "huggingface-explicit"
        return {
            "configured": configured,
            "resolved": True,
            "value": str(candidate.resolve()) if candidate.exists() else configured,
            "kind": kind,
            "source": "explicit configuration",
            "revision": _tokenizer_revision(configured),
            "local_cache_path": (str(candidate.resolve()) if candidate.exists() else None),
            "resolved_model": configured.split("@", 1)[0],
            "fingerprint": fingerprint
            or {
                "algorithm": "sha256",
                "identity": json_fingerprint(
                    {
                        "repository": configured.split("@", 1)[0],
                        "revision": _tokenizer_revision(configured),
                    }
                ),
            },
        }
    directory = config.model.host_path.parent
    tokenizer_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    )
    if any((directory / name).is_file() for name in tokenizer_files):
        return {
            "configured": "auto",
            "resolved": True,
            "value": str(directory),
            "kind": "local-auto",
            "fingerprint": _tokenizer_fingerprint(directory),
        }
    if "/" in config.model.alias:
        return {
            "configured": "auto",
            "resolved": True,
            "value": config.model.alias,
            "kind": "huggingface-alias",
            "fingerprint": None,
        }
    return {
        "configured": "auto",
        "resolved": False,
        "value": None,
        "kind": "unresolved",
        "reason": "model alias is not a Hugging Face repository and no local tokenizer files exist",
    }


def _verify_benchy_pin(config: StudyConfig, discovery: dict[str, Any]) -> None:
    requirement = config.benchmark.version_requirement.strip()
    if not requirement:
        raise DiscoveryError(
            "benchmark.version_requirement is empty; run discover, pin the reported "
            "llama-benchy release/commit in the study config, then create the study"
        )
    normalized = requirement if any(char in requirement for char in "<>=!~") else f"=={requirement}"
    raw = discovery.get("llama_benchy", {})
    actual_text = str(raw.get("version", "")).strip()
    distribution_version = raw.get("distribution_version")
    if not distribution_version:
        match = re.search(r"(?<!\d)(\d+\.\d+(?:\.\d+)?)", actual_text)
        distribution_version = match.group(1) if match else None
    capabilities = BenchyCapabilities(
        executable=str(raw.get("executable", "")),
        version=actual_text,
        help_text=str(raw.get("help", "")),
        flags=frozenset(raw.get("flags", [])),
        distribution_version=(str(distribution_version) if distribution_version else None),
        package_location=raw.get("package_location"),
        executable_version_output=str(raw.get("executable_version_output", actual_text)),
    )
    try:
        validate_benchy_version(capabilities, normalized)
    except BenchmarkError as exc:
        raise DiscoveryError(
            f"llama-benchy version {actual_text!r} does not contain configured pin "
            f"{requirement!r}: {exc}"
        ) from exc


def _tokenizer_fingerprint(directory: Path) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for path in sorted(directory.glob("*token*")):
        if path.is_file():
            files[path.name] = chunked_file_fingerprint(path)
    return {"directory": str(directory.resolve()), "files": files}


def _tokenizer_revision(value: str) -> str | None:
    _repository, separator, revision = value.partition("@")
    return revision if separator and revision else None


def _stable_gpu_inventory(gpu: Any) -> list[dict[str, Any]]:
    """Return GPU identity without clocks, power, temperature, usage, or timing data.

    ROCm SMI changes the set of telemetry keys it emits depending on driver state.
    Identity therefore uses an explicit allowlist. Substring matching is unsafe:
    for example, ``pcie clock level`` contains ``pci`` but is runtime telemetry.
    """
    if not isinstance(gpu, dict):
        return []
    devices = gpu.get("devices")
    if not isinstance(devices, list):
        devices = []
    identity_keys = {
        "architecture",
        "card model",
        "card series",
        "card sku",
        "card vendor",
        "device rev",
        "gfx version",
        "guid",
        "node id",
        "pci bus",
        "pci bus id",
        "pci device id",
        "pci domain",
        "product name",
        "product series",
        "runtime key",
        "serial number",
        "subsystem id",
        "unique id",
        "uuid",
    }
    result = [
        {
            key: value
            for key, value in device.items()
            if _normalized_identity_key(key) in identity_keys
        }
        for device in devices
        if isinstance(device, dict)
    ]
    nvidia = gpu.get("nvidia_devices")
    if isinstance(nvidia, list):
        result.extend(
            {
                "index": row[0] if len(row) > 0 else None,
                "uuid": row[1] if len(row) > 1 else None,
                "pci": row[2] if len(row) > 2 else None,
                "name": row[3] if len(row) > 3 else None,
                "memory_total": row[4] if len(row) > 4 else None,
            }
            for row in nvidia
            if isinstance(row, list)
        )
    return result


def _normalized_identity_key(value: Any) -> str:
    return " ".join(str(value).replace("_", " ").replace("-", " ").lower().split())


def _legacy_gpu_inventory(gpu: Any) -> list[dict[str, Any]]:
    """Reproduce the former broad marker selection for stored fingerprint checks."""
    if not isinstance(gpu, dict):
        return []
    devices = gpu.get("devices")
    if not isinstance(devices, list):
        devices = []
    markers = (
        "unique",
        "serial",
        "product",
        "sku",
        "pci",
        "uuid",
        "guid",
        "series",
        "architecture",
    )
    result = [
        {
            key: value
            for key, value in device.items()
            if key == "runtime_key" or any(marker in key.lower() for marker in markers)
        }
        for device in devices
        if isinstance(device, dict)
    ]
    nvidia = gpu.get("nvidia_devices")
    if isinstance(nvidia, list):
        result.extend(
            {
                "index": row[0] if len(row) > 0 else None,
                "uuid": row[1] if len(row) > 1 else None,
                "pci": row[2] if len(row) > 2 else None,
                "name": row[3] if len(row) > 3 else None,
                "memory_total": row[4] if len(row) > 4 else None,
            }
            for row in nvidia
            if isinstance(row, list)
        )
    return result


def _stable_command(host: dict[str, Any], name: str) -> dict[str, Any] | None:
    command = host.get("commands", {}).get(name)
    if not isinstance(command, dict):
        return None
    return {
        "returncode": command.get("returncode"),
        "stdout": command.get("stdout"),
        "stderr": command.get("stderr"),
    }


def _content_identity(fingerprint: Any) -> dict[str, Any] | None:
    if not isinstance(fingerprint, dict):
        return None
    return {
        "algorithm": fingerprint.get("algorithm"),
        "sha256": fingerprint.get("sha256"),
        "size_bytes": fingerprint.get("size_bytes"),
    }


def _stable_llama_version_identity(version: Any) -> dict[str, Any] | None:
    """Return version/build evidence without volatile backend diagnostics.

    llama-server can emit ggml/ROCm diagnostics on the same streams as
    ``--version``. Some of those lines start with a changing elapsed-time
    prefix, so hashing the complete transcript makes an unchanged binary look
    different on every inspection. Prefer the conservative llama.cpp version
    and toolchain declarations. If the output has no recognized declaration,
    retain a whitespace-normalized fallback instead of discarding evidence.
    """
    if version is None:
        return None
    if not isinstance(version, str):
        return {"kind": "raw-fallback", "value": version}
    lines = [" ".join(line.split()) for line in version.splitlines() if line.strip()]
    semantic = [
        line
        for line in lines
        if _LLAMA_VERSION_DECLARATION.match(line) or _LLAMA_BUILD_TOOLCHAIN.match(line)
    ]
    if semantic:
        return {"kind": "semantic-lines", "lines": semantic}
    return {"kind": "raw-fallback", "text": "\n".join(lines)}


def _stable_chat_template_identity(policy: Any) -> dict[str, Any] | None:
    """Select persistent chat-template semantics and content identity.

    Validation booleans are discovery evidence, not identity. The host path is
    also omitted: its mount source/target semantics already participate in the
    configuration fingerprint, while the container path and template content
    are recorded here. ``decision`` is explanatory prose derived from the two
    mode fields and must not make studies incompatible after wording changes.
    """
    if not isinstance(policy, dict):
        return None
    embedded_templates = policy.get("embedded_templates")
    if isinstance(embedded_templates, list):
        embedded_templates = sorted(
            embedded_templates,
            key=canonical_json,
        )
    return {
        "configured_mode": policy.get("configured_mode"),
        "effective_mode": policy.get("effective_mode"),
        "embedded_templates": embedded_templates,
        "embedded_fingerprint": policy.get("embedded_fingerprint"),
        "external_container_path": policy.get("external_container_path"),
        "external_fingerprint": _content_identity(policy.get("external_fingerprint")),
    }


def _stable_tokenizer_policy(policy: Any) -> dict[str, Any] | None:
    if not isinstance(policy, dict):
        return None
    fingerprint = policy.get("fingerprint")
    stable_files: dict[str, Any] = {}
    if isinstance(fingerprint, dict):
        files = fingerprint.get("files")
        if isinstance(files, dict):
            stable_files = {name: _content_identity(value) for name, value in sorted(files.items())}
    return {
        "configured": policy.get("configured"),
        "resolved": policy.get("resolved"),
        "value": policy.get("value"),
        "kind": policy.get("kind"),
        "source": policy.get("source"),
        "repository": policy.get("repository"),
        "resolved_revision": policy.get("resolved_revision"),
        "manifest_fingerprint": policy.get("manifest_fingerprint"),
        "self_test": policy.get("self_test"),
        "files": stable_files,
    }


def _current_dataset(dataset: Any) -> dict[str, Any] | None:
    if not isinstance(dataset, dict):
        return None
    path = Path(str(dataset.get("local_path", "")))
    if not path.is_file():
        raise EnvironmentChanged(f"prepared benchmark dataset disappeared: {path}")
    return {
        "source": dataset.get("source"),
        "local_path": str(path),
        "fingerprint": chunked_file_fingerprint(path),
    }
