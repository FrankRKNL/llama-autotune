from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config.schema import StudyConfig
from ..types import Candidate, ProposalReason, RuntimeCapabilities
from .schema import SearchSpace


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    classification: str | None = None
    reasons: tuple[str, ...] = ()


class CandidateValidator:
    def __init__(
        self,
        config: StudyConfig,
        capabilities: RuntimeCapabilities,
        search_space: SearchSpace,
    ) -> None:
        self.config = config
        self.capabilities = capabilities
        self.search_space = search_space

    def validate(self, candidate: Candidate) -> ValidationResult:
        if self.config.gpu_topology.policy == "fixed":
            fixed = tuple(self.config.gpu_topology.devices)
            allowed = {fixed}
            if self.config.gpu_topology.allow_reordering and len(fixed) > 1:
                allowed.add(tuple(reversed(fixed)))
            raw_subset = candidate.parameters.get("gpu_subset")
            if isinstance(raw_subset, (list, tuple)) and raw_subset:
                requested = tuple(int(value) for value in raw_subset)
                if requested not in allowed:
                    return ValidationResult(
                        False,
                        "policy_ineligible",
                        (
                            "candidate GPU subset violates fixed gpu_topology membership/order policy",
                        ),
                    )
            raw_visible = candidate.parameters.get("hip_visible_devices")
            if raw_visible is not None and raw_subset is None:
                try:
                    visible = tuple(
                        int(part.strip())
                        for part in str(raw_visible).split(",")
                        if part.strip()
                    )
                except ValueError:
                    visible = ()
                if visible and visible not in allowed:
                    return ValidationResult(
                        False,
                        "policy_ineligible",
                        ("candidate visibility violates fixed gpu_topology policy",),
                    )
        try:
            p = self.search_space.normalize(candidate.parameters)
        except (TypeError, ValueError, OverflowError) as exc:
            return ValidationResult(
                False,
                "statically_invalid",
                (f"candidate normalization failed: {exc}",),
            )
        reasons: list[str] = []
        classification = "statically_invalid"

        if int(p.get("ctx_size", self.config.immutable.ctx_size)) != 262144:
            reasons.append("ctx_size must remain 262144")
            classification = "policy_ineligible"
        if int(p.get("parallel", self.config.immutable.parallel)) != 1:
            reasons.append("parallel must remain 1")
            classification = "policy_ineligible"
        mtp_supported = self.capabilities.supports("--spec-type") and (
            not self.capabilities.enum_values.get("--spec-type")
            or "draft-mtp" in self.capabilities.enum_values.get("--spec-type", ())
        )
        mtp_required = self.config.mtp.policy == "required" or (
            self.config.mtp.policy == "required_if_supported" and mtp_supported
        )
        if (
            not candidate.diagnostic_only
            and self.config.mtp.policy == "required"
            and not mtp_supported
        ):
            reasons.append("required MTP is unavailable in the exact runtime")
            classification = "unsupported"
        if (
            not candidate.diagnostic_only
            and self.config.mtp.policy == "disabled"
            and p.get("mtp_enabled", False)
        ):
            reasons.append("MTP is disabled by study policy")
            classification = "policy_ineligible"
        if not candidate.diagnostic_only and mtp_required:
            if p.get("mtp_enabled") is False:
                reasons.append("MTP is required for eligible candidates")
                classification = "policy_ineligible"
            elif (
                candidate.reason
                not in {
                    ProposalReason.BASELINE,
                    ProposalReason.DRIFT_ANCHOR,
                }
                and self.capabilities.supports("--spec-type")
                and p.get("spec_type") != "draft-mtp"
            ):
                reasons.append("eligible candidate must explicitly use --spec-type draft-mtp")
                classification = "policy_ineligible"

        split_mode = p.get("split_mode", self.config.baseline.get("split_mode", "layer"))
        devices = p.get("llama_devices", self.config.baseline.get("llama_devices", []))
        gpu_count = len(devices) if isinstance(devices, (list, tuple)) else 0
        tensor_split = p.get("tensor_split", self.config.baseline.get("tensor_split"))
        flash = p.get("flash_attention", "auto")
        cache_k = p.get("cache_type_k", self.config.baseline.get("cache_type_k", "f16"))
        cache_v = p.get("cache_type_v", self.config.baseline.get("cache_type_v", "f16"))
        if split_mode == "tensor":
            if gpu_count < 2:
                reasons.append("tensor split requires at least two llama devices")
            if flash == "off":
                reasons.append("tensor split requires Flash Attention")
            if cache_k not in {"f16", "f32", "bf16"} or cache_v not in {
                "f16",
                "f32",
                "bf16",
            }:
                reasons.append("tensor split requires non-quantized K and V cache")
            supported_modes = self.capabilities.enum_values.get("--split-mode", ())
            if supported_modes and "tensor" not in supported_modes:
                reasons.append("exact runtime does not advertise tensor split")
                classification = "unsupported"
        if split_mode == "none" and tensor_split is not None and "tensor_split" in p:
            reasons.append("tensor_split is inactive when split_mode is none")
        if split_mode == "none" and gpu_count > 1:
            reasons.append(
                "split_mode=none is unsafe with multiple selected llama devices: "
                "the model and 256k KV cache are placed on one GPU"
            )
            classification = "infeasible"
        if tensor_split is not None and split_mode in {"layer", "tensor"}:
            if not isinstance(tensor_split, (list, tuple)) or len(tensor_split) != gpu_count:
                reasons.append("tensor_split length must match selected llama devices")
            elif any(float(value) <= 0 for value in tensor_split):
                reasons.append("tensor_split values must be positive")

        batch = int(p.get("batch_size", self.config.baseline.get("batch_size", 2048)))
        ubatch = int(p.get("ubatch_size", self.config.baseline.get("ubatch_size", 512)))
        if batch < 1 or ubatch < 1:
            reasons.append("batch sizes must be positive")
        if ubatch > batch:
            reasons.append("ubatch_size cannot exceed batch_size")
        if batch > 65536 or ubatch > 16384:
            reasons.append("batch allocation exceeds configured safety search bounds")
        mtp_max = p.get("mtp_draft_tokens")
        mtp_min = p.get("mtp_min_tokens")
        if isinstance(mtp_max, (int, float)) and isinstance(mtp_min, (int, float)) and mtp_min > mtp_max:
            reasons.append("mtp_min_tokens cannot exceed mtp_draft_tokens")
        cpuset = p.get("cpuset_cpus")
        if cpuset:
            cpu_count = _cpu_set_count(str(cpuset))
            if int(p.get("threads", 1)) > cpu_count or int(p.get("threads_batch", 1)) > cpu_count:
                reasons.append("thread count cannot exceed the selected Docker cpuset")

        for spec in self.search_space.parameters:
            if spec.name not in p or not spec.runtime_flag:
                continue
            if spec.runtime_flag not in self.capabilities.flags:
                reasons.append(f"{spec.name} requires unsupported runtime flag {spec.runtime_flag}")
                classification = "unsupported"
            if spec.name == "tensor_split":
                value = p[spec.name]
                if not isinstance(value, (list, tuple)) or len(value) != gpu_count:
                    reasons.append("tensor_split is outside the active GPU-count domain")
                elif any(
                    float(item) < self.search_space.minimum_tensor_split_share - 1e-9
                    for item in value
                ):
                    reasons.append(
                        "tensor_split violates gpu_topology.minimum_tensor_split_share"
                    )
            elif not spec.accepts(p[spec.name]):
                reasons.append(f"{spec.name}={p[spec.name]!r} is outside the active domain")

        return ValidationResult(
            valid=not reasons,
            classification=classification if reasons else None,
            reasons=tuple(reasons),
        )

    def memory_precheck(
        self,
        candidate: Candidate,
        empirical_model: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Conservative learned boundary check.

        Exact fit remains a runtime measurement. This only rejects regions that
        have already failed with equal-or-smaller memory pressure.
        """
        if not empirical_model:
            return ValidationResult(True)
        base = {} if candidate.parameters.get("_runtime_defaults_control") else self.config.baseline
        p = self.search_space.normalize({**base, **candidate.parameters})
        key = _memory_branch(p)
        batch = int(p.get("batch_size", 2048))
        ubatch = int(p.get("ubatch_size", 512))
        failures = empirical_model.get("oom_failures", [])
        if isinstance(failures, list):
            for failure in failures:
                if not isinstance(failure, dict) or failure.get("branch") != key:
                    continue
                failed_batch = int(failure.get("batch_size", batch))
                failed_ubatch = int(failure.get("ubatch_size", ubatch))
                if batch >= failed_batch and ubatch >= failed_ubatch:
                    return ValidationResult(
                        False,
                        "infeasible",
                        (
                            "empirical memory model rejects a batch/ubatch point "
                            "dominated by a persisted OOM in the same branch",
                        ),
                    )
        return ValidationResult(True)


def _cpu_set_count(value: str) -> int:
    cpus: set[int] = set()
    try:
        for part in value.split(","):
            if "-" in part:
                start, end = (int(item) for item in part.split("-", 1))
                cpus.update(range(start, end + 1))
            elif part.strip():
                cpus.add(int(part))
    except ValueError:
        return 0
    return len(cpus)


def _memory_branch(parameters: dict[str, Any]) -> dict[str, Any]:
    devices = parameters.get("llama_devices", [])
    gpu_count = len(devices) if isinstance(devices, (list, tuple)) else 0
    tensor_split = parameters.get("tensor_split")
    return {
        "gpu_count": gpu_count,
        "split_mode": parameters.get("split_mode"),
        "tensor_split": list(tensor_split) if isinstance(tensor_split, (list, tuple)) else None,
        "cache_type_k": parameters.get("cache_type_k"),
        "cache_type_v": parameters.get("cache_type_v"),
        "flash_attention": parameters.get("flash_attention"),
        "gpu_layers": parameters.get("gpu_layers"),
        "mtp_enabled": parameters.get("mtp_enabled", True),
    }
