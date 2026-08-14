from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ..config.schema import LongContextSentinelSettings
from ..types import Candidate, ProposalReason
from ..util import json_fingerprint

SENTINEL_EVIDENCE_PROTOCOL = "semantic-long-context-evidence-v1"


@dataclass(frozen=True)
class SentinelDecision:
    run: bool
    reasons: tuple[str, ...]
    branch_fingerprint: str


@dataclass(frozen=True)
class MemoryBoundaryAssessment:
    near_memory_boundary: bool
    memory_boundary_reason: str | None
    limiting_device: str | None
    minimum_vram_headroom_mib: float | None
    system_ram_headroom_mib: float | None
    memory_estimate_confidence: str


@dataclass(frozen=True)
class SentinelEvidenceCompatibility:
    compatible: bool
    contract_fingerprint: str
    evidence_kind: str | None
    reasons: tuple[str, ...]


def semantic_sentinel_contract(
    definition: dict[str, Any],
    *,
    benchmark_environment_fingerprint: str,
) -> dict[str, Any]:
    """Build the physical safety contract, excluding administrative metadata."""
    return {
        "protocol": SENTINEL_EVIDENCE_PROTOCOL,
        "prompt_tokens": int(definition.get("prompt_tokens") or 0),
        "generation_tokens": int(definition.get("generation_tokens") or 0),
        "content_profile": definition.get("content_profile"),
        "cached_prefix_tokens": int(definition.get("cached_prefix_tokens") or 0),
        "cache_reuse_expected": bool(definition.get("cache_reuse_expected")),
        "tokenizer_manifest_fingerprint": definition.get(
            "tokenizer_manifest_fingerprint"
        ),
        "chat_template": definition.get("chat_template"),
        "benchmark_client": definition.get("benchmark_client"),
        "immutable": definition.get("immutable"),
        "execution_protocol_version": definition.get("execution_protocol_version"),
        "benchmark_environment_fingerprint": benchmark_environment_fingerprint,
    }


def semantic_sentinel_compatibility(
    target_definition: dict[str, Any],
    evidence_definition: dict[str, Any],
    execution: dict[str, Any],
    *,
    target_environment_fingerprint: str,
    allow_objective_dominance: bool = True,
    max_age_hours: float | None = None,
    now: datetime | None = None,
) -> SentinelEvidenceCompatibility:
    """Assess whether one clean execution proves the sentinel safety contract.

    Phase, fidelity, workload name, weight, and qualification flags are excluded:
    they do not change physical work.  A regular objective execution may dominate
    the sentinel only when it has at least the requested prompt and generation
    lengths and otherwise matches the complete physical/environment contract.
    """
    target = semantic_sentinel_contract(
        target_definition,
        benchmark_environment_fingerprint=target_environment_fingerprint,
    )
    contract_fingerprint = json_fingerprint(target)
    reasons: list[str] = []
    if str(execution.get("status")) != "completed":
        reasons.append("execution is not completed")
    if not bool(execution.get("correctness_passed")):
        reasons.append("execution did not pass correctness")
    if str(execution.get("contamination_status") or "clean") != "clean":
        reasons.append("execution is contaminated")
    if execution.get("excluded_sample_reason"):
        reasons.append("execution is excluded")
    evidence_environment = str(
        execution.get("benchmark_environment_fingerprint") or ""
    )
    if evidence_environment != target_environment_fingerprint:
        reasons.append("benchmark environment fingerprint differs")

    evidence_prompt = int(evidence_definition.get("prompt_tokens") or 0)
    evidence_generation = int(evidence_definition.get("generation_tokens") or 0)
    target_prompt = int(target["prompt_tokens"])
    target_generation = int(target["generation_tokens"])
    evidence_type = str(evidence_definition.get("workload_type") or "standard")
    exact_sentinel = evidence_type == "long_context_sentinel"
    if exact_sentinel:
        if evidence_prompt != target_prompt:
            reasons.append("sentinel prompt length differs")
        if evidence_generation != target_generation:
            reasons.append("sentinel generation length differs")
    elif allow_objective_dominance:
        if evidence_prompt < target_prompt:
            reasons.append("objective prompt is shorter than sentinel contract")
        if evidence_generation < target_generation:
            reasons.append("objective generation is shorter than sentinel contract")
    else:
        reasons.append("ordinary objective evidence is not allowed by policy")

    comparable_fields = (
        "content_profile",
        "cached_prefix_tokens",
        "cache_reuse_expected",
        "tokenizer_manifest_fingerprint",
        "chat_template",
        "benchmark_client",
        "immutable",
        "execution_protocol_version",
    )
    evidence_contract = semantic_sentinel_contract(
        evidence_definition,
        benchmark_environment_fingerprint=evidence_environment,
    )
    for field in comparable_fields:
        if evidence_contract.get(field) != target.get(field):
            reasons.append(f"physical contract field {field} differs")

    if max_age_hours is not None and max_age_hours > 0:
        completed_at = _parse_timestamp(execution.get("completed_at"))
        if completed_at is None:
            reasons.append("execution completion time is unavailable")
        else:
            reference = now or datetime.now(timezone.utc)
            age_hours = (reference - completed_at).total_seconds() / 3600
            if age_hours < 0 or age_hours > max_age_hours:
                reasons.append("execution is outside the sentinel freshness window")

    return SentinelEvidenceCompatibility(
        compatible=not reasons,
        contract_fingerprint=contract_fingerprint,
        evidence_kind="sentinel" if exact_sentinel else "dominating-objective",
        reasons=tuple(reasons),
    )


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def material_branch_fingerprint(candidate: Candidate) -> str:
    parameters = candidate.canonical_parameters()
    material = {
        key: parameters.get(key)
        for key in (
            "gpu_subset",
            "visible_device_indices",
            "split_mode",
            "main_gpu",
            "flash_attention",
            "cache_type_k",
            "cache_type_v",
            "kv_offload",
            "op_offload",
            "spec_type",
            "mtp_n",
        )
        if key in parameters
    }
    return json_fingerprint(material)


def decide_long_context_sentinel(
    settings: LongContextSentinelSettings,
    candidate: Candidate,
    *,
    completed_trials: int,
    completed_branch_fingerprints: set[str],
    sentinel_already_completed: bool,
    is_new_incumbent: bool = False,
    is_incumbent_child: bool = False,
    near_memory_boundary: bool = False,
) -> SentinelDecision:
    branch = material_branch_fingerprint(candidate)
    if not settings.enabled or sentinel_already_completed:
        return SentinelDecision(False, (), branch)
    reasons: list[str] = []
    if settings.run_for_baseline and candidate.reason is ProposalReason.BASELINE:
        reasons.append("baseline")
    if (
        settings.run_for_first_candidate_in_branch
        and int(candidate.fidelity) >= settings.run_for_first_candidate_min_fidelity
        and branch not in completed_branch_fingerprints
    ):
        reasons.append("first-candidate-in-branch")
    cadence = settings.run_every_n_completed_trials
    if cadence > 0 and completed_trials > 0 and completed_trials % cadence == 0:
        reasons.append("completed-trial-cadence")
    if settings.run_for_new_incumbent and is_new_incumbent:
        reasons.append("new-incumbent")
    if settings.run_for_incumbent_child and is_incumbent_child:
        reasons.append("incumbent-child")
    if near_memory_boundary:
        reasons.append("memory-feasibility-boundary")
    if (
        candidate.parent_trial_id is not None
        and int(candidate.fidelity) >= settings.run_before_promotion_to_fidelity
    ):
        reasons.append("pre-promotion-gate")
    return SentinelDecision(bool(reasons), tuple(dict.fromkeys(reasons)), branch)


def assess_memory_boundary(
    telemetry_summary: dict[str, Any],
    *,
    vram_headroom_threshold_mib: float,
    maximum_host_ram_gib: float,
) -> MemoryBoundaryAssessment:
    gpu = telemetry_summary.get("gpu")
    headroom: dict[str, float] = {}
    if isinstance(gpu, dict):
        for card, values in gpu.items():
            if isinstance(values, dict) and isinstance(
                values.get("minimum_free_vram_mib"), (int, float)
            ):
                headroom[str(card)] = float(values["minimum_free_vram_mib"])
    limiting = min(headroom, key=lambda card: headroom[card]) if headroom else None
    minimum = headroom.get(limiting) if limiting is not None else None
    peak_host_gib = telemetry_summary.get("peak_host_ram_used_gib")
    system_headroom = (
        (maximum_host_ram_gib - float(peak_host_gib)) * 1024
        if isinstance(peak_host_gib, (int, float))
        else None
    )
    reasons: list[str] = []
    if minimum is not None and minimum <= vram_headroom_threshold_mib:
        reasons.append("measured VRAM headroom is below the sentinel threshold")
    if system_headroom is not None and system_headroom <= vram_headroom_threshold_mib:
        reasons.append("measured system RAM headroom is below the sentinel threshold")
    confidence = "measured" if minimum is not None or system_headroom is not None else "unavailable"
    return MemoryBoundaryAssessment(
        near_memory_boundary=bool(reasons),
        memory_boundary_reason="; ".join(reasons) if reasons else None,
        limiting_device=limiting,
        minimum_vram_headroom_mib=minimum,
        system_ram_headroom_mib=system_headroom,
        memory_estimate_confidence=confidence,
    )
