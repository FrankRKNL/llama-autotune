from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any


class Fidelity(IntEnum):
    SMOKE = 0
    CORE = 1
    EXTENDED = 2
    FINALIST = 3
    NEAR_FULL = 4
    CONFIRMATION = 5


class TrialStatus(StrEnum):
    PROPOSED = "proposed"
    RUNNING = "running"
    COMPLETED = "completed"
    PROMOTED = "promoted"
    PRUNED = "pruned"
    STATICALLY_INVALID = "statically_invalid"
    UNSUPPORTED = "unsupported"
    INFEASIBLE = "infeasible"
    POLICY_INELIGIBLE = "policy_ineligible"
    STARTUP_TIMEOUT = "startup_timeout"
    STARTUP_CRASH = "startup_crash"
    MODEL_LOAD_FAILURE = "model_load_failure"
    OOM = "oom"
    REQUEST_TIMEOUT = "request_timeout"
    HTTP_FAILURE = "http_failure"
    BENCHMARK_TOOL_FAILURE = "benchmark_tool_failure"
    CORRECTNESS_FAILURE = "correctness_failure"
    THERMAL_VIOLATION = "thermal_violation"
    RESOURCE_VIOLATION = "resource_violation"
    DRIVER_FAILURE = "driver_failure"
    CLEANUP_FAILURE = "cleanup_failure"
    INTERNAL_ERROR = "internal_error"
    EXTERNALLY_INTERRUPTED = "externally_interrupted"
    SUPERSEDED = "superseded"

    @property
    def terminal(self) -> bool:
        return self not in {self.PROPOSED, self.RUNNING}


class ProposalReason(StrEnum):
    BASELINE = "baseline"
    CONSERVATIVE_BASELINE = "conservative_baseline"
    DEFAULTS_CONTROL = "defaults_control"
    DIAGNOSTIC_CONTROL = "diagnostic_control"
    BRANCH_SEED = "branch_seed"
    RANDOM_EXPLORATION = "random_exploration"
    ORDERED_NEIGHBOR = "ordered_neighbor"
    OUTWARD_PROBE = "outward_probe"
    LOCAL_NEIGHBOR = "local_neighbor"
    INTERACTION_TEST = "interaction_test"
    FINALIST_CONFIRMATION = "finalist_confirmation"
    DRIFT_ANCHOR = "drift_anchor"
    REGRESSION_VERIFICATION = "regression_verification"
    HISTORICAL_PRIOR = "historical_prior"
    PROMOTION = "promotion_from_lower_fidelity"
    PARETO_DIVERSIFICATION = "pareto_diversification"
    PARETO_CONTINUATION = "pareto_continuation"
    FAILURE_BOUNDARY = "failure_boundary_refinement"
    OOM_RETRY = "oom_confirmation_retry"
    LONG_CONTEXT_SENTINEL = "long_context_sentinel"
    TENSOR_SPLIT_REFINEMENT = "tensor_split_refinement"
    ADAPTIVE_REFINEMENT = "adaptive_refinement"
    ADAPTIVE_INTERACTION = "adaptive_interaction"


class QualificationState(StrEnum):
    EXPERIMENTAL = "experimental"
    SHORT_CONTEXT = "short-context-qualified"
    LONG_CONTEXT = "long-context-qualified"
    NEAR_FULL = "near-full-qualified"
    CONFIRMATION = "confirmation-qualified"
    STRESS = "stress-qualified"
    PRODUCTION = "production-qualified"


@dataclass(frozen=True)
class CommandResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    started_at: str
    ended_at: str
    duration_seconds: float
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Workload:
    name: str
    prompt_tokens: int
    generation_tokens: int
    weight: float
    min_fidelity: Fidelity
    content_profile: str
    qualification_gate: bool = False
    target_utilization: float | None = None
    prefix_cached: bool = False
    workload_type: str = "standard"
    cached_prefix_tokens: int = 0
    new_prompt_tokens: int | None = None
    cache_reuse_expected: bool = False
    # Required objective workloads fail comparison closed when either the
    # candidate, baseline, or any required metric is absent.  Optional workloads
    # may be omitted without silently changing the required objective contract.
    required: bool = True

    @property
    def effective_new_prompt_tokens(self) -> int:
        return self.new_prompt_tokens if self.new_prompt_tokens is not None else self.prompt_tokens

    @property
    def is_near_full(self) -> bool:
        return self.qualification_gate or self.workload_type == "near_full"


@dataclass(frozen=True)
class Candidate:
    parameters: dict[str, Any]
    reason: ProposalReason
    parent_trial_id: int | None = None
    fidelity: Fidelity = Fidelity.SMOKE
    diagnostic_only: bool = False

    def canonical_parameters(self) -> dict[str, Any]:
        result = {key: self.parameters[key] for key in sorted(self.parameters)}
        split = result.get("tensor_split")
        if isinstance(split, (list, tuple)) and split:
            values = tuple(float(item) for item in split)
            total = sum(values)
            if total > 0:
                normalized = tuple(round(item / total, 8) for item in values)
                correction = round(1.0 - sum(normalized), 8)
                if correction:
                    normalized = (
                        *normalized[:-1],
                        round(normalized[-1] + correction, 8),
                    )
                result["tensor_split"] = normalized
        return result


@dataclass
class WorkloadMetrics:
    workload: str
    prompt_tokens_requested: int
    prompt_tokens_actual: int | None = None
    generated_tokens: int | None = None
    prompt_tps: float | None = None
    generation_tps: float | None = None
    ttfr_ms: float | None = None
    estimated_prompt_processing_ms: float | None = None
    e2e_ttft_ms: float | None = None
    # Legacy semantic aliases retained only for lossless migration/readback.
    # New parser output never writes TTFR into ``ttft_ms``.
    ttft_ms: float | None = None
    prompt_processing_ms: float | None = None
    generation_duration_ms: float | None = None
    total_request_latency_ms: float | None = None
    inter_token_latency_mean_ms: float | None = None
    inter_token_latency_p50_ms: float | None = None
    inter_token_latency_p95_ms: float | None = None
    total_tokens_per_second: float | None = None
    # Legacy fields are retained for lossless schema migration. New evidence
    # must use the semantically explicit fields above.
    e2e_ms: float | None = None
    inter_token_ms: float | None = None
    mtp_proposed: int | None = None
    mtp_accepted: int | None = None
    correctness_passed: bool = False
    correctness_failure_reason: str | None = None
    metric_schema_version: int = 3
    parser_version: str = "0.2.2.post13"
    source_metric_name: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def mtp_acceptance(self) -> float | None:
        if not self.mtp_proposed:
            return None
        return self.mtp_accepted / self.mtp_proposed if self.mtp_accepted is not None else None


@dataclass
class WorkloadExecution:
    workload: str
    repetition_index: int
    fidelity_requested: Fidelity
    prompt_tokens_requested: int
    generation_tokens_requested: int
    metrics: WorkloadMetrics
    randomization_block: int = 0
    prompt_tokens_actual: int | None = None
    generation_tokens_actual: int | None = None
    status: str = "completed"
    raw_artifact_path: str | None = None
    contamination_status: str = "clean"
    phase_id: str | None = None
    qualification_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialOutcome:
    status: TrialStatus
    trial_id: int | None = None
    metrics: list[WorkloadMetrics] = field(default_factory=list)
    score: float | None = None
    qualified: bool = False
    error_class: str | None = None
    error_message: str | None = None
    artifacts: dict[str, Path] = field(default_factory=dict)
    resource_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeCapabilities:
    version_text: str
    help_text: str
    device_text: str
    flags: frozenset[str]
    aliases: dict[str, str]
    enum_values: dict[str, tuple[str, ...]]
    defaults: dict[str, Any] = field(default_factory=dict)
    option_help: dict[str, str] = field(default_factory=dict)
    binary_sha256: str | None = None
    image_id: str | None = None
    image_digests: tuple[str, ...] = ()

    def supports(self, *names: str) -> bool:
        return any(name in self.flags for name in names)
