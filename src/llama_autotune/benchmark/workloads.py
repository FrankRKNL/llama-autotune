from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from ..runtime.endpoint import EndpointClient, calculate_near_full_token_plan
from ..types import Fidelity, TrialStatus, Workload
from .cache_evidence import CacheReuseStatus
from .protocol_cost import BenchmarkProtocolContract, ProtocolChargeScope, ProtocolTokenLeg

if TYPE_CHECKING:
    from ..config.schema import StudyConfig

CONTENT_PROFILES: dict[str, str] = {
    "english": (
        "The observatory stood above the quiet valley. Each evening the team compared "
        "new measurements with the previous season, documented anomalies, and discussed "
        "which explanation could be tested without disturbing the instruments. "
    ),
    "dutch": (
        "Aan de rand van de polder stond een klein onderzoeksstation. Iedere ochtend "
        "vergeleek het team de metingen, noteerde afwijkingen en besprak welke proef de "
        "verschillen kon verklaren zonder de bestaande gegevens te beïnvloeden. "
    ),
    "code-json": (
        "```python\n"
        "def rolling_average(values, window):\n"
        "    if window < 1:\n"
        "        raise ValueError('window must be positive')\n"
        "    return [sum(values[i-window:i]) / window for i in range(window, len(values)+1)]\n"
        "```\n"
        '{"service":"inference","healthy":true,"limits":{"parallel":1,"context":262144}}\n'
    ),
    "retrieval": (
        "Document A states that the experiment started after calibration. Document B "
        "records the ambient temperature and the identifiers of all devices. The answer "
        "must cite the relevant document and distinguish observations from inferences. "
    ),
    "long-document": (
        "Chapter: Measurement and uncertainty. A useful result records both the observed "
        "quantity and the conditions under which it was obtained. Repetition reveals "
        "variance; randomized order helps separate treatment effects from environmental drift. "
    ),
}

PHYSICAL_COST_PROTOCOL = "physical-protocol-token-cost-v2"


class UnknownCacheReserve(StrEnum):
    """Admission assumption when runtime cache behavior is not known yet."""

    FALLBACK = "fallback"
    REUSE = "reuse"


@dataclass(frozen=True)
class WorkloadCostBreakdown:
    protocol: str
    workload: str
    fidelity: int
    baseline_tokens: int
    planned_repetitions: int
    reused_repetitions: int
    occupied_unusable_repetitions: int
    suppressed_repetitions: int
    executions_to_run: int
    cache_status: str
    reused_cache_status: str
    main_warmup_cache_status: str
    reused_main_warmup_cache_status: str
    physical_assumption: str
    main_warmup_physical_assumption: str
    benchmark_protocol_contract: dict[str, Any]
    logical_tokens_full: int
    logical_tokens_to_run: int
    physical_tokens_full: int
    physical_tokens_reserved: int
    reuse_avoided_logical_tokens: int
    reuse_avoided_physical_tokens: int
    suppression_avoided_logical_tokens: int
    suppression_avoided_physical_tokens: int
    observed_physical_tokens: int | None
    component_tokens_to_run: dict[str, int]

    @property
    def normalized_logical_cost_full(self) -> float:
        return self.logical_tokens_full / self.baseline_tokens

    @property
    def normalized_logical_cost_to_run(self) -> float:
        return self.logical_tokens_to_run / self.baseline_tokens

    @property
    def normalized_physical_cost_full(self) -> float:
        return self.physical_tokens_full / self.baseline_tokens

    @property
    def normalized_physical_cost_reserved(self) -> float:
        return self.physical_tokens_reserved / self.baseline_tokens

    @property
    def normalized_physical_cost_observed(self) -> float | None:
        if self.observed_physical_tokens is None:
            return None
        return self.observed_physical_tokens / self.baseline_tokens

    @property
    def normalized_reuse_avoided_logical_cost(self) -> float:
        return self.reuse_avoided_logical_tokens / self.baseline_tokens

    @property
    def normalized_reuse_avoided_physical_cost(self) -> float:
        return self.reuse_avoided_physical_tokens / self.baseline_tokens

    @property
    def normalized_suppression_avoided_logical_cost(self) -> float:
        return self.suppression_avoided_logical_tokens / self.baseline_tokens

    @property
    def normalized_suppression_avoided_physical_cost(self) -> float:
        return self.suppression_avoided_physical_tokens / self.baseline_tokens

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            {
                "normalized_logical_cost_full": self.normalized_logical_cost_full,
                "normalized_logical_cost_to_run": self.normalized_logical_cost_to_run,
                "normalized_physical_cost_full": self.normalized_physical_cost_full,
                "normalized_physical_cost_reserved": self.normalized_physical_cost_reserved,
                "normalized_physical_cost_observed": self.normalized_physical_cost_observed,
                "normalized_reuse_avoided_logical_cost": (
                    self.normalized_reuse_avoided_logical_cost
                ),
                "normalized_reuse_avoided_physical_cost": (
                    self.normalized_reuse_avoided_physical_cost
                ),
                "normalized_suppression_avoided_logical_cost": (
                    self.normalized_suppression_avoided_logical_cost
                ),
                "normalized_suppression_avoided_physical_cost": (
                    self.normalized_suppression_avoided_physical_cost
                ),
            }
        )
        return result


@dataclass(frozen=True)
class FidelityCostBreakdown:
    protocol: str
    fidelity: int
    baseline_tokens: int
    workloads: tuple[WorkloadCostBreakdown, ...]
    trial_auxiliary_legs: tuple[ProtocolTokenLeg, ...] = ()
    charge_trial_auxiliary: bool = True

    @property
    def trial_auxiliary_tokens(self) -> int:
        return sum(leg.total_tokens for leg in self.trial_auxiliary_legs)

    @property
    def normalized_trial_auxiliary_cost(self) -> float:
        if not self.charge_trial_auxiliary:
            return 0.0
        return self.trial_auxiliary_tokens / self.baseline_tokens

    @property
    def normalized_logical_cost_full(self) -> float:
        return sum(item.normalized_logical_cost_full for item in self.workloads)

    @property
    def normalized_logical_cost_to_run(self) -> float:
        return sum(item.normalized_logical_cost_to_run for item in self.workloads)

    @property
    def normalized_physical_cost_full(self) -> float:
        return (
            sum(item.normalized_physical_cost_full for item in self.workloads)
            + self.normalized_trial_auxiliary_cost
        )

    @property
    def normalized_physical_cost_reserved(self) -> float:
        return (
            sum(item.normalized_physical_cost_reserved for item in self.workloads)
            + self.normalized_trial_auxiliary_cost
        )

    @property
    def normalized_reuse_avoided_logical_cost(self) -> float:
        return sum(item.normalized_reuse_avoided_logical_cost for item in self.workloads)

    @property
    def normalized_reuse_avoided_physical_cost(self) -> float:
        return sum(item.normalized_reuse_avoided_physical_cost for item in self.workloads)

    @property
    def normalized_suppression_avoided_logical_cost(self) -> float:
        return sum(item.normalized_suppression_avoided_logical_cost for item in self.workloads)

    @property
    def normalized_suppression_avoided_physical_cost(self) -> float:
        return sum(item.normalized_suppression_avoided_physical_cost for item in self.workloads)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "fidelity": self.fidelity,
            "baseline_tokens": self.baseline_tokens,
            "normalized_logical_cost_full": self.normalized_logical_cost_full,
            "normalized_logical_cost_to_run": self.normalized_logical_cost_to_run,
            "normalized_physical_cost_full": self.normalized_physical_cost_full,
            "normalized_physical_cost_reserved": self.normalized_physical_cost_reserved,
            "normalized_reuse_avoided_logical_cost": (self.normalized_reuse_avoided_logical_cost),
            "normalized_reuse_avoided_physical_cost": (self.normalized_reuse_avoided_physical_cost),
            "normalized_suppression_avoided_logical_cost": (
                self.normalized_suppression_avoided_logical_cost
            ),
            "normalized_suppression_avoided_physical_cost": (
                self.normalized_suppression_avoided_physical_cost
            ),
            "normalized_trial_auxiliary_cost": self.normalized_trial_auxiliary_cost,
            "trial_auxiliary_tokens": self.trial_auxiliary_tokens,
            "charge_trial_auxiliary": self.charge_trial_auxiliary,
            "trial_auxiliary_legs": [leg.to_dict() for leg in self.trial_auxiliary_legs],
            "workloads": [item.to_dict() for item in self.workloads],
        }


def workloads_for_fidelity(
    workloads: tuple[Workload, ...], fidelity: Fidelity
) -> tuple[Workload, ...]:
    return tuple(workload for workload in workloads if workload.min_fidelity <= fidelity)


def logical_cost_baseline_tokens(config: StudyConfig) -> int:
    """Return the immutable F0 logical-token denominator used by normalized cost.

    Exposed for append-only historical/forensic accounting so observed physical
    request totals remain expressed in the same units as the study budget.
    """

    baseline = _logical_stage_tokens(config, Fidelity.SMOKE)
    if baseline <= 0:
        raise ValueError("fidelity 0 has no measurable token cost")
    return baseline


def normalized_fidelity_logical_cost(config: StudyConfig, fidelity: Fidelity) -> float:
    """Estimate useful evidence volume relative to the configured F0 volume.

    This is intentionally not physical compute accounting. Cached-prefix
    prefill/fallback legs and auxiliary requests are represented by the physical
    cost API below.
    """

    baseline = logical_cost_baseline_tokens(config)
    return _logical_stage_tokens(config, fidelity) / baseline


def normalized_fidelity_cost(config: StudyConfig, fidelity: Fidelity) -> float:
    """Compatibility alias for the historical logical/evidence cost."""

    return normalized_fidelity_logical_cost(config, fidelity)


def normalized_workload_cost(
    config: StudyConfig,
    fidelity: Fidelity,
    workload: Workload,
) -> float:
    baseline_tokens = _logical_stage_tokens(config, Fidelity.SMOKE)
    if baseline_tokens <= 0:
        raise ValueError("fidelity 0 has no measurable token cost")
    tokens = _logical_tokens_per_repetition(config, workload) * (
        config.benchmark.repetitions_for(fidelity)
    )
    return tokens / baseline_tokens


def workload_cost_breakdown(
    config: StudyConfig,
    fidelity: Fidelity,
    workload: Workload,
    *,
    protocol_contract: BenchmarkProtocolContract,
    reused_repetitions: int = 0,
    occupied_unusable_repetitions: int = 0,
    suppressed_repetitions: int = 0,
    cache_status: CacheReuseStatus | str | None = None,
    reused_cache_status: CacheReuseStatus | str | None = None,
    main_warmup_cache_status: CacheReuseStatus | str | None = None,
    reused_main_warmup_cache_status: CacheReuseStatus | str | None = None,
    unknown_cache_reserve: UnknownCacheReserve | str = UnknownCacheReserve.FALLBACK,
    observed_prompt_tokens: int | None = None,
    observed_generation_tokens: int | None = None,
    observed_auxiliary_tokens: int = 0,
) -> WorkloadCostBreakdown:
    """Build separate logical, admission, avoided, and observed token ledgers.

    ``protocol_contract`` is mandatory so physical admission cannot silently
    omit llama-benchy's calibration, coherence, latency, discarded main warmup,
    or an explicitly scheduled once-per-workload probe. Cached main requests
    always include prefix prefill; unknown follow-up behavior reserves fallback
    full reprocessing by default. Logical/evidence accounting is unchanged.
    """

    repetitions = config.benchmark.repetitions_for(fidelity)
    if not 0 <= reused_repetitions <= repetitions:
        raise ValueError("reused_repetitions must be within the configured repetition target")
    if not 0 <= occupied_unusable_repetitions <= repetitions:
        raise ValueError(
            "occupied_unusable_repetitions must be within the configured repetition target"
        )
    if not 0 <= suppressed_repetitions <= repetitions:
        raise ValueError(
            "suppressed_repetitions must be within the configured repetition target"
        )
    if (
        reused_repetitions
        + occupied_unusable_repetitions
        + suppressed_repetitions
        > repetitions
    ):
        raise ValueError(
            "reused, occupied-unusable, and suppressed repetitions cannot exceed "
            "the repetition target"
        )
    if not isinstance(protocol_contract, BenchmarkProtocolContract):
        raise TypeError("protocol_contract must be a BenchmarkProtocolContract")
    if observed_auxiliary_tokens < 0:
        raise ValueError("observed auxiliary token counts cannot be negative")
    reserve = UnknownCacheReserve(str(unknown_cache_reserve))
    status = _coerce_cache_status(workload, cache_status)
    reuse_status = _coerce_cache_status(
        workload,
        reused_cache_status if reused_cache_status is not None else cache_status,
    )
    warmup_status = _coerce_cache_status(workload, main_warmup_cache_status)
    reused_warmup_status = _coerce_cache_status(
        workload,
        (
            reused_main_warmup_cache_status
            if reused_main_warmup_cache_status is not None
            else main_warmup_cache_status
        ),
    )
    if (
        workload.cache_reuse_expected
        and reused_repetitions
        and reuse_status not in {CacheReuseStatus.CONFIRMED, CacheReuseStatus.INFERRED}
    ):
        raise ValueError(
            "cache-specific reuse requires confirmed or strongly inferred cache evidence"
        )
    # Durable repetition identities can be occupied by historical evidence that
    # is no longer semantically usable (for example, a cache-followup row later
    # proven to have fallen back to full reprocessing). The execution scheduler
    # will not silently overwrite such a repetition, and physical admission must
    # mirror that reality: it is neither reusable evidence nor new compute.
    executions_to_run = (
        repetitions
        - reused_repetitions
        - occupied_unusable_repetitions
        - suppressed_repetitions
    )
    baseline_tokens = _logical_stage_tokens(config, Fidelity.SMOKE)
    if baseline_tokens <= 0:
        raise ValueError("fidelity 0 has no measurable token cost")

    logical_per_execution = _logical_tokens_per_repetition(config, workload)
    physical_workload = (
        replace(workload, prompt_tokens=protocol_contract.workload_prompt_tokens)
        if protocol_contract.workload_prompt_tokens is not None
        and not workload.cache_reuse_expected
        else workload
    )
    if (
        workload.cache_reuse_expected
        and not protocol_contract.cache_prefill_probe_tokens
    ):
        raise ValueError(
            "cached workload physical admission requires the exact context-load probe count"
        )
    measured_components, physical_assumption = _physical_main_components(
        config,
        physical_workload,
        status=status,
        unknown_cache_reserve=reserve,
        cache_prefill_probe_tokens=protocol_contract.cache_prefill_probe_tokens or 0,
    )
    warmup_components, warmup_assumption = _physical_main_components(
        config,
        physical_workload,
        status=warmup_status,
        unknown_cache_reserve=reserve,
        cache_prefill_probe_tokens=protocol_contract.cache_prefill_probe_tokens or 0,
    )
    component_per_execution = {
        f"measured.{name}": tokens for name, tokens in measured_components.items()
    }
    for name, tokens in warmup_components.items():
        component_per_execution[f"main_warmup.{name}"] = tokens * protocol_contract.main_warmup_runs
    for name, tokens in protocol_contract.components(ProtocolChargeScope.PER_INVOCATION).items():
        component_per_execution[f"protocol.{name}"] = tokens
    per_workload_components = {
        f"protocol.{name}": tokens
        for name, tokens in protocol_contract.components(ProtocolChargeScope.PER_WORKLOAD).items()
    }
    physical_per_execution = sum(component_per_execution.values())

    reused_measured_components, _ = _physical_main_components(
        config,
        physical_workload,
        status=reuse_status,
        unknown_cache_reserve=reserve,
        cache_prefill_probe_tokens=protocol_contract.cache_prefill_probe_tokens or 0,
    )
    reused_warmup_components, _ = _physical_main_components(
        config,
        physical_workload,
        status=reused_warmup_status,
        unknown_cache_reserve=reserve,
        cache_prefill_probe_tokens=protocol_contract.cache_prefill_probe_tokens or 0,
    )
    reused_physical_per_execution = (
        sum(reused_measured_components.values())
        + sum(reused_warmup_components.values()) * protocol_contract.main_warmup_runs
        + protocol_contract.per_invocation_tokens
    )
    observed_physical_tokens: int | None = None
    if observed_prompt_tokens is not None or observed_generation_tokens is not None:
        if observed_prompt_tokens is None or observed_generation_tokens is None:
            raise ValueError(
                "observed prompt and generation token totals must be supplied together"
            )
        if min(observed_prompt_tokens, observed_generation_tokens) < 0:
            raise ValueError("observed token totals cannot be negative")
        observed_physical_tokens = (
            observed_prompt_tokens + observed_generation_tokens + observed_auxiliary_tokens
        )
        if executions_to_run == 0 and observed_physical_tokens:
            raise ValueError("reused evidence cannot also be charged as newly observed compute")
    elif observed_auxiliary_tokens:
        raise ValueError("observed auxiliary tokens require observed prompt/generation totals")

    components_to_run: dict[str, int] = {
        name: tokens * executions_to_run for name, tokens in component_per_execution.items()
    }
    # Once-per-workload probes only execute when at least one fresh benchmark
    # invocation is needed. A fully reused workload must be genuinely compute-free.
    # Conversely, skipping the entire workload avoids that probe cost as well.
    per_workload_tokens = sum(per_workload_components.values())
    per_workload_tokens_to_run = per_workload_tokens if executions_to_run > 0 else 0
    if executions_to_run > 0:
        components_to_run.update(per_workload_components)
    reuse_avoided_per_workload_tokens = (
        per_workload_tokens
        if executions_to_run == 0 and reused_repetitions > 0 and suppressed_repetitions == 0
        else 0
    )
    suppression_avoided_per_workload_tokens = (
        per_workload_tokens
        if executions_to_run == 0 and suppressed_repetitions > 0
        else 0
    )
    return WorkloadCostBreakdown(
        protocol=PHYSICAL_COST_PROTOCOL,
        workload=workload.name,
        fidelity=int(fidelity),
        baseline_tokens=baseline_tokens,
        planned_repetitions=repetitions,
        reused_repetitions=reused_repetitions,
        occupied_unusable_repetitions=occupied_unusable_repetitions,
        suppressed_repetitions=suppressed_repetitions,
        executions_to_run=executions_to_run,
        cache_status=status.value,
        reused_cache_status=reuse_status.value,
        main_warmup_cache_status=warmup_status.value,
        reused_main_warmup_cache_status=reused_warmup_status.value,
        physical_assumption=physical_assumption,
        main_warmup_physical_assumption=warmup_assumption,
        benchmark_protocol_contract=protocol_contract.to_dict(),
        logical_tokens_full=logical_per_execution * repetitions,
        logical_tokens_to_run=logical_per_execution * executions_to_run,
        physical_tokens_full=physical_per_execution * repetitions + per_workload_tokens,
        physical_tokens_reserved=(
            physical_per_execution * executions_to_run + per_workload_tokens_to_run
        ),
        reuse_avoided_logical_tokens=logical_per_execution * reused_repetitions,
        reuse_avoided_physical_tokens=(
            reused_physical_per_execution * reused_repetitions
            + reuse_avoided_per_workload_tokens
        ),
        suppression_avoided_logical_tokens=(
            logical_per_execution * suppressed_repetitions
        ),
        suppression_avoided_physical_tokens=(
            physical_per_execution * suppressed_repetitions
            + suppression_avoided_per_workload_tokens
        ),
        observed_physical_tokens=observed_physical_tokens,
        component_tokens_to_run=components_to_run,
    )


def fidelity_cost_breakdown(
    config: StudyConfig,
    fidelity: Fidelity,
    *,
    protocol_contracts: Mapping[str, BenchmarkProtocolContract],
    reused_repetitions: Mapping[str, int] | None = None,
    occupied_unusable_repetitions: Mapping[str, int] | None = None,
    suppressed_repetitions: Mapping[str, int] | None = None,
    cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    reused_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    main_warmup_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    reused_main_warmup_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    unknown_cache_reserve: UnknownCacheReserve | str = UnknownCacheReserve.FALLBACK,
    trial_auxiliary_legs: tuple[ProtocolTokenLeg, ...] = (),
    charge_trial_auxiliary: bool = True,
) -> FidelityCostBreakdown:
    """Return a reuse-aware physical admission plan for one fidelity target."""

    reused = reused_repetitions or {}
    occupied_unusable = occupied_unusable_repetitions or {}
    suppressed = suppressed_repetitions or {}
    statuses = cache_statuses or {}
    reuse_statuses = reused_cache_statuses or {}
    warmup_statuses = main_warmup_cache_statuses or {}
    reused_warmup_statuses = reused_main_warmup_cache_statuses or {}
    selected_workloads = workloads_for_fidelity(config.workloads, fidelity)
    missing_contracts = [
        workload.name for workload in selected_workloads if workload.name not in protocol_contracts
    ]
    if missing_contracts:
        raise ValueError(
            "physical admission requires a protocol contract for every workload: "
            + ", ".join(missing_contracts)
        )
    rows = tuple(
        workload_cost_breakdown(
            config,
            fidelity,
            workload,
            protocol_contract=protocol_contracts[workload.name],
            reused_repetitions=int(reused.get(workload.name, 0)),
            occupied_unusable_repetitions=int(
                occupied_unusable.get(workload.name, 0)
            ),
            suppressed_repetitions=int(suppressed.get(workload.name, 0)),
            cache_status=statuses.get(workload.name),
            reused_cache_status=reuse_statuses.get(workload.name),
            main_warmup_cache_status=warmup_statuses.get(workload.name),
            reused_main_warmup_cache_status=reused_warmup_statuses.get(workload.name),
            unknown_cache_reserve=unknown_cache_reserve,
        )
        for workload in selected_workloads
    )
    return FidelityCostBreakdown(
        protocol=PHYSICAL_COST_PROTOCOL,
        fidelity=int(fidelity),
        baseline_tokens=_logical_stage_tokens(config, Fidelity.SMOKE),
        workloads=rows,
        trial_auxiliary_legs=tuple(trial_auxiliary_legs),
        charge_trial_auxiliary=bool(charge_trial_auxiliary),
    )


def normalized_workload_physical_cost(
    config: StudyConfig,
    fidelity: Fidelity,
    workload: Workload,
    *,
    protocol_contract: BenchmarkProtocolContract,
    reused_repetitions: int = 0,
    occupied_unusable_repetitions: int = 0,
    suppressed_repetitions: int = 0,
    cache_status: CacheReuseStatus | str | None = None,
    reused_cache_status: CacheReuseStatus | str | None = None,
    main_warmup_cache_status: CacheReuseStatus | str | None = None,
    reused_main_warmup_cache_status: CacheReuseStatus | str | None = None,
    unknown_cache_reserve: UnknownCacheReserve | str = UnknownCacheReserve.FALLBACK,
) -> float:
    """Physical token reserve for the fresh repetitions of one workload."""

    return workload_cost_breakdown(
        config,
        fidelity,
        workload,
        protocol_contract=protocol_contract,
        reused_repetitions=reused_repetitions,
        occupied_unusable_repetitions=occupied_unusable_repetitions,
        suppressed_repetitions=suppressed_repetitions,
        cache_status=cache_status,
        reused_cache_status=reused_cache_status,
        main_warmup_cache_status=main_warmup_cache_status,
        reused_main_warmup_cache_status=reused_main_warmup_cache_status,
        unknown_cache_reserve=unknown_cache_reserve,
    ).normalized_physical_cost_reserved


def normalized_fidelity_physical_cost(
    config: StudyConfig,
    fidelity: Fidelity,
    *,
    protocol_contracts: Mapping[str, BenchmarkProtocolContract],
    reused_repetitions: Mapping[str, int] | None = None,
    occupied_unusable_repetitions: Mapping[str, int] | None = None,
    suppressed_repetitions: Mapping[str, int] | None = None,
    cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    reused_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    main_warmup_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    reused_main_warmup_cache_statuses: Mapping[str, CacheReuseStatus | str] | None = None,
    unknown_cache_reserve: UnknownCacheReserve | str = UnknownCacheReserve.FALLBACK,
    trial_auxiliary_legs: tuple[ProtocolTokenLeg, ...] = (),
    charge_trial_auxiliary: bool = True,
) -> float:
    """Physical admission reserve for a reuse-aware fidelity plan."""

    return fidelity_cost_breakdown(
        config,
        fidelity,
        protocol_contracts=protocol_contracts,
        reused_repetitions=reused_repetitions,
        occupied_unusable_repetitions=occupied_unusable_repetitions,
        suppressed_repetitions=suppressed_repetitions,
        cache_statuses=cache_statuses,
        reused_cache_statuses=reused_cache_statuses,
        main_warmup_cache_statuses=main_warmup_cache_statuses,
        reused_main_warmup_cache_statuses=reused_main_warmup_cache_statuses,
        unknown_cache_reserve=unknown_cache_reserve,
        trial_auxiliary_legs=trial_auxiliary_legs,
        charge_trial_auxiliary=charge_trial_auxiliary,
    ).normalized_physical_cost_reserved


def _logical_stage_tokens(config: StudyConfig, fidelity: Fidelity) -> int:
    repetitions = config.benchmark.repetitions_for(fidelity)
    return sum(
        _logical_tokens_per_repetition(config, workload) * repetitions
        for workload in workloads_for_fidelity(config.workloads, fidelity)
    )


def _logical_tokens_per_repetition(config: StudyConfig, workload: Workload) -> int:
    prompt = planned_workload_prompt_tokens(config, workload)
    if workload.cache_reuse_expected:
        prompt = workload.effective_new_prompt_tokens
    return prompt + workload.generation_tokens


def planned_workload_prompt_tokens(
    config: StudyConfig,
    workload: Workload,
    *,
    template_overhead: int = 0,
) -> int:
    """Resolve a workload's request prompt using the runtime token contract."""
    if workload.prompt_tokens:
        return workload.prompt_tokens
    return calculate_near_full_token_plan(
        context_size=config.immutable.ctx_size,
        generation_tokens=workload.generation_tokens,
        template_overhead=template_overhead,
        special_tokens=config.near_full_context.required_special_tokens,
        safety_margin=config.near_full_context.safety_margin_tokens,
        target_utilization=(
            workload.target_utilization
            if workload.target_utilization is not None
            else config.near_full_context.target_utilization
        ),
    ).target_prompt_tokens


def _resolved_prompt_tokens(config: StudyConfig, workload: Workload) -> int:
    """Compatibility alias for pre-post42 internal callers."""
    return planned_workload_prompt_tokens(config, workload)


def _coerce_cache_status(
    workload: Workload,
    cache_status: CacheReuseStatus | str | None,
) -> CacheReuseStatus:
    if not workload.cache_reuse_expected:
        return CacheReuseStatus.NOT_APPLICABLE
    if cache_status is None:
        return CacheReuseStatus.UNCONFIRMED
    return CacheReuseStatus(str(cache_status))


def _physical_main_components(
    config: StudyConfig,
    workload: Workload,
    *,
    status: CacheReuseStatus,
    unknown_cache_reserve: UnknownCacheReserve,
    cache_prefill_probe_tokens: int,
) -> tuple[dict[str, int], str]:
    prompt_tokens = planned_workload_prompt_tokens(config, workload)
    generation_tokens = workload.generation_tokens
    if not workload.cache_reuse_expected:
        return (
            {
                "workload_prompt": prompt_tokens,
                "workload_generation": generation_tokens,
            },
            "not_applicable",
        )

    prefix_tokens = workload.cached_prefix_tokens
    new_prompt_tokens = workload.effective_new_prompt_tokens
    fallback = status == CacheReuseStatus.FALLBACK or (
        status in {CacheReuseStatus.UNCONFIRMED, CacheReuseStatus.PROTOCOL_FAILURE}
        and unknown_cache_reserve == UnknownCacheReserve.FALLBACK
    )
    if status == CacheReuseStatus.CONFIRMED:
        assumption = "confirmed_reuse"
    elif status == CacheReuseStatus.INFERRED:
        assumption = "strongly_inferred_reuse"
    elif status == CacheReuseStatus.FALLBACK:
        assumption = "observed_fallback"
    elif fallback:
        assumption = "fallback_reserve_unconfirmed"
    else:
        assumption = "reuse_reserve_unconfirmed"
    return (
        {
            "cache_prefix_prefill_prompt": prefix_tokens,
            "cache_prefix_prefill_probe": cache_prefill_probe_tokens,
            "cache_prefix_prefill_generation": generation_tokens,
            "cache_followup_new_prompt": new_prompt_tokens,
            "cache_followup_reprocessed_prefix": prefix_tokens if fallback else 0,
            "cache_followup_generation": generation_tokens,
        },
        assumption,
    )


def normalized_cost_consumed(
    config: StudyConfig,
    trials: list[dict[str, Any]],
) -> float:
    non_consuming = {
        TrialStatus.PROPOSED.value,
        TrialStatus.STATICALLY_INVALID.value,
        TrialStatus.UNSUPPORTED.value,
        TrialStatus.INFEASIBLE.value,
        TrialStatus.POLICY_INELIGIBLE.value,
    }

    def consumed(row: dict[str, Any]) -> float:
        status = str(row["status"])
        resource = row.get("resource", {})
        actual = resource.get("normalized_cost_actual") if isinstance(resource, dict) else None
        # post38: SUPERSEDED normally means a never-executed stale proposal, but
        # prerequisite recovery can supersede a late scoring failure *after* valid
        # benchmark executions were committed.  Such compute still counts against
        # hard normalized-cost budgets.
        if status == TrialStatus.SUPERSEDED.value:
            return float(actual) if isinstance(actual, (int, float)) else 0.0
        if status in non_consuming:
            return 0.0
        if isinstance(actual, (int, float)):
            return float(actual)
        # post40: an admitted RUNNING trial may already have an exact reuse-aware
        # incremental reservation even though final actual cost is not known yet.
        # Use that durable reservation for live reporting/budget snapshots instead
        # of pessimistically charging the full fidelity cost.  PROPOSED rows remain
        # non-consuming until they actually start.
        reserved = resource.get("normalized_cost_reserved") if isinstance(resource, dict) else None
        if status == TrialStatus.RUNNING.value and isinstance(reserved, (int, float)):
            return float(reserved)
        return normalized_fidelity_cost(config, Fidelity(int(row["fidelity"])))

    return sum(consumed(row) for row in trials)


def build_token_sized_text(
    endpoint: EndpointClient,
    profile: str,
    target_tokens: int,
    *,
    tolerance: int = 2,
) -> tuple[str, int]:
    """Build natural text close to a target using the server tokenizer.

    It uses exponential bracketing followed by binary search; no guessed
    characters-per-token ratio becomes benchmark evidence.
    """
    if target_tokens < 1:
        raise ValueError("target_tokens must be positive")
    block = CONTENT_PROFILES.get(profile)
    if block is None:
        raise KeyError(f"unknown content profile {profile!r}")
    block_tokens = len(endpoint.tokenize(block))
    if block_tokens < 1:
        raise ValueError("content block tokenizes to zero tokens")
    low = max(1, target_tokens // block_tokens)
    high = max(2, low * 2)
    cache: dict[int, tuple[str, int]] = {}

    def measure(repetitions: int) -> tuple[str, int]:
        if repetitions not in cache:
            text = (block + "\n") * repetitions
            cache[repetitions] = (text, len(endpoint.tokenize(text)))
        return cache[repetitions]

    while measure(high)[1] < target_tokens:
        low, high = high, high * 2
    best = measure(low)
    under: tuple[int, str, int] | None = None
    over: tuple[int, str, int] | None = None
    while low <= high:
        middle = (low + high) // 2
        current = measure(middle)
        if current[1] <= target_tokens and (under is None or current[1] > under[2]):
            under = (middle, current[0], current[1])
        if current[1] >= target_tokens and (over is None or current[1] < over[2]):
            over = (middle, current[0], current[1])
        if abs(current[1] - target_tokens) < abs(best[1] - target_tokens):
            best = current
        if abs(current[1] - target_tokens) <= tolerance:
            return current
        if current[1] < target_tokens:
            low = middle + 1
        else:
            high = middle - 1
    # Repetition count is coarse when a source block contains many tokens.
    # Refine within the final block using the server tokenizer itself.
    if under and over and under[0] < over[0]:
        suffix = over[1][len(under[1]) :]
        char_low, char_high = 0, len(suffix)
        while char_low <= char_high:
            middle = (char_low + char_high) // 2
            text = under[1] + suffix[:middle]
            current = (text, len(endpoint.tokenize(text)))
            if abs(current[1] - target_tokens) < abs(best[1] - target_tokens):
                best = current
            if abs(current[1] - target_tokens) <= tolerance:
                return current
            if current[1] < target_tokens:
                char_low = middle + 1
            else:
                char_high = middle - 1
    return best
