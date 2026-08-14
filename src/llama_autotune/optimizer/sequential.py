from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Mapping, Sequence

from ..analysis.scoring import score_confidence, score_metrics
from ..optimizer.promotion import ConfidenceScore, should_prune
from ..types import Workload, WorkloadMetrics


@dataclass(frozen=True)
class SequentialPruneDecision:
    prune: bool
    mode: str | None = None
    reason: str | None = None
    candidate_confidence: ConfidenceScore | None = None
    incumbent_confidence: ConfidenceScore | None = None
    objective_lane: str | None = None
    candidate_objective: float | None = None
    reference_objective: float | None = None


@dataclass(frozen=True)
class DeferredGateDecision:
    run: bool
    reason: str
    margin_fraction: float


def evaluate_deferred_gate_admission(
    *,
    candidate_metrics: Sequence[WorkloadMetrics],
    incumbent_metrics: Sequence[WorkloadMetrics],
    workloads: Sequence[Workload],
    practical_fraction: float,
    latency_metric: str,
) -> DeferredGateDecision:
    """Decide whether an expensive deferred safety gate is informative enough to run.

    This is deliberately weaker than trial pruning: a dominated candidate remains valid
    F0/F1 evidence, but a branch-only long-context sentinel can be skipped when the
    candidate is materially worse on generation, prompt processing *and* latency for
    every scored workload. Any missing metric or objective trade-off admits the gate.
    """
    scored = tuple(workload for workload in workloads if workload.weight > 0)
    margin = max(0.05, practical_fraction * 2.0)
    if not scored:
        return DeferredGateDecision(True, "no scored workloads", margin)
    candidate = {metric.workload: metric for metric in candidate_metrics}
    incumbent = {metric.workload: metric for metric in incumbent_metrics}
    names = {workload.name for workload in scored}
    if not names.issubset(candidate) or not names.issubset(incumbent):
        return DeferredGateDecision(True, "incomplete comparable evidence", margin)

    for workload in scored:
        left = candidate[workload.name]
        right = incumbent[workload.name]
        if not left.correctness_passed or not right.correctness_passed:
            return DeferredGateDecision(True, "correctness evidence is incomplete", margin)
        for attribute in ("generation_tps", "prompt_tps"):
            candidate_value = getattr(left, attribute, None)
            incumbent_value = getattr(right, attribute, None)
            if not _positive(candidate_value) or not _positive(incumbent_value):
                return DeferredGateDecision(True, f"{attribute} is unavailable", margin)
            if float(candidate_value) > float(incumbent_value) * (1.0 - margin):
                return DeferredGateDecision(
                    True,
                    f"candidate remains competitive on {workload.name}:{attribute}",
                    margin,
                )
        candidate_latency = getattr(left, latency_metric, None)
        incumbent_latency = getattr(right, latency_metric, None)
        if not _positive(candidate_latency) or not _positive(incumbent_latency):
            return DeferredGateDecision(True, f"{latency_metric} is unavailable", margin)
        if float(candidate_latency) < float(incumbent_latency) * (1.0 + margin):
            return DeferredGateDecision(
                True,
                f"candidate remains competitive on {workload.name}:{latency_metric}",
                margin,
            )

    return DeferredGateDecision(
        False,
        (
            "candidate is materially Pareto-dominated on every cheap scored workload; "
            "deferred branch-only sentinel is unlikely to change the phase decision"
        ),
        margin,
    )


def evaluate_objective_lane_prune(
    *,
    candidate_objectives: Mapping[str, float],
    frontier_objectives: Mapping[str, float],
    repetitions: int,
    minimum_repetitions: int,
    practical_fraction: float,
    latency_metric: str,
) -> SequentialPruneDecision:
    """Prune a Pareto specialist only against its strongest objective lane.

    The balanced composite is intentionally ignored here.  A candidate admitted via
    Pareto diversification is assigned to the objective where it is most competitive
    with the same-fidelity frontier.  It remains alive while it is within the configured
    diversity margin of that frontier (or improves it), and is pruned only when enough
    repetitions show that it has lost even that specialist lane.
    """
    axes = ("generation_tps", "prompt_tps", latency_metric)
    candidates: list[tuple[float, str, float, float]] = []
    for axis in axes:
        candidate = candidate_objectives.get(axis)
        reference = frontier_objectives.get(axis)
        if not _positive(candidate) or not _positive(reference):
            continue
        if axis == latency_metric or axis.endswith("_ms"):
            competitiveness = float(reference) / float(candidate)
        else:
            competitiveness = float(candidate) / float(reference)
        candidates.append((competitiveness, axis, float(candidate), float(reference)))
    if not candidates:
        return SequentialPruneDecision(False, reason="objective lane evidence unavailable")

    competitiveness, lane, candidate_value, reference_value = max(candidates)
    margin = max(0.05, practical_fraction)
    if repetitions < minimum_repetitions:
        return SequentialPruneDecision(
            False,
            mode=f"objective-lane:{lane}",
            reason="objective lane minimum repetitions not reached",
            objective_lane=lane,
            candidate_objective=candidate_value,
            reference_objective=reference_value,
        )

    threshold = 1.0 - margin
    prune = competitiveness < threshold
    return SequentialPruneDecision(
        prune,
        mode=f"objective-lane:{lane}",
        reason=(
            f"candidate lost protected {lane} lane by more than {margin:.1%}"
            if prune
            else f"candidate remains competitive on protected {lane} lane"
        ),
        objective_lane=lane,
        candidate_objective=candidate_value,
        reference_objective=reference_value,
    )


def evaluate_sequential_prune(
    *,
    candidate_metrics: Sequence[WorkloadMetrics],
    incumbent_metrics: Sequence[WorkloadMetrics],
    workloads: Sequence[Workload],
    baseline: Mapping[str, WorkloadMetrics] | None,
    candidate_repetitions: Mapping[str, int],
    incumbent_repetitions: Mapping[str, int],
    minimum_repetitions: int,
    practical_fraction: float,
    preserve_diversity: bool,
    latency_metric: str,
    seed: int,
) -> SequentialPruneDecision:
    """Conservatively decide whether the remainder of a trial can be skipped.

    The decision is only made after every scored workload at the current fidelity
    has comparable evidence.  Two gates are available:

    * catastrophic one-round domination: every throughput objective is at most
      half the incumbent and latency is no better on every workload;
    * normal confidence pruning: after ``minimum_repetitions`` per workload, the
      candidate's optimistic score bound is below the incumbent's pessimistic
      bound by the configured practical-effect margin.

    The first gate exists to cheaply reject truly pathological candidates while
    remaining deliberately too strict for ordinary performance differences.
    """
    scored = tuple(workload for workload in workloads if workload.weight > 0)
    if not scored:
        return SequentialPruneDecision(False, reason="no scored workloads")

    candidate_by_name = {metric.workload: metric for metric in candidate_metrics}
    incumbent_by_name = {metric.workload: metric for metric in incumbent_metrics}
    names = {workload.name for workload in scored}
    if not names.issubset(candidate_by_name) or not names.issubset(incumbent_by_name):
        return SequentialPruneDecision(False, reason="incomplete workload coverage")
    if any(candidate_repetitions.get(name, 0) < 1 for name in names):
        return SequentialPruneDecision(False, reason="candidate lacks a full first round")
    if any(incumbent_repetitions.get(name, 0) < 1 for name in names):
        return SequentialPruneDecision(False, reason="incumbent lacks comparable coverage")

    if _catastrophically_dominated(
        candidate_by_name,
        incumbent_by_name,
        scored,
        latency_metric=latency_metric,
    ):
        return SequentialPruneDecision(
            True,
            mode="catastrophic-one-round",
            reason=(
                "candidate is <=50% of incumbent generation and prompt throughput "
                "and has no latency advantage on every scored workload"
            ),
        )

    if any(candidate_repetitions.get(name, 0) < minimum_repetitions for name in names):
        return SequentialPruneDecision(False, reason="minimum repetitions not reached")
    if any(incumbent_repetitions.get(name, 0) < minimum_repetitions for name in names):
        return SequentialPruneDecision(False, reason="incumbent confidence is insufficient")

    candidate_list = [candidate_by_name[workload.name] for workload in scored]
    incumbent_list = [incumbent_by_name[workload.name] for workload in scored]
    workload_tuple = tuple(scored)
    # An incumbent is a valid local reference for pairwise sequential racing when
    # the study-level baseline has not yet accumulated every higher-fidelity
    # workload.  This is explicit relative evidence, never candidate self-scaling.
    baseline_dict = dict(baseline or incumbent_by_name)
    candidate_confidence = score_confidence(
        candidate_list,
        workload_tuple,
        baseline=baseline_dict,
        seed=seed,
        latency_metric=latency_metric,
    )
    incumbent_confidence = score_confidence(
        incumbent_list,
        workload_tuple,
        baseline=baseline_dict,
        seed=seed + 1,
        latency_metric=latency_metric,
    )

    if preserve_diversity:
        candidate_score = score_metrics(
            candidate_list,
            workload_tuple,
            baseline=baseline_dict,
            latency_metric=latency_metric,
        )
        incumbent_score = score_metrics(
            incumbent_list,
            workload_tuple,
            baseline=baseline_dict,
            latency_metric=latency_metric,
        )
        for workload in scored:
            candidate_component = candidate_score.components.get(workload.name)
            incumbent_component = incumbent_score.components.get(workload.name)
            if candidate_component is None or incumbent_component is None:
                continue
            diversity_fraction = max(0.05, practical_fraction)
            if candidate_component > incumbent_component * (1 + diversity_fraction):
                return SequentialPruneDecision(
                    False,
                    mode="diversity-rescue",
                    reason=f"candidate materially leads incumbent on {workload.name}",
                    candidate_confidence=candidate_confidence,
                    incumbent_confidence=incumbent_confidence,
                )

    prune = should_prune(
        candidate_confidence,
        incumbent_confidence,
        practical_fraction=practical_fraction,
        minimum_repetitions=minimum_repetitions,
    )
    return SequentialPruneDecision(
        prune,
        mode="confidence-bound" if prune else None,
        reason=(
            "candidate optimistic score bound is below incumbent pessimistic bound"
            if prune
            else "confidence intervals still overlap"
        ),
        candidate_confidence=candidate_confidence,
        incumbent_confidence=incumbent_confidence,
    )


def _catastrophically_dominated(
    candidate: Mapping[str, WorkloadMetrics],
    incumbent: Mapping[str, WorkloadMetrics],
    workloads: Sequence[Workload],
    *,
    latency_metric: str,
) -> bool:
    """Require an intentionally extreme, all-objective, all-workload loss."""
    for workload in workloads:
        left = candidate[workload.name]
        right = incumbent[workload.name]
        if not left.correctness_passed or not right.correctness_passed:
            return False
        for raw_key, attribute in (
            ("tg_req_throughput", "generation_tps"),
            ("pp_req_throughput", "prompt_tps"),
        ):
            candidate_value = _representative_value(left, raw_key, attribute)
            incumbent_value = _representative_value(right, raw_key, attribute)
            if not _positive(candidate_value) or not _positive(incumbent_value):
                return False
            if float(candidate_value) > float(incumbent_value) * 0.50:
                return False
        latency_key = "ttfr" if latency_metric == "ttfr_ms" else "e2e_ttft"
        candidate_latency = _representative_value(left, latency_key, latency_metric)
        incumbent_latency = _representative_value(right, latency_key, latency_metric)
        if not _positive(candidate_latency) or not _positive(incumbent_latency):
            return False
        # A latency win is a legitimate trade-off, so it vetoes one-round pruning.
        if float(candidate_latency) < float(incumbent_latency):
            return False
    return True


def _representative_value(
    metric: WorkloadMetrics,
    raw_key: str,
    attribute: str,
) -> float | None:
    selected = metric.raw.get("selected_benchmark")
    value = selected.get(raw_key) if isinstance(selected, dict) else None
    values = value.get("values") if isinstance(value, dict) else None
    if isinstance(values, list):
        finite = [
            float(item)
            for item in values
            if isinstance(item, (int, float))
            and not isinstance(item, bool)
            and math.isfinite(float(item))
            and float(item) > 0
        ]
        if finite:
            return float(statistics.median(finite))
    scalar = getattr(metric, attribute, None)
    return float(scalar) if _positive(scalar) else None


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0
