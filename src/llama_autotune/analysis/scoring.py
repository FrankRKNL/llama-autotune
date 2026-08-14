from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass, replace
from typing import Any

from ..benchmark.cache_evidence import cache_semantic_valid
from ..optimizer.promotion import ConfidenceScore
from ..types import Workload, WorkloadMetrics

SCORE_PROTOCOL = "baseline-relative-composite-v4-complete-evidence"
SCORE_CONFIDENCE_PROTOCOL = "independent-side-estimator-bootstrap-v4-dispersion"
UNCERTAINTY_KIND = "descriptive-bootstrap-dispersion"


class MissingBaselineEvidence(ValueError):
    """Raised when a relative performance score has no comparable baseline."""


class MissingRequiredEvidence(ValueError):
    """Raised when a required workload or objective metric is incomplete."""


@dataclass(frozen=True)
class ScoreResult:
    score: float
    components: dict[str, float]
    qualified: bool
    disqualifications: tuple[str, ...]
    required_workload_coverage: float = 1.0
    outlier_policy: str = "none"
    excluded_outliers: int = 0


@dataclass(frozen=True)
class PreparedMetrics:
    """Metrics after applying the estimator's configured sample policy.

    The input evidence remains immutable.  Diagnostics make sample exclusion
    explicit and can be persisted by the study layer without rewriting raw rows.
    """

    metrics: tuple[WorkloadMetrics, ...]
    outlier_policy: str
    excluded_indices: dict[str, tuple[int, ...]]

    @property
    def excluded_count(self) -> int:
        return sum(len(indices) for indices in self.excluded_indices.values())


def score_confidence(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    baseline: dict[str, WorkloadMetrics] | None = None,
    resource_factors: dict[str, float] | None = None,
    seed: int = 42,
    latency_metric: str = "ttfr_ms",
    confidence_level: float = 0.95,
    draws: int = 2000,
    outlier_policy: str = "none",
    fidelity: int | None = None,
    minimum_workload_coverage: float = 0.0,
) -> ConfidenceScore:
    """Return estimator-consistent *descriptive* score uncertainty.

    Candidate and baseline samples are resampled independently.  Every draw
    recomputes arithmetic means for each side before applying the same ratio and
    geometric aggregation as :func:`score_metrics`.  There is deliberately no
    candidate/baseline index pairing, modulo cycling, or post-hoc calibration.

    Historical repetitions were not randomized/interleaved statistical samples,
    so the percentile bounds describe observed repetition sensitivity and make
    no exact population-coverage claim.  Future block/session-aware evidence can
    introduce an inferential protocol without relabeling this one.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    prepared = prepare_metrics_for_scoring(
        metrics,
        latency_metric=latency_metric,
        outlier_policy=outlier_policy,
    )
    prepared_baseline = prepare_metrics_for_scoring(
        list((baseline or {}).values()),
        latency_metric=latency_metric,
        outlier_policy=outlier_policy,
    )
    baseline_by_name = {metric.workload: metric for metric in prepared_baseline.metrics}
    active = _active_scored_workloads(prepared.metrics, workloads, fidelity=fidelity)
    _require_complete_evidence(
        list(prepared.metrics),
        active,
        baseline=baseline_by_name,
        latency_metric=latency_metric,
        minimum_workload_coverage=minimum_workload_coverage,
    )
    by_name = {metric.workload: metric for metric in prepared.metrics}
    weighted = [
        (workload, by_name[workload.name], baseline_by_name[workload.name])
        for workload in active
        if workload.name in by_name and workload.name in baseline_by_name
        and _metric_semantically_usable(by_name[workload.name], workload)
        and _metric_semantically_usable(baseline_by_name[workload.name], workload)
    ]
    if not weighted:
        return ConfidenceScore(
            0.0,
            0.0,
            0.0,
            0,
            uncertainty_kind=UNCERTAINTY_KIND,
            coverage_claim=False,
            protocol=SCORE_CONFIDENCE_PROTOCOL,
            estimate=0.0,
            confidence_level=confidence_level,
        )

    repetitions = min(
        _minimum_side_sample_depth(candidate, latency_metric=latency_metric)
        for _workload, candidate, _reference in weighted
    )
    repetitions = min(
        repetitions,
        *(
            _minimum_side_sample_depth(reference, latency_metric=latency_metric)
            for _workload, _candidate, reference in weighted
        ),
    )
    samples = _independent_side_composite_draws(
        weighted,
        seed=seed,
        draws=draws,
        latency_metric=latency_metric,
        outlier_policy="none",  # already prepared above
    )
    multiplier = _resource_multiplier(resource_factors)
    if multiplier != 1.0:
        samples = [value * multiplier for value in samples]
    median, low, high = _empirical_interval(samples, confidence=confidence_level)
    point = score_metrics(
        list(prepared.metrics),
        workloads,
        baseline=baseline_by_name,
        resource_factors=resource_factors,
        latency_metric=latency_metric,
        fidelity=fidelity,
        minimum_workload_coverage=minimum_workload_coverage,
    ).score
    return ConfidenceScore(
        median=median,
        low=low,
        high=high,
        repetitions=repetitions,
        uncertainty_kind=UNCERTAINTY_KIND,
        coverage_claim=False,
        protocol=SCORE_CONFIDENCE_PROTOCOL,
        estimate=point,
        confidence_level=confidence_level,
    )


def calibrate_confidence_to_score(
    confidence: ConfidenceScore,
    score: float,
) -> ConfidenceScore:
    """Compatibility shim that records, but never calibrates, the point estimate.

    Pre-post42 callers invoked this function to scale bootstrap quantiles until
    the bootstrap median equaled the point score.  That changes the uncertainty
    distribution after observing the target.  The bounds and distribution median
    now remain untouched; ``estimate`` carries the authoritative score separately.
    New code should consume ``score_confidence(...).estimate`` and omit this call.
    """
    return replace(confidence, estimate=max(0.0, float(score)))


def workload_score_confidence(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    baseline: dict[str, WorkloadMetrics] | None = None,
    seed: int = 42,
    latency_metric: str = "ttfr_ms",
    confidence_level: float = 0.95,
    draws: int = 1000,
    outlier_policy: str = "none",
    fidelity: int | None = None,
    minimum_workload_coverage: float = 0.0,
) -> dict[str, ConfidenceScore]:
    """Return per-workload descriptive bootstrap dispersion."""
    prepared = prepare_metrics_for_scoring(
        metrics, latency_metric=latency_metric, outlier_policy=outlier_policy
    )
    prepared_baseline = prepare_metrics_for_scoring(
        list((baseline or {}).values()),
        latency_metric=latency_metric,
        outlier_policy=outlier_policy,
    )
    baseline_by_name = {metric.workload: metric for metric in prepared_baseline.metrics}
    active = _active_scored_workloads(prepared.metrics, workloads, fidelity=fidelity)
    _require_complete_evidence(
        list(prepared.metrics),
        active,
        baseline=baseline_by_name,
        latency_metric=latency_metric,
        minimum_workload_coverage=minimum_workload_coverage,
    )
    by_name = {metric.workload: metric for metric in prepared.metrics}
    result: dict[str, ConfidenceScore] = {}
    for offset, workload in enumerate(active):
        metric = by_name.get(workload.name)
        reference = baseline_by_name.get(workload.name)
        if metric is None or reference is None:
            continue
        if not _metric_semantically_usable(metric, workload) or not _metric_semantically_usable(
            reference, workload
        ):
            continue
        values = _independent_side_workload_draws(
            metric,
            reference,
            seed=seed + offset,
            draws=draws,
            latency_metric=latency_metric,
            outlier_policy="none",
        )
        median, low, high = _empirical_interval(values, confidence=confidence_level)
        point = _workload_component(metric, reference, latency_metric=latency_metric)
        result[workload.name] = ConfidenceScore(
            median=median,
            low=low,
            high=high,
            repetitions=min(
                _minimum_side_sample_depth(metric, latency_metric=latency_metric),
                _minimum_side_sample_depth(reference, latency_metric=latency_metric),
            ),
            uncertainty_kind=UNCERTAINTY_KIND,
            coverage_claim=False,
            protocol=SCORE_CONFIDENCE_PROTOCOL,
            estimate=point,
            confidence_level=confidence_level,
        )
    return result


def score_samples(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    baseline: dict[str, WorkloadMetrics] | None = None,
    latency_metric: str = "ttfr_ms",
    seed: int = 42,
    draws: int = 2000,
    outlier_policy: str = "none",
    fidelity: int | None = None,
    minimum_workload_coverage: float = 0.0,
) -> list[float]:
    """Return independent-side estimator-bootstrap draws."""
    prepared = prepare_metrics_for_scoring(
        metrics, latency_metric=latency_metric, outlier_policy=outlier_policy
    )
    prepared_baseline = prepare_metrics_for_scoring(
        list((baseline or {}).values()),
        latency_metric=latency_metric,
        outlier_policy=outlier_policy,
    )
    baseline_by_name = {metric.workload: metric for metric in prepared_baseline.metrics}
    active = _active_scored_workloads(prepared.metrics, workloads, fidelity=fidelity)
    _require_complete_evidence(
        list(prepared.metrics),
        active,
        baseline=baseline_by_name,
        latency_metric=latency_metric,
        minimum_workload_coverage=minimum_workload_coverage,
    )
    by_name = {metric.workload: metric for metric in prepared.metrics}
    weighted = [
        (workload, by_name[workload.name], baseline_by_name[workload.name])
        for workload in active
        if workload.name in by_name and workload.name in baseline_by_name
        and _metric_semantically_usable(by_name[workload.name], workload)
        and _metric_semantically_usable(baseline_by_name[workload.name], workload)
    ]
    if not weighted:
        return [0.0]
    return _independent_side_composite_draws(
        weighted,
        seed=seed,
        draws=draws,
        latency_metric=latency_metric,
        outlier_policy="none",
    )


def prepare_metrics_for_scoring(
    metrics: list[WorkloadMetrics],
    *,
    latency_metric: str = "ttfr_ms",
    outlier_policy: str = "none",
) -> PreparedMetrics:
    """Apply a configured sample policy to the actual scoring estimator.

    ``mad`` excludes an entire repetition when any required objective axis is a
    3.5-MAD outlier.  Joint exclusion preserves within-execution covariance.  It
    is only applied with at least four complete, equally sized observations; an
    incomplete raw vector is left unchanged and surfaced to completeness checks.
    """
    if outlier_policy not in {"none", "mad"}:
        raise ValueError("outlier_policy must be none or mad")
    if outlier_policy == "none":
        return PreparedMetrics(tuple(metrics), outlier_policy, {})
    prepared: list[WorkloadMetrics] = []
    excluded: dict[str, tuple[int, ...]] = {}
    for metric in metrics:
        axes = _axis_samples(metric, latency_metric=latency_metric)
        lengths = {len(values) for values in axes.values()}
        if len(axes) != 3 or len(lengths) != 1 or next(iter(lengths), 0) < 4:
            prepared.append(metric)
            continue
        count = next(iter(lengths))
        rejected: set[int] = set()
        for values in axes.values():
            center = statistics.median(values)
            mad = statistics.median(abs(value - center) for value in values)
            if mad <= 0:
                continue
            rejected.update(
                index
                for index, value in enumerate(values)
                if abs(value - center) > 3.5 * mad
            )
        kept = [index for index in range(count) if index not in rejected]
        # Never manufacture an estimate by filtering away every observation.
        if not rejected or not kept:
            prepared.append(metric)
            continue
        filtered = {name: [values[index] for index in kept] for name, values in axes.items()}
        selected = dict(metric.raw.get("selected_benchmark", {}))
        for attribute, raw_key in _objective_axes(latency_metric):
            existing = selected.get(raw_key)
            unit = existing.get("unit") if isinstance(existing, dict) else None
            values = filtered[attribute]
            selected[raw_key] = {
                "mean": sum(values) / len(values),
                "values": values,
                **({"unit": unit} if unit is not None else {}),
            }
        raw = dict(metric.raw)
        raw["selected_benchmark"] = selected
        raw["scoring_aggregation"] = {
            "outlier_policy": "mad",
            "input_count": count,
            "included_count": len(kept),
            "excluded_indices": sorted(rejected),
            "joint_row_exclusion": True,
        }
        filtered_generation = sum(filtered["generation_tps"]) / len(kept)
        filtered_prompt = sum(filtered["prompt_tps"]) / len(kept)
        filtered_latency = sum(filtered[latency_metric]) / len(kept)
        if latency_metric == "ttfr_ms":
            updated = replace(
                metric,
                generation_tps=filtered_generation,
                prompt_tps=filtered_prompt,
                ttfr_ms=filtered_latency,
                raw=raw,
            )
        elif latency_metric == "e2e_ttft_ms":
            updated = replace(
                metric,
                generation_tps=filtered_generation,
                prompt_tps=filtered_prompt,
                e2e_ttft_ms=filtered_latency,
                raw=raw,
            )
        else:  # guarded by _source_key_for_latency, retained for type narrowing
            raise ValueError(f"unsupported latency objective metric {latency_metric!r}")
        prepared.append(updated)
        excluded[metric.workload] = tuple(sorted(rejected))
    return PreparedMetrics(tuple(prepared), outlier_policy, excluded)


def _independent_side_composite_draws(
    weighted: list[tuple[Workload, WorkloadMetrics, WorkloadMetrics]],
    *,
    seed: int,
    draws: int,
    latency_metric: str,
    outlier_policy: str,
) -> list[float]:
    rng = random.Random(seed)
    result: list[float] = []
    for _ in range(max(1, int(draws))):
        weighted_logs = 0.0
        total_weight = 0.0
        for workload, candidate, reference in weighted:
            candidate_means = _resampled_axis_means(
                candidate, rng=rng, latency_metric=latency_metric
            )
            baseline_means = _resampled_axis_means(
                reference, rng=rng, latency_metric=latency_metric
            )
            component = _component_from_axes(
                candidate_means, baseline_means, latency_metric=latency_metric
            )
            weighted_logs += workload.weight * math.log(max(1e-12, component))
            total_weight += workload.weight
        result.append(math.exp(weighted_logs / total_weight))
    return result


def _independent_side_workload_draws(
    metric: WorkloadMetrics,
    reference: WorkloadMetrics,
    *,
    seed: int,
    draws: int,
    latency_metric: str,
    outlier_policy: str,
) -> list[float]:
    rng = random.Random(seed)
    return [
        _component_from_axes(
            _resampled_axis_means(metric, rng=rng, latency_metric=latency_metric),
            _resampled_axis_means(reference, rng=rng, latency_metric=latency_metric),
            latency_metric=latency_metric,
        )
        for _ in range(max(1, int(draws)))
    ]


def _resampled_axis_means(
    metric: WorkloadMetrics,
    *,
    rng: random.Random,
    latency_metric: str,
) -> dict[str, float]:
    axes = _axis_samples(metric, latency_metric=latency_metric)
    lengths = {len(values) for values in axes.values()}
    if len(lengths) == 1:
        count = next(iter(lengths))
        indices = [rng.randrange(count) for _ in range(count)]
        return {
            name: sum(values[index] for index in indices) / count
            for name, values in axes.items()
        }
    # Older partial vectors cannot preserve within-side row covariance.  Sample
    # each marginal at its own real length; never cycle one vector modulo another.
    return {
        name: sum(values[rng.randrange(len(values))] for _ in range(len(values))) / len(values)
        for name, values in axes.items()
    }


def _axis_samples(
    metric: WorkloadMetrics,
    *,
    latency_metric: str,
) -> dict[str, list[float]]:
    result: dict[str, list[float]] = {}
    for attribute, raw_key in _objective_axes(latency_metric):
        values = _raw_metric_values(metric, raw_key)
        if not values:
            scalar = getattr(metric, attribute, None)
            if isinstance(scalar, (int, float)) and math.isfinite(float(scalar)):
                values = [float(scalar)]
        if values:
            result[attribute] = values
    return result


def _minimum_side_sample_depth(
    metric: WorkloadMetrics,
    *,
    latency_metric: str,
) -> int:
    axes = _axis_samples(metric, latency_metric=latency_metric)
    return min((len(values) for values in axes.values()), default=0)


def _component_from_axes(
    candidate: dict[str, float],
    baseline: dict[str, float],
    *,
    latency_metric: str,
) -> float:
    ratios = [
        candidate["generation_tps"] / baseline["generation_tps"],
        candidate["prompt_tps"] / baseline["prompt_tps"],
        baseline[latency_metric] / candidate[latency_metric],
    ]
    return math.exp(sum(math.log(max(1e-12, value)) for value in ratios) / 3.0)


def _workload_component(
    metric: WorkloadMetrics,
    reference: WorkloadMetrics,
    *,
    latency_metric: str,
) -> float:
    candidate = {
        name: float(getattr(metric, name))
        for name, _raw_key in _objective_axes(latency_metric)
    }
    baseline = {
        name: float(getattr(reference, name))
        for name, _raw_key in _objective_axes(latency_metric)
    }
    return _component_from_axes(candidate, baseline, latency_metric=latency_metric)


def _empirical_interval(
    values: list[float],
    *,
    confidence: float,
) -> tuple[float, float, float]:
    data = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not data:
        return 0.0, 0.0, 0.0
    median = float(statistics.median(data))
    alpha = (1.0 - confidence) / 2.0
    lower = max(0, min(len(data) - 1, int(alpha * len(data))))
    upper = max(0, min(len(data) - 1, int((1.0 - alpha) * len(data)) - 1))
    return median, float(data[lower]), float(data[upper])


def _raw_metric_values(metric: WorkloadMetrics, key: str) -> list[float]:
    selected: Any = metric.raw.get("selected_benchmark")
    if not isinstance(selected, dict):
        # Compatibility with evidence recorded by releases before the wrapper.
        report = metric.raw.get("benchy", metric.raw)
        benchmarks = report.get("benchmarks") if isinstance(report, dict) else None
        selected = benchmarks[0] if isinstance(benchmarks, list) and benchmarks else None
    value = selected.get(key) if isinstance(selected, dict) else None
    values = value.get("values") if isinstance(value, dict) else None
    if not isinstance(values, list):
        return []
    return [
        float(item)
        for item in values
        if isinstance(item, (int, float)) and math.isfinite(float(item))
    ]


def objective_summary(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    latency_metric: str = "ttfr_ms",
) -> dict[str, float]:
    """Summarize raw objective axes across positive-weight workloads.

    These values are deliberately not collapsed into the balanced composite score.
    They let the racing optimizer preserve a materially different operating point
    (for example, a max-generation row split) without letting it replace the balanced
    incumbent.
    """
    by_name = {metric.workload: metric for metric in metrics}
    axes: dict[str, tuple[str, bool]] = {
        "generation_tps": ("generation_tps", True),
        "prompt_tps": ("prompt_tps", True),
        latency_metric: (latency_metric, False),
    }
    result: dict[str, float] = {}
    for name, (attribute, _higher_is_better) in axes.items():
        weighted_logs = 0.0
        total_weight = 0.0
        for workload in workloads:
            if workload.weight <= 0:
                continue
            metric = by_name.get(workload.name)
            if metric is None or not metric.correctness_passed:
                continue
            if not _metric_semantically_usable(metric, workload):
                continue
            value = getattr(metric, attribute, None)
            if not isinstance(value, (int, float)) or value <= 0:
                continue
            weighted_logs += workload.weight * math.log(float(value))
            total_weight += workload.weight
        if total_weight > 0:
            result[name] = math.exp(weighted_logs / total_weight)
    return result


def score_metrics(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    baseline: dict[str, WorkloadMetrics] | None = None,
    resource_factors: dict[str, float] | None = None,
    finalist: bool = False,
    latency_metric: str = "ttfr_ms",
    outlier_policy: str = "none",
    fidelity: int | None = None,
    minimum_workload_coverage: float = 0.0,
) -> ScoreResult:
    prepared = prepare_metrics_for_scoring(
        metrics, latency_metric=latency_metric, outlier_policy=outlier_policy
    )
    prepared_baseline = prepare_metrics_for_scoring(
        list((baseline or {}).values()),
        latency_metric=latency_metric,
        outlier_policy=outlier_policy,
    )
    baseline_by_name = {metric.workload: metric for metric in prepared_baseline.metrics}
    active = _active_scored_workloads(prepared.metrics, workloads, fidelity=fidelity)
    coverage = _require_complete_evidence(
        list(prepared.metrics),
        active,
        baseline=baseline_by_name,
        latency_metric=latency_metric,
        minimum_workload_coverage=minimum_workload_coverage,
    )
    by_name = {metric.workload: metric for metric in prepared.metrics}
    components: dict[str, float] = {}
    weighted_logs = 0.0
    total_weight = 0.0
    failures: list[str] = []
    for workload in active:
        metric = by_name.get(workload.name)
        baseline_metric = baseline_by_name.get(workload.name)
        if metric is None or baseline_metric is None:
            # Missing required evidence has already failed closed.  Optional
            # workloads are intentionally omitted rather than partially scored.
            continue
        if not metric.correctness_passed:
            continue
        if not _metric_semantically_usable(metric, workload) or not _metric_semantically_usable(
            baseline_metric, workload
        ):
            continue
        if not _has_complete_objective(metric, latency_metric=latency_metric):
            continue
        if not _has_complete_objective(baseline_metric, latency_metric=latency_metric):
            continue
        component = _workload_component(
            metric, baseline_metric, latency_metric=latency_metric
        )
        components[workload.name] = component
        weighted_logs += workload.weight * math.log(max(1e-12, component))
        total_weight += workload.weight

    scoped_fidelity = _scoring_fidelity(prepared.metrics, workloads, fidelity=fidelity)
    if finalist:
        for workload in workloads:
            if not workload.qualification_gate or int(workload.min_fidelity) > scoped_fidelity:
                continue
            metric = by_name.get(workload.name)
            if metric is None:
                failures.append(f"missing qualification workload {workload.name}")
                continue
            if not metric.correctness_passed:
                failures.append(f"correctness failed for {workload.name}")
                continue
            evidence = metric.raw.get("near_full_qualification")
            if not isinstance(evidence, dict) or not bool(evidence.get("qualification_passed")):
                failures.append(f"{workload.name} did not pass calculated near-full qualification")
    if total_weight <= 0:
        return ScoreResult(
            0.0,
            components,
            False,
            tuple(failures or ["no scored workloads"]),
            required_workload_coverage=coverage,
            outlier_policy=outlier_policy,
            excluded_outliers=prepared.excluded_count,
        )
    score = math.exp(weighted_logs / total_weight)
    for key, factor in (resource_factors or {}).items():
        bounded = min(1.0, max(0.0, float(factor)))
        components[f"factor:{key}"] = bounded
    score *= _resource_multiplier(resource_factors)
    qualified = (
        finalist
        and not failures
        and any(
            workload.qualification_gate
            and int(workload.min_fidelity) <= scoped_fidelity
            and workload.name in by_name
            for workload in workloads
        )
    )
    return ScoreResult(
        score,
        components,
        qualified,
        tuple(failures),
        required_workload_coverage=coverage,
        outlier_policy=outlier_policy,
        excluded_outliers=prepared.excluded_count,
    )


def _require_complete_evidence(
    metrics: list[WorkloadMetrics],
    workloads: tuple[Workload, ...],
    *,
    baseline: dict[str, WorkloadMetrics] | None,
    latency_metric: str,
    minimum_workload_coverage: float,
) -> float:
    """Fail closed for required candidate and baseline objective evidence."""
    if not 0.0 <= minimum_workload_coverage <= 1.0:
        raise ValueError("minimum_workload_coverage must be in [0, 1]")
    by_name = {metric.workload: metric for metric in metrics}
    missing_candidate: list[str] = []
    missing_baseline: list[str] = []
    observed_weight = 0.0
    total_weight = sum(workload.weight for workload in workloads if workload.weight > 0)
    for workload in workloads:
        if workload.weight <= 0:
            continue
        metric = by_name.get(workload.name)
        if metric is None:
            if workload.required:
                missing_candidate.append(f"{workload.name}:workload")
            continue
        if not metric.correctness_passed:
            if workload.required:
                missing_candidate.append(f"{workload.name}:correctness")
            continue
        if not _metric_semantically_usable(metric, workload):
            if workload.required:
                missing_candidate.append(f"{workload.name}:semantic-validity")
            continue
        reference = baseline.get(workload.name) if baseline is not None else None
        if reference is None or not reference.correctness_passed:
            if workload.required:
                missing_baseline.append(f"{workload.name}:workload")
            continue
        if not _metric_semantically_usable(reference, workload):
            if workload.required:
                missing_baseline.append(f"{workload.name}:semantic-validity")
            continue
        candidate_missing = [
            attribute
            for attribute, _raw_key in _objective_axes(latency_metric)
            if not _positive_finite(getattr(metric, attribute, None))
        ]
        if candidate_missing:
            if workload.required:
                missing_candidate.extend(
                    f"{workload.name}:{attribute}" for attribute in candidate_missing
                )
            continue
        reference_missing = [
            attribute
            for attribute, _raw_key in _objective_axes(latency_metric)
            if not _positive_finite(getattr(reference, attribute, None))
        ]
        if reference_missing:
            if workload.required:
                missing_baseline.extend(
                    f"{workload.name}:{attribute}" for attribute in reference_missing
                )
            continue
        observed_weight += workload.weight
    if missing_baseline:
        raise MissingBaselineEvidence(
            "missing comparable baseline evidence for "
            + ", ".join(sorted(set(missing_baseline)))
        )
    if missing_candidate:
        raise MissingRequiredEvidence(
            "missing required candidate evidence for "
            + ", ".join(sorted(set(missing_candidate)))
        )
    coverage = observed_weight / total_weight if total_weight > 0 else 0.0
    if coverage + 1e-12 < minimum_workload_coverage:
        raise MissingRequiredEvidence(
            f"comparable workload coverage {coverage:.6f} is below required "
            f"{minimum_workload_coverage:.6f}"
        )
    return coverage


def _scoring_fidelity(
    metrics: tuple[WorkloadMetrics, ...],
    workloads: tuple[Workload, ...],
    *,
    fidelity: int | None,
) -> int:
    if fidelity is not None:
        return int(fidelity)
    levels = {
        int(workload.min_fidelity)
        for workload in workloads
        if any(metric.workload == workload.name for metric in metrics)
    }
    return max(levels, default=0)


def _active_scored_workloads(
    metrics: tuple[WorkloadMetrics, ...],
    workloads: tuple[Workload, ...],
    *,
    fidelity: int | None,
) -> tuple[Workload, ...]:
    scoped = _scoring_fidelity(metrics, workloads, fidelity=fidelity)
    return tuple(
        workload
        for workload in workloads
        if workload.weight > 0 and int(workload.min_fidelity) <= scoped
    )


def _has_complete_objective(
    metric: WorkloadMetrics,
    *,
    latency_metric: str,
) -> bool:
    return all(
        _positive_finite(getattr(metric, attribute, None))
        for attribute, _raw_key in _objective_axes(latency_metric)
    )


def _metric_semantically_usable(metric: WorkloadMetrics, workload: Workload) -> bool:
    if not workload.cache_reuse_expected:
        return True
    evidence = metric.raw.get("cache_evidence")
    return cache_semantic_valid(evidence if isinstance(evidence, dict) else None)


def _positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
    )


def _objective_axes(latency_metric: str) -> tuple[tuple[str, str], ...]:
    return (
        ("generation_tps", "tg_req_throughput"),
        ("prompt_tps", "pp_req_throughput"),
        (latency_metric, _source_key_for_latency(latency_metric)),
    )


def _resource_multiplier(resource_factors: dict[str, float] | None) -> float:
    multiplier = 1.0
    for factor in (resource_factors or {}).values():
        multiplier *= min(1.0, max(0.0, float(factor)))
    return multiplier


def _source_key_for_latency(metric: str) -> str:
    if metric == "ttfr_ms":
        return "ttfr"
    if metric == "e2e_ttft_ms":
        return "e2e_ttft"
    raise ValueError(f"unsupported latency objective metric {metric!r}")
