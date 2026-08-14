from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Summary:
    count: int
    mean: float
    median: float
    stdev: float
    mad: float
    ci_low: float
    ci_high: float


def summarize(
    values: Iterable[float],
    *,
    confidence: float = 0.95,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> Summary:
    data = [float(value) for value in values if math.isfinite(float(value))]
    if not data:
        raise ValueError("cannot summarize an empty sample")
    median = statistics.median(data)
    low, high = bootstrap_interval(
        data,
        confidence=confidence,
        samples=bootstrap_samples,
        seed=seed,
        statistic=statistics.median,
    )
    return Summary(
        count=len(data),
        mean=statistics.fmean(data),
        median=median,
        stdev=statistics.stdev(data) if len(data) > 1 else 0.0,
        mad=statistics.median(abs(value - median) for value in data),
        ci_low=low,
        ci_high=high,
    )


def _median(values: list[float]) -> float:
    return float(statistics.median(values))


def bootstrap_interval(
    values: list[float],
    *,
    confidence: float = 0.95,
    samples: int = 2000,
    seed: int = 42,
    statistic: Callable[[list[float]], float] = _median,
) -> tuple[float, float]:
    if not values:
        raise ValueError("values cannot be empty")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    estimates = sorted(statistic(rng.choices(values, k=n)) for _ in range(samples))
    alpha = (1 - confidence) / 2
    lower = max(0, min(samples - 1, int(alpha * samples)))
    upper = max(0, min(samples - 1, int((1 - alpha) * samples) - 1))
    return float(estimates[lower]), float(estimates[upper])


def paired_improvement(
    candidate: list[float], baseline: list[float], *, higher_is_better: bool = True
) -> Summary:
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("paired samples must be non-empty and equal length")
    differences = [
        (left - right) if higher_is_better else (right - left)
        for left, right in zip(candidate, baseline, strict=True)
    ]
    return summarize(differences)


def practically_better(
    candidate: Summary,
    incumbent: Summary,
    *,
    minimum_fraction: float,
    higher_is_better: bool = True,
) -> bool:
    if higher_is_better:
        return candidate.ci_low > incumbent.ci_high * (1 + minimum_fraction)
    return candidate.ci_high < incumbent.ci_low * (1 - minimum_fraction)
