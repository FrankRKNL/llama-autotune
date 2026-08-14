from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConfidenceScore:
    median: float
    low: float
    high: float
    repetitions: int
    # ``low``/``high`` are not necessarily inferential confidence bounds.  New
    # scoring code records the uncertainty semantics explicitly so sparse,
    # non-randomized benchmark repetitions are not presented as population
    # coverage claims.  Defaults retain compatibility with persisted pre-post42
    # optimizer state and third-party callers constructing the original four
    # fields positionally.
    uncertainty_kind: str = "legacy-confidence-interval"
    coverage_claim: bool = True
    protocol: str | None = None
    estimate: float | None = None
    confidence_level: float | None = None


def should_prune(
    candidate: ConfidenceScore,
    incumbent: ConfidenceScore,
    *,
    practical_fraction: float,
    minimum_repetitions: int,
) -> bool:
    if candidate.repetitions < minimum_repetitions:
        return False
    return candidate.high < incumbent.low * (1 - practical_fraction)


def should_promote(
    candidate: ConfidenceScore,
    incumbent: ConfidenceScore,
    *,
    practical_fraction: float = 0.0,
    diversity_winner: bool = False,
) -> bool:
    """Promote only when optimistic evidence clears a practical margin.

    Diversity winners remain eligible because they intentionally represent a
    different Pareto-like operating point.  For ordinary candidates the same
    practical-effect threshold used by pruning prevents a noisy one-run result
    just below the incumbent from automatically consuming higher-fidelity budget.
    """
    return diversity_winner or candidate.high >= incumbent.low * (1 + practical_fraction)
