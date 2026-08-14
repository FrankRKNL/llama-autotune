"""Noise estimation and adaptive confirmation.

POST45 used fixed repetition counts (``runs_by_fidelity``) for every candidate.
That spends the same confirmation compute on a 20% improvement and on a 0.2%
one.  The redesigned policy instead learns the actual run-to-run variability
from evidence and only spends confirmation runs when the measured gap is close
to that variability.

The model is deliberately practical, not publication-grade: it keeps a robust
estimate of the relative measurement spread and turns it into three-way
decisions (clear win / marginal / tie).  Its entire state is serializable and
deterministic under a fixed evidence stream.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ConfirmationDecision(StrEnum):
    CLEAR_WIN = "clear_win"
    MARGINAL = "marginal"
    TIE = "tie"
    CLEAR_LOSS = "clear_loss"


@dataclass
class NoiseModel:
    """Learns the relative run-to-run variability from repeated evidence.

    ``samples`` collects relative differences between repeated measurements of
    equivalent work.  The robust estimate is the median absolute relative
    deviation, floored so a perfectly quiet synthetic surface still leaves a
    sensible confirmation margin.
    """

    minimum_relative_noise: float = 0.002
    maximum_samples: int = 64
    samples: list[float] = field(default_factory=list)

    def observe_repeat(self, first: float, second: float) -> None:
        """Record two measurements of the same candidate/workload."""
        if not (first and second) or first <= 0 or second <= 0:
            return
        baseline = max(abs(first), abs(second))
        if baseline == 0:
            return
        relative = abs(first - second) / baseline
        self.samples.append(relative)
        if len(self.samples) > self.maximum_samples:
            # Drop the oldest half in one shot; keeps amortized cost low and
            # the estimate responsive to genuine drift.
            self.samples = self.samples[len(self.samples) // 2 :]

    def observe_relative(self, relative: float) -> None:
        if relative >= 0:
            self.samples.append(relative)
            if len(self.samples) > self.maximum_samples:
                self.samples = self.samples[len(self.samples) // 2 :]

    @property
    def relative_noise(self) -> float:
        if not self.samples:
            return self.minimum_relative_noise
        estimate = statistics.median(self.samples)
        return max(self.minimum_relative_noise, estimate)

    def margin(self, *, confidence_multiplier: float = 2.0) -> float:
        """Decision margin: a gap smaller than this is within measurement noise."""
        return confidence_multiplier * self.relative_noise

    def state_dict(self) -> dict[str, Any]:
        return {
            "minimum_relative_noise": self.minimum_relative_noise,
            "maximum_samples": self.maximum_samples,
            "samples": list(self.samples),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "NoiseModel":
        model = cls(
            minimum_relative_noise=float(state.get("minimum_relative_noise", 0.002)),
            maximum_samples=int(state.get("maximum_samples", 64)),
        )
        model.samples = [float(value) for value in state.get("samples", [])]
        return model


@dataclass
class ConfirmationPolicy:
    """Turn a measured gap plus learned noise into a confirmation decision.

    The intent from the redesign brief:

        large improvement relative to noise   -> accept with minimal repeats
        marginal improvement                  -> collect confirmation run(s)
        effectively tied                      -> treat as equivalent

    ``practical_fraction`` is the smallest relative improvement that is worth
    chasing at all (the "do not overtune insignificant differences" guard).
    """

    practical_fraction: float = 0.01
    confidence_multiplier: float = 2.0
    maximum_confirmation_runs: int = 3

    def classify(
        self,
        candidate_score: float,
        incumbent_score: float,
        noise: NoiseModel,
    ) -> ConfirmationDecision:
        if incumbent_score <= 0:
            return ConfirmationDecision.CLEAR_WIN if candidate_score > 0 else ConfirmationDecision.TIE
        relative_gap = (candidate_score - incumbent_score) / abs(incumbent_score)
        margin = max(
            noise.margin(confidence_multiplier=self.confidence_multiplier),
            self.practical_fraction,
        )
        if relative_gap > margin:
            return ConfirmationDecision.CLEAR_WIN
        if relative_gap < -margin:
            return ConfirmationDecision.CLEAR_LOSS
        # Inside +/- margin.  A gap that still exceeds a fraction of the
        # practical threshold deserves confirmation; a negligible one is a tie.
        if abs(relative_gap) > self.practical_fraction * 0.5:
            return ConfirmationDecision.MARGINAL
        return ConfirmationDecision.TIE

    def confirmation_runs_needed(
        self,
        decision: ConfirmationDecision,
        runs_already: int = 0,
    ) -> int:
        if decision in (ConfirmationDecision.CLEAR_WIN, ConfirmationDecision.CLEAR_LOSS):
            return 0
        if decision == ConfirmationDecision.TIE:
            return 0
        remaining = self.maximum_confirmation_runs - runs_already
        return max(0, min(1, remaining)) if remaining <= 0 else 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "practical_fraction": self.practical_fraction,
            "confidence_multiplier": self.confidence_multiplier,
            "maximum_confirmation_runs": self.maximum_confirmation_runs,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ConfirmationPolicy":
        return cls(
            practical_fraction=float(state.get("practical_fraction", 0.01)),
            confidence_multiplier=float(state.get("confidence_multiplier", 2.0)),
            maximum_confirmation_runs=int(state.get("maximum_confirmation_runs", 3)),
        )
