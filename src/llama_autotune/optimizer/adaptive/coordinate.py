"""One-dimensional adaptive coordinate search with explicit convergence state.

This replaces POST45's static breadth queues for ordered parameters.  For a
single numeric/discrete knob it performs:

    EXPLORE NEIGHBORS -> IDENTIFY DIRECTION -> EXPAND -> FIND BRACKET
        -> REFINE INSIDE BRACKET -> CONFIRM -> MARK LOCALLY CONVERGED

The state machine is explicit and persisted, so the search is auditable and can
be resumed or reconstructed.  It never enumerates the whole domain: every
proposal is a directional probe, an expansion step, or a bracket bisection.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .domains import Number, ParameterDomain


class CoordinateState(StrEnum):
    UNEXPLORED = "unexplored"
    DIRECTION_PROBING = "direction_probing"
    EXPANDING = "expanding"
    BRACKETED = "bracketed"
    REFINING = "refining"
    CONFIRMING = "confirming"
    CONVERGED = "converged"
    BLOCKED = "blocked"
    DOMINATED = "dominated"


@dataclass(frozen=True)
class CoordinateProposal:
    value: Number
    reason: str
    state_after: CoordinateState


@dataclass
class CoordinateSearch:
    """Noise-aware coarse-to-fine search over one ordered parameter.

    All comparisons use a relative ``margin`` supplied by the caller (derived
    from the learned noise model plus the practical-significance floor), so the
    same object works on a silent synthetic surface and on noisy hardware.
    """

    domain: ParameterDomain
    practical_fraction: float = 0.01
    confirmations: int = 1

    observations: dict[Number, list[float]] = field(default_factory=dict)
    failures: dict[Number, str] = field(default_factory=dict)
    state: CoordinateState = CoordinateState.UNEXPLORED
    direction: int | None = None
    best_value: Number | None = None
    bracket: tuple[Number, Number] | None = None
    _confirmation_count: int = 0
    _emitted: set[tuple[Number, str]] = field(default_factory=set)

    # -- observation -----------------------------------------------------
    def observe(self, value: Number, score: float) -> None:
        normalized = self.domain.normalize(value)
        self.observations.setdefault(normalized, []).append(float(score))
        if self.best_value is None or self._score(normalized) > self._score(self.best_value):
            self.best_value = normalized

    def observe_failure(self, value: Number, kind: str) -> None:
        normalized = self.domain.normalize(value)
        self.failures[normalized] = kind
        if kind == "oom" and self.domain.resource_monotone and self.domain.dynamic:
            # Values at or beyond a monotonic resource boundary are excluded.
            # The boundary is computed in value space (one quantum below the
            # failed value) so it stays grid-aligned on every scale.
            just_below = self.domain.normalize(float(normalized) - self._quantum())
            if (
                self.domain.contains(just_below)
                and self.domain.coordinate(just_below) < self.domain.coordinate(normalized)
            ):
                self.domain = self.domain.restrict_upper(just_below)
        if self.best_value is None or not self.domain.contains(self.best_value):
            self._recover_best()

    # -- proposal --------------------------------------------------------
    def propose(self, start: Number | None = None, margin: float | None = None) -> CoordinateProposal | None:
        effective_margin = max(margin or 0.0, self.practical_fraction)
        if self.state in (CoordinateState.CONVERGED, CoordinateState.BLOCKED):
            return None
        if self.observations and (
            self.best_value is None or not self.domain.contains(self.best_value)
        ):
            self._recover_best()
        if not self.observations:
            initial = self._initial_value(start)
            if initial is None:
                self.state = CoordinateState.BLOCKED
                return None
            return self._emit(initial, "ordered-start", CoordinateState.DIRECTION_PROBING)

        if self.state == CoordinateState.UNEXPLORED:
            self.state = CoordinateState.DIRECTION_PROBING

        if self.state == CoordinateState.DIRECTION_PROBING:
            proposal = self._direction_probe(effective_margin)
            if proposal is not None:
                return proposal
            return self._after_direction(effective_margin)

        if self.state == CoordinateState.EXPANDING:
            proposal = self._expand_step(effective_margin)
            if proposal is not None:
                return proposal
            return self._after_direction(effective_margin)

        # BRACKETED / REFINING / CONFIRMING
        return self._refine(effective_margin)

    # -- direction probing ------------------------------------------------
    def _direction_probe(self, margin: float) -> CoordinateProposal | None:
        assert self.best_value is not None
        step = self._initial_step(self.best_value)
        for direction in (-1, 1):
            candidate = self._step_from(self.best_value, direction * step)
            if candidate is not None and self._untested(candidate):
                self.direction = direction
                return self._emit(candidate, "direction-probe", CoordinateState.DIRECTION_PROBING)
        return None

    def _after_direction(self, margin: float) -> CoordinateProposal | None:
        assert self.best_value is not None
        best = self.best_value
        lower = self._observed_neighbor(best, -1)
        upper = self._observed_neighbor(best, 1)
        lower_better = lower is not None and self._materially_better(lower, best, margin)
        upper_better = upper is not None and self._materially_better(upper, best, margin)

        if upper_better and not lower_better:
            self.direction = 1
            self.best_value = upper
            self.state = CoordinateState.EXPANDING
            return self.propose(margin=margin)
        if lower_better and not upper_better:
            self.direction = -1
            self.best_value = lower
            self.state = CoordinateState.EXPANDING
            return self.propose(margin=margin)

        # Neither side is materially better: the optimum is bracketed here.
        self._set_bracket(lower, upper)
        self.state = CoordinateState.BRACKETED
        return self._refine(margin)

    # -- expansion --------------------------------------------------------
    def _expand_step(self, margin: float) -> CoordinateProposal | None:
        assert self.best_value is not None and self.direction is not None
        best = self.best_value
        step = self._measured_step(best, self.direction)
        candidate = self._step_from(best, self.direction * step)
        if candidate is None:
            # Reached the domain boundary while improving: bracket at the edge.
            self._set_bracket(self._observed_neighbor(best, -1), self._observed_neighbor(best, 1))
            self.state = CoordinateState.BRACKETED
            return None
        if self._untested(candidate):
            return self._emit(candidate, "expansion", CoordinateState.EXPANDING)
        # Already measured: decide continue vs bracket.
        if self._materially_better(candidate, best, margin):
            self.best_value = candidate
            return self._expand_step(margin)
        self._set_bracket(self._observed_neighbor(best, -1), self._observed_neighbor(best, 1))
        self.state = CoordinateState.BRACKETED
        return None

    # -- refinement -------------------------------------------------------
    def _refine(self, margin: float) -> CoordinateProposal | None:
        assert self.best_value is not None
        if self.state == CoordinateState.BRACKETED:
            self.state = CoordinateState.REFINING
        best = self.best_value
        lower = self._worse_neighbor(best, -1, margin)
        upper = self._worse_neighbor(best, 1, margin)
        self._set_bracket(lower, upper)

        candidates: list[tuple[float, Number]] = []
        for neighbor in (lower, upper):
            if neighbor is None:
                continue
            midpoint = self._midpoint(best, neighbor)
            if midpoint is not None and self._untested(midpoint):
                gap = abs(self.domain.coordinate(midpoint) - self.domain.coordinate(best))
                candidates.append((gap, midpoint))
        if candidates:
            candidates.sort(key=lambda item: -item[0])
            return self._emit(candidates[0][1], "bracket-refinement", CoordinateState.REFINING)

        # No untested midpoint remains at domain resolution: confirm the best.
        if self._confirmation_count < self.confirmations and len(self.observations.get(best, [])) <= self._confirmation_count:
            self._confirmation_count += 1
            return self._emit(best, "confirmation", CoordinateState.CONFIRMING)

        self.state = CoordinateState.CONVERGED
        return None

    # -- helpers ----------------------------------------------------------
    def _recover_best(self) -> None:
        """Re-derive the incumbent from observations still inside the domain."""
        best: Number | None = None
        for value in self.observations:
            if not self.domain.contains(value):
                continue
            if best is None or self._score(value) > self._score(best):
                best = value
        self.best_value = best

    def _emit(self, value: Number, reason: str, state_after: CoordinateState) -> CoordinateProposal:
        self._emitted.add((value, reason))
        return CoordinateProposal(value=value, reason=reason, state_after=state_after)

    def _score(self, value: Number) -> float:
        samples = self.observations.get(value)
        if not samples:
            return float("-inf")
        return statistics.median(samples)

    def _materially_better(self, left: Number, right: Number, margin: float) -> bool:
        left_score = self._score(left)
        right_score = self._score(right)
        if math.isinf(left_score) or math.isinf(right_score):
            return left_score > right_score
        scale = max(abs(left_score), abs(right_score), 1e-12)
        return left_score - right_score > margin * scale

    def _untested(self, value: Number) -> bool:
        normalized = self.domain.normalize(value)
        return (
            self.domain.contains(normalized)
            and normalized not in self.observations
            and normalized not in self.failures
        )

    def _observed_neighbor(self, value: Number, direction: int) -> Number | None:
        observed = sorted(
            (v for v in self.observations if self.domain.contains(v)),
            key=self.domain.coordinate,
        )
        if value not in observed:
            return None
        index = observed.index(value) + direction
        if 0 <= index < len(observed):
            return observed[index]
        return None

    def _worse_neighbor(self, value: Number, direction: int, margin: float) -> Number | None:
        neighbor = self._observed_neighbor(value, direction)
        if neighbor is None:
            return None
        if self._materially_better(value, neighbor, margin) or not self._materially_better(
            neighbor, value, margin
        ):
            return neighbor
        return neighbor

    def _set_bracket(self, lower: Number | None, upper: Number | None) -> None:
        if lower is None and upper is None:
            self.bracket = None
            return
        low = lower if lower is not None else (self.best_value if self.best_value is not None else upper)
        high = upper if upper is not None else (self.best_value if self.best_value is not None else lower)
        if low is None or high is None:
            self.bracket = None
            return
        if self.domain.coordinate(low) > self.domain.coordinate(high):
            low, high = high, low
        self.bracket = (low, high)

    def _midpoint(self, a: Number, b: Number) -> Number | None:
        coordinate = (self.domain.coordinate(a) + self.domain.coordinate(b)) / 2.0
        candidate = self.domain.normalize(self.domain.from_coordinate(coordinate))
        if candidate == a or candidate == b:
            return None
        return candidate

    def _initial_value(self, start: Number | None) -> Number | None:
        if start is not None and self.domain.contains(self.domain.normalize(start)):
            return self.domain.normalize(start)
        if self.domain.dynamic:
            middle = (
                self.domain.coordinate(self.domain.lower_bound)
                + self.domain.coordinate(self.domain.upper_bound)
            ) / 2.0
            return self.domain.normalize(self.domain.from_coordinate(middle))
        anchors = self.domain.coarse_values()
        if not anchors:
            return None
        return anchors[len(anchors) // 2]

    def _quantum(self) -> float:
        if self.domain.quantum is not None:
            return float(self.domain.quantum)
        return self.domain._anchor_gap()

    def _initial_step(self, value: Number) -> float:
        if self.domain.scale == "log2":
            return 1.0  # one octave: multiplicatively symmetric x/2, x*2
        magnitude = abs(self.domain.coordinate(value))
        desired = magnitude * 0.5 if magnitude > self._quantum() else self._quantum()
        return max(self._quantum(), desired)

    def _measured_step(self, value: Number, direction: int) -> float:
        neighbor = self._observed_neighbor(value, -direction)
        if neighbor is not None:
            gap = abs(self.domain.coordinate(value) - self.domain.coordinate(neighbor))
            if gap > 0:
                return gap
        return self._initial_step(value)

    def _step_from(self, value: Number, coordinate_delta: float) -> Number | None:
        coordinate = self.domain.coordinate(value) + coordinate_delta
        candidate = self.domain.normalize(self.domain.from_coordinate(coordinate))
        if candidate == value or not self.domain.contains(candidate):
            return None
        return candidate

    # -- introspection ----------------------------------------------------
    @property
    def converged(self) -> bool:
        return self.state == CoordinateState.CONVERGED

    def summary(self) -> dict[str, Any]:
        return {
            "state": str(self.state),
            "best": self.best_value,
            "best_score": None if self.best_value is None else self._score(self.best_value),
            "direction": self.direction,
            "bracket": list(self.bracket) if self.bracket else None,
            "observations": {str(key): len(value) for key, value in self.observations.items()},
            "failures": {str(key): value for key, value in self.failures.items()},
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain.to_dict(),
            "practical_fraction": self.practical_fraction,
            "confirmations": self.confirmations,
            "observations": [
                {"value": value, "scores": scores} for value, scores in self.observations.items()
            ],
            "failures": {str(key): value for key, value in self.failures.items()},
            "state": str(self.state),
            "direction": self.direction,
            "best_value": self.best_value,
            "bracket": list(self.bracket) if self.bracket else None,
            "confirmation_count": self._confirmation_count,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "CoordinateSearch":
        search = cls(
            domain=ParameterDomain.from_dict(state["domain"]),
            practical_fraction=float(state.get("practical_fraction", 0.01)),
            confirmations=int(state.get("confirmations", 1)),
        )
        search.observations = {
            item["value"]: [float(score) for score in item.get("scores", [])]
            for item in state.get("observations", [])
        }
        search.failures = dict(state.get("failures", {}))
        search.state = CoordinateState(state.get("state", CoordinateState.UNEXPLORED))
        search.direction = state.get("direction")
        search.best_value = state.get("best_value")
        bracket = state.get("bracket")
        search.bracket = tuple(bracket) if bracket else None
        search._confirmation_count = int(state.get("confirmation_count", 0))
        return search
