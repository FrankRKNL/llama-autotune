from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

Number = int | float


@dataclass(frozen=True)
class OrderedProposal:
    value: Number
    reason: str


class OrderedExplorer:
    """Noise-aware ordered expansion and local refinement.

    Legacy domains (no numeric bounds) retain the post21 finite-grid behaviour.
    Post22 numeric domains can extrapolate beyond coarse anchors, bracket an optimum,
    and bisect the bracket down to the configured quantum.  This turns values such as
    2048 -> 4096 into a directional 6144 probe instead of jumping blindly to 8192.
    """

    def __init__(
        self,
        values: tuple[Number, ...],
        *,
        practical_fraction: float = 0.01,
        confirmations: int = 2,
        lower_bound: Number | None = None,
        upper_bound: Number | None = None,
        quantum: Number | None = None,
        scale: str = "linear",
    ) -> None:
        if not values:
            raise ValueError("ordered values cannot be empty")
        self.values = tuple(sorted(dict.fromkeys(values)))
        self.practical_fraction = practical_fraction
        self.confirmations = confirmations
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.quantum = quantum
        self.scale = scale
        if (lower_bound is None) != (upper_bound is None):
            raise ValueError("lower_bound and upper_bound must be provided together")
        if lower_bound is not None and upper_bound is not None and lower_bound > upper_bound:
            raise ValueError("lower_bound cannot exceed upper_bound")
        if quantum is not None and float(quantum) <= 0:
            raise ValueError("quantum must be positive")
        if scale not in {"linear", "log2"}:
            raise ValueError("ordered scale must be 'linear' or 'log2'")
        if scale == "log2" and any(float(value) <= 0 for value in self.values):
            raise ValueError("log2 ordered values must be positive")
        if scale == "log2" and (
            lower_bound is not None and float(lower_bound) <= 0
            or upper_bound is not None and float(upper_bound) <= 0
        ):
            raise ValueError("log2 ordered bounds must be positive")
        self.observations: dict[Number, list[float]] = {}
        self._outward_probed: set[tuple[Number, int]] = set()

    @property
    def dynamic(self) -> bool:
        return self.lower_bound is not None and self.upper_bound is not None

    def observe(self, value: Number, score: float) -> None:
        normalized = self._normalize(value)
        if self.dynamic:
            if not self._within_bounds(normalized):
                raise ValueError(f"{value!r} is outside this ordered domain")
        elif normalized not in self.values:
            raise ValueError(f"{value!r} is outside this ordered domain")
        self.observations.setdefault(normalized, []).append(float(score))

    def propose(self, start: Number | None = None) -> OrderedProposal | None:
        if self.dynamic:
            return self._propose_dynamic(start)
        return self._propose_finite(start)

    def _propose_finite(self, start: Number | None = None) -> OrderedProposal | None:
        if not self.observations:
            initial = start if start in self.values else self.values[len(self.values) // 2]
            return OrderedProposal(initial, "ordered-start")
        best = self.best_value()
        assert best is not None
        tied = self.practical_best_values()
        if len(tied) > 1:
            tied_indices = [self.values.index(value) for value in tied]
            untested = [value for value in self.values if value not in self.observations]
            if untested:
                value = min(
                    untested,
                    key=lambda item: (
                        min(abs(self.values.index(item) - index) for index in tied_indices),
                        self.values.index(item),
                    ),
                )
                return OrderedProposal(value, "tie-exploration")
        best_index = self.values.index(best)

        # Confirm one apparent regression before terminating a direction.
        for direction in (1, -1):
            index = best_index + direction
            if not 0 <= index < len(self.values):
                continue
            value = self.values[index]
            samples = self.observations.get(value, [])
            if not samples:
                return OrderedProposal(value, "directional-neighbor")
            outward_index = best_index + 2 * direction
            is_new_frontier = (
                not 0 <= outward_index < len(self.values)
                or self.values[outward_index] not in self.observations
            )
            if (
                is_new_frontier
                and len(samples) < self.confirmations
                and self._is_regression(value, best)
            ):
                return OrderedProposal(value, "regression-confirmation")

        # One strategic outward probe beyond a confirmed worse neighbor.
        for direction in (1, -1):
            neighbor_index = best_index + direction
            outward_index = best_index + 2 * direction
            key = (best, direction)
            if not (
                0 <= neighbor_index < len(self.values) and 0 <= outward_index < len(self.values)
            ):
                continue
            neighbor = self.values[neighbor_index]
            outward = self.values[outward_index]
            if (
                len(self.observations.get(neighbor, [])) >= self.confirmations
                and self._is_regression(neighbor, best)
                and key not in self._outward_probed
            ):
                self._outward_probed.add(key)
                if outward not in self.observations:
                    return OrderedProposal(outward, "outward-probe")

        ranked = sorted(
            self.observations,
            key=lambda value: statistics.median(self.observations[value]),
            reverse=True,
        )
        incumbent = ranked[0]
        incumbent_index = self.values.index(incumbent)
        for direction in (1, -1):
            index = incumbent_index + direction
            if 0 <= index < len(self.values) and self.values[index] not in self.observations:
                return OrderedProposal(self.values[index], "best-neighbor")

        untested = [value for value in self.values if value not in self.observations]
        if untested:
            return OrderedProposal(untested[len(untested) // 2], "non-local-probe")
        return None

    def _propose_dynamic(self, start: Number | None = None) -> OrderedProposal | None:
        if not self.observations:
            if start is not None and self._within_bounds(start):
                return OrderedProposal(self._normalize(start), "ordered-start")
            middle = (float(self.lower_bound) + float(self.upper_bound)) / 2
            return OrderedProposal(self._normalize(middle), "ordered-start")

        observed = sorted(self.observations)
        best = self.best_value()
        assert best is not None
        tied = self.practical_best_values()
        if len(tied) > 1:
            tie_proposal = self._tie_exploration_dynamic(tied)
            if tie_proposal is not None:
                return OrderedProposal(tie_proposal, "tie-exploration")
        best_index = observed.index(best)
        lower = observed[best_index - 1] if best_index > 0 else None
        upper = observed[best_index + 1] if best_index + 1 < len(observed) else None

        # If the current best sits on an observed frontier and the preceding point
        # materially improved toward it, continue with the same measured step.
        if lower is not None and best_index == len(observed) - 1:
            if self._materially_better(best, lower):
                proposal = self._offset(best, self._coordinate(best) - self._coordinate(lower))
                if self._new_in_bounds(proposal):
                    return OrderedProposal(proposal, "directional-expansion")
        if upper is not None and best_index == 0:
            if self._materially_better(best, upper):
                proposal = self._offset(best, self._coordinate(best) - self._coordinate(upper))
                if self._new_in_bounds(proposal):
                    return OrderedProposal(proposal, "directional-expansion")

        # Confirm an apparent regression at either side before declaring a bracket.
        for neighbor in (upper, lower):
            if neighbor is None or not self._is_regression(neighbor, best):
                continue
            # Only reconfirm a regression at the newly explored outer frontier.
            # Interior points already served as directional evidence on the way to
            # the current best and should not be re-measured before bracketing.
            is_outer = neighbor == observed[0] or neighbor == observed[-1]
            samples = self.observations.get(neighbor, [])
            if is_outer and len(samples) < self.confirmations:
                return OrderedProposal(neighbor, "regression-confirmation")

        # Once a worse value brackets the best, bisect the interval.  Repeated
        # bisection naturally shrinks to quantum-sized local refinement.
        bracket_candidates: list[tuple[int, float, Number]] = []
        for neighbor in (lower, upper):
            if neighbor is None or not self._is_regression(neighbor, best):
                continue
            gap = abs(self._coordinate(neighbor) - self._coordinate(best))
            midpoint = self._normalize(
                self._from_coordinate(
                    (self._coordinate(neighbor) + self._coordinate(best)) / 2
                )
            )
            if self._new_in_bounds(midpoint):
                is_outer = int(neighbor == observed[0] or neighbor == observed[-1])
                bracket_candidates.append((is_outer, gap, midpoint))
        if bracket_candidates:
            _, _, value = max(bracket_candidates, key=lambda item: (item[0], item[1]))
            return OrderedProposal(value, "bracket-refinement")

        # With only one observed point (or no directional trend yet), probe a
        # meaningful local step.  Prefer downward first to establish a reference;
        # the next observation can then extrapolate upward using the measured delta.
        if len(observed) == 1:
            step = self._initial_step(best)
            for direction in (-1, 1):
                proposal = self._offset(best, direction * step)
                if self._new_in_bounds(proposal):
                    return OrderedProposal(proposal, "directional-neighbor")

        # If the best has no tested point on one side, grow a local step into that
        # side rather than jumping to the next coarse anchor.
        for direction, neighbor in ((1, upper), (-1, lower)):
            if neighbor is not None:
                continue
            step = self._frontier_step(observed, best, direction)
            proposal = self._offset(best, direction * step)
            if self._new_in_bounds(proposal):
                return OrderedProposal(proposal, "best-neighbor")

        # Strategic non-local escape in case the surface is not unimodal.
        anchors = [self._normalize(value) for value in self.values]
        untested_anchors = [value for value in anchors if self._new_in_bounds(value)]
        if untested_anchors:
            untested_anchors.sort(
                key=lambda value: abs(self._coordinate(value) - self._coordinate(best)),
                reverse=True,
            )
            return OrderedProposal(untested_anchors[0], "non-local-probe")
        return None

    def best_value(self) -> Number | None:
        if not self.observations:
            return None
        tied = self.practical_best_values()
        most_samples = max(len(self.observations[value]) for value in tied)
        confirmed = [value for value in tied if len(self.observations[value]) == most_samples]
        center = statistics.median(self._coordinate(value) for value in confirmed)
        return min(
            confirmed,
            key=lambda value: (abs(self._coordinate(value) - center), self._coordinate(value)),
        )

    def practical_best_values(self) -> tuple[Number, ...]:
        """Return observations indistinguishable from the empirical leader.

        The same practical-effect rule drives both status reporting and proposal
        selection.  Flat/noisy measurements therefore cannot make one method call
        the first inserted value best while another silently chooses the smallest.
        """
        if not self.observations:
            return ()
        top_score = max(self._median(value) for value in self.observations)
        return tuple(
            sorted(
                value
                for value in self.observations
                if not self._score_materially_better(top_score, self._median(value))
            )
        )

    def _median(self, value: Number) -> float:
        return statistics.median(self.observations[value])

    def _materially_better(self, left: Number, right: Number) -> bool:
        return self._score_materially_better(self._median(left), self._median(right))

    def _is_regression(self, value: Number, reference: Number) -> bool:
        return self._score_materially_better(self._median(reference), self._median(value))

    def _score_materially_better(self, left: float, right: float) -> bool:
        scale = max(abs(left), abs(right), 1e-12)
        return left - right > self.practical_fraction * scale

    def _tie_exploration_dynamic(self, tied: tuple[Number, ...]) -> Number | None:
        ordered = sorted(tied, key=self._coordinate)
        candidates: list[Number] = []
        for left, right in zip(ordered, ordered[1:]):
            midpoint = self._normalize(
                self._from_coordinate(
                    (self._coordinate(left) + self._coordinate(right)) / 2
                )
            )
            if self._new_in_bounds(midpoint) and midpoint not in candidates:
                candidates.append(midpoint)
        lower_step = (
            self._coordinate(ordered[1]) - self._coordinate(ordered[0])
            if len(ordered) > 1
            else self._initial_step(ordered[0])
        )
        upper_step = (
            self._coordinate(ordered[-1]) - self._coordinate(ordered[-2])
            if len(ordered) > 1
            else self._initial_step(ordered[-1])
        )
        for value in (
            self._offset(ordered[0], -lower_step),
            self._offset(ordered[-1], upper_step),
        ):
            if self._new_in_bounds(value) and value not in candidates:
                candidates.append(value)
        if not candidates:
            candidates = [
                self._normalize(value)
                for value in self.values
                if self._new_in_bounds(self._normalize(value))
            ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda value: (
                min(
                    abs(self._coordinate(value) - self._coordinate(reference))
                    for reference in ordered
                ),
                self._coordinate(value),
            ),
        )

    def _quantum_value(self) -> float:
        if self.quantum is not None:
            return float(self.quantum)
        numeric = sorted(float(value) for value in self.values)
        gaps = [b - a for a, b in zip(numeric, numeric[1:]) if b > a]
        return min(gaps) if gaps else 1.0

    def _initial_step(self, value: Number) -> float:
        if self.scale == "log2":
            # One octave gives multiplicatively symmetric probes (x/2, x*2).
            return 1.0
        q = self._quantum_value()
        magnitude = abs(float(value))
        if magnitude > q:
            # 50% gives 4096 -> 2048/6144 and scales naturally for batch sizes.
            desired = magnitude * 0.5
        else:
            # Probabilities around zero need an absolute seed step from anchors.
            numeric = sorted(float(item) for item in self.values)
            gaps = [b - a for a, b in zip(numeric, numeric[1:]) if b > a]
            desired = min(gaps) if gaps else q
        return max(q, self._round_to_quantum(desired))

    def _frontier_step(self, observed: list[Number], best: Number, direction: int) -> float:
        index = observed.index(best)
        neighbor_index = index - direction
        if 0 <= neighbor_index < len(observed):
            gap = abs(self._coordinate(best) - self._coordinate(observed[neighbor_index]))
            if gap > 0:
                if self.scale == "log2":
                    # ``gap`` is measured in octaves.  The value-space quantum is
                    # applied later by ``_normalize`` and must not become a number
                    # of octaves (for example 256 for a batch-size quantum).
                    return gap
                return max(self._quantum_value(), gap)
        return self._initial_step(best)

    def neighbor_values(self, value: Number) -> tuple[Number, ...]:
        """Return the initial two-sided dynamic probes in the configured scale."""
        if not self.dynamic:
            return ()
        normalized = self._normalize(value)
        step = self._initial_step(normalized)
        result: list[Number] = []
        for direction in (-1, 1):
            proposal = self._offset(normalized, direction * step)
            if self._within_bounds(proposal) and proposal != normalized and proposal not in result:
                result.append(proposal)
        return tuple(result)

    def _coordinate(self, value: Number) -> float:
        number = float(value)
        if self.scale == "log2":
            if number <= 0:
                raise ValueError("log2 ordered values must be positive")
            return math.log2(number)
        return number

    def _from_coordinate(self, value: float) -> float:
        return 2.0**value if self.scale == "log2" else value

    def _offset(self, value: Number, coordinate_delta: float) -> Number:
        return self._normalize(
            self._from_coordinate(self._coordinate(value) + coordinate_delta)
        )

    def _round_to_quantum(self, value: float) -> float:
        q = self._quantum_value()
        return max(q, round(value / q) * q)

    def _normalize(self, value: Number) -> Number:
        if not self.dynamic:
            return value
        q = self._quantum_value()
        origin = float(self.lower_bound)
        steps = round((float(value) - origin) / q)
        normalized = origin + steps * q
        normalized = min(float(self.upper_bound), max(origin, normalized))
        integer_domain = all(
            isinstance(item, int) and not isinstance(item, bool) for item in self.values
        ) and all(
            isinstance(item, int) and not isinstance(item, bool)
            for item in (self.lower_bound, self.upper_bound, self.quantum)
            if item is not None
        )
        if integer_domain:
            return int(round(normalized))
        # Avoid floating-point fingerprints such as 0.15000000000000002.
        decimals = max(0, int(math.ceil(-math.log10(q))) + 2) if q < 1 else 8
        return round(normalized, decimals)

    def _within_bounds(self, value: Number) -> bool:
        if not self.dynamic:
            return value in self.values
        return float(self.lower_bound) <= float(value) <= float(self.upper_bound)

    def _new_in_bounds(self, value: Number) -> bool:
        normalized = self._normalize(value)
        return self._within_bounds(normalized) and normalized not in self.observations

    def state_dict(self) -> dict[str, Any]:
        return {
            "values": list(self.values),
            "practical_fraction": self.practical_fraction,
            "confirmations": self.confirmations,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "quantum": self.quantum,
            "scale": self.scale,
            "observations": [
                {"value": value, "scores": scores} for value, scores in self.observations.items()
            ],
            "outward_probed": [
                {"value": value, "direction": direction}
                for value, direction in sorted(self._outward_probed)
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> OrderedExplorer:
        values = tuple(
            value
            for value in state.get("values", [])
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        )
        explorer = cls(
            values,
            practical_fraction=float(state.get("practical_fraction", 0.01)),
            confirmations=int(state.get("confirmations", 2)),
            lower_bound=state.get("lower_bound"),
            upper_bound=state.get("upper_bound"),
            quantum=state.get("quantum"),
            scale=str(state.get("scale", "linear")),
        )
        explorer.observations = {
            explorer._normalize(item["value"]): [float(score) for score in item.get("scores", [])]
            for item in state.get("observations", [])
            if isinstance(item, dict)
            and isinstance(item.get("value"), (int, float))
            and not isinstance(item.get("value"), bool)
            and explorer._within_bounds(item["value"])
        }
        explorer._outward_probed = {
            (item["value"], int(item["direction"]))
            for item in state.get("outward_probed", [])
            if isinstance(item, dict)
            and isinstance(item.get("value"), (int, float))
            and int(item.get("direction", 0)) in {-1, 1}
        }
        return explorer
