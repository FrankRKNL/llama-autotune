"""Structural (categorical) branch management.

Section 5 of the redesign brief: parameters such as ``split_mode``, cache type
and flash attention do not line-search well -- they define qualitatively
different execution regimes.  The policy therefore treats each structural
configuration as its own *branch*, carries a branch-specific incumbent, and
compares branches against each other rather than forcing them through a shared
numeric ordering.

Two rules govern branch pruning:

* A branch that is *materially* worse than another (beyond the learned noise
  margin plus the practical-significance floor) is **dominated** and stops
  receiving budget.
* A branch that is the best at *some* objective (e.g. prompt throughput even if
  another branch wins generation throughput) is a **Pareto specialist** and is
  preserved even when it loses the scalar score.

The component is pure and serializable; it only consumes scores/objective
vectors supplied by the caller, so it is fully testable on synthetic surfaces.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .noise import ConfirmationPolicy, NoiseModel


class BranchStatus(StrEnum):
    ACTIVE = "active"
    DOMINATED = "dominated"
    PARETO = "pareto"
    CONVERGED = "converged"


@dataclass
class BranchState:
    """One structural configuration and its incumbent evidence."""

    identity: tuple[tuple[str, Any], ...]
    scores: list[float] = field(default_factory=list)
    # Optional multi-objective vector for Pareto bookkeeping (metric -> value).
    objectives: dict[str, float] = field(default_factory=dict)
    best_parameters: dict[str, Any] | None = None
    status: BranchStatus = BranchStatus.ACTIVE

    @property
    def key(self) -> tuple[tuple[str, Any], ...]:
        return tuple(sorted(self.identity))

    @property
    def score(self) -> float | None:
        if not self.scores:
            return None
        return statistics.median(self.scores)

    def observe(self, score: float, objectives: dict[str, float] | None = None,
                parameters: dict[str, Any] | None = None) -> None:
        self.scores.append(float(score))
        if objectives:
            # Keep the best per objective so a specialist's peak is remembered.
            for name, value in objectives.items():
                if value is None:
                    continue
                current = self.objectives.get(name)
                if current is None or value > current:
                    self.objectives[name] = value
        if parameters is None:
            return
        if self.best_parameters is None or self._latest_best():
            self.best_parameters = dict(parameters)

    def _latest_best(self) -> bool:
        # Called after append; the last score is the candidate for incumbent.
        best = self.score
        return best is not None and self.scores and self.scores[-1] >= best


@dataclass
class BranchManager:
    """Tracks every structural branch and prunes dominated ones.

    ``objective_names`` lists metrics used for Pareto preservation.  A branch
    that leads on any listed objective is never marked dominated, only the
    scalar score decides active-vs-pareto bookkeeping.
    """

    confirmation: ConfirmationPolicy = field(default_factory=ConfirmationPolicy)
    objective_names: tuple[str, ...] = ()
    branches: dict[tuple, BranchState] = field(default_factory=dict)

    def branch(self, identity: tuple[tuple[str, Any], ...]) -> BranchState:
        key = tuple(sorted(identity))
        if key not in self.branches:
            self.branches[key] = BranchState(identity=key)
        return self.branches[key]

    def observe(self, identity: tuple[tuple[str, Any], ...], score: float,
                objectives: dict[str, float] | None = None,
                parameters: dict[str, Any] | None = None) -> BranchState:
        state = self.branch(identity)
        state.observe(score, objectives, parameters)
        return state

    # -- comparison / pruning -------------------------------------------
    def leaders(self, noise: NoiseModel) -> list[BranchState]:
        """Branches not dominated by any other branch (noise-aware)."""
        evaluated = [b for b in self.branches.values() if b.score is not None]
        keep: list[BranchState] = []
        for candidate in evaluated:
            dominated = False
            for rival in evaluated:
                if rival is candidate:
                    continue
                if self._dominates(rival, candidate, noise):
                    dominated = True
                    break
            if not dominated:
                keep.append(candidate)
        return keep

    def prune(self, noise: NoiseModel) -> None:
        """Mark dominated branches; preserve Pareto specialists."""
        evaluated = [b for b in self.branches.values() if b.score is not None]
        pareto_keys = self._pareto_leader_keys(evaluated)
        for branch in evaluated:
            if branch.key in pareto_keys:
                if branch.status == BranchStatus.ACTIVE:
                    branch.status = BranchStatus.PARETO
                continue
            if any(self._dominates(rival, branch, noise) for rival in evaluated
                   if rival is not branch):
                branch.status = BranchStatus.DOMINATED
            elif branch.status == BranchStatus.DOMINATED:
                # Noise revision can resurrect a branch; keep bookkeeping honest.
                branch.status = BranchStatus.ACTIVE

    def _pareto_leader_keys(self, evaluated: list[BranchState]) -> set[tuple]:
        leader_keys: set[tuple] = set()
        for name in self.objective_names:
            best_value = None
            for branch in evaluated:
                value = branch.objectives.get(name)
                if value is None:
                    continue
                if best_value is None or value > best_value:
                    best_value = value
            if best_value is None:
                continue
            for branch in evaluated:
                if branch.objectives.get(name) == best_value:
                    leader_keys.add(branch.key)
        return leader_keys

    def _dominates(self, rival: BranchState, candidate: BranchState,
                   noise: NoiseModel) -> bool:
        """True when ``rival`` is decisively better than ``candidate``."""
        if rival.score is None or candidate.score is None:
            return False
        decision = self.confirmation.classify(rival.score, candidate.score, noise)
        # Only a clear win dominates; marginal/tie keep both branches alive.
        return decision.value == "clear_win"

    def best_branch(self, noise: NoiseModel) -> BranchState | None:
        evaluated = [b for b in self.branches.values() if b.score is not None]
        if not evaluated:
            return None
        return max(evaluated, key=lambda b: b.score)

    # -- persistence ----------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "confirmation": self.confirmation.state_dict(),
            "objective_names": list(self.objective_names),
            "branches": [
                {
                    "identity": [[name, value] for name, value in branch.identity],
                    "scores": list(branch.scores),
                    "objectives": dict(branch.objectives),
                    "best_parameters": branch.best_parameters,
                    "status": str(branch.status),
                }
                for branch in self.branches.values()
            ],
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "BranchManager":
        manager = cls(
            confirmation=ConfirmationPolicy.from_state_dict(state.get("confirmation", {})),
            objective_names=tuple(state.get("objective_names", ())),
        )
        for item in state.get("branches", []):
            identity = tuple((name, value) for name, value in item.get("identity", []))
            branch = manager.branch(identity)
            branch.scores = [float(value) for value in item.get("scores", [])]
            branch.objectives = dict(item.get("objectives", {}))
            branch.best_parameters = item.get("best_parameters")
            branch.status = BranchStatus(item.get("status", BranchStatus.ACTIVE))
        return manager
