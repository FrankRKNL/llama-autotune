"""Top-level adaptive search policy orchestrator.

``AdaptiveSearchPolicy`` composes the pure building blocks into a complete
search strategy that operates on plain parameter dictionaries, so it can be
driven by a synthetic objective surface without any execution machinery:

    branch seeding -> prune dominated branches -> coordinate descent within the
    leading branch -> noise-aware confirmation -> convergence.

It implements the same shape as :class:`~llama_autotune.optimizer.interface.
ProposalEngine` (``propose``/``observe``), but stays decoupled from ``Candidate``
so it remains unit-testable.  The integration layer (see ``study.py``) adapts
these parameter dictionaries into real candidates.

Determinism: with a fixed evidence stream the policy produces a fixed proposal
sequence; there is no hidden randomness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .branches import BranchManager, BranchStatus
from .coordinate import CoordinateSearch, CoordinateState
from .domains import DomainRegistry, ParameterDomain
from .noise import ConfirmationPolicy, NoiseModel

Number = int | float


@dataclass
class AdaptiveSearchPolicy:
    registry: DomainRegistry
    confirmation: ConfirmationPolicy = field(default_factory=ConfirmationPolicy)
    noise: NoiseModel = field(default_factory=NoiseModel)
    objective_names: tuple[str, ...] = ()
    # Starting hint for ordered parameters (param -> value).  Optional.
    start_parameters: dict[str, Any] = field(default_factory=dict)

    branch_manager: BranchManager = field(init=False)
    _seed_queue: list[tuple] = field(default_factory=list)
    _seeded: bool = False
    _active_branch: tuple | None = None
    _coord: dict[str, CoordinateSearch] = field(default_factory=dict)
    _incumbent: dict[str, Any] = field(default_factory=dict)
    _param_order: list[str] = field(default_factory=list)
    _cursor: int = 0
    _pending: dict[str, Any] | None = None
    _done: bool = False

    def __post_init__(self) -> None:
        self.branch_manager = BranchManager(
            confirmation=self.confirmation, objective_names=self.objective_names
        )
        self._seed_queue = list(self.registry.branch_configurations())
        self._param_order = list(self.registry.ordered)

    # -- public API -----------------------------------------------------
    def propose(self) -> dict[str, Any] | None:
        if self._done:
            return None
        # Phase 1: seed every structural branch once.
        if self._seed_queue:
            config = self._seed_queue.pop(0)
            params = self._default_ordered()
            params.update(dict(config))
            self._pending = {"kind": "seed", "config": config, "params": params}
            return dict(params)

        # Phase 2: coordinate descent inside the leading active branch.
        if self._active_branch is None:
            if not self._select_active_branch():
                self._done = True
                return None

        proposal = self._next_coordinate_proposal()
        if proposal is not None:
            name, value = proposal
            params = dict(self._incumbent)
            params[name] = value
            self._pending = {"kind": "coord", "param": name, "value": value, "params": params}
            return params

        # No coordinate can move: refresh branch pruning and try switching branch.
        self.branch_manager.prune(self.noise)
        if self._select_active_branch(exclude_current=True):
            return self.propose()
        self._done = True
        return None

    def observe(
        self,
        parameters: dict[str, Any],
        score: float | None,
        *,
        objectives: dict[str, float] | None = None,
        failure: str | None = None,
    ) -> None:
        config = self._branch_identity(parameters)
        if score is not None:
            self.branch_manager.observe(config, score, objectives, parameters)

        pending = self._pending
        self._pending = None
        if pending is None:
            return

        if pending["kind"] == "seed":
            # Establish an incumbent if this seed beats what we have.
            if score is not None and not self._incumbent:
                self._incumbent = dict(parameters)
            return

        # Coordinate feedback.
        name = pending["param"]
        search = self._coord.get(name)
        if search is None:
            return
        if failure is not None:
            search.observe_failure(pending["value"], failure)
            return
        if score is None:
            return
        search.observe(pending["value"], score)
        # Adopt the value into the incumbent if it improved the branch best.
        if search.best_value is not None:
            self._incumbent[name] = search.best_value

    @property
    def done(self) -> bool:
        return self._done

    @property
    def incumbent(self) -> dict[str, Any]:
        return dict(self._incumbent)

    # -- internals ------------------------------------------------------
    def _default_ordered(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, domain in self.registry.ordered.items():
            if name in self.start_parameters:
                result[name] = domain.normalize(self.start_parameters[name])
                continue
            result[name] = self._domain_start(domain)
        return result

    def _domain_start(self, domain: ParameterDomain) -> Number:
        if domain.dynamic:
            middle = (
                domain.coordinate(domain.lower_bound) + domain.coordinate(domain.upper_bound)
            ) / 2.0
            return domain.normalize(domain.from_coordinate(middle))
        anchors = domain.coarse_values()
        return anchors[len(anchors) // 2]

    def _branch_identity(self, parameters: dict[str, Any]) -> tuple:
        names = self.registry.effective_branch_parameters()
        return tuple(sorted((name, parameters.get(name)) for name in names))

    def _select_active_branch(self, *, exclude_current: bool = False) -> bool:
        best = None
        for branch in self.branch_manager.branches.values():
            if branch.score is None or branch.status == BranchStatus.DOMINATED:
                continue
            if exclude_current and branch.key == self._active_branch:
                continue
            if best is None or branch.score > best.score:
                best = branch
        if best is None:
            return False
        if best.key == self._active_branch and self._coord:
            return True
        self._active_branch = best.key
        # Seed the incumbent with this branch's best known parameters.
        if best.best_parameters:
            self._incumbent = dict(best.best_parameters)
        else:
            base = self._default_ordered()
            base.update(dict(best.key))
            self._incumbent = base
        self._coord = {
            name: CoordinateSearch(
                domain=self._fresh_domain(name),
                practical_fraction=self.confirmation.practical_fraction,
                confirmations=self.confirmation.maximum_confirmation_runs,
            )
            for name in self._param_order
        }
        self._cursor = 0
        return True

    def _fresh_domain(self, name: str) -> ParameterDomain:
        return ParameterDomain.from_dict(self.registry.ordered[name].to_dict())

    def _next_coordinate_proposal(self) -> tuple[str, Number] | None:
        if not self._param_order:
            return None
        count = len(self._param_order)
        for _ in range(count):
            self._cursor %= count
            name = self._param_order[self._cursor]
            search = self._coord[name]
            margin = self.noise.margin(
                confidence_multiplier=self.confirmation.confidence_multiplier
            )
            proposal = search.propose(start=self._incumbent.get(name), margin=margin)
            if proposal is not None:
                return name, proposal.value
            self._cursor += 1
        return None

    # -- persistence ----------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "registry": self.registry.to_dict(),
            "confirmation": self.confirmation.state_dict(),
            "noise": self.noise.state_dict(),
            "objective_names": list(self.objective_names),
            "start_parameters": dict(self.start_parameters),
            "branch_manager": self.branch_manager.state_dict(),
            "seed_queue": [
                [[name, value] for name, value in config] for config in self._seed_queue
            ],
            "active_branch": [
                [name, value] for name, value in (self._active_branch or ())
            ],
            "incumbent": dict(self._incumbent),
            "param_order": list(self._param_order),
            "cursor": self._cursor,
            "done": self._done,
            "coord": {name: search.state_dict() for name, search in self._coord.items()},
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "AdaptiveSearchPolicy":
        policy = cls(
            registry=DomainRegistry.from_dict(state["registry"]),
            confirmation=ConfirmationPolicy.from_state_dict(state.get("confirmation", {})),
            noise=NoiseModel.from_state_dict(state.get("noise", {})),
            objective_names=tuple(state.get("objective_names", ())),
            start_parameters=dict(state.get("start_parameters", {})),
        )
        policy.branch_manager = BranchManager.from_state_dict(state.get("branch_manager", {}))
        policy._seed_queue = [
            tuple((name, value) for name, value in config)
            for config in state.get("seed_queue", [])
        ]
        active = state.get("active_branch") or []
        policy._active_branch = tuple((name, value) for name, value in active) or None
        policy._incumbent = dict(state.get("incumbent", {}))
        policy._param_order = list(state.get("param_order", []))
        policy._cursor = int(state.get("cursor", 0))
        policy._done = bool(state.get("done", False))
        policy._coord = {
            name: CoordinateSearch.from_state_dict(data)
            for name, data in state.get("coord", {}).items()
        }
        return policy
