"""Adapter between the pure adaptive policy and the execution/evidence engine.

Section 3 of the redesign brief requires the search policy to be replaceable and
testable without Docker/GPU.  :mod:`llama_autotune.optimizer.adaptive.policy` is
that pure policy; this module is the thin bridge that lets it drive a real study:

* :func:`build_domain_registry` derives capability-based domains from the existing
  :class:`~llama_autotune.search_space.schema.SearchSpace` (no hardcoded grids).
* :class:`AdaptiveProposalAdapter` implements the
  :class:`~llama_autotune.optimizer.interface.ProposalEngine` shape
  (``propose``/``observe``) over ``Candidate``/``TrialOutcome``, so the policy can
  be swapped in where ``RacingOptimizer`` is used today.

The adapter never touches Docker, the database, or the scheduler: it only
translates parameter dictionaries to candidates and benchmark outcomes back into
policy evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ...search_space.schema import ParameterKind, SearchSpace
from ...types import Candidate, ProposalReason, TrialOutcome, TrialStatus
from .domains import DomainRegistry, ParameterDomain
from .policy import AdaptiveSearchPolicy

# Structural parameters that define genuinely different execution regimes and are
# cheap enough to branch over.  The full Cartesian product of every categorical
# parameter would explode the branch count, so only this curated set defines branch
# identity by default; the rest are pinned while their branch is tuned.
DEFAULT_BRANCH_PARAMETERS: tuple[str, ...] = ("split_mode", "flash_attention")

# Ordered parameters whose value is monotonically related to memory pressure.
# Used for safe OOM-boundary inference.
_RESOURCE_MONOTONE: frozenset[str] = frozenset(
    {"batch_size", "ubatch_size", "gpu_layers", "mtp_draft_tokens"}
)


def build_domain_registry(
    search_space: SearchSpace,
    *,
    branch_parameters: tuple[str, ...] | None = None,
) -> DomainRegistry:
    """Derive a :class:`DomainRegistry` from an existing search space.

    Ordered parameters with numeric bounds become line-searchable domains;
    categorical/boolean parameters become structural domains.  Only parameters in
    ``branch_parameters`` (defaulting to :data:`DEFAULT_BRANCH_PARAMETERS`,
    restricted to those actually present) define branch identity; other structural
    parameters are still recorded so they can be pinned deterministically.
    """
    registry = DomainRegistry()
    present = {spec.name for spec in search_space.parameters}
    chosen = tuple(
        name
        for name in (branch_parameters or DEFAULT_BRANCH_PARAMETERS)
        if name in present
    )
    registry.branch_parameters = chosen

    for spec in search_space.parameters:
        if spec.kind == ParameterKind.ORDERED and _is_numeric_domain(spec):
            registry.add(
                ParameterDomain(
                    name=spec.name,
                    kind="ordered",
                    values=tuple(
                        value
                        for value in spec.values
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    ),
                    lower_bound=spec.lower_bound,
                    upper_bound=spec.upper_bound,
                    quantum=spec.quantum,
                    scale=spec.scale,
                    resource_monotone=spec.name in _RESOURCE_MONOTONE,
                )
            )
        elif spec.kind in (ParameterKind.CATEGORICAL, ParameterKind.BOOLEAN):
            if not spec.values:
                continue
            registry.add(
                ParameterDomain(name=spec.name, kind="structural", values=tuple(spec.values))
            )
    return registry


def _is_numeric_domain(spec: Any) -> bool:
    return (
        spec.lower_bound is not None
        and spec.upper_bound is not None
        and all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in spec.values
        )
    )


@dataclass
class AdaptiveProposalAdapter:
    """ProposalEngine-shaped wrapper of :class:`AdaptiveSearchPolicy`.

    ``base_parameters`` carries the steady, non-tuned portion of a candidate
    (devices, visibility, model-level flags) that the search space ``normalize``
    needs to produce a valid candidate.  The adapter merges each policy proposal
    over that base before normalizing.
    """

    search_space: SearchSpace
    policy: AdaptiveSearchPolicy
    base_parameters: dict[str, Any] = field(default_factory=dict)
    _last_reason: ProposalReason = ProposalReason.ADAPTIVE_REFINEMENT

    @classmethod
    def from_search_space(
        cls,
        search_space: SearchSpace,
        *,
        branch_parameters: tuple[str, ...] | None = None,
        base_parameters: dict[str, Any] | None = None,
        start_parameters: dict[str, Any] | None = None,
        objective_names: tuple[str, ...] = (),
    ) -> "AdaptiveProposalAdapter":
        registry = build_domain_registry(
            search_space, branch_parameters=branch_parameters
        )
        policy = AdaptiveSearchPolicy(
            registry=registry,
            objective_names=objective_names,
            start_parameters=dict(start_parameters or {}),
        )
        return cls(
            search_space=search_space,
            policy=policy,
            base_parameters=dict(base_parameters or {}),
        )

    # -- ProposalEngine protocol ----------------------------------------
    def propose(self) -> Candidate | None:
        parameters = self.policy.propose()
        if parameters is None:
            return None
        reason = self._reason_for(parameters)
        merged = self.search_space.normalize({**self.base_parameters, **parameters})
        return Candidate(parameters=merged, reason=reason)

    def observe(self, candidate: Candidate, outcome: TrialOutcome) -> None:
        failure = _failure_kind(outcome.status)
        self.policy.observe(
            candidate.parameters,
            outcome.score,
            objectives=_objectives(outcome),
            failure=failure,
        )

    # -- helpers --------------------------------------------------------
    def _reason_for(self, parameters: dict[str, Any]) -> ProposalReason:
        pending = self.policy._pending
        if pending and pending.get("kind") == "seed":
            return ProposalReason.BRANCH_SEED
        return ProposalReason.ADAPTIVE_REFINEMENT

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "base_parameters": dict(self.base_parameters),
        }

    @classmethod
    def from_state_dict(
        cls, search_space: SearchSpace, state: dict[str, Any]
    ) -> "AdaptiveProposalAdapter":
        return cls(
            search_space=search_space,
            policy=AdaptiveSearchPolicy.from_state_dict(state["policy"]),
            base_parameters=dict(state.get("base_parameters", {})),
        )


def _failure_kind(status: TrialStatus) -> str | None:
    if status == TrialStatus.OOM:
        return "oom"
    if status in (
        TrialStatus.INFEASIBLE,
        TrialStatus.UNSUPPORTED,
        TrialStatus.STATICALLY_INVALID,
    ):
        return "infeasible"
    return None


def _objectives(outcome: TrialOutcome) -> dict[str, float] | None:
    """Extract a small multi-objective vector for Pareto bookkeeping."""
    if not outcome.metrics:
        return None
    prompt = [m.prompt_tps for m in outcome.metrics if m.prompt_tps]
    generation = [m.generation_tps for m in outcome.metrics if m.generation_tps]
    objectives: dict[str, float] = {}
    if prompt:
        objectives["prompt_tps"] = sum(prompt) / len(prompt)
    if generation:
        objectives["generation_tps"] = sum(generation) / len(generation)
    return objectives or None
