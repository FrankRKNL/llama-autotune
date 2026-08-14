"""RacingOptimizer-shaped facade over the adaptive search policy.

:class:`AdaptiveOptimizer` lets :class:`~llama_autotune.study.StudyRunner` drive
the redesigned coarse-to-fine policy without changing its call sites.  It
implements the subset of the ``RacingOptimizer`` surface the runner touches and
keeps its bookkeeping internally consistent:

* ``propose`` / ``propose_frontier`` / ``observe`` delegate search decisions to
  :class:`AdaptiveProposalAdapter` (the pure policy).
* Scheduler hooks that only make sense for the racing breadth queue (recovery,
  promotion, comparison-frontier management) are satisfied with safe, minimal
  semantics so an adaptive study still produces a coherent incumbent and evidence
  trail.

The facade is deliberately conservative: it is an opt-in backend selected with
``optimizer.method = "adaptive"``; the historical ``racing`` method remains the
default and is untouched.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ...search_space.schema import SearchSpace
from ...types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus
from .adapter import AdaptiveProposalAdapter


@dataclass
class AdaptiveOptimizer:
    search_space: SearchSpace
    adapter: AdaptiveProposalAdapter
    config: Any = None
    evidence_protocol: str = "v0.2.2"

    # Internally-consistent bookkeeping consumed by the runner/reporting.
    completed: list[tuple[Candidate, TrialOutcome]] = field(default_factory=list)
    observed_trial_ids: set[int] = field(default_factory=set)
    queue: deque = field(default_factory=deque)
    finalist_pool: list[Candidate] = field(default_factory=list)
    empirical_memory_model: dict[str, Any] = field(default_factory=dict)
    _excluded: set[tuple] = field(default_factory=set)
    _max_fidelity: Fidelity = Fidelity.CORE

    @classmethod
    def from_search_space(
        cls,
        config: Any,
        search_space: SearchSpace,
        *,
        branch_parameters: tuple[str, ...] | None = None,
        base_parameters: dict[str, Any] | None = None,
        start_parameters: dict[str, Any] | None = None,
    ) -> "AdaptiveOptimizer":
        adapter = AdaptiveProposalAdapter.from_search_space(
            search_space,
            branch_parameters=branch_parameters,
            base_parameters=base_parameters,
            start_parameters=start_parameters,
            objective_names=("prompt_tps", "generation_tps"),
        )
        return cls(search_space=search_space, adapter=adapter, config=config)

    # -- proposal surface -----------------------------------------------
    def propose_frontier(self, **_: Any) -> Candidate | None:
        # The adaptive policy generates work on demand; there is no persisted
        # breadth frontier to drain first.
        return None

    def propose(
        self,
        *,
        max_fidelity: Fidelity = Fidelity.CORE,
        remaining_normalized_cost: float | None = None,
        excluded_fingerprints: set[str] | None = None,
    ) -> Candidate | None:
        self._max_fidelity = max_fidelity
        # Bounded retry: skip proposals the runner has deferred this invocation.
        for _ in range(64):
            candidate = self.adapter.propose()
            if candidate is None:
                return None
            candidate = self._with_fidelity(candidate, max_fidelity)
            if self._identity(candidate) not in self._excluded:
                return candidate
        return None

    def observe(self, candidate: Candidate, outcome: TrialOutcome) -> None:
        self.adapter.observe(candidate, outcome)
        if outcome.trial_id is not None:
            self.observed_trial_ids.add(int(outcome.trial_id))
        self.completed.append((candidate, outcome))
        self._excluded.discard(self._identity(candidate))

    # -- scheduler hooks (safe minimal semantics) -----------------------
    def prioritize_queue(self, *_: Any, **__: Any) -> dict[str, Any]:
        return {"active": False, "reason": "adaptive policy has no breadth queue"}

    def defer_budget_blocked(self, candidate: Candidate) -> None:
        self._excluded.add(self._identity(candidate))

    def recover_prerequisite_blocked(self, candidate: Candidate) -> None:
        self._excluded.add(self._identity(candidate))

    def compact_pending_branch_seeds(self) -> None:
        return None

    def protected_comparison_frontier(self, fidelity: Fidelity) -> list[tuple[str, Candidate]]:
        # Expose the best completed candidate per reason as a minimal frontier.
        best = self.best_candidate()
        if best is None:
            return []
        return [("adaptive_incumbent", best)]

    def strategic_lineage(self, candidate: Candidate) -> dict[str, Any] | None:
        return None

    def adaptive_search_summary(self) -> dict[str, Any]:
        policy = self.adapter.policy
        return {
            "method": "adaptive",
            "done": policy.done,
            "incumbent": policy.incumbent,
            "branches": [
                {
                    "identity": [[name, value] for name, value in branch.identity],
                    "status": str(branch.status),
                    "score": branch.score,
                }
                for branch in policy.branch_manager.branches.values()
            ],
            "noise": policy.noise.relative_noise,
        }

    def best_candidate(self) -> Candidate | None:
        best_candidate = None
        best_score: float | None = None
        for candidate, outcome in self.completed:
            if outcome.status != TrialStatus.COMPLETED or outcome.score is None:
                continue
            if best_score is None or outcome.score > best_score:
                best_score = outcome.score
                best_candidate = candidate
        return best_candidate

    # -- recovery / replay hooks (no-ops for the adaptive backend) ------
    def rebuild_adaptive_evidence(self, *a: Any, **k: Any) -> None:
        return None

    def recover_adaptive_frontier_refinements(self, *a: Any, **k: Any) -> None:
        return None

    def recover_corrected_promotions(self, *a: Any, **k: Any) -> None:
        return None

    def recover_objective_diversity_promotions(self, *a: Any, **k: Any) -> None:
        return None

    def recover_sequentially_pruned_diversity_continuations(self, *a: Any, **k: Any) -> None:
        return None

    def refresh_persisted_outcome(self, *a: Any, **k: Any) -> None:
        return None

    def register_persisted(self, *a: Any, **k: Any) -> None:
        return None

    def release_persisted_candidate(self, *a: Any, **k: Any) -> None:
        return None

    def reopen_persisted_trial(self, *a: Any, **k: Any) -> None:
        return None

    def proposal_fingerprint(self, candidate: Candidate) -> str:
        # The runner computes its own exclusion fingerprints; this key is only
        # used for the facade's internal defer bookkeeping.
        return repr(self._identity(candidate))

    # -- persistence ----------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "method": "adaptive",
            "adapter": self.adapter.state_dict(),
            "excluded": [list(item) for item in self._excluded],
            "observed_trial_ids": sorted(self.observed_trial_ids),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "adapter" in state:
            self.adapter = AdaptiveProposalAdapter.from_state_dict(
                self.search_space, state["adapter"]
            )
        self._excluded = {
            tuple(tuple(pair) for pair in item) for item in state.get("excluded", [])
        }
        self.observed_trial_ids = {int(value) for value in state.get("observed_trial_ids", [])}

    # -- helpers --------------------------------------------------------
    @staticmethod
    def _identity(candidate: Candidate) -> tuple:
        return tuple(sorted((key, repr(value)) for key, value in candidate.parameters.items()))

    @staticmethod
    def _with_fidelity(candidate: Candidate, fidelity: Fidelity) -> Candidate:
        return Candidate(
            parameters=candidate.parameters,
            reason=candidate.reason,
            parent_trial_id=candidate.parent_trial_id,
            fidelity=fidelity,
            diagnostic_only=candidate.diagnostic_only,
        )
