from __future__ import annotations

import math
import random
import statistics
import sys
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from ..benchmark.cache_evidence import cache_semantic_valid
from ..benchmark.workloads import planned_workload_prompt_tokens
from ..config.schema import StudyConfig
from ..optimizer.ordered_search import OrderedExplorer
from ..optimizer.promotion import ConfidenceScore, should_promote, should_prune
from ..search_space.constraints import CandidateValidator
from ..search_space.schema import ParameterKind, ParameterSpec, SearchSpace
from ..search_space.tensor_refinement import adaptive_simplex_neighbors
from ..types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus
from ..util import json_fingerprint

_SUCCESSFUL = {TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED}
_NON_EXECUTED = {
    TrialStatus.STATICALLY_INVALID,
    TrialStatus.UNSUPPORTED,
    TrialStatus.INFEASIBLE,
    TrialStatus.POLICY_INELIGIBLE,
    TrialStatus.SUPERSEDED,
}
_BRANCH_EVIDENCE = {
    TrialStatus.COMPLETED,
    TrialStatus.PROMOTED,
    TrialStatus.PRUNED,
    TrialStatus.STATICALLY_INVALID,
    TrialStatus.UNSUPPORTED,
    TrialStatus.INFEASIBLE,
    TrialStatus.POLICY_INELIGIBLE,
    TrialStatus.OOM,
    TrialStatus.THERMAL_VIOLATION,
    TrialStatus.RESOURCE_VIOLATION,
    TrialStatus.CORRECTNESS_FAILURE,
}
_REPEATABLE_REASONS = {
    ProposalReason.DRIFT_ANCHOR,
    ProposalReason.REGRESSION_VERIFICATION,
    ProposalReason.FINALIST_CONFIRMATION,
    ProposalReason.OOM_RETRY,
    ProposalReason.PARETO_CONTINUATION,
}
_MAX_PENDING_TENSOR_REFINEMENTS = 8
_MAX_PENDING_TENSOR_REFINEMENTS_PER_BRANCH = 2
_MISSING = object()

COMPARISON_EVIDENCE_PROTOCOL = "fidelity-workload-comparability-v1"
CONVERGENCE_EVIDENCE_PROTOCOL = "fresh-objective-execution-v1"
PROMOTION_ELIGIBILITY_PROTOCOL = "promotion-eligibility-v1"
STRATEGIC_LINEAGE_PROTOCOL = "strategic-lineage-v1"


@dataclass(frozen=True)
class PromotionEligibility:
    """Auditable result of the one promotion-safety predicate.

    Promotion is a scientific-evidence transition, not merely a queue operation.
    Keeping the individual checks makes recovery decisions explainable and prevents
    a migration path from silently applying a weaker set of gates than live racing.
    """

    eligible: bool
    reasons: tuple[str, ...]
    checks: dict[str, bool]
    exception_policy: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": PROMOTION_ELIGIBILITY_PROTOCOL,
            **asdict(self),
            "reasons": list(self.reasons),
        }


def expected_comparison_signature(config: StudyConfig, fidelity: Fidelity | int) -> str:
    """Return the lane in which scores are directly comparable.

    A score is meaningful only for the exact fidelity, active weighted workload
    definitions, and repetition target that produced it.  Keeping those facts in
    the signature prevents a cheap F0 score from outranking a more complete F1/F2
    score merely because their numeric scales happen to cross.
    """

    level = Fidelity(int(fidelity))
    workloads = [
        {
            "name": workload.name,
            "prompt_tokens": workload.prompt_tokens,
            "generation_tokens": workload.generation_tokens,
            "weight": workload.weight,
            "content_profile": workload.content_profile,
            "workload_type": workload.workload_type,
            "prefix_cached": workload.prefix_cached,
            "cached_prefix_tokens": workload.cached_prefix_tokens,
            "new_prompt_tokens": workload.new_prompt_tokens,
            "cache_reuse_expected": workload.cache_reuse_expected,
        }
        for workload in config.workloads
        if workload.min_fidelity <= level and workload.weight > 0
    ]
    return json_fingerprint(
        {
            "protocol": COMPARISON_EVIDENCE_PROTOCOL,
            "fidelity": int(level),
            "target_repetitions": config.benchmark.repetitions_for(level),
            "workloads": workloads,
        }
    )


def build_comparison_evidence(
    config: StudyConfig,
    fidelity: Fidelity | int,
    metrics: list[Any] | tuple[Any, ...],
    *,
    sequentially_pruned: bool = False,
    executions_skipped: int = 0,
) -> dict[str, Any]:
    """Build explicit, auditable evidence completeness metadata for a score.

    POST42 keeps this marker aligned with the scoring contract: required
    workloads fail closed, optional workloads may be absent or semantically
    unusable only when the configured comparable-weight coverage still passes.
    In particular, a cache-followup that was reclassified as full-reprocessing
    must not masquerade as valid cache evidence merely because its repetition
    rows exist.
    """

    level = Fidelity(int(fidelity))
    active = [
        workload
        for workload in config.workloads
        if workload.min_fidelity <= level and workload.weight > 0
    ]
    expected = [workload.name for workload in active]
    required_names = {workload.name for workload in active if workload.required}
    workload_by_name = {workload.name: workload for workload in active}
    target = config.benchmark.repetitions_for(level)
    observed_repetitions: dict[str, int | None] = {}
    semantically_unusable_required: list[str] = []
    semantically_unusable_optional: list[str] = []
    observed_weight = 0.0
    for metric in metrics:
        name = getattr(metric, "workload", None)
        if name not in workload_by_name:
            continue
        workload = workload_by_name[str(name)]
        raw = getattr(metric, "raw", {})
        semantic_valid = True
        if workload.cache_reuse_expected:
            evidence = raw.get("cache_evidence") if isinstance(raw, dict) else None
            semantic_valid = cache_semantic_valid(
                evidence if isinstance(evidence, dict) else None
            )
        if not semantic_valid:
            target_list = (
                semantically_unusable_required
                if workload.required
                else semantically_unusable_optional
            )
            target_list.append(str(name))
            continue
        repetitions = raw.get("_measurement_runs") if isinstance(raw, dict) else None
        observed_repetitions[str(name)] = (
            int(repetitions)
            if isinstance(repetitions, int) and not isinstance(repetitions, bool)
            else None
        )
        observed_weight += float(workload.weight)

    missing_required = sorted(required_names - set(observed_repetitions))
    missing_optional = sorted(
        set(expected) - required_names - set(observed_repetitions)
    )
    undersampled_required = {
        name: repetitions
        for name, repetitions in observed_repetitions.items()
        if name in required_names
        and repetitions is not None
        and repetitions < target
    }
    undersampled_optional = {
        name: repetitions
        for name, repetitions in observed_repetitions.items()
        if name not in required_names
        and repetitions is not None
        and repetitions < target
    }
    total_weight = sum(float(workload.weight) for workload in active)
    coverage = observed_weight / total_weight if total_weight > 0 else 0.0
    minimum_coverage = float(
        config.benchmark.minimum_comparable_workload_coverage
    )
    coverage_ok = coverage + 1e-12 >= minimum_coverage
    complete = (
        not sequentially_pruned
        and not missing_required
        and not undersampled_required
        and coverage_ok
    )
    reason = None
    if sequentially_pruned:
        reason = "sequential-pruning-left-partial-evidence"
    elif missing_required:
        reason = "missing-required-weighted-workloads"
    elif undersampled_required:
        reason = "incomplete-required-repetition-set"
    elif not coverage_ok:
        reason = "insufficient-comparable-workload-coverage"
    return {
        "protocol": COMPARISON_EVIDENCE_PROTOCOL,
        "comparable": complete,
        "fidelity": int(level),
        "workload_signature": expected_comparison_signature(config, level),
        "workloads": expected,
        "required_workloads": sorted(required_names),
        "optional_workloads": sorted(set(expected) - required_names),
        "target_repetitions": target,
        "observed_repetitions": observed_repetitions,
        "missing_required_workloads": missing_required,
        "missing_optional_workloads": missing_optional,
        "semantically_unusable_required_workloads": sorted(
            set(semantically_unusable_required)
        ),
        "semantically_unusable_optional_workloads": sorted(
            set(semantically_unusable_optional)
        ),
        "undersampled_required_workloads": undersampled_required,
        "undersampled_optional_workloads": undersampled_optional,
        "comparable_workload_coverage": coverage,
        "minimum_comparable_workload_coverage": minimum_coverage,
        "executions_skipped": max(0, int(executions_skipped)),
        "reason": reason,
    }


def comparison_evidence_signature(
    config: StudyConfig,
    fidelity: Fidelity | int | None,
    resource_summary: dict[str, Any] | None,
    *,
    status: TrialStatus | str | None = None,
) -> str | None:
    """Return a comparable lane signature, or ``None`` for partial evidence.

    Explicit post24 metadata is validated fail-closed.  Legacy studies remain
    resumable: an unmarked outcome is treated as complete unless its durable
    sequential-pruning record says it was cut short.  Reconciliation writes the
    explicit marker before rebuilding optimizer evidence.
    """

    resource = resource_summary if isinstance(resource_summary, dict) else {}
    marker = resource.get("comparison_evidence")
    if isinstance(marker, dict):
        if marker.get("protocol") != COMPARISON_EVIDENCE_PROTOCOL:
            return None
        if marker.get("comparable") is not True:
            return None
        marker_fidelity = marker.get("fidelity")
        if not isinstance(marker_fidelity, int) or isinstance(marker_fidelity, bool):
            return None
        if fidelity is not None and marker_fidelity != int(fidelity):
            return None
        expected = expected_comparison_signature(config, marker_fidelity)
        if marker.get("workload_signature") != expected:
            return None
        return expected

    sequential = resource.get("sequential_pruning")
    if isinstance(sequential, dict) and bool(sequential.get("pruned")):
        return None
    if status is not None:
        parsed_status = status if isinstance(status, TrialStatus) else TrialStatus(str(status))
        if parsed_status is TrialStatus.PRUNED:
            # A PRUNED row without a sequential marker is a legitimate completed
            # race outcome (for example an optimizer confidence prune).
            pass
    if fidelity is None:
        # Compatibility lane for in-memory legacy/test outcomes. Persisted rows
        # always provide fidelity and are explicitly marked during reconciliation.
        return "legacy-unscoped-complete-evidence"
    return expected_comparison_signature(config, fidelity)


def has_current_comparison_evidence_marker(
    config: StudyConfig,
    fidelity: Fidelity | int,
    resource_summary: dict[str, Any] | None,
) -> bool:
    resource = resource_summary if isinstance(resource_summary, dict) else {}
    marker = resource.get("comparison_evidence")
    return (
        isinstance(marker, dict)
        and marker.get("protocol") == COMPARISON_EVIDENCE_PROTOCOL
        and isinstance(marker.get("comparable"), bool)
        and marker.get("fidelity") == int(fidelity)
        and marker.get("workload_signature")
        == expected_comparison_signature(config, fidelity)
    )


def trial_comparison_signature(config: StudyConfig, trial: dict[str, Any]) -> str | None:
    return comparison_evidence_signature(
        config,
        int(trial["fidelity"]),
        dict(trial.get("resource", {})),
        status=str(trial.get("status")),
    )


def convergence_evidence_marker(
    resource_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    """Normalize the durable fresh-measurement marker used by convergence gates.

    A scored trial row is not automatically a new statistical observation.  A
    regression/finalist confirmation may reuse compatible workload executions; if
    no fresh objective workload was measured, counting that row again inflates both
    minimum-evidence and no-improvement patience.

    POST36 persists an explicit marker.  The compatibility fallback also understands
    POST35's ``workload_reuse`` summary, so existing reuse-only confirmation rows are
    excluded immediately without deleting or rewriting their valid measurements.
    """

    resource = resource_summary if isinstance(resource_summary, dict) else {}
    marker = resource.get("convergence_evidence")
    if (
        isinstance(marker, dict)
        and marker.get("protocol") == CONVERGENCE_EVIDENCE_PROTOCOL
    ):
        raw_count = marker.get("fresh_objective_executions", 0)
        try:
            count = max(0, int(raw_count))
        except (TypeError, ValueError):
            count = 0
        return {
            "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
            "fresh_objective_executions": count,
            "eligible": bool(marker.get("eligible")) and count > 0,
            "source": str(marker.get("source") or "persisted-marker"),
        }

    reuse = resource.get("workload_reuse")
    if isinstance(reuse, dict):
        if "new_objective_executions_added" in reuse:
            raw_count = reuse.get("new_objective_executions_added", 0)
            source = "workload-reuse-objective-count"
        elif "new_executions_added" in reuse:
            # POST35 compatibility.  In the affected study every reuse-only
            # regression row has an exact zero here.  Positive legacy values are
            # conservatively accepted until DB-aware migration can classify the
            # workload type precisely.
            raw_count = reuse.get("new_executions_added", 0)
            source = "post35-workload-reuse-fallback"
        else:
            raw_count = None
            source = "legacy-unmarked"
        if raw_count is not None:
            try:
                count = max(0, int(raw_count))
            except (TypeError, ValueError):
                count = 0
            return {
                "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
                "fresh_objective_executions": count,
                "eligible": count > 0,
                "source": source,
            }

    # Truly old studies predate workload reuse accounting.  Preserve their valid
    # successful measurements rather than retroactively erasing them.
    return {
        "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
        "fresh_objective_executions": 1,
        "eligible": True,
        "source": "legacy-unmarked-assumed-fresh",
    }


def has_fresh_convergence_evidence(
    resource_summary: dict[str, Any] | None,
) -> bool:
    return bool(convergence_evidence_marker(resource_summary).get("eligible"))


def has_current_convergence_evidence_marker(
    resource_summary: dict[str, Any] | None,
) -> bool:
    resource = resource_summary if isinstance(resource_summary, dict) else {}
    marker = resource.get("convergence_evidence")
    return (
        isinstance(marker, dict)
        and marker.get("protocol") == CONVERGENCE_EVIDENCE_PROTOCOL
        and isinstance(marker.get("eligible"), bool)
        and isinstance(marker.get("fresh_objective_executions"), int)
        and not isinstance(marker.get("fresh_objective_executions"), bool)
    )


def trial_has_fresh_convergence_evidence(trial: dict[str, Any]) -> bool:
    return has_fresh_convergence_evidence(dict(trial.get("resource", {})))


def assess_promotion_eligibility(
    config: StudyConfig,
    candidate: Candidate,
    outcome: TrialOutcome,
    *,
    exception_policy: str | None = None,
) -> PromotionEligibility:
    """Apply the authoritative evidence gate for every promotion path.

    ``pareto-recovery-from-balanced-prune`` is the sole supported exception.  It
    permits a *completed-evidence* PRUNED row to continue because balanced-score
    pruning is not a safety failure.  It does not waive comparability, freshness,
    correctness/contamination, sentinel, environment, or qualification checks.
    """

    resource = (
        outcome.resource_summary
        if isinstance(outcome.resource_summary, dict)
        else {}
    )
    allowed_statuses = {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
    if exception_policy == "pareto-recovery-from-balanced-prune":
        allowed_statuses.add(TrialStatus.PRUNED)

    status_ok = outcome.status in allowed_statuses
    score_ok = (
        isinstance(outcome.score, (int, float))
        and not isinstance(outcome.score, bool)
        and math.isfinite(float(outcome.score))
    )
    comparable = (
        comparison_evidence_signature(
            config,
            candidate.fidelity,
            resource,
            status=outcome.status,
        )
        is not None
    )
    fresh = has_fresh_convergence_evidence(resource)

    sentinel = resource.get("long_context_sentinel", {})
    sentinel_clear = not (
        isinstance(sentinel, dict)
        and bool(sentinel.get("incumbent_pending_sentinel", False))
    )
    disqualifications = resource.get("disqualifications", [])
    no_disqualifications = not (
        isinstance(disqualifications, (list, tuple)) and disqualifications
    )
    gpu_interference = resource.get("gpu_interference", {})
    uncontaminated = not (
        isinstance(gpu_interference, dict)
        and bool(gpu_interference.get("contaminated", False))
    )
    correctness = resource.get("correctness", {})
    correctness_ok = not (
        isinstance(correctness, dict)
        and correctness.get("passed") is False
    ) and resource.get("correctness_passed") is not False
    not_excluded = not bool(resource.get("promotion_excluded", False))

    environment = resource.get("evidence_environment", {})
    environment_compatible = not (
        isinstance(environment, dict)
        and environment.get("compatible") is False
    ) and resource.get("environment_compatible") is not False

    explicit_policy = resource.get("promotion_policy", {})
    explicit_qualification_required = (
        isinstance(explicit_policy, dict)
        and bool(explicit_policy.get("qualification_required", False))
    )
    # F4/near-full is the first fidelity whose score contract contains the
    # near-full qualification workload.  Earlier fidelities deliberately remain
    # experimental and cannot use the generic ``qualified`` bit as a promotion
    # gate; their explicit long-context sentinel state is checked above.
    qualification_required = (
        candidate.fidelity >= Fidelity.NEAR_FULL
        or explicit_qualification_required
    )
    qualification_ok = not qualification_required or bool(outcome.qualified)
    fidelity_allows_promotion = candidate.fidelity < Fidelity.CONFIRMATION
    ordinary_candidate = (
        not candidate.diagnostic_only
        and candidate.reason != ProposalReason.DRIFT_ANCHOR
    )

    checks = {
        "successful_status": status_ok,
        "finite_score": score_ok,
        "comparable_evidence": comparable,
        "fresh_objective_evidence": fresh,
        "sentinel_clear": sentinel_clear,
        "no_disqualifications": no_disqualifications,
        "correctness_clear": correctness_ok,
        "contamination_clear": uncontaminated,
        "environment_compatible": environment_compatible,
        "not_explicitly_excluded": not_excluded,
        "qualification_satisfied": qualification_ok,
        "fidelity_allows_promotion": fidelity_allows_promotion,
        "ordinary_candidate": ordinary_candidate,
    }
    reasons = tuple(name for name, passed in checks.items() if not passed)
    return PromotionEligibility(
        eligible=not reasons,
        reasons=reasons,
        checks=checks,
        exception_policy=exception_policy,
    )


def convergence_lane_statistics(
    config: StudyConfig,
    trials: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    meaningful_fraction: float,
) -> dict[str, dict[str, Any]]:
    """Reconstruct lane-local convergence evidence from durable trial rows.

    Patience is only meaningful inside a lane whose scores are directly comparable.
    Keeping the count, best score, and stagnation counter together prevents the
    post25 failure mode where ``max(no_improvement_by_evidence)`` could let one
    stale lane open the global stop gate while a higher-fidelity lane was improving.
    """

    threshold = 1.0 + max(0.0, float(meaningful_fraction))
    result: dict[str, dict[str, Any]] = {}
    for trial in sorted(trials, key=lambda item: int(item.get("id", -1))):
        try:
            status = TrialStatus(str(trial.get("status")))
        except ValueError:
            continue
        score = trial.get("score")
        if bool(trial.get("diagnostic_only")):
            continue
        if (
            status not in _SUCCESSFUL
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(float(score))
            or not trial_has_fresh_convergence_evidence(trial)
        ):
            continue
        signature = trial_comparison_signature(config, trial)
        if signature is None:
            continue
        fidelity = int(trial.get("fidelity", int(Fidelity.SMOKE)))
        lane = result.setdefault(
            signature,
            {
                "signature": signature,
                "fidelity": fidelity,
                "informative": 0,
                "best_score": None,
                "without_improvement": 0,
            },
        )
        lane["fidelity"] = max(int(lane["fidelity"]), fidelity)
        lane["informative"] = int(lane["informative"]) + 1
        previous = lane["best_score"]
        numeric_score = float(score)
        if previous is None or numeric_score > float(previous) * threshold:
            lane["best_score"] = numeric_score
            lane["without_improvement"] = 0
        else:
            lane["without_improvement"] = int(lane["without_improvement"]) + 1
    return result


def select_convergence_lane(
    lane_statistics: dict[str, dict[str, Any]],
    *,
    minimum_trials: int,
) -> dict[str, Any] | None:
    """Select the strongest lane eligible to govern phase convergence.

    A lane must independently contain ``minimum_trials`` comparable observations.
    Among eligible lanes we prefer the highest fidelity, then the one with the most
    evidence. Sparse auxiliary/promotion lanes can therefore neither force an early
    stop nor block the main search lane forever.
    """

    eligible = [
        lane
        for lane in lane_statistics.values()
        if int(lane.get("informative", 0)) >= max(0, int(minimum_trials))
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda lane: (
            int(lane.get("fidelity", -1)),
            int(lane.get("informative", 0)),
            str(lane.get("signature", "")),
        ),
    )


class RacingOptimizer:
    """Deterministic conditional explorer with multi-fidelity promotion."""

    def __init__(
        self,
        config: StudyConfig,
        search_space: SearchSpace,
        validator: CandidateValidator,
        *,
        historical_priors: list[Candidate] | None = None,
    ) -> None:
        self.config = config
        self.search_space = search_space
        self.validator = validator
        self.rng = random.Random(config.study.seed)
        self.queue: deque[Candidate] = deque(
            [*self._initial_candidates(), *(historical_priors or [])]
        )
        self.finalist_pool: list[Candidate] = []
        self.seen: set[str] = set()
        self.completed: list[tuple[Candidate, TrialOutcome]] = []
        self.observed_trial_ids: set[int] = set()
        self.empirical_memory_model: dict[str, Any] = {"oom_failures": []}
        self.anchor_scores: list[float] = []
        self.drift_events: list[dict[str, Any]] = []
        self.ordered_explorers: dict[str, OrderedExplorer] = {}
        self.ordered_bases: dict[str, dict[str, Any]] = {}
        self.ordered_metadata: dict[str, dict[str, Any]] = {}
        self.adaptive_lanes: dict[str, str] = {}
        # Durable scientific branch identity.  Queue reasons describe the current
        # scheduling action; they are not lineage, and may legitimately change at
        # every fidelity.  This map is persisted independently of queue reasons.
        self.strategic_lineages: dict[str, dict[str, Any]] = {}
        self.evidence_protocol: str | None = None
        self.trials_since_anchor = 0

    def promotion_eligibility(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
        *,
        exception_policy: str | None = None,
    ) -> PromotionEligibility:
        return assess_promotion_eligibility(
            self.config,
            candidate,
            outcome,
            exception_policy=exception_policy,
        )

    def propose(
        self,
        *,
        max_fidelity: Fidelity = Fidelity.NEAR_FULL,
        remaining_normalized_cost: float | None = None,
        excluded_fingerprints: set[str] | None = None,
    ) -> Candidate | None:
        self.prioritize_queue(
            max_fidelity=max_fidelity,
            remaining_normalized_cost=remaining_normalized_cost,
        )
        if not self.queue and self.finalist_pool:
            self.rng.shuffle(self.finalist_pool)
            self.queue.extend(self.finalist_pool)
            self.finalist_pool.clear()
        deferred: deque[Candidate] = deque()
        excluded = excluded_fingerprints or set()
        while self.queue:
            candidate = self.queue.popleft()
            if candidate.fidelity > max_fidelity:
                deferred.append(candidate)
                continue
            fingerprint = _candidate_fingerprint(candidate)
            if fingerprint in excluded:
                deferred.append(candidate)
                continue
            repeatable = candidate.reason in _REPEATABLE_REASONS
            if not repeatable and fingerprint in self.seen:
                continue
            if not repeatable:
                self.seen.add(fingerprint)
            if self.validator.validate(candidate).valid:
                self.queue.extendleft(reversed(deferred))
                return candidate
        self.queue.extend(deferred)
        if self.finalist_pool:
            eligible = [
                candidate for candidate in self.finalist_pool if candidate.fidelity <= max_fidelity
            ]
            if eligible:
                self.finalist_pool = [
                    candidate
                    for candidate in self.finalist_pool
                    if candidate.fidelity > max_fidelity
                ]
                self.rng.shuffle(eligible)
                self.queue.extend(eligible)
                return self.propose(
                    max_fidelity=max_fidelity,
                    remaining_normalized_cost=remaining_normalized_cost,
                    excluded_fingerprints=excluded,
                )
        for _ in range(100):
            base = self._choose_parent_parameters()
            parameters = self.search_space.sample(self.rng, base)
            changed = sum(
                1 for key in set(base) | set(parameters) if base.get(key) != parameters.get(key)
            )
            if changed >= 2:
                reason = ProposalReason.INTERACTION_TEST
            elif self.completed:
                reason = ProposalReason.LOCAL_NEIGHBOR
            else:
                reason = ProposalReason.RANDOM_EXPLORATION
            candidate = Candidate(
                parameters=parameters,
                reason=reason,
                fidelity=Fidelity.SMOKE,
            )
            fingerprint = _candidate_fingerprint(candidate)
            # post30: exclusions are a proposal-wide contract, not merely a queue
            # filter.  post29 honored them for queued/finalist work but forgot the
            # random-exploration fallback, allowing a just-deferred candidate to be
            # synthesized again indefinitely.
            if fingerprint in excluded:
                continue
            if fingerprint in self.seen:
                continue
            self.seen.add(fingerprint)
            if self.validator.validate(candidate).valid:
                return candidate
        return None

    def reconcile_persisted_frontier(self) -> dict[str, int]:
        """Normalize restored pending work before a resumed scheduling pass.

        post29 could persist thousands of copies of a temporarily budget-blocked
        candidate and could also leave a pending candidate fingerprint in ``seen``.
        The durable queue is authoritative for *pending* work: if a non-repeatable
        candidate is still queued, a stale seen marker must not make it unreachable.
        Exact completed/reused work is still rejected later by the study database.
        """
        before = len(self.queue)
        pending_fingerprints = {
            _candidate_fingerprint(candidate)
            for candidate in self.queue
            if candidate.reason not in _REPEATABLE_REASONS
        }
        stale_seen = len(self.seen.intersection(pending_fingerprints))
        self.seen.difference_update(pending_fingerprints)

        retained: deque[Candidate] = deque()
        fingerprints: set[str] = set()
        duplicate_drops = 0
        for candidate in self.queue:
            fingerprint = _candidate_fingerprint(candidate)
            if candidate.reason not in _REPEATABLE_REASONS and fingerprint in fingerprints:
                duplicate_drops += 1
                continue
            retained.append(candidate)
            if candidate.reason not in _REPEATABLE_REASONS:
                fingerprints.add(fingerprint)
        self.queue = retained
        return {
            "before": before,
            "after": len(self.queue),
            "dropped_duplicates": duplicate_drops,
            "cleared_stale_seen": stale_seen,
        }

    def _release_eligible_finalists(
        self,
        *,
        max_fidelity: Fidelity,
    ) -> int:
        """Release earned near-full finalists into the active priority queue.

        POST44 kept NEAR_FULL promotions in ``finalist_pool`` until the ordinary
        queue became empty.  A long adaptive/breadth tail could therefore consume
        the phase budget before an already-earned near-full qualification was ever
        considered.  POST45 makes the pool a holding area only for fidelity that is
        not yet eligible in the current phase.  Once eligible, finalists join the
        normal queue and are ordered by the existing safety/comparison-aware
        information-priority scheduler.
        """
        if (
            not self.config.optimizer.prioritize_near_full_finalists
            or not self.finalist_pool
        ):
            return 0

        existing = {_candidate_fingerprint(candidate) for candidate in self.queue}
        retained: list[Candidate] = []
        released = 0
        for candidate in self.finalist_pool:
            if candidate.fidelity > max_fidelity:
                retained.append(candidate)
                continue
            fingerprint = _candidate_fingerprint(candidate)
            if fingerprint in existing:
                # The active queue is authoritative for duplicate pending work.
                continue
            self.queue.append(candidate)
            existing.add(fingerprint)
            released += 1
        self.finalist_pool = retained
        return released

    def propose_frontier(
        self,
        *,
        max_fidelity: Fidelity = Fidelity.NEAR_FULL,
        remaining_normalized_cost: float | None = None,
        excluded_fingerprints: set[str] | None = None,
    ) -> Candidate | None:
        """Return only already-persisted frontier work; never synthesize fallback work.

        This is the work-conserving primitive used by post31.  A resumed study must
        deterministically drain/skip its durable queue before random/adaptive fallback
        generation is allowed to run.
        """
        self.prioritize_queue(
            max_fidelity=max_fidelity,
            remaining_normalized_cost=remaining_normalized_cost,
            durable_pending_authoritative=True,
        )
        excluded = excluded_fingerprints or set()
        deferred: deque[Candidate] = deque()
        while self.queue:
            candidate = self.queue.popleft()
            if candidate.fidelity > max_fidelity:
                deferred.append(candidate)
                continue
            fingerprint = _candidate_fingerprint(candidate)
            if fingerprint in excluded:
                deferred.append(candidate)
                continue
            repeatable = candidate.reason in _REPEATABLE_REASONS
            if not repeatable and fingerprint in self.seen:
                # A queued candidate can carry a stale provisional seen marker after
                # an interrupted/deferred run.  Pending frontier work wins; the DB
                # layer still prevents re-running completed exact duplicates.
                self.seen.discard(fingerprint)
            if not repeatable:
                self.seen.add(fingerprint)
            if self.validator.validate(candidate).valid:
                self.queue.extendleft(reversed(deferred))
                return candidate
        self.queue.extend(deferred)
        return None

    def proposal_fingerprint(self, candidate: Candidate) -> str:
        """Return the optimizer's durable proposal identity for ``candidate``.

        The StudyRunner also has an execution/configuration fingerprint used for
        SQLite reuse and artifact identity.  Those fingerprints intentionally
        describe different layers and are *not interchangeable*.  Scheduler
        exclusion sets must use this optimizer identity because ``propose`` and
        ``propose_frontier`` compare against the same namespace.
        """
        return _candidate_fingerprint(candidate)

    def defer_budget_blocked(self, candidate: Candidate) -> None:
        """Return a caller-rejected proposal to the durable search frontier.

        ``propose`` marks non-repeatable candidates as seen when it hands them to
        the study runner.  Budget admission happens one layer later because exact
        reuse and sentinel reservations live in the study/database layer.  When a
        candidate is temporarily unaffordable, undo that provisional seen mark and
        requeue it.  The caller supplies its fingerprint through
        ``excluded_fingerprints`` on subsequent proposals for the rest of the phase,
        so cheaper work can pass it without losing the candidate for a later phase.
        """
        fingerprint = _candidate_fingerprint(candidate)
        if candidate.reason not in _REPEATABLE_REASONS:
            self.seen.discard(fingerprint)
        self.queue.append(candidate)

    def recover_prerequisite_blocked(self, candidate: Candidate) -> bool:
        """Return a scheduler-invalid prerequisite-blocked candidate to the frontier.

        A candidate may have been handed out and marked ``seen`` before a later
        StudyRunner/database prerequisite check discovered that its same-fidelity
        baseline was missing.  Recovery must release that provisional identity and
        enqueue it exactly once; post38 queue ordering will then keep it behind the
        pending canonical baseline.
        """
        fingerprint = _candidate_fingerprint(candidate)
        self.seen.discard(fingerprint)
        return self._enqueue_unique(candidate)

    def observe(self, candidate: Candidate, outcome: TrialOutcome) -> None:
        if outcome.trial_id is not None and outcome.trial_id in self.observed_trial_ids:
            return
        if outcome.trial_id is not None:
            self.observed_trial_ids.add(outcome.trial_id)
        if outcome.status == TrialStatus.OOM:
            if candidate.reason == ProposalReason.OOM_RETRY:
                # A second cleanly reproduced capacity OOM is strong enough to
                # become a learned memory boundary.  A first OOM is treated as
                # potentially transient and gets one bounded confirmation retry.
                outcome.resource_summary["oom_confirmed"] = True
                self._record_oom(candidate, outcome)
            else:
                outcome.resource_summary["oom_confirmed"] = False
                outcome.resource_summary["oom_retry_scheduled"] = True
                self.queue.appendleft(
                    Candidate(
                        parameters=dict(candidate.parameters),
                        reason=ProposalReason.OOM_RETRY,
                        parent_trial_id=outcome.trial_id,
                        fidelity=candidate.fidelity,
                        diagnostic_only=candidate.diagnostic_only,
                    )
                )
        self._observe_anchor(candidate, outcome)
        self._observe_ordered(candidate, outcome)
        self._observe_tensor_split(candidate, outcome)
        fresh_objective_evidence = self._has_fresh_objective_evidence(outcome)
        if outcome.status not in _NON_EXECUTED and fresh_objective_evidence:
            self.trials_since_anchor += 1
        eligibility = self.promotion_eligibility(candidate, outcome)
        outcome.resource_summary["promotion_eligibility"] = eligibility.to_dict()
        lineage = self._ensure_strategic_lineage(candidate, outcome)
        if eligibility.eligible:
            if (
                self._is_effective_baseline(candidate)
                or outcome.status == TrialStatus.PROMOTED
            ):
                promoted, pruned = True, False
            else:
                incumbent = self._incumbent(candidate.fidelity)
                confidence = _confidence(outcome)
                incumbent_confidence = _confidence(incumbent[1]) if incumbent else None
                diversity_winner = self._is_diversity_winner(outcome, candidate.fidelity)
                practical_fraction = self.config.optimizer.practical_improvement_percent / 100
                pruned = (
                    not diversity_winner
                    and incumbent_confidence is not None
                    and should_prune(
                        confidence,
                        incumbent_confidence,
                        practical_fraction=practical_fraction,
                        minimum_repetitions=(
                            self.config.optimizer.minimum_repetitions_for_prune
                        ),
                    )
                )
                promoted = not pruned and (
                    incumbent_confidence is None
                    or should_promote(
                        confidence,
                        incumbent_confidence,
                        practical_fraction=practical_fraction,
                        diversity_winner=diversity_winner,
                    )
                )
            if promoted:
                outcome.status = TrialStatus.PROMOTED
                next_reason = self._promotion_reason(candidate, outcome)
                promoted_candidate = Candidate(
                    parameters=candidate.parameters,
                    reason=next_reason,
                    parent_trial_id=outcome.trial_id,
                    fidelity=Fidelity(int(candidate.fidelity) + 1),
                    diagnostic_only=candidate.diagnostic_only,
                )
                if promoted_candidate.fidelity == Fidelity.NEAR_FULL:
                    self.finalist_pool.append(promoted_candidate)
                else:
                    self.queue.append(promoted_candidate)
                self._propagate_strategic_lineage(
                    candidate,
                    promoted_candidate,
                    outcome,
                    lineage=lineage,
                )
            elif pruned:
                outcome.status = TrialStatus.PRUNED
        self.completed.append((candidate, outcome))
        if (
            outcome.status not in _NON_EXECUTED
            and fresh_objective_evidence
            and self.trials_since_anchor >= self.config.optimizer.anchor_every_trials
        ):
            self.queue.append(
                Candidate(
                    parameters=dict(self.config.baseline),
                    reason=ProposalReason.DRIFT_ANCHOR,
                    fidelity=Fidelity.SMOKE,
                )
            )
            self.trials_since_anchor = 0

    def register_persisted(self, candidate: Candidate) -> None:
        """Prevent re-execution when reconciling the database after a crash."""
        if candidate.reason != ProposalReason.DRIFT_ANCHOR:
            self.seen.add(_candidate_fingerprint(candidate))

    def reopen_persisted_trial(self, trial_id: int) -> Candidate | None:
        """Remove a legacy terminal observation before resuming the same trial.

        Candidate identity remains registered because the trial is resumed directly
        from durable storage rather than proposed again.  Queue order and RNG state
        are deliberately untouched.
        """

        matches = [
            (index, candidate)
            for index, (candidate, outcome) in enumerate(self.completed)
            if outcome.trial_id == trial_id
        ]
        if len(matches) > 1:
            raise ValueError(
                f"optimizer state contains duplicate outcomes for trial {trial_id}"
            )
        self.observed_trial_ids.discard(trial_id)
        if not matches:
            return None
        index, candidate = matches[0]
        del self.completed[index]
        self.register_persisted(candidate)
        return candidate

    def release_persisted_candidate(self, candidate: Candidate) -> bool:
        """Release a never-executed superseded identity when no durable copy remains."""

        fingerprint = _candidate_fingerprint(candidate)
        represented = any(
            _candidate_fingerprint(other) == fingerprint
            for other, _outcome in self.completed
        ) or any(
            _candidate_fingerprint(other) == fingerprint
            for other in [*self.queue, *self.finalist_pool]
        )
        if represented or fingerprint not in self.seen:
            return False
        self.seen.remove(fingerprint)
        return True

    def refresh_persisted_outcome(
        self,
        trial_id: int,
        *,
        resource_summary: dict[str, Any] | None = None,
        score: float | None | object = _MISSING,
        status: TrialStatus | str | None = None,
        qualified: bool | None = None,
    ) -> bool:
        """Refresh derived evidence without replaying proposal side effects."""
        for _candidate, outcome in self.completed:
            if outcome.trial_id == trial_id:
                if resource_summary is not None:
                    outcome.resource_summary = dict(resource_summary)
                if score is not _MISSING:
                    outcome.score = None if score is None else float(score)
                if status is not None:
                    outcome.status = (
                        status if isinstance(status, TrialStatus) else TrialStatus(status)
                    )
                if qualified is not None:
                    outcome.qualified = bool(qualified)
                return True
        return False

    def rebuild_adaptive_evidence(
        self,
        *,
        discard_stale_queue: bool = False,
    ) -> dict[str, int]:
        """Replay corrected durable outcomes into fresh ordered explorers.

        Derived-score migrations can change every utility without changing candidate
        identity. Completed outcomes and RNG state remain durable, while utilities,
        synthetic objective lanes, and proposals derived from them are rebuilt.
        """
        dropped_queue = 0
        dropped_finalists = 0
        dropped_lanes = 0
        if discard_stale_queue:
            derived_reasons = {
                ProposalReason.ADAPTIVE_REFINEMENT,
                ProposalReason.ADAPTIVE_INTERACTION,
                ProposalReason.ORDERED_NEIGHBOR,
                ProposalReason.OUTWARD_PROBE,
                ProposalReason.LOCAL_NEIGHBOR,
                ProposalReason.INTERACTION_TEST,
                ProposalReason.TENSOR_SPLIT_REFINEMENT,
                ProposalReason.RANDOM_EXPLORATION,
                ProposalReason.PROMOTION,
                ProposalReason.FINALIST_CONFIRMATION,
                ProposalReason.PARETO_DIVERSIFICATION,
                ProposalReason.PARETO_CONTINUATION,
                ProposalReason.REGRESSION_VERIFICATION,
            }
            stale_candidates = [
                candidate
                for candidate in [*self.queue, *self.finalist_pool]
                if candidate.reason in derived_reasons
            ]
            retained = deque(
                candidate for candidate in self.queue if candidate.reason not in derived_reasons
            )
            dropped_queue = len(self.queue) - len(retained)
            self.queue = retained
            retained_finalists = [
                candidate
                for candidate in self.finalist_pool
                if candidate.reason not in derived_reasons
            ]
            dropped_finalists = len(self.finalist_pool) - len(retained_finalists)
            self.finalist_pool = retained_finalists
            dropped_lanes = len(self.adaptive_lanes)
            self.adaptive_lanes.clear()
            completed_fingerprints = {
                _candidate_fingerprint(candidate)
                for candidate, _outcome in self.completed
                if candidate.reason != ProposalReason.DRIFT_ANCHOR
            }
            for candidate in stale_candidates:
                fingerprint = _candidate_fingerprint(candidate)
                if fingerprint not in completed_fingerprints:
                    self.seen.discard(fingerprint)
        self.ordered_explorers.clear()
        self.ordered_bases.clear()
        self.ordered_metadata.clear()
        if discard_stale_queue:
            self.anchor_scores.clear()
            self.drift_events.clear()
            for _candidate, outcome in self.completed:
                outcome.resource_summary.pop("anchor_drift", None)
            for candidate, outcome in sorted(
                self.completed,
                key=lambda item: (
                    item[1].trial_id if item[1].trial_id is not None else -1
                ),
            ):
                self._observe_anchor(candidate, outcome, enqueue=False)
        replayed = 0
        for candidate, outcome in self.completed:
            before = sum(
                len(scores)
                for explorer in self.ordered_explorers.values()
                for scores in explorer.observations.values()
            )
            self._observe_ordered(candidate, outcome, enqueue=False)
            after = sum(
                len(scores)
                for explorer in self.ordered_explorers.values()
                for scores in explorer.observations.values()
            )
            if after > before:
                replayed += 1
        return {
            "outcomes": replayed,
            "dimensions": len(self.ordered_explorers),
            "dropped_stale_proposals": dropped_queue,
            "dropped_stale_finalists": dropped_finalists,
            "dropped_adaptive_lanes": dropped_lanes,
            "rebuilt_anchor_scores": len(self.anchor_scores),
            "rebuilt_drift_events": len(self.drift_events),
        }

    def recover_corrected_promotions(
        self,
        *,
        max_fidelity: Fidelity,
    ) -> list[dict[str, Any]]:
        """Seed baseline calibration and corrected incumbents after score migration."""

        existing = {
            _candidate_fingerprint(candidate)
            for candidate in [*self.queue, *self.finalist_pool]
        }
        existing.update(
            _candidate_fingerprint(candidate)
            for candidate, outcome in self.completed
            if outcome.status in _BRANCH_EVIDENCE
            and not (
                outcome.status is TrialStatus.OOM
                and not bool(outcome.resource_summary.get("oom_confirmed"))
            )
        )
        recovered: list[dict[str, Any]] = []

        def enqueue(parent: Candidate, outcome: TrialOutcome, reason: ProposalReason) -> None:
            next_fidelity = Fidelity(int(parent.fidelity) + 1)
            candidate = Candidate(
                parameters=dict(parent.parameters),
                reason=reason,
                parent_trial_id=outcome.trial_id,
                fidelity=next_fidelity,
                diagnostic_only=parent.diagnostic_only,
            )
            fingerprint = _candidate_fingerprint(candidate)
            if fingerprint in existing or not self.validator.validate(candidate).valid:
                return
            # A transient failure at this fidelity may have registered the identity
            # in ``seen``.  It must not block a fresh calibration/promotion attempt.
            self.seen.discard(fingerprint)
            if next_fidelity >= Fidelity.NEAR_FULL:
                self.finalist_pool.append(candidate)
            else:
                self.queue.append(candidate)
            self._propagate_strategic_lineage(parent, candidate, outcome)
            existing.add(fingerprint)
            recovered.append(
                {
                    "source_trial_id": outcome.trial_id,
                    "source_fidelity": int(parent.fidelity),
                    "target_fidelity": int(next_fidelity),
                    "reason": reason.value,
                    "score": outcome.score,
                }
            )

        successful = [
            (candidate, outcome)
            for candidate, outcome in self.completed
            if self.promotion_eligibility(candidate, outcome).eligible
        ]
        for fidelity_value in range(int(Fidelity.SMOKE), int(max_fidelity)):
            fidelity = Fidelity(fidelity_value)

            # A PROMOTED status is durable evidence that this exact branch earned a
            # next-fidelity continuation.  Protocol migrations may intentionally
            # discard derived queue state, so rebuild *all* such continuations
            # before adding calibration/incumbent proposals.  Reuse-only historical
            # confirmations are excluded above by the fresh-evidence gate and are
            # downgraded to COMPLETED by StudyRunner migration before replay.
            durable_promotions = [
                item
                for item in successful
                if item[0].fidelity == fidelity
                and item[1].status is TrialStatus.PROMOTED
                and item[0].reason != ProposalReason.DRIFT_ANCHOR
            ]
            for promoted_parent, promoted_outcome in sorted(
                durable_promotions,
                key=lambda item: item[1].trial_id or 10**18,
            ):
                durable_reason = self._promotion_reason(
                    promoted_parent, promoted_outcome
                )
                enqueue(promoted_parent, promoted_outcome, durable_reason)

            baselines = [
                item
                for item in successful
                if item[0].fidelity == fidelity
                and self._is_effective_baseline(item[0])
                and item[0].reason != ProposalReason.DRIFT_ANCHOR
            ]
            if baselines:
                baseline = min(
                    baselines,
                    key=lambda item: (
                        item[1].trial_id if item[1].trial_id is not None else 10**18
                    ),
                )
                enqueue(baseline[0], baseline[1], ProposalReason.BASELINE)

            eligible = [
                item
                for item in successful
                if item[0].fidelity == fidelity
                and item[0].reason != ProposalReason.DRIFT_ANCHOR
            ]
            if eligible:
                incumbent = max(
                    eligible,
                    key=lambda item: (
                        float(item[1].score or float("-inf")),
                        -(item[1].trial_id or 0),
                    ),
                )
                enqueue(
                    incumbent[0],
                    incumbent[1],
                    self._promotion_reason(incumbent[0], incumbent[1]),
                )
        return recovered

    def recover_objective_diversity_promotions(self) -> list[dict[str, Any]]:
        """Restore higher-fidelity lanes for old balanced-pruned Pareto-like trials.

        Post18 adds objective-axis diversity.  A post17 study may already contain a
        max-generation candidate that was pruned only because it lost the balanced
        composite race.  Re-queue its exact parameters at the next fidelity without
        rewriting the historical trial status.
        """
        existing = {
            _candidate_fingerprint(candidate)
            for candidate in [*self.queue, *self.finalist_pool]
        }
        recovered: list[dict[str, Any]] = []
        for candidate, outcome in list(self.completed):
            if outcome.status is not TrialStatus.PRUNED:
                continue
            if candidate.fidelity >= Fidelity.NEAR_FULL or candidate.diagnostic_only:
                continue
            summary = outcome.resource_summary
            sequential = summary.get("sequential_pruning", {})
            if isinstance(sequential, dict) and bool(sequential.get("pruned")):
                continue
            disqualifications = summary.get("disqualifications", [])
            if isinstance(disqualifications, list) and disqualifications:
                continue
            eligibility = self.promotion_eligibility(
                candidate,
                outcome,
                exception_policy="pareto-recovery-from-balanced-prune",
            )
            if not eligibility.eligible:
                continue
            if not self._is_diversity_winner(outcome, candidate.fidelity):
                continue
            promoted = Candidate(
                parameters=dict(candidate.parameters),
                reason=ProposalReason.PARETO_DIVERSIFICATION,
                parent_trial_id=outcome.trial_id,
                fidelity=Fidelity(int(candidate.fidelity) + 1),
                diagnostic_only=False,
            )
            fingerprint = _candidate_fingerprint(promoted)
            if fingerprint in self.seen or fingerprint in existing:
                continue
            self.queue.append(promoted)
            self._ensure_strategic_lineage(candidate, outcome)
            self._propagate_strategic_lineage(candidate, promoted, outcome)
            existing.add(fingerprint)
            recovered.append(
                {
                    "source_trial_id": outcome.trial_id,
                    "from_fidelity": int(candidate.fidelity),
                    "to_fidelity": int(promoted.fidelity),
                    "reason": promoted.reason.value,
                }
            )
        return recovered

    def recover_sequentially_pruned_diversity_continuations(
        self,
        *,
        blocked_fingerprints: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Continue old Pareto trials that balanced sequential pruning cut short.

        Post21 makes sequential pruning objective-lane aware.  Studies produced by
        post20 may already contain a Pareto candidate with useful same-fidelity
        executions but a terminal PRUNED status caused only by the balanced CI gate.
        Re-queue the exact candidate at the *same* fidelity so durable workload
        executions are reused and only the skipped repetitions are measured.
        """
        blocked = set(blocked_fingerprints or set())
        existing = {
            _candidate_fingerprint(candidate)
            for candidate in [*self.queue, *self.finalist_pool]
        }
        successful = {
            _candidate_fingerprint(candidate)
            for candidate, outcome in self.completed
            if outcome.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            and self._has_comparable_evidence(candidate, outcome)
            and self._has_fresh_objective_evidence(outcome)
        }
        recovered: list[dict[str, Any]] = []
        for candidate, outcome in list(self.completed):
            if outcome.status is not TrialStatus.PRUNED or candidate.diagnostic_only:
                continue
            if candidate.reason not in {
                ProposalReason.PARETO_DIVERSIFICATION,
                ProposalReason.PARETO_CONTINUATION,
            }:
                continue
            summary = outcome.resource_summary
            sequential = summary.get("sequential_pruning", {})
            if not isinstance(sequential, dict) or not bool(sequential.get("pruned")):
                continue
            disqualifications = summary.get("disqualifications", [])
            if isinstance(disqualifications, list) and any(
                not str(item).startswith("sequential pruning:")
                for item in disqualifications
            ):
                continue
            # This is completion work at the same fidelity, not a promotion or a
            # winner claim. Requeue the explicitly Pareto-lane candidate so its
            # skipped samples can be filled, without comparing its partial score.
            continuation = Candidate(
                parameters=dict(candidate.parameters),
                reason=ProposalReason.PARETO_CONTINUATION,
                parent_trial_id=outcome.trial_id,
                fidelity=candidate.fidelity,
                diagnostic_only=False,
            )
            fingerprint = _candidate_fingerprint(continuation)
            if fingerprint in successful or fingerprint in blocked or fingerprint in existing:
                continue
            self.queue.appendleft(continuation)
            existing.add(fingerprint)
            recovered.append(
                {
                    "source_trial_id": outcome.trial_id,
                    "fidelity": int(candidate.fidelity),
                    "reason": continuation.reason.value,
                    "objective_summary": dict(summary.get("objective_summary", {})),
                }
            )
        return recovered

    def recover_adaptive_frontier_refinements(self) -> list[dict[str, Any]]:
        """Seed post22 coordinate search around the best durable frontiers.

        Existing studies contain valuable promoted candidates but may never have
        exercised the adaptive numeric/MTP domains because older FIFO queues spent
        the budget first.  Seed cheap F0 one-coordinate probes around the highest
        successful balanced and objective frontiers.  Subsequent F0 observations
        continue directionally through ``_observe_ordered`` and normal promotion.
        """
        successful = [
            (candidate, outcome)
            for candidate, outcome in self.completed
            if outcome.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            and outcome.score is not None
            and self._has_comparable_evidence(candidate, outcome)
            and self._has_fresh_objective_evidence(outcome)
            and not candidate.diagnostic_only
        ]
        if not successful:
            return []
        highest = max(int(candidate.fidelity) for candidate, _ in successful)
        frontier = [item for item in successful if int(item[0].fidelity) == highest]
        selected: list[tuple[str, Candidate, TrialOutcome]] = []

        balanced = max(frontier, key=lambda item: float(item[1].score or float("-inf")))
        selected.append(("balanced", balanced[0], balanced[1]))
        pareto_reasons = {
            ProposalReason.PARETO_DIVERSIFICATION,
            ProposalReason.PARETO_CONTINUATION,
        }
        specialists = [item for item in successful if item[0].reason in pareto_reasons]
        specialist_lanes: dict[int, str] = {}
        for specialist_candidate, specialist_outcome in specialists:
            if specialist_outcome.trial_id is None:
                continue
            lane = self._strongest_objective_lane(
                specialist_outcome,
                specialist_candidate.fidelity,
            )
            if lane is not None:
                specialist_lanes[int(specialist_outcome.trial_id)] = lane

        for lane in ("generation_tps", "prompt_tps", "ttfr_ms"):
            # A specialist may temporarily lag the balanced branch by one fidelity
            # while it is being continued/promoted.  Preserve it only on the axis
            # where it is actually strongest; do not let a max-generation row branch
            # become the seed for prompt/latency refinement merely because it is Pareto.
            lane_specialists = [
                item
                for item in specialists
                if item[1].trial_id is not None
                and specialist_lanes.get(int(item[1].trial_id)) == lane
            ]
            lane_source = lane_specialists or frontier
            lane_fidelity = max(int(item[0].fidelity) for item in lane_source)
            eligible = [
                item
                for item in lane_source
                if int(item[0].fidelity) == lane_fidelity
                and isinstance(
                    item[1].resource_summary.get("objective_summary", {}).get(lane),
                    (int, float),
                )
                and float(item[1].resource_summary["objective_summary"][lane]) > 0
            ]
            if not eligible:
                eligible = [
                    item
                    for item in frontier
                    if isinstance(
                        item[1].resource_summary.get("objective_summary", {}).get(lane),
                        (int, float),
                    )
                    and float(item[1].resource_summary["objective_summary"][lane]) > 0
                ]
            if not eligible:
                continue
            if lane.endswith("_ms"):
                winner = min(
                    eligible,
                    key=lambda item: float(item[1].resource_summary["objective_summary"][lane]),
                )
            else:
                winner = max(
                    eligible,
                    key=lambda item: float(item[1].resource_summary["objective_summary"][lane]),
                )
            # One measured frontier is not evidence of three distinct objective
            # specialists. Seeding identical balanced/generation/prefill/latency
            # lanes multiplies the same probes and assigns exclusive fake roles.
            if (
                not lane_specialists
                and len(eligible) == 1
                and _candidate_fingerprint(winner[0])
                == _candidate_fingerprint(balanced[0])
            ):
                continue
            selected.append((lane, winner[0], winner[1]))

        existing = {_candidate_fingerprint(candidate) for candidate in self.queue}
        recovered: list[dict[str, Any]] = []
        # Search the knobs that most directly affect throughput/latency first.
        ordered_priority = (
            "batch_size",
            "ubatch_size",
            "mtp_draft_tokens",
            "mtp_p_split",
            "threads",
            "threads_batch",
            "mtp_draft_threads",
            "mtp_draft_threads_batch",
            "gpu_max_hw_queues",
            "poll",
            "prio",
            "prio_batch",
            "mtp_min_tokens",
            "mtp_p_min",
            "mtp_draft_prio",
            "mtp_draft_prio_batch",
        )
        categorical_priority = (
            "mtp_draft_cache_type_k",
            "mtp_draft_cache_type_v",
            "mtp_draft_device",
            "mtp_draft_gpu_layers",
            "cache_type_k",
            "cache_type_v",
            "flash_attention",
            "poll_batch",
            "kv_offload",
            "op_offload",
            "mmap",
            "mlock",
            "backend_sampling",
            "repack",
            "kv_unified",
            "swa_full",
            "cpu_strict",
            "cpu_strict_batch",
            "mtp_draft_cpu_strict",
            "mtp_draft_cpu_strict_batch",
            "mtp_draft_poll",
            "mtp_draft_poll_batch",
            "mtp_backend_sampling",
        )

        # Avoid seeding the same parameter point multiple times when balanced,
        # prefill and latency happen to share one frontier candidate.
        lane_parent_seen: set[tuple[str, str]] = set()
        for lane, parent, parent_outcome in selected:
            parent_key = json_fingerprint(parent.canonical_parameters())
            pair = (lane, parent_key)
            if pair in lane_parent_seen:
                continue
            lane_parent_seen.add(pair)
            base_parameters = self.search_space.normalize(dict(parent.parameters))
            generated_for_lane = 0

            for name in ordered_priority:
                try:
                    spec = self.search_space.get(name)
                except KeyError:
                    continue
                if spec.kind != ParameterKind.ORDERED or not spec.active(base_parameters):
                    continue
                current = base_parameters.get(name, spec.default_value)
                if not isinstance(current, (int, float)) or isinstance(current, bool):
                    continue
                self._prime_adaptive_explorer(spec, base_parameters, lane)
                for value in self._adaptive_seed_values(spec, current):
                    parameters = self.search_space.normalize({**base_parameters, name: value})
                    candidate = Candidate(
                        parameters=parameters,
                        reason=ProposalReason.ADAPTIVE_REFINEMENT,
                        parent_trial_id=parent_outcome.trial_id,
                        fidelity=Fidelity.SMOKE,
                    )
                    fingerprint = _candidate_fingerprint(candidate)
                    if fingerprint in self.seen or fingerprint in existing:
                        continue
                    if not self.validator.validate(candidate).valid:
                        continue
                    self.queue.append(candidate)
                    existing.add(fingerprint)
                    self.adaptive_lanes[fingerprint] = lane
                    recovered.append(
                        {
                            "source_trial_id": parent_outcome.trial_id,
                            "source_fidelity": int(parent.fidelity),
                            "lane": lane,
                            "parameter": name,
                            "from": current,
                            "to": value,
                            "reason": candidate.reason.value,
                        }
                    )
                    generated_for_lane += 1
                    # Two-sided seed gives the explorer a bracket/direction quickly.
                    if generated_for_lane >= 8:
                        break
                if generated_for_lane >= 8:
                    break

            categorical_added = 0
            for name in categorical_priority:
                if categorical_added >= 4:
                    break
                try:
                    spec = self.search_space.get(name)
                except KeyError:
                    continue
                if spec.kind == ParameterKind.ORDERED or not spec.active(base_parameters):
                    continue
                current = base_parameters.get(name, spec.default_value)
                alternatives = [value for value in spec.values if value != current]
                for value in alternatives[:1]:
                    candidate = Candidate(
                        parameters=self.search_space.normalize(
                            {**base_parameters, name: value}
                        ),
                        reason=ProposalReason.ADAPTIVE_REFINEMENT,
                        parent_trial_id=parent_outcome.trial_id,
                        fidelity=Fidelity.SMOKE,
                    )
                    fingerprint = _candidate_fingerprint(candidate)
                    if fingerprint in self.seen or fingerprint in existing:
                        continue
                    if not self.validator.validate(candidate).valid:
                        continue
                    self.queue.append(candidate)
                    existing.add(fingerprint)
                    self.adaptive_lanes[fingerprint] = lane
                    recovered.append(
                        {
                            "source_trial_id": parent_outcome.trial_id,
                            "source_fidelity": int(parent.fidelity),
                            "lane": lane,
                            "parameter": name,
                            "from": current,
                            "to": value,
                            "reason": candidate.reason.value,
                        }
                    )
                    categorical_added += 1
                    break

            # Explicit local pair probes capture the two strongest interactions.
            interaction_pairs = (
                ("batch_size", "ubatch_size"),
                ("mtp_draft_tokens", "mtp_p_split"),
                ("mtp_draft_tokens", "mtp_p_min"),
                ("threads", "threads_batch"),
                ("mtp_draft_threads", "mtp_draft_threads_batch"),
            )
            for first, second in interaction_pairs:
                try:
                    a = self.search_space.get(first)
                    b = self.search_space.get(second)
                except KeyError:
                    continue
                av = base_parameters.get(first, a.default_value)
                bv = base_parameters.get(second, b.default_value)
                if not isinstance(av, (int, float)) or not isinstance(bv, (int, float)):
                    continue
                a_values = self._adaptive_seed_values(a, av)
                b_values = self._adaptive_seed_values(b, bv)
                if not a_values or not b_values:
                    continue
                interaction = Candidate(
                    parameters=self.search_space.normalize(
                        {**base_parameters, first: a_values[-1], second: b_values[-1]}
                    ),
                    reason=ProposalReason.ADAPTIVE_INTERACTION,
                    parent_trial_id=parent_outcome.trial_id,
                    fidelity=Fidelity.SMOKE,
                )
                fingerprint = _candidate_fingerprint(interaction)
                if (
                    fingerprint not in self.seen
                    and fingerprint not in existing
                    and self.validator.validate(interaction).valid
                ):
                    self.queue.append(interaction)
                    existing.add(fingerprint)
                    self.adaptive_lanes[fingerprint] = lane
                    recovered.append(
                        {
                            "source_trial_id": parent_outcome.trial_id,
                            "source_fidelity": int(parent.fidelity),
                            "lane": lane,
                            "parameter": f"{first}×{second}",
                            "from": [av, bv],
                            "to": [a_values[-1], b_values[-1]],
                            "reason": interaction.reason.value,
                        }
                    )
        return recovered

    def _adaptive_seed_values(self, spec: ParameterSpec, current: Any) -> tuple[Any, ...]:
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            return ()
        numeric = tuple(
            value
            for value in spec.values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        )
        if not numeric:
            return ()
        explorer = OrderedExplorer(
            numeric,
            practical_fraction=(self.config.optimizer.practical_improvement_percent / 100),
            confirmations=self.config.optimizer.ordered_confirmation_runs,
            lower_bound=spec.lower_bound,
            upper_bound=spec.upper_bound,
            quantum=spec.quantum,
            scale=spec.scale,
        )
        if explorer.dynamic:
            return explorer.neighbor_values(current)
        values = sorted(numeric)
        if current not in values:
            return ()
        index = values.index(current)
        result = []
        if index > 0:
            result.append(values[index - 1])
        if index + 1 < len(values):
            result.append(values[index + 1])
        return tuple(result)

    def _prime_adaptive_explorer(
        self, spec: ParameterSpec, parameters: dict[str, Any], lane: str
    ) -> None:
        current = parameters.get(spec.name)
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            return
        base = {key: value for key, value in parameters.items() if key != spec.name}
        key = json_fingerprint({"parameter": spec.name, "branch": base, "lane": lane})
        if key in self.ordered_explorers:
            return
        numeric = tuple(
            value
            for value in spec.values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        )
        if not numeric:
            return
        explorer = OrderedExplorer(
            numeric,
            practical_fraction=(self.config.optimizer.practical_improvement_percent / 100),
            confirmations=self.config.optimizer.ordered_confirmation_runs,
            lower_bound=spec.lower_bound,
            upper_bound=spec.upper_bound,
            quantum=spec.quantum,
            scale=spec.scale,
        )
        for prior, prior_outcome in self.completed:
            if prior.fidelity != Fidelity.SMOKE:
                continue
            prior_value = prior.parameters.get(spec.name)
            if not isinstance(prior_value, (int, float)) or isinstance(prior_value, bool):
                continue
            prior_base = {
                k: v for k, v in self.search_space.normalize(dict(prior.parameters)).items()
                if k != spec.name
            }
            if prior_base != base:
                continue
            signal = self._adaptive_signal(prior_outcome, lane)
            if signal is None:
                continue
            try:
                explorer.observe(prior_value, signal)
            except ValueError:
                continue
        self.ordered_explorers[key] = explorer
        self.ordered_bases[key] = base
        self.ordered_metadata[key] = {
            "parameter": spec.name,
            "lane": lane,
            "runtime_flag": spec.runtime_flag,
        }

    def _ordered_comparison_state(self, explorer: OrderedExplorer) -> dict[str, Any]:
        """Return evidence maturity for one ordered coordinate explorer.

        Two distinct values are necessary to make a directional comparison. Each of
        the two empirical leaders must then reach ``ordered_confirmation_runs`` before
        the result is allowed to drive learned outward/bracket refinement. This keeps
        a single noisy F0 observation useful for *acquiring* a neighbour without
        pretending that the direction is already learned.
        """

        confirmations = max(1, int(self.config.optimizer.ordered_confirmation_runs))
        observations = explorer.observations
        total_samples = sum(len(scores) for scores in observations.values())
        if len(observations) < 2:
            return {
                "comparison_ready": False,
                "status": "observed" if observations else "unobserved",
                "distinct_values": len(observations),
                "total_samples": total_samples,
                "required_confirmations": confirmations,
                "confirmation_value": None,
            }
        ranked = sorted(
            observations,
            key=lambda value: (
                statistics.median(observations[value]),
                len(observations[value]),
                -float(value),
            ),
            reverse=True,
        )
        contenders = ranked[:2]
        underconfirmed = [
            value for value in contenders if len(observations[value]) < confirmations
        ]
        confirmation_value = None
        if underconfirmed:
            confirmation_value = min(
                underconfirmed,
                key=lambda value: (
                    len(observations[value]),
                    -statistics.median(observations[value]),
                    float(value),
                ),
            )
        return {
            "comparison_ready": confirmation_value is None,
            "status": "comparison-ready" if confirmation_value is None else "observed",
            "distinct_values": len(observations),
            "total_samples": total_samples,
            "required_confirmations": confirmations,
            "confirmation_value": confirmation_value,
        }

    def adaptive_search_summary(self) -> dict[str, Any]:
        dimensions = []
        for key, explorer in self.ordered_explorers.items():
            metadata = dict(self.ordered_metadata.get(key, {}))
            observations = [
                {
                    "value": value,
                    "samples": len(scores),
                    "median_utility": statistics.median(scores),
                }
                for value, scores in sorted(explorer.observations.items(), key=lambda item: item[0])
            ]
            maturity = self._ordered_comparison_state(explorer)
            preview = OrderedExplorer.from_state_dict(explorer.state_dict())
            next_proposal = preview.propose()
            practical_best = explorer.practical_best_values()
            if not maturity["comparison_ready"]:
                best_status = maturity["status"]
            elif not practical_best:
                best_status = "unobserved"
            elif len(practical_best) > 1:
                best_status = "indistinguishable"
            else:
                best_status = "leader"
            next_model = None
            confirmation_value = maturity.get("confirmation_value")
            if confirmation_value is not None:
                next_model = {
                    "value": confirmation_value,
                    "reason": "evidence-confirmation",
                }
            elif next_proposal is not None:
                next_model = {
                    "value": next_proposal.value,
                    "reason": (
                        "evidence-neighbor"
                        if not maturity["comparison_ready"]
                        else next_proposal.reason
                    ),
                }
            dimensions.append(
                {
                    **metadata,
                    "best_value": explorer.best_value(),
                    "practical_best_values": list(practical_best),
                    "best_status": best_status,
                    "comparison_ready": bool(maturity["comparison_ready"]),
                    "evidence_status": maturity["status"],
                    "distinct_values": maturity["distinct_values"],
                    "total_samples": maturity["total_samples"],
                    "required_confirmations": maturity["required_confirmations"],
                    "observations": observations,
                    "next": next_model,
                }
            )
        return {
            "protocol": "adaptive-coordinate-search-v3",
            "dimensions": dimensions,
            "lane_assignments": len(self.adaptive_lanes),
        }

    def compact_pending_branch_seeds(
        self,
        *,
        durable_pending_authoritative: bool = False,
    ) -> dict[str, Any]:
        """Drop redundant Cartesian branch seeds after restoring durable evidence.

        Older studies may contain a large ``gpu_subset × split_mode`` seed queue.
        Keep enough pending seeds to cover the strategic GPU topologies and any split
        mode not yet attempted, while preserving all non-branch proposals.  Dropped
        combinations remain reachable through normal interaction/random exploration.
        """
        branch = [
            candidate
            for candidate in self.queue
            if candidate.reason == ProposalReason.BRANCH_SEED
        ]
        if not branch:
            return {"before": 0, "after": 0, "dropped": 0, "kept": []}
        try:
            gpu_spec = self.search_space.get("gpu_subset")
            split_spec = self.search_space.get("split_mode")
        except KeyError:
            return {"before": len(branch), "after": len(branch), "dropped": 0, "kept": []}

        required_subsets = strategic_gpu_subsets(
            gpu_spec.values, self.config.baseline.get("hip_visible_devices")
        )
        required_modes = tuple(str(value) for value in split_spec.values)
        observed_subsets: set[tuple[int, ...]] = set()
        observed_modes: set[str] = set()
        comparable_modes: list[tuple[int, float, str]] = []
        for candidate, outcome in self.completed:
            if outcome.status not in _BRANCH_EVIDENCE:
                continue
            if outcome.status == TrialStatus.OOM and candidate.reason != ProposalReason.OOM_RETRY:
                # A first OOM is only provisional evidence until the bounded
                # confirmation retry reproduces it.
                continue
            normalized = self.search_space.normalize(
                {**self.config.baseline, **candidate.parameters}
            )
            subset = normalized.get("gpu_subset")
            if isinstance(subset, (list, tuple)):
                observed_subsets.add(tuple(int(value) for value in subset))
            mode = normalized.get("split_mode")
            if isinstance(mode, str):
                observed_modes.add(mode)
            if (
                outcome.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
                and outcome.score is not None
                and self._has_comparable_evidence(candidate, outcome)
                and self._has_fresh_objective_evidence(outcome)
                and isinstance(mode, str)
            ):
                comparable_modes.append(
                    (int(candidate.fidelity), float(outcome.score), mode)
                )
        best_mode: str | None = None
        if comparable_modes:
            highest_fidelity = max(item[0] for item in comparable_modes)
            best_mode = max(
                (item for item in comparable_modes if item[0] == highest_fidelity),
                key=lambda item: item[1],
            )[2]
        if best_mode is None:
            best_mode = _preferred_split_mode(split_spec.values, self.config.baseline)

        selected: list[Candidate] = []
        selected_fingerprints: set[str] = set()

        def choose(
            options: list[Candidate],
            *,
            preferred_subset: tuple[int, ...] | None = None,
        ) -> None:
            if not options:
                return
            options.sort(
                key=lambda candidate: _branch_seed_priority(
                    candidate,
                    best_mode=best_mode,
                    preferred_subset=preferred_subset,
                )
            )
            winner = options[0]
            fingerprint = _candidate_fingerprint(winner)
            if fingerprint not in selected_fingerprints:
                selected.append(winner)
                selected_fingerprints.add(fingerprint)

        for subset in required_subsets:
            if subset in observed_subsets:
                continue
            choose(
                [candidate for candidate in branch if _candidate_subset(candidate) == subset],
                preferred_subset=subset,
            )

        anchor_subset = next(
            (subset for subset in required_subsets if len(subset) >= 2),
            required_subsets[0] if required_subsets else None,
        )
        for mode in required_modes:
            if mode in observed_modes:
                continue
            choose(
                [
                    candidate
                    for candidate in branch
                    if candidate.parameters.get("split_mode") == mode
                ],
                preferred_subset=anchor_subset,
            )

        non_branch = [
            candidate
            for candidate in self.queue
            if candidate.reason != ProposalReason.BRANCH_SEED
        ]
        # Keep non-branch proposals and strategic seeds, then let the post19
        # information-priority scheduler order them.  This prevents a restored
        # higher-fidelity promotion from starving behind an old F1/F0 FIFO tail.
        self.queue = deque([*non_branch, *selected])
        priority_result = self.prioritize_queue(
            max_fidelity=Fidelity.NEAR_FULL,
            durable_pending_authoritative=durable_pending_authoritative,
        )
        return {
            "before": len(branch),
            "after": len(selected),
            "dropped": len(branch) - len(selected),
            "preferred_split_mode": best_mode,
            "observed_gpu_subsets": [list(item) for item in sorted(observed_subsets)],
            "required_gpu_subsets": [list(item) for item in required_subsets],
            "observed_split_modes": sorted(observed_modes),
            "required_split_modes": list(required_modes),
            "kept": [_candidate_to_dict(candidate) for candidate in selected],
            "dropped_duplicates": int(priority_result.get("dropped_duplicates", 0)),
            "cleared_stale_seen": int(priority_result.get("cleared_stale_seen", 0)),
        }

    def prioritize_queue(
        self,
        *,
        max_fidelity: Fidelity,
        remaining_normalized_cost: float | None = None,
        durable_pending_authoritative: bool = False,
    ) -> dict[str, Any]:
        """Order pending work by information value instead of restored FIFO age.

        Post18 could recover a Pareto specialist but append it behind dozens of
        lower-fidelity promotions/refinements.  Post19 protects the evidence that
        has already earned more expensive fidelity: safety/recovery work first,
        then the balanced incumbent promotion, Pareto lanes, the higher-fidelity
        baseline, and other earned promotions.  Breadth/refinement work follows.

        ``remaining_normalized_cost`` does not hard-reject candidates because
        workload reuse makes the eventual incremental cost lower than the planned
        full-fidelity cost.  It is used as a pressure signal: once the remaining
        phase budget is small, information-rich earned promotions become strictly
        preferred to new breadth.
        """
        released_finalists = self._release_eligible_finalists(
            max_fidelity=max_fidelity
        )
        if not self.queue:
            return {
                "count": 0,
                "released_finalists": released_finalists,
                "budget_pressure": False,
                "remaining_normalized_cost": remaining_normalized_cost,
            }

        incumbent_ids: dict[int, int] = {}
        parent_scores: dict[int, float] = {}
        parent_candidates: dict[int, Candidate] = {}
        for fidelity in Fidelity:
            incumbent = self._incumbent(fidelity)
            if incumbent and incumbent[1].trial_id is not None:
                incumbent_ids[int(fidelity)] = int(incumbent[1].trial_id)
        for completed_candidate, outcome in self.completed:
            if outcome.trial_id is not None:
                parent_candidates[int(outcome.trial_id)] = completed_candidate
                if outcome.score is not None:
                    parent_scores[int(outcome.trial_id)] = float(outcome.score)

        # A phase with less than roughly two max-fidelity candidates of budget left
        # is considered information-constrained.  This is intentionally a priority
        # signal, not a hard admission gate, because exact reuse can lower real cost.
        max_stage_cost = self._configured_fidelity_cost(max_fidelity)
        budget_pressure = (
            remaining_normalized_cost is not None
            and max_stage_cost > 0
            and remaining_normalized_cost <= 2.0 * max_stage_cost
        )

        safety_reasons = {
            ProposalReason.OOM_RETRY,
            ProposalReason.REGRESSION_VERIFICATION,
            ProposalReason.FINALIST_CONFIRMATION,
            ProposalReason.PARETO_CONTINUATION,
        }

        # post38: relative scoring at a fidelity is impossible until the canonical
        # baseline has evidence at that exact fidelity/workload signature.  Keep a
        # pending same-fidelity baseline ahead of every non-baseline candidate, even
        # when a newly promoted incumbent would otherwise win the higher-fidelity
        # tie-break.  This is deliberately identity-based rather than reason-based:
        # aliases/branch seeds that normalize to the configured baseline are valid
        # baseline identities too.
        pending_baseline_fidelities = {
            int(candidate.fidelity)
            for candidate in self.queue
            if self._is_effective_baseline(candidate)
        }

        def priority(item: tuple[int, Candidate]) -> tuple[Any, ...]:
            index, candidate = item
            fidelity = int(candidate.fidelity)
            source_fidelity = max(0, fidelity - 1)
            parent_id = candidate.parent_trial_id
            parent_is_incumbent = (
                parent_id is not None
                and incumbent_ids.get(source_fidelity) == int(parent_id)
            )
            parent_score = (
                parent_scores.get(int(parent_id), float("-inf"))
                if parent_id is not None
                else float("-inf")
            )
            parent_candidate = (
                parent_candidates.get(int(parent_id))
                if parent_id is not None
                else None
            )
            lineage = self._ensure_strategic_lineage(candidate)
            durable_strategic_branch = (
                lineage is not None and bool(lineage.get("protected", False))
            )
            durable_pareto_lane = (
                durable_strategic_branch
                and str(lineage.get("lane", ""))
                in {"generation_tps", "prompt_tps", "ttfr_ms"}
            )
            branch_continuation = (
                candidate.reason == ProposalReason.PROMOTION
                and (
                    durable_strategic_branch
                    or (
                        parent_candidate is not None
                        and parent_candidate.reason == ProposalReason.BRANCH_SEED
                    )
                )
            )
            baseline_prerequisite_pending = (
                fidelity in pending_baseline_fidelities
                and not self._is_effective_baseline(candidate)
            )

            if (
                candidate.reason == ProposalReason.BASELINE
                and candidate.fidelity == Fidelity.SMOKE
                and candidate.parent_trial_id is None
            ):
                # Calibration must exist before any normalized objective can carry
                # information. In particular, a one-trial smoke phase cannot allow
                # a branch seed to shadow the baseline.
                lane = -1
            elif candidate.reason in safety_reasons:
                lane = 0
            elif branch_continuation:
                # post37: a mandatory branch that earned a next-fidelity
                # continuation is unfinished strategic evidence, not ordinary
                # promotion tail work.  Do not let a deeper baseline/incumbent
                # jump consume max-fidelity budget before that branch has been
                # validated one stage higher.  This remains protected even under
                # budget pressure; normal non-branch lower-fidelity promotions keep
                # the post20 high-fidelity pressure behavior.
                lane = 0.5 + 0.001 * min(
                    100, int((lineage or {}).get("generation", 0))
                )
            elif candidate.reason in {
                ProposalReason.DRIFT_ANCHOR,
                ProposalReason.BRANCH_SEED,
            }:
                # These are mandatory evidence: drift validates comparability and
                # strategic branch seeds are the explicit early-stop blockers.
                lane = 7 if budget_pressure else 4
            elif budget_pressure and candidate.fidelity == max_fidelity:
                # Under phase-budget pressure, finish the protected frontier before
                # spending more budget on lower-fidelity breadth.  Post19 ranked an
                # F1 child of the F0 incumbent in the same incumbent lane as the F2
                # child of the F1 incumbent.  That allowed the lower-fidelity child
                # to split the F2 balanced/Pareto pair.
                if (
                    parent_is_incumbent
                    and candidate.reason
                    in {ProposalReason.PROMOTION, ProposalReason.BASELINE}
                ):
                    lane = 1
                elif candidate.reason in {
                    ProposalReason.PARETO_DIVERSIFICATION,
                    ProposalReason.PARETO_CONTINUATION,
                } or durable_pareto_lane:
                    lane = 2
                elif (
                    candidate.reason == ProposalReason.BASELINE
                    and candidate.parent_trial_id is not None
                ):
                    lane = 3
                elif candidate.reason == ProposalReason.PROMOTION:
                    lane = 4
                else:
                    lane = 5
            elif (
                candidate.fidelity > Fidelity.SMOKE
                and parent_is_incumbent
                and candidate.reason in {ProposalReason.PROMOTION, ProposalReason.BASELINE}
            ):
                lane = 6 if budget_pressure else 1
            elif candidate.reason in {
                ProposalReason.PARETO_DIVERSIFICATION,
                ProposalReason.PARETO_CONTINUATION,
            } or durable_pareto_lane:
                lane = 7 if budget_pressure else 2
            elif (
                candidate.reason == ProposalReason.BASELINE
                and candidate.parent_trial_id is not None
                and candidate.fidelity > Fidelity.SMOKE
            ):
                lane = 8 if budget_pressure else 3
            elif candidate.reason in {
                ProposalReason.ADAPTIVE_REFINEMENT,
                ProposalReason.ADAPTIVE_INTERACTION,
            }:
                # post22: learned coordinate probes are more informative than old
                # F1 breadth, but never jump ahead of protected F2/F3 frontier work.
                lane = 8 if budget_pressure else 5
            elif (
                candidate.reason == ProposalReason.PROMOTION
                and candidate.fidelity > Fidelity.SMOKE
            ):
                lane = (
                    9
                    if budget_pressure
                    else (4 if candidate.fidelity >= Fidelity.EXTENDED else 5)
                )
            elif candidate.fidelity >= Fidelity.EXTENDED:
                lane = 10 if budget_pressure else 5
            elif candidate.fidelity == Fidelity.CORE:
                lane = 11 if budget_pressure else 7
            else:
                lane = 14 if budget_pressure else 10

            # post38 prerequisite guard: if the canonical baseline at this exact
            # fidelity is still pending, every non-baseline candidate at that
            # fidelity is held behind it.  The leading key leaves all legacy lane
            # ordering unchanged when no prerequisite is pending.
            prerequisite_key = 1 if baseline_prerequisite_pending else 0

            # Higher fidelity first within an information lane.  For earned
            # promotions, prefer the strongest parent; otherwise preserve FIFO.
            score_key = -parent_score if parent_score != float("-inf") else float("inf")
            return (prerequisite_key, lane, -fidelity, score_key, index)

        before = list(self.queue)
        ordered = [candidate for _, candidate in sorted(enumerate(before), key=priority)]
        self.queue = deque(ordered)
        compacted = self._compact_pending_queue(
            durable_pending_authoritative=durable_pending_authoritative
        )
        return {
            "count": len(self.queue),
            "released_finalists": released_finalists,
            "dropped_duplicates": compacted["duplicates"],
            "dropped_tensor_refinements": compacted["tensor_refinements"],
            "cleared_stale_seen": compacted["cleared_stale_seen"],
            "budget_pressure": budget_pressure,
            "remaining_normalized_cost": remaining_normalized_cost,
            "max_fidelity": int(max_fidelity),
            "front": [_candidate_to_dict(candidate) for candidate in list(self.queue)[:10]],
        }

    def _compact_pending_queue(
        self,
        *,
        durable_pending_authoritative: bool = False,
    ) -> dict[str, int]:
        """Bound stale duplicates and speculative tensor work in the pending queue.

        In normal optimizer operation, ``seen`` remains an execution-identity guard.
        During the post32 StudyRunner durable-frontier scan, however, queue membership
        is authoritative *pending* work until the database reuse check says otherwise.
        That mode preserves queued candidates carrying stale/provisional seen markers
        and clears those markers so the frontier can hand them to the DB-aware runner.
        """
        retained: deque[Candidate] = deque()
        fingerprints: set[str] = set()
        tensor_by_branch: dict[str, int] = {}
        tensor_total = 0
        duplicate_drops = 0
        tensor_drops = 0
        stale_seen_clears = 0
        for candidate in self.queue:
            fingerprint = _candidate_fingerprint(candidate)
            if candidate.reason not in _REPEATABLE_REASONS:
                if fingerprint in fingerprints:
                    duplicate_drops += 1
                    continue
                if fingerprint in self.seen:
                    if durable_pending_authoritative:
                        self.seen.discard(fingerprint)
                        stale_seen_clears += 1
                    else:
                        duplicate_drops += 1
                        continue
            if candidate.reason == ProposalReason.TENSOR_SPLIT_REFINEMENT:
                branch = _tensor_refinement_branch(candidate)
                if (
                    tensor_total >= _MAX_PENDING_TENSOR_REFINEMENTS
                    or tensor_by_branch.get(branch, 0)
                    >= _MAX_PENDING_TENSOR_REFINEMENTS_PER_BRANCH
                ):
                    tensor_drops += 1
                    continue
                tensor_total += 1
                tensor_by_branch[branch] = tensor_by_branch.get(branch, 0) + 1
            retained.append(candidate)
            fingerprints.add(fingerprint)
        self.queue = retained
        return {
            "duplicates": duplicate_drops,
            "tensor_refinements": tensor_drops,
            "cleared_stale_seen": stale_seen_clears,
        }

    def _enqueue_unique(self, candidate: Candidate) -> bool:
        """Reserve a non-repeatable candidate when it enters a pending pool."""
        if candidate.reason in _REPEATABLE_REASONS:
            self.queue.append(candidate)
            return True
        fingerprint = _candidate_fingerprint(candidate)
        if fingerprint in self.seen or any(
            _candidate_fingerprint(item) == fingerprint
            for item in [*self.queue, *self.finalist_pool]
        ):
            return False
        self.queue.append(candidate)
        return True

    def _configured_fidelity_cost(self, fidelity: Fidelity) -> float:
        # Keep the optimizer independent from StudyRunner budget accounting while
        # using the same token/repetition model as normalized_fidelity_cost().
        workloads = [
            workload for workload in self.config.workloads if workload.min_fidelity <= fidelity
        ]
        smoke = [
            workload
            for workload in self.config.workloads
            if workload.min_fidelity <= Fidelity.SMOKE
        ]

        def token_volume(items: list[Any], stage: Fidelity) -> int:
            repetitions = self.config.benchmark.repetitions_for(stage)
            total = 0
            for workload in items:
                prompt_tokens = planned_workload_prompt_tokens(self.config, workload)
                total += (prompt_tokens + int(workload.generation_tokens)) * repetitions
            return total

        denominator = token_volume(smoke, Fidelity.SMOKE)
        if denominator <= 0:
            return 0.0
        return token_volume(workloads, fidelity) / denominator

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
            "rng_state": _state_to_json(self.rng.getstate()),
            "queue": [_candidate_to_dict(candidate) for candidate in self.queue],
            "finalist_pool": [_candidate_to_dict(candidate) for candidate in self.finalist_pool],
            "seen": sorted(self.seen),
            "completed": [
                {
                    "candidate": _candidate_to_dict(candidate),
                    "outcome": {
                        "trial_id": outcome.trial_id,
                        "status": outcome.status.value,
                        "score": outcome.score,
                        "qualified": outcome.qualified,
                        "resource_summary": outcome.resource_summary,
                    },
                }
                for candidate, outcome in self.completed
            ],
            "observed_trial_ids": sorted(self.observed_trial_ids),
            "trials_since_anchor": self.trials_since_anchor,
            "empirical_memory_model": self.empirical_memory_model,
            "anchor_scores": self.anchor_scores,
            "drift_events": self.drift_events,
            "ordered_explorers": {
                key: explorer.state_dict() for key, explorer in self.ordered_explorers.items()
            },
            "ordered_bases": self.ordered_bases,
            "ordered_metadata": self.ordered_metadata,
            "adaptive_lanes": self.adaptive_lanes,
            "strategic_lineages": self.strategic_lineages,
            "evidence_protocol": self.evidence_protocol,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        version = int(state.get("version", -1))
        if version not in {1, 2}:
            raise ValueError("unsupported optimizer-state version")
        if version >= 2:
            persisted_python = str(state.get("python_version", ""))
            current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
            if persisted_python and persisted_python != current_python:
                raise ValueError(
                    "optimizer RNG state was created by Python "
                    f"{persisted_python}, current runtime is {current_python}; "
                    "resume with the original Python minor version"
                )
        self.rng.setstate(_state_from_json(state["rng_state"]))
        self.queue = deque(_candidate_from_dict(item) for item in state.get("queue", []))
        self.finalist_pool = [_candidate_from_dict(item) for item in state.get("finalist_pool", [])]
        self.seen = {str(item) for item in state.get("seen", [])}
        self.completed = []
        for item in state.get("completed", []):
            raw_outcome = item["outcome"]
            self.completed.append(
                (
                    _candidate_from_dict(item["candidate"]),
                    TrialOutcome(
                        status=TrialStatus(str(raw_outcome["status"])),
                        trial_id=(
                            int(raw_outcome["trial_id"])
                            if raw_outcome.get("trial_id") is not None
                            else None
                        ),
                        score=(
                            float(raw_outcome["score"])
                            if raw_outcome.get("score") is not None
                            else None
                        ),
                        qualified=bool(raw_outcome.get("qualified", False)),
                        resource_summary=dict(raw_outcome.get("resource_summary", {})),
                    ),
                )
            )
        self.observed_trial_ids = {int(item) for item in state.get("observed_trial_ids", [])}
        self.trials_since_anchor = int(state.get("trials_since_anchor", 0))
        self.empirical_memory_model = dict(
            state.get("empirical_memory_model", {"oom_failures": []})
        )
        self.anchor_scores = [float(item) for item in state.get("anchor_scores", [])]
        self.drift_events = [
            dict(item) for item in state.get("drift_events", []) if isinstance(item, dict)
        ]
        self.ordered_explorers = {
            str(key): OrderedExplorer.from_state_dict(value)
            for key, value in state.get("ordered_explorers", {}).items()
            if isinstance(value, dict)
        }
        self.ordered_bases = {
            str(key): dict(value)
            for key, value in state.get("ordered_bases", {}).items()
            if isinstance(value, dict)
        }
        self.ordered_metadata = {
            str(key): dict(value)
            for key, value in state.get("ordered_metadata", {}).items()
            if isinstance(value, dict)
        }
        self.adaptive_lanes = {
            str(key): str(value)
            for key, value in state.get("adaptive_lanes", {}).items()
            if isinstance(value, str)
        }
        self.strategic_lineages = {
            str(key): dict(value)
            for key, value in state.get("strategic_lineages", {}).items()
            if isinstance(value, dict)
            and value.get("protocol") == STRATEGIC_LINEAGE_PROTOCOL
        }
        raw_evidence_protocol = state.get("evidence_protocol")
        self.evidence_protocol = (
            str(raw_evidence_protocol)
            if isinstance(raw_evidence_protocol, str) and raw_evidence_protocol
            else None
        )
        self.rebuild_strategic_lineages()
        self.reconcile_persisted_frontier()

    def _initial_candidates(self) -> list[Candidate]:
        mtp_supported = any(spec.name == "spec_type" for spec in self.search_space.parameters)
        mtp_enabled = self.config.mtp.policy != "disabled" and (
            mtp_supported or self.config.mtp.policy == "required"
        )
        mtp: dict[str, Any] = {"mtp_enabled": mtp_enabled}
        if mtp_enabled and mtp_supported:
            mtp["spec_type"] = "draft-mtp"
        exact = Candidate(
            parameters=dict(self.config.baseline),
            reason=ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        )
        conservative_values = {
            **self.config.baseline,
            "split_mode": "layer",
            "batch_size": 2048,
            "ubatch_size": 512,
            "cache_type_k": "f16",
            "cache_type_v": "f16",
            "flash_attention": "auto",
            **mtp,
        }
        result: list[Candidate] = [
            exact,
            Candidate(
                parameters=conservative_values,
                reason=ProposalReason.CONSERVATIVE_BASELINE,
                fidelity=Fidelity.SMOKE,
            ),
            Candidate(
                parameters={
                    "_runtime_defaults_control": True,
                    **{
                        key: self.config.baseline[key]
                        for key in (
                            "hip_visible_devices",
                            "llama_devices",
                            "gpu_subset",
                        )
                        if key in self.config.baseline
                    },
                    **mtp,
                },
                reason=ProposalReason.DEFAULTS_CONTROL,
                fidelity=Fidelity.SMOKE,
            ),
        ]
        if (
            self.config.mtp.allow_disabled_diagnostic_control
            and self.config.mtp.policy != "disabled"
        ):
            result.append(
                Candidate(
                    parameters={**self.config.baseline, "mtp_enabled": False},
                    reason=ProposalReason.DIAGNOSTIC_CONTROL,
                    fidelity=Fidelity.SMOKE,
                    diagnostic_only=True,
                )
            )
        gpu_spec: ParameterSpec | None
        split_spec: ParameterSpec | None
        try:
            gpu_spec = self.search_space.get("gpu_subset")
            split_spec = self.search_space.get("split_mode")
        except KeyError:
            gpu_spec = split_spec = None
        if gpu_spec and split_spec:
            subsets = strategic_gpu_subsets(
                gpu_spec.values, self.config.baseline.get("hip_visible_devices")
            )
            preferred_mode = _preferred_split_mode(split_spec.values, self.config.baseline)
            seeded: set[str] = set()

            def add_seed(subset: tuple[int, ...], split_mode: str) -> None:
                if split_mode == "tensor" and len(subset) < 2:
                    return
                parameters = {
                    **self.config.baseline,
                    **mtp,
                    "gpu_subset": subset,
                    "split_mode": split_mode,
                    "tensor_split": [1.0] * len(subset),
                }
                if split_mode == "tensor":
                    parameters.update(
                        {
                            "flash_attention": "on",
                            "cache_type_k": "f16",
                            "cache_type_v": "f16",
                        }
                    )
                candidate = Candidate(
                    parameters=self.search_space.normalize(parameters),
                    reason=ProposalReason.BRANCH_SEED,
                    fidelity=Fidelity.SMOKE,
                )
                fingerprint = _candidate_fingerprint(candidate)
                if fingerprint not in seeded:
                    result.append(candidate)
                    seeded.add(fingerprint)

            # Cover representative GPU topologies with the configured baseline split
            # instead of exhausting the full Cartesian product up front.
            for subset in subsets:
                add_seed(subset, preferred_mode)

            # Cover each alternative split mode once on a sensible topology.
            multi = next((subset for subset in subsets if len(subset) >= 2), None)
            single = next((subset for subset in subsets if len(subset) == 1), None)
            for split_mode in split_spec.values:
                mode = str(split_mode)
                if mode == preferred_mode:
                    continue
                if mode == "none":
                    target = single or (subsets[0] if subsets else None)
                elif mode == "tensor":
                    target = multi
                else:
                    target = multi or (subsets[0] if subsets else None)
                if target is not None:
                    add_seed(target, mode)
        return result

    def _choose_parent_parameters(self) -> dict[str, Any]:
        successful = [
            (candidate, outcome)
            for candidate, outcome in self.completed
            if outcome.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            and outcome.score is not None
            and self._has_comparable_evidence(candidate, outcome)
            and self._has_fresh_objective_evidence(outcome)
            and not candidate.diagnostic_only
        ]
        if not successful or self.rng.random() < 0.35:
            return dict(self.config.baseline)
        successful.sort(key=lambda item: item[1].score or float("-inf"), reverse=True)
        diverse_top = successful[: min(5, len(successful))]
        return dict(self.rng.choice(diverse_top)[0].parameters)

    def _ensure_strategic_lineage(
        self,
        candidate: Candidate,
        outcome: TrialOutcome | None = None,
    ) -> dict[str, Any] | None:
        """Infer/persist branch identity independently from proposal reason.

        The inference path is intentionally deterministic so pre-post42 optimizer
        states acquire the same lineage on every resume.  A branch is protected
        only after it is either an explicit strategic seed or materially wins a
        raw objective lane; inheriting identity does not guarantee endless
        promotion.
        """

        fingerprint = _candidate_fingerprint(candidate)
        existing = self.strategic_lineages.get(fingerprint)
        parent_lineage: dict[str, Any] | None = None
        if candidate.parent_trial_id is not None:
            parent = next(
                (
                    (parent_candidate, parent_outcome)
                    for parent_candidate, parent_outcome in self.completed
                    if parent_outcome.trial_id == candidate.parent_trial_id
                ),
                None,
            )
            if parent is not None:
                parent_lineage = self._ensure_strategic_lineage(*parent)

        lineage = dict(existing) if isinstance(existing, dict) else None
        if lineage is None and parent_lineage is not None:
            lineage = {
                **parent_lineage,
                "source_trial_id": candidate.parent_trial_id,
                "generation": int(parent_lineage.get("generation", 0)) + 1,
            }
        if lineage is None and candidate.reason == ProposalReason.BRANCH_SEED:
            lineage = {
                "protocol": STRATEGIC_LINEAGE_PROTOCOL,
                "branch_id": json_fingerprint(
                    {
                        "root_parameters": candidate.canonical_parameters(),
                        "diagnostic_only": candidate.diagnostic_only,
                    }
                ),
                "lane": "strategic_branch",
                "root_trial_id": outcome.trial_id if outcome is not None else None,
                "source_trial_id": outcome.trial_id if outcome is not None else None,
                "generation": 0,
                "protected": True,
                "protection_basis": "configured-strategic-branch",
            }
        if lineage is None and candidate.reason in {
            ProposalReason.PARETO_DIVERSIFICATION,
            ProposalReason.PARETO_CONTINUATION,
        }:
            lane = (
                self._strongest_objective_lane(outcome, candidate.fidelity)
                if outcome is not None
                else None
            ) or "strategic_branch"
            lineage = {
                "protocol": STRATEGIC_LINEAGE_PROTOCOL,
                "branch_id": json_fingerprint(
                    {
                        "root_parameters": candidate.canonical_parameters(),
                        "legacy_pareto_lane": lane,
                    }
                ),
                "lane": lane,
                "root_trial_id": outcome.trial_id if outcome is not None else None,
                "source_trial_id": outcome.trial_id if outcome is not None else None,
                "generation": 0,
                "protected": True,
                "protection_basis": "persisted-pareto-reason-migration",
            }

        # Objective evidence can upgrade an ordinary inherited promotion into a
        # durable Pareto lineage.  Exclude the outcome itself in the comparison
        # helpers, so this works identically during live observe and state rebuild.
        if outcome is not None and self._is_diversity_winner(outcome, candidate.fidelity):
            lane = self._strongest_objective_lane(outcome, candidate.fidelity)
            if lane is not None:
                if lineage is None:
                    lineage = {
                        "protocol": STRATEGIC_LINEAGE_PROTOCOL,
                        "branch_id": json_fingerprint(
                            {
                                "root_parameters": candidate.canonical_parameters(),
                                "first_objective_lane": lane,
                            }
                        ),
                        "root_trial_id": outcome.trial_id,
                        "generation": 0,
                    }
                lineage.update(
                    {
                        "protocol": STRATEGIC_LINEAGE_PROTOCOL,
                        "lane": lane,
                        "source_trial_id": outcome.trial_id,
                        "protected": True,
                        "protection_basis": "material-raw-objective-frontier",
                    }
                )

        if lineage is not None:
            lineage.setdefault("protocol", STRATEGIC_LINEAGE_PROTOCOL)
            lineage.setdefault("lane", "strategic_branch")
            lineage.setdefault("generation", 0)
            lineage.setdefault("protected", False)
            self.strategic_lineages[fingerprint] = lineage
            return dict(lineage)
        return None

    def _propagate_strategic_lineage(
        self,
        parent: Candidate,
        child: Candidate,
        outcome: TrialOutcome,
        *,
        lineage: dict[str, Any] | None = None,
    ) -> None:
        source = lineage or self._ensure_strategic_lineage(parent, outcome)
        if source is None:
            return
        self.strategic_lineages[_candidate_fingerprint(child)] = {
            **source,
            "protocol": STRATEGIC_LINEAGE_PROTOCOL,
            "source_trial_id": outcome.trial_id,
            "generation": int(source.get("generation", 0)) + 1,
        }

    def strategic_lineage(self, candidate: Candidate) -> dict[str, Any] | None:
        lineage = self._ensure_strategic_lineage(candidate)
        return dict(lineage) if lineage is not None else None

    def protected_comparison_frontier(
        self,
        fidelity: Fidelity,
    ) -> list[tuple[str, Candidate]]:
        """Return the minimum useful challenger set for a baseline at ``fidelity``.

        One balanced continuation is required.  In addition, at most one durable
        specialist per raw objective lane is protected.  The result is stable under
        queue reordering and resume because ties use parent evidence then candidate
        fingerprint, never deque position.
        """

        if fidelity <= Fidelity.SMOKE:
            return []
        pending = [
            candidate
            for candidate in [*self.queue, *self.finalist_pool]
            if candidate.fidelity == fidelity
            and not self._is_effective_baseline(candidate)
            and not candidate.diagnostic_only
            and self.validator.validate(candidate).valid
        ]
        unique: dict[str, Candidate] = {
            _candidate_fingerprint(candidate): candidate for candidate in pending
        }
        pending = list(unique.values())
        if not pending:
            return []

        parent_scores = {
            int(outcome.trial_id): float(outcome.score)
            for _candidate, outcome in self.completed
            if outcome.trial_id is not None
            and isinstance(outcome.score, (int, float))
            and math.isfinite(float(outcome.score))
        }
        incumbent = self._incumbent(Fidelity(int(fidelity) - 1))
        incumbent_id = (
            int(incumbent[1].trial_id)
            if incumbent is not None and incumbent[1].trial_id is not None
            else None
        )

        def strength(candidate: Candidate) -> tuple[int, float, str]:
            parent_id = candidate.parent_trial_id
            return (
                1 if parent_id is not None and parent_id == incumbent_id else 0,
                parent_scores.get(int(parent_id), float("-inf"))
                if parent_id is not None
                else float("-inf"),
                # max() is used below; invert the deterministic textual tie by
                # sorting separately rather than depending on insertion order.
                _candidate_fingerprint(candidate),
            )

        ranked = sorted(
            pending,
            key=lambda candidate: (
                -strength(candidate)[0],
                -strength(candidate)[1],
                strength(candidate)[2],
            ),
        )
        selected: list[tuple[str, Candidate]] = [("balanced_challenger", ranked[0])]
        selected_fingerprints = {_candidate_fingerprint(ranked[0])}
        for lane in ("generation_tps", "prompt_tps", "ttfr_ms"):
            specialists = [
                candidate
                for candidate in pending
                if (
                    (lineage := self._ensure_strategic_lineage(candidate)) is not None
                    and bool(lineage.get("protected", False))
                    and lineage.get("lane") == lane
                )
            ]
            if not specialists:
                continue
            specialist = sorted(
                specialists,
                key=lambda candidate: (
                    -strength(candidate)[0],
                    -strength(candidate)[1],
                    strength(candidate)[2],
                ),
            )[0]
            fingerprint = _candidate_fingerprint(specialist)
            if fingerprint in selected_fingerprints:
                continue
            selected.append((f"pareto:{lane}", specialist))
            selected_fingerprints.add(fingerprint)
        return selected

    def rebuild_strategic_lineages(self) -> int:
        before = len(self.strategic_lineages)
        for candidate, outcome in sorted(
            self.completed,
            key=lambda item: item[1].trial_id if item[1].trial_id is not None else -1,
        ):
            self._ensure_strategic_lineage(candidate, outcome)
        return len(self.strategic_lineages) - before

    def _promotion_reason(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
    ) -> ProposalReason:
        if self._is_effective_baseline(candidate):
            return ProposalReason.BASELINE
        lineage = self._ensure_strategic_lineage(candidate, outcome)
        is_current_objective_frontier = self._is_diversity_winner(
            outcome, candidate.fidelity
        )
        if (
            lineage is not None
            and bool(lineage.get("protected"))
            and is_current_objective_frontier
        ) or candidate.reason in {
            ProposalReason.PARETO_DIVERSIFICATION,
            ProposalReason.PARETO_CONTINUATION,
        }:
            return ProposalReason.PARETO_DIVERSIFICATION
        return ProposalReason.PROMOTION

    def _incumbent(self, fidelity: Fidelity) -> tuple[Candidate, TrialOutcome] | None:
        eligible = [
            item
            for item in self.completed
            if item[0].fidelity == fidelity
            and item[1].status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            and item[1].score is not None
            and self._has_comparable_evidence(item[0], item[1])
            and self._has_fresh_objective_evidence(item[1])
            and not item[0].diagnostic_only
        ]
        return max(eligible, key=lambda item: item[1].score or float("-inf"), default=None)

    def _has_comparable_evidence(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
    ) -> bool:
        return (
            comparison_evidence_signature(
                self.config,
                candidate.fidelity,
                outcome.resource_summary,
                status=outcome.status,
            )
            is not None
        )

    @staticmethod
    def _has_fresh_objective_evidence(outcome: TrialOutcome) -> bool:
        return has_fresh_convergence_evidence(outcome.resource_summary)

    def _is_diversity_winner(self, outcome: TrialOutcome, fidelity: Fidelity) -> bool:
        if not self.config.optimizer.preserve_diverse_finalists:
            return False
        if (
            comparison_evidence_signature(
                self.config,
                fidelity,
                outcome.resource_summary,
                status=outcome.status,
            )
            is None
        ):
            return False
        diversity_fraction = max(
            0.05,
            self.config.optimizer.practical_improvement_percent / 100,
        )

        # First preserve a materially better positive-weight workload component.
        components = outcome.resource_summary.get("score_components", {})
        if isinstance(components, dict):
            weights = {workload.name: workload.weight for workload in self.config.workloads}
            for name, value in components.items():
                if (
                    name.startswith("factor:")
                    or not isinstance(value, (int, float))
                    or weights.get(name, 0.0) <= 0
                ):
                    continue
                previous = [
                    float(other.resource_summary.get("score_components", {}).get(name))
                    for candidate, other in self.completed
                    if candidate.fidelity == fidelity
                    and other is not outcome
                    and (
                        outcome.trial_id is None
                        or other.trial_id != outcome.trial_id
                    )
                    and other.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
                    and self._has_comparable_evidence(candidate, other)
                    and self._has_fresh_objective_evidence(other)
                    and isinstance(
                        other.resource_summary.get("score_components", {}).get(name),
                        (int, float),
                    )
                ]
                if previous and float(value) > max(previous) * (1 + diversity_fraction):
                    return True

        # Then preserve real objective-axis records.  This keeps a max-generation
        # operating point alive even when its prefill/latency trade-off loses the
        # balanced composite race.
        objectives = outcome.resource_summary.get("objective_summary", {})
        if not isinstance(objectives, dict):
            return False
        for axis, value in objectives.items():
            if not isinstance(value, (int, float)) or value <= 0:
                continue
            previous = [
                float(other.resource_summary.get("objective_summary", {}).get(axis))
                for candidate, other in self.completed
                if candidate.fidelity == fidelity
                and other is not outcome
                and (
                    outcome.trial_id is None
                    or other.trial_id != outcome.trial_id
                )
                and other.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
                and self._has_comparable_evidence(candidate, other)
                and self._has_fresh_objective_evidence(other)
                and isinstance(
                    other.resource_summary.get("objective_summary", {}).get(axis),
                    (int, float),
                )
                and float(other.resource_summary.get("objective_summary", {}).get(axis)) > 0
            ]
            if not previous:
                continue
            if axis.endswith("_ms"):
                if float(value) < min(previous) / (1 + diversity_fraction):
                    return True
            elif float(value) > max(previous) * (1 + diversity_fraction):
                return True
        return False

    def _strongest_objective_lane(
        self,
        outcome: TrialOutcome,
        fidelity: Fidelity,
    ) -> str | None:
        objectives = outcome.resource_summary.get("objective_summary", {})
        if not isinstance(objectives, dict):
            return None
        same_fidelity = [
            other
            for candidate, other in self.completed
            if candidate.fidelity == fidelity
            and other.status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            and self._has_comparable_evidence(candidate, other)
            and self._has_fresh_objective_evidence(other)
            and isinstance(other.resource_summary.get("objective_summary"), dict)
        ]
        scored: list[tuple[float, str]] = []
        for lane in ("generation_tps", "prompt_tps", "ttfr_ms"):
            value = objectives.get(lane)
            if not isinstance(value, (int, float)) or float(value) <= 0:
                continue
            references = [
                float(other.resource_summary["objective_summary"][lane])
                for other in same_fidelity
                if isinstance(
                    other.resource_summary.get("objective_summary", {}).get(lane),
                    (int, float),
                )
                and float(other.resource_summary["objective_summary"][lane]) > 0
            ]
            if not references:
                continue
            if lane.endswith("_ms"):
                competitiveness = min(references) / float(value)
            else:
                competitiveness = float(value) / max(references)
            scored.append((competitiveness, lane))
        if not scored:
            return None
        return max(scored, key=lambda item: item[0])[1]

    def _record_oom(self, candidate: Candidate, outcome: TrialOutcome) -> None:
        base = {} if candidate.parameters.get("_runtime_defaults_control") else self.config.baseline
        p = self.search_space.normalize({**base, **candidate.parameters})
        devices = p.get("llama_devices", [])
        tensor_split = p.get("tensor_split")
        branch = {
            "gpu_count": len(devices) if isinstance(devices, (list, tuple)) else 0,
            "split_mode": p.get("split_mode"),
            "tensor_split": (
                list(tensor_split) if isinstance(tensor_split, (list, tuple)) else None
            ),
            "cache_type_k": p.get("cache_type_k"),
            "cache_type_v": p.get("cache_type_v"),
            "flash_attention": p.get("flash_attention"),
            "gpu_layers": p.get("gpu_layers"),
            "mtp_enabled": p.get("mtp_enabled", True),
        }
        failure = {
            "branch": branch,
            "batch_size": int(p.get("batch_size", 2048)),
            "ubatch_size": int(p.get("ubatch_size", 512)),
            "source_trial_id": outcome.trial_id,
        }
        failures = self.empirical_memory_model.setdefault("oom_failures", [])
        if isinstance(failures, list) and failure not in failures:
            failures.append(failure)

    def _observe_anchor(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
        *,
        enqueue: bool = True,
    ) -> None:
        if outcome.score is None or outcome.status not in {
            TrialStatus.COMPLETED,
            TrialStatus.PROMOTED,
        } or not self._has_comparable_evidence(
            candidate, outcome
        ) or not self._has_fresh_objective_evidence(outcome):
            return
        if (
            self._is_effective_baseline(candidate)
            and candidate.reason != ProposalReason.DRIFT_ANCHOR
            and candidate.fidelity == Fidelity.SMOKE
        ):
            self.anchor_scores.append(float(outcome.score))
            return
        if candidate.reason != ProposalReason.DRIFT_ANCHOR:
            return
        # Keep the drift reference fixed.  Folding every drift anchor into the
        # reference causes sustained monotonic drift to move the goalposts and
        # eventually hide itself.  Existing post15 state migrates naturally: the
        # oldest persisted anchor remains the reference.
        reference = self.anchor_scores[0] if self.anchor_scores else outcome.score
        drift_percent = (float(outcome.score) / reference - 1) * 100 if reference else 0.0
        event = {
            "trial_id": outcome.trial_id,
            "reference_score": reference,
            "observed_score": outcome.score,
            "drift_percent": drift_percent,
            "exceeds_threshold": (
                abs(drift_percent) > self.config.optimizer.max_anchor_drift_percent
            ),
        }
        outcome.resource_summary["anchor_drift"] = event
        self.drift_events.append(event)
        self.anchor_scores.append(float(outcome.score))
        # Bound diagnostic history; index 0 is the fixed reference and must stay.
        if len(self.anchor_scores) > 64:
            self.anchor_scores[:] = [self.anchor_scores[0], *self.anchor_scores[-63:]]
        if enqueue and event["exceeds_threshold"]:
            finalists = [
                item
                for item in self.completed
                if item[1].score is not None
                and item[1].status in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
                and self._has_comparable_evidence(item[0], item[1])
                and self._has_fresh_objective_evidence(item[1])
                and not item[0].diagnostic_only
                and not self._is_effective_baseline(item[0])
            ]
            finalists.sort(key=lambda item: item[1].score or float("-inf"), reverse=True)
            for prior, prior_outcome in finalists[:3]:
                self.finalist_pool.append(
                    Candidate(
                        parameters=prior.parameters,
                        reason=ProposalReason.REGRESSION_VERIFICATION,
                        parent_trial_id=prior_outcome.trial_id,
                        fidelity=Fidelity.NEAR_FULL,
                    )
                )

    def _is_effective_baseline(self, candidate: Candidate) -> bool:
        if candidate.parameters.get("_runtime_defaults_control"):
            return False
        baseline = self.search_space.normalize(dict(self.config.baseline))
        effective = self.search_space.normalize(
            {**self.config.baseline, **candidate.parameters}
        )
        return Candidate(
            baseline,
            ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        ).canonical_parameters() == Candidate(
            effective,
            ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        ).canonical_parameters()

    def _observe_ordered(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
        *,
        enqueue: bool = True,
    ) -> None:
        # Ordered tuning remains deliberately low-fidelity: new parameter points are
        # discovered cheaply at F0 and can then earn promotion through the normal
        # racing machinery.  post22 makes the F0 explorer adaptive (dynamic numeric
        # values, objective lanes, and parent-directed continuation) instead of a
        # finite anchor walk.
        if (
            candidate.fidelity != Fidelity.SMOKE
            or candidate.reason
            in {
                ProposalReason.DRIFT_ANCHOR,
                ProposalReason.DIAGNOSTIC_CONTROL,
            }
            or outcome.status not in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            or outcome.score is None
            or not self._has_comparable_evidence(candidate, outcome)
            or not self._has_fresh_objective_evidence(outcome)
        ):
            return
        active = [
            spec
            for spec in self.search_space.parameters
            if spec.kind == ParameterKind.ORDERED
            and spec.name in candidate.parameters
            and spec.active(candidate.parameters)
            and isinstance(candidate.parameters.get(spec.name), (int, float))
            and not isinstance(candidate.parameters.get(spec.name), bool)
        ]
        if not active:
            return

        lane = self.adaptive_lanes.get(_candidate_fingerprint(candidate), "balanced")

        # If this point came from an adaptive parent, continue the parameter that
        # actually changed.  Otherwise rotate across active dimensions so a broad
        # baseline does not always tune only batch_size.
        parent_parameters: dict[str, Any] | None = None
        if candidate.parent_trial_id is not None:
            for prior, prior_outcome in self.completed:
                if prior_outcome.trial_id == candidate.parent_trial_id:
                    parent_parameters = prior.parameters
                    break
        changed_ordered = []
        if parent_parameters is not None:
            changed_ordered = [
                spec
                for spec in active
                if parent_parameters.get(spec.name) != candidate.parameters.get(spec.name)
            ]
        if len(changed_ordered) > 1:
            # A multi-parameter child is interaction evidence, not a marginal causal
            # observation.  Feeding its joint score into one coordinate explorer was
            # a post25 source of false blame/credit (for example batch_size×ubatch).
            # The durable trial remains available to Pareto/promotion logic; only the
            # one-dimensional learner abstains.
            return
        if changed_ordered:
            # A parent-child result is causal evidence only for the ordered
            # coordinate that actually changed. Falling through to unchanged
            # coordinates after an ineligible/unsupported changed parameter would
            # silently attribute the same score to a parameter that never moved.
            active = changed_ordered
        else:
            offset = (outcome.trial_id or len(self.completed)) % len(active)
            active = [active[(offset + index) % len(active)] for index in range(len(active))]

        for spec in active:
            current = candidate.parameters.get(spec.name)
            if not isinstance(current, (int, float)) or isinstance(current, bool):
                continue
            effective_lane = lane
            if spec.name.startswith("mtp_"):
                mtp_evidence = outcome.resource_summary.get("mtp_evidence", {})
                if not isinstance(mtp_evidence, dict) or mtp_evidence.get("verified") is not True:
                    # Do not infer an MTP operating direction from a run where the
                    # draft path itself was not durably verified.
                    continue
                effective_lane = "generation_tps"
            signal = self._adaptive_signal(outcome, effective_lane)
            if signal is None:
                continue
            numeric_values = tuple(
                value
                for value in spec.values
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            )
            if not numeric_values:
                continue
            base = {key: value for key, value in candidate.parameters.items() if key != spec.name}
            key = json_fingerprint(
                {"parameter": spec.name, "branch": base, "lane": effective_lane}
            )
            explorer = self.ordered_explorers.get(key)
            if explorer is None:
                explorer = OrderedExplorer(
                    numeric_values,
                    practical_fraction=(self.config.optimizer.practical_improvement_percent / 100),
                    confirmations=self.config.optimizer.ordered_confirmation_runs,
                    lower_bound=spec.lower_bound,
                    upper_bound=spec.upper_bound,
                    quantum=spec.quantum,
                    scale=spec.scale,
                )
                self.ordered_explorers[key] = explorer
                self.ordered_bases[key] = base
                self.ordered_metadata[key] = {
                    "parameter": spec.name,
                    "lane": effective_lane,
                    "runtime_flag": spec.runtime_flag,
                }
            try:
                explorer.observe(current, float(signal))
            except ValueError:
                continue
            maturity = self._ordered_comparison_state(explorer)
            confirmation_value = maturity.get("confirmation_value")
            if confirmation_value is not None:
                confirmation = Candidate(
                    parameters={**base, spec.name: confirmation_value},
                    reason=ProposalReason.REGRESSION_VERIFICATION,
                    parent_trial_id=outcome.trial_id,
                    fidelity=Fidelity.SMOKE,
                )
                fingerprint = _candidate_fingerprint(confirmation)
                if enqueue and self._enqueue_unique(confirmation):
                    self.adaptive_lanes[fingerprint] = effective_lane
                return
            proposal = explorer.propose(start=current)
            if proposal is None:
                continue
            if proposal.reason == "regression-confirmation":
                reason = ProposalReason.REGRESSION_VERIFICATION
            elif explorer.dynamic and (
                candidate.reason
                in {ProposalReason.ADAPTIVE_REFINEMENT, ProposalReason.ADAPTIVE_INTERACTION}
                or _candidate_fingerprint(candidate) in self.adaptive_lanes
            ):
                reason = ProposalReason.ADAPTIVE_REFINEMENT
            elif proposal.reason == "outward-probe":
                reason = ProposalReason.OUTWARD_PROBE
            else:
                reason = ProposalReason.ORDERED_NEIGHBOR
            refined = Candidate(
                parameters={**base, spec.name: proposal.value},
                reason=reason,
                parent_trial_id=outcome.trial_id,
                fidelity=Fidelity.SMOKE,
            )
            fingerprint = _candidate_fingerprint(refined)
            if enqueue and self._enqueue_unique(refined):
                self.adaptive_lanes[fingerprint] = effective_lane
            return

    def _adaptive_signal(self, outcome: TrialOutcome, lane: str) -> float | None:
        if lane == "balanced":
            return float(outcome.score) if outcome.score is not None else None
        objectives = outcome.resource_summary.get("objective_summary", {})
        if not isinstance(objectives, dict):
            return None
        value = objectives.get(lane)
        if not isinstance(value, (int, float)) or float(value) <= 0:
            return None
        if lane.endswith("_ms"):
            return 1_000_000.0 / float(value)
        return float(value)

    def _observe_tensor_split(
        self,
        candidate: Candidate,
        outcome: TrialOutcome,
    ) -> None:
        split = candidate.parameters.get("tensor_split")
        if (
            not isinstance(split, (list, tuple))
            or len(split) < 2
            or outcome.status not in {TrialStatus.COMPLETED, TrialStatus.PROMOTED}
            or outcome.score is None
            or not self._has_comparable_evidence(candidate, outcome)
            or not self._has_fresh_objective_evidence(outcome)
        ):
            return
        branch = _tensor_refinement_branch(candidate)
        related = sum(
            1
            for prior, prior_outcome in self.completed
            if isinstance(prior.parameters.get("tensor_split"), (list, tuple))
            and len(prior.parameters["tensor_split"]) == len(split)
            and _tensor_refinement_branch(prior) == branch
            and prior_outcome.status in _SUCCESSFUL
            and self._has_comparable_evidence(prior, prior_outcome)
            and self._has_fresh_objective_evidence(prior_outcome)
        )
        telemetry = outcome.resource_summary.get("telemetry", {})
        gpu = telemetry.get("gpu", {}) if isinstance(telemetry, dict) else {}
        headroom = [
            float(values.get("minimum_free_vram_mib", 0.0))
            for _card, values in sorted(gpu.items())
            if isinstance(values, dict)
            and isinstance(values.get("minimum_free_vram_mib"), (int, float))
        ]
        if len(headroom) != len(split):
            headroom = []
        neighbors = list(adaptive_simplex_neighbors(
            split,
            refinement_generation=related,
            per_gpu_headroom_mib=headroom or None,
            minimum_component=(
                self.config.gpu_topology.minimum_tensor_split_share
                if self.config.gpu_topology.policy == "fixed"
                else 0.02
            ),
        ))
        if headroom:
            neighbors.sort(
                key=lambda neighbor: sum(
                    float(weight) * float(room)
                    for weight, room in zip(neighbor, headroom, strict=True)
                ),
                reverse=True,
            )
        elif len(neighbors) > 1:
            # Preserve two opposite simplex directions without admitting the full
            # O(gpu_count^2) neighborhood into the queue at once.
            neighbors = [neighbors[0], neighbors[-1], *neighbors[1:-1]]

        self._compact_pending_queue()
        pending_tensor = [
            item
            for item in self.queue
            if item.reason == ProposalReason.TENSOR_SPLIT_REFINEMENT
        ]
        branch_pending = sum(
            _tensor_refinement_branch(item) == branch for item in pending_tensor
        )
        slots = min(
            _MAX_PENDING_TENSOR_REFINEMENTS - len(pending_tensor),
            _MAX_PENDING_TENSOR_REFINEMENTS_PER_BRANCH - branch_pending,
        )
        if slots <= 0:
            return
        added = 0
        for neighbor in neighbors:
            parameters = dict(candidate.parameters)
            parameters["tensor_split"] = neighbor
            refined = Candidate(
                parameters=parameters,
                reason=ProposalReason.TENSOR_SPLIT_REFINEMENT,
                parent_trial_id=outcome.trial_id,
                fidelity=candidate.fidelity,
                diagnostic_only=candidate.diagnostic_only,
            )
            if self._enqueue_unique(refined):
                added += 1
                if added >= slots:
                    break


def _parse_visible_subset(value: Any) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        parsed = tuple(int(part.strip()) for part in str(value).split(",") if part.strip())
    except ValueError:
        return None
    return parsed or None


def strategic_gpu_subsets(
    values: tuple[Any, ...],
    baseline_visible: Any,
) -> tuple[tuple[int, ...], ...]:
    """Return broad topology coverage without a Cartesian quick-phase explosion."""
    subsets = [
        tuple(int(item) for item in value)
        for value in values
        if isinstance(value, (list, tuple)) and value
    ]
    if not subsets:
        return ()
    available = set(subsets)
    baseline = _parse_visible_subset(baseline_visible)
    chosen: list[tuple[int, ...]] = []

    def add(value: tuple[int, ...] | None) -> None:
        if value is not None and value in available and value not in chosen:
            chosen.append(value)

    add(baseline)
    add(tuple(reversed(baseline)) if baseline else None)

    # One representative for every GPU count keeps scaling behavior observable.
    for count in sorted({len(value) for value in subsets}):
        candidates = [value for value in subsets if len(value) == count]
        if baseline:
            candidates.sort(
                key=lambda value: (
                    -len(set(value) & set(baseline)),
                    value,
                )
            )
        else:
            candidates.sort()
        add(candidates[0] if candidates else None)

    # A same-size topology maximally different from the baseline catches physical-GPU
    # heterogeneity without testing every ordered pair.
    if baseline:
        same_size = [value for value in subsets if len(value) == len(baseline)]
        if same_size:
            same_size.sort(
                key=lambda value: (
                    len(set(value) & set(baseline)),
                    value,
                )
            )
            add(same_size[0])

    largest = max(len(value) for value in subsets)
    largest_values = sorted(value for value in subsets if len(value) == largest)
    if largest_values:
        add(largest_values[0])
        add(tuple(reversed(largest_values[0])))
    return tuple(chosen)


def _preferred_split_mode(values: tuple[Any, ...], baseline: dict[str, Any]) -> str:
    modes = tuple(str(value) for value in values)
    configured = str(baseline.get("split_mode", ""))
    if configured in modes:
        return configured
    if "layer" in modes:
        return "layer"
    return modes[0] if modes else "layer"


def _candidate_subset(candidate: Candidate) -> tuple[int, ...] | None:
    value = candidate.parameters.get("gpu_subset")
    if not isinstance(value, (list, tuple)):
        return None
    return tuple(int(item) for item in value)


def _branch_seed_priority(
    candidate: Candidate,
    *,
    best_mode: str | None,
    preferred_subset: tuple[int, ...] | None,
) -> tuple[int, int, int, str]:
    subset = _candidate_subset(candidate)
    mode = str(candidate.parameters.get("split_mode", ""))
    return (
        0 if mode == best_mode else 1,
        0 if preferred_subset is not None and subset == preferred_subset else 1,
        len(subset) if subset is not None else 999,
        _candidate_fingerprint(candidate),
    )


def _candidate_fingerprint(candidate: Candidate) -> str:
    return json_fingerprint(
        {
            "parameters": candidate.canonical_parameters(),
            "fidelity": int(candidate.fidelity),
        }
    )


def _tensor_refinement_branch(candidate: Candidate) -> str:
    parameters = candidate.canonical_parameters()
    parameters.pop("tensor_split", None)
    return json_fingerprint(
        {
            "parameters": parameters,
            "fidelity": int(candidate.fidelity),
            "diagnostic_only": candidate.diagnostic_only,
        }
    )


def _confidence(outcome: TrialOutcome) -> ConfidenceScore:
    raw = outcome.resource_summary.get("score_confidence", {})
    if isinstance(raw, dict) and all(
        isinstance(raw.get(key), (int, float)) for key in ("median", "low", "high", "repetitions")
    ):
        return ConfidenceScore(
            median=float(raw["median"]),
            low=float(raw["low"]),
            high=float(raw["high"]),
            repetitions=int(raw["repetitions"]),
        )
    score = float(outcome.score or 0.0)
    return ConfidenceScore(score, score, score, 1)


def _candidate_to_dict(candidate: Candidate) -> dict[str, Any]:
    return {
        "parameters": candidate.canonical_parameters(),
        "reason": candidate.reason.value,
        "parent_trial_id": candidate.parent_trial_id,
        "fidelity": int(candidate.fidelity),
        "diagnostic_only": candidate.diagnostic_only,
    }


def _candidate_from_dict(value: dict[str, Any]) -> Candidate:
    return Candidate(
        parameters=dict(value["parameters"]),
        reason=ProposalReason(str(value["reason"])),
        parent_trial_id=(
            int(value["parent_trial_id"]) if value.get("parent_trial_id") is not None else None
        ),
        fidelity=Fidelity(int(value["fidelity"])),
        diagnostic_only=bool(value.get("diagnostic_only", False)),
    )


def _state_to_json(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_state_to_json(item) for item in value]
    if isinstance(value, list):
        return [_state_to_json(item) for item in value]
    return value


def _state_from_json(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_state_from_json(item) for item in value)
    return value
