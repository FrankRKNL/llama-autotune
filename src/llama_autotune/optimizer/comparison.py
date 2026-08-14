from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..types import Candidate, Fidelity
from ..util import json_fingerprint

COMPARISON_RESERVATION_PROTOCOL = "atomic-comparison-reservation-v1"


@dataclass(frozen=True)
class ComparisonMemberPlan:
    role: str
    candidate: Candidate
    candidate_fingerprint: str
    required_cost: float
    base_cost: float
    sentinel_cost: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "member_key": json_fingerprint(
                {
                    "role": self.role,
                    "candidate_fingerprint": self.candidate_fingerprint,
                    "fidelity": int(self.candidate.fidelity),
                }
            ),
            "role": self.role,
            "candidate_fingerprint": self.candidate_fingerprint,
            "parent_trial_id": self.candidate.parent_trial_id,
            "fidelity": int(self.candidate.fidelity),
            "reason": self.candidate.reason.value,
            "parameters": self.candidate.canonical_parameters(),
            "diagnostic_only": self.candidate.diagnostic_only,
            "required_cost": float(self.required_cost),
            "base_cost": float(self.base_cost),
            "sentinel_cost": float(self.sentinel_cost),
            "detail": {
                "base_cost": float(self.base_cost),
                "sentinel_cost": float(self.sentinel_cost),
                "reason": self.candidate.reason.value,
            },
        }


@dataclass(frozen=True)
class ComparisonSetPlan:
    comparison_key: str
    phase_id: str
    fidelity: Fidelity
    members: tuple[ComparisonMemberPlan, ...]
    required_cost: float
    phase_remaining: float | None
    study_remaining: float
    feasible: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": COMPARISON_RESERVATION_PROTOCOL,
            "comparison_key": self.comparison_key,
            "phase_id": self.phase_id,
            "fidelity": int(self.fidelity),
            "members": [member.to_dict() for member in self.members],
            "required_cost": float(self.required_cost),
            "phase_remaining": self.phase_remaining,
            "study_remaining": float(self.study_remaining),
            "feasible": self.feasible,
            "reasons": list(self.reasons),
        }


def comparison_key(
    *,
    phase_id: str,
    fidelity: Fidelity,
    members: Iterable[ComparisonMemberPlan],
    comparison_signature: str,
) -> str:
    """Stable identity for an immutable minimum-useful comparison contract."""

    identities = sorted(
        (member.role, member.candidate_fingerprint) for member in members
    )
    return json_fingerprint(
        {
            "protocol": COMPARISON_RESERVATION_PROTOCOL,
            "phase_id": phase_id,
            "fidelity": int(fidelity),
            "comparison_signature": comparison_signature,
            "members": identities,
        }
    )


def reserved_pending_cost(
    reservations: Iterable[dict[str, Any]],
    *,
    excluding_candidate_fingerprint: str | None = None,
) -> float:
    """Return outstanding reserve without double-counting admitted trials.

    A member in ``admitted``/``running`` state is already charged through the
    trial-level normalized-cost reservation.  Only pending members sequester
    otherwise unconsumed budget.  The candidate currently requesting admission may
    spend its own reserve, so that member is excluded by fingerprint.
    """

    total = 0.0
    for reservation in reservations:
        if str(reservation.get("state")) != "active":
            continue
        members = reservation.get("members", [])
        if not isinstance(members, (list, tuple)):
            continue
        for member in members:
            if not isinstance(member, dict) or str(member.get("state")) != "pending":
                continue
            if (
                excluding_candidate_fingerprint is not None
                and str(member.get("candidate_fingerprint"))
                == excluding_candidate_fingerprint
            ):
                continue
            cost = member.get("required_cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                total += max(0.0, float(cost))
    return total
