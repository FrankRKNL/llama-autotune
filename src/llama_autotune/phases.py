from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .types import Fidelity


class PhaseName(StrEnum):
    LEGACY = "legacy"
    SMOKE = "smoke"
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"
    CONFIRMATION = "confirmation"
    STRESS = "stress"


@dataclass(frozen=True)
class PhasePolicy:
    name: PhaseName
    rank: int
    max_fidelity: Fidelity
    default_trial_cap: int | None
    description: str


PHASE_POLICIES: dict[PhaseName, PhasePolicy] = {
    PhaseName.LEGACY: PhasePolicy(
        PhaseName.LEGACY,
        -1,
        Fidelity.FINALIST,
        None,
        "Evidence migrated from a pre-phase study.",
    ),
    PhaseName.SMOKE: PhasePolicy(
        PhaseName.SMOKE,
        0,
        Fidelity.SMOKE,
        1,
        "Baseline feasibility and lifecycle verification.",
    ),
    PhaseName.QUICK: PhasePolicy(
        PhaseName.QUICK,
        1,
        Fidelity.CORE,
        12,
        "Broad, inexpensive exploration and major branch screening.",
    ),
    PhaseName.STANDARD: PhasePolicy(
        PhaseName.STANDARD,
        2,
        Fidelity.EXTENDED,
        100,
        "Representative workloads and conditional interaction search.",
    ),
    PhaseName.DEEP: PhasePolicy(
        PhaseName.DEEP,
        3,
        Fidelity.NEAR_FULL,
        None,
        "Long-context refinement and selective near-full qualification.",
    ),
    PhaseName.CONFIRMATION: PhasePolicy(
        PhaseName.CONFIRMATION,
        4,
        Fidelity.CONFIRMATION,
        None,
        "Repeated finalist confirmation under randomized restart conditions.",
    ),
    PhaseName.STRESS: PhasePolicy(
        PhaseName.STRESS,
        5,
        Fidelity.CONFIRMATION,
        None,
        "Sustained stability and resource-headroom qualification.",
    ),
}


def parse_phase(value: str | PhaseName) -> PhaseName:
    try:
        return value if isinstance(value, PhaseName) else PhaseName(value)
    except ValueError as exc:
        supported = ", ".join(item.value for item in PhaseName if item is not PhaseName.LEGACY)
        raise ValueError(f"unsupported phase {value!r}; choose one of: {supported}") from exc


def default_phase_for_mode(mode: str) -> PhaseName:
    mapping = {
        "quick": PhaseName.QUICK,
        "standard": PhaseName.STANDARD,
        "deep": PhaseName.DEEP,
        "exhaustive": PhaseName.STRESS,
    }
    return mapping[mode]
