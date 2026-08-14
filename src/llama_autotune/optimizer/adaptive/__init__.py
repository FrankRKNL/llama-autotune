"""Adaptive coarse-to-fine search policy (POST46).

This package is the redesigned *search policy* half of llama-autotune.  It is
deliberately separated from the execution/evidence engine: every component here
is pure, deterministic under a fixed evidence stream, and fully serializable, so
it can be driven by a synthetic objective surface in tests without Docker, GPUs,
or a live llama-server.

Components
----------
``domains``      capability-derived value domains (no hardcoded grids).
``coordinate``   one-dimensional direction/expand/bracket/refine line search.
``noise``        learned measurement noise + adaptive confirmation policy.
``branches``     structural (categorical) branch incumbents, domination, Pareto.
"""

from .branches import BranchManager, BranchState, BranchStatus
from .coordinate import CoordinateProposal, CoordinateSearch, CoordinateState
from .domains import DomainRegistry, ParameterDomain
from .noise import ConfirmationDecision, ConfirmationPolicy, NoiseModel

__all__ = [
    "BranchManager",
    "BranchState",
    "BranchStatus",
    "CoordinateProposal",
    "CoordinateSearch",
    "CoordinateState",
    "ConfirmationDecision",
    "ConfirmationPolicy",
    "DomainRegistry",
    "NoiseModel",
    "ParameterDomain",
]
