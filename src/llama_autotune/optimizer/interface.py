from __future__ import annotations

from typing import Protocol

from ..types import Candidate, TrialOutcome


class ProposalEngine(Protocol):
    def propose(self) -> Candidate | None: ...

    def observe(self, candidate: Candidate, outcome: TrialOutcome) -> None: ...
