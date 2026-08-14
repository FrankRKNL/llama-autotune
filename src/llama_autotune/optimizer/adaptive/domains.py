"""Parameter domains for the adaptive search policy.

A domain is the legal, capability-derived value set for one parameter.  The
search policy never hardcodes hardware-specific grids: domains are supplied by
the caller (from discovery/search-space construction) and the policy only
interprets their structure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Number = int | float


@dataclass(frozen=True)
class ParameterDomain:
    """One tunable parameter's legal domain.

    ``kind`` is ``ordered`` for numeric/discrete line-searchable parameters
    (batch sizes, ubatch, threads, MTP probabilities...) or ``structural`` for
    categorical parameters that define search branches (split_mode, cache
    types, flash attention...).

    Ordered domains carry optional numeric bounds, a quantum and a scale.  The
    coarse anchors in ``values`` are hardware-sensible reference points; the
    policy is free to probe between them but never outside the bounds.
    """

    name: str
    kind: str
    values: tuple[Any, ...] = ()
    lower_bound: Number | None = None
    upper_bound: Number | None = None
    quantum: Number | None = None
    scale: str = "linear"
    # Resource-monotone parameters (larger value => more memory) allow safe
    # OOM-boundary inference.  Conservative default: no inference.
    resource_monotone: bool = False

    def __post_init__(self) -> None:
        if self.kind not in {"ordered", "structural"}:
            raise ValueError(f"unknown domain kind {self.kind!r}")
        if self.kind == "ordered" and not self.values and self.lower_bound is None:
            raise ValueError(f"ordered domain {self.name!r} needs values or bounds")
        if self.scale not in {"linear", "log2"}:
            raise ValueError("scale must be 'linear' or 'log2'")
        if (self.lower_bound is None) != (self.upper_bound is None):
            raise ValueError("bounds must be provided together")

    @property
    def dynamic(self) -> bool:
        return self.lower_bound is not None and self.upper_bound is not None

    def contains(self, value: Any) -> bool:
        if self.dynamic:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return False
            return float(self.lower_bound) <= number <= float(self.upper_bound)
        return value in self.values

    def coordinate(self, value: Number) -> float:
        number = float(value)
        if self.scale == "log2":
            if number <= 0:
                raise ValueError("log2 domains require positive values")
            return math.log2(number)
        return number

    def from_coordinate(self, coordinate: float) -> float:
        return 2.0**coordinate if self.scale == "log2" else coordinate

    def normalize(self, value: Number) -> Number:
        """Snap a value onto the quantum grid inside the bounds.

        Snapping always happens in value space so hardware-aligned grids
        (multiples of the quantum) survive both scales; the ``log2`` scale only
        affects step/midpoint geometry, not the legal value lattice.
        """
        if not self.dynamic:
            return value
        quantum = float(self.quantum) if self.quantum is not None else self._anchor_gap()
        origin = float(self.lower_bound)
        steps = round((float(value) - origin) / quantum)
        snapped = origin + steps * quantum
        snapped = min(float(self.upper_bound), max(origin, snapped))
        if self._integer_domain():
            return int(round(snapped))
        decimals = max(0, int(math.ceil(-math.log10(quantum))) + 2) if quantum < 1 else 8
        return round(snapped, decimals)

    def coarse_values(self) -> tuple[Any, ...]:
        """Sorted legal anchor values, restricted to the bounds."""
        if not self.dynamic:
            return tuple(sorted(self.values))
        return tuple(
            sorted(
                value
                for value in self.values
                if float(self.lower_bound) <= float(value) <= float(self.upper_bound)
            )
        )

    def restrict_upper(self, new_upper: Number) -> "ParameterDomain":
        """Return a copy whose upper bound only shrinks (OOM learning)."""
        if not self.dynamic:
            raise ValueError("finite domains cannot be boundary-restricted")
        if float(new_upper) >= float(self.upper_bound):
            return self
        return ParameterDomain(
            name=self.name,
            kind=self.kind,
            values=tuple(
                value for value in self.values if float(value) <= float(new_upper)
            ),
            lower_bound=self.lower_bound,
            upper_bound=new_upper,
            quantum=self.quantum,
            scale=self.scale,
            resource_monotone=self.resource_monotone,
        )

    def _anchor_gap(self) -> float:
        numeric = sorted(float(value) for value in self.values)
        gaps = [b - a for a, b in zip(numeric, numeric[1:]) if b > a]
        return min(gaps) if gaps else 1.0

    def _integer_domain(self) -> bool:
        def is_int(item: Any) -> bool:
            return isinstance(item, int) and not isinstance(item, bool)

        candidates = [*self.values]
        if self.lower_bound is not None:
            candidates.extend([self.lower_bound, self.upper_bound, self.quantum])
        return bool(candidates) and all(
            item is None or is_int(item) for item in candidates
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "values": list(self.values),
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "quantum": self.quantum,
            "scale": self.scale,
            "resource_monotone": self.resource_monotone,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParameterDomain":
        return cls(
            name=str(data["name"]),
            kind=str(data["kind"]),
            values=tuple(data.get("values", ())),
            lower_bound=data.get("lower_bound"),
            upper_bound=data.get("upper_bound"),
            quantum=data.get("quantum"),
            scale=str(data.get("scale", "linear")),
            resource_monotone=bool(data.get("resource_monotone", False)),
        )


@dataclass
class DomainRegistry:
    """All tunable domains plus which structural parameters define branches."""

    ordered: dict[str, ParameterDomain] = field(default_factory=dict)
    structural: dict[str, ParameterDomain] = field(default_factory=dict)
    # Names of structural parameters whose combination defines a branch
    # identity.  Defaults to every structural domain.
    branch_parameters: tuple[str, ...] = ()

    def add(self, domain: ParameterDomain) -> None:
        if domain.kind == "ordered":
            self.ordered[domain.name] = domain
        else:
            self.structural[domain.name] = domain

    def effective_branch_parameters(self) -> tuple[str, ...]:
        if self.branch_parameters:
            return tuple(self.branch_parameters)
        return tuple(sorted(self.structural))

    def branch_configurations(self) -> tuple[tuple[tuple[str, Any], ...], ...]:
        """Enumerate structural branch identities (bounded Cartesian product)."""
        names = self.effective_branch_parameters()
        configs: list[tuple[tuple[str, Any], ...]] = [()]
        for name in names:
            domain = self.structural[name]
            configs = [
                (*config, (name, value)) for config in configs for value in domain.values
            ]
        return tuple(configs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordered": [domain.to_dict() for domain in self.ordered.values()],
            "structural": [domain.to_dict() for domain in self.structural.values()],
            "branch_parameters": list(self.branch_parameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DomainRegistry":
        registry = cls()
        for item in data.get("ordered", []):
            registry.add(ParameterDomain.from_dict(item))
        for item in data.get("structural", []):
            registry.add(ParameterDomain.from_dict(item))
        registry.branch_parameters = tuple(data.get("branch_parameters", ()))
        return registry
