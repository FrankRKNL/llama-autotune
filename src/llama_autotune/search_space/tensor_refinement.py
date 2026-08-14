from __future__ import annotations

import math
from collections.abc import Iterable


def normalize_simplex(values: Iterable[float]) -> tuple[float, ...]:
    numbers = tuple(float(value) for value in values)
    if len(numbers) < 2:
        raise ValueError("tensor split requires at least two GPUs")
    if any(not math.isfinite(value) or value <= 0 for value in numbers):
        raise ValueError("tensor split components must be finite and positive")
    total = sum(numbers)
    normalized = [round(value / total, 8) for value in numbers]
    normalized[-1] = round(normalized[-1] + 1.0 - sum(normalized), 8)
    if any(value <= 0 for value in normalized):
        raise ValueError("normalized tensor split contains a nonpositive component")
    return tuple(normalized)


def adaptive_simplex_neighbors(
    values: Iterable[float],
    *,
    refinement_generation: int,
    per_gpu_headroom_mib: Iterable[float] | None = None,
    minimum_component: float = 0.02,
) -> tuple[tuple[float, ...], ...]:
    center = normalize_simplex(values)
    count = len(center)
    # The scale shrinks continuously; it is not a permanent fixed grid.
    scale = max(0.005, 0.12 / math.sqrt(1 + max(0, refinement_generation)))
    headroom = (
        tuple(float(value) for value in per_gpu_headroom_mib)
        if per_gpu_headroom_mib is not None
        else ()
    )
    directions: list[tuple[int, int]] = [
        (left, right) for left in range(count) for right in range(count) if left != right
    ]
    if len(headroom) == count:
        # Prefer shifting placement toward the GPU with more measured room.
        directions.sort(
            key=lambda pair: headroom[pair[0]] - headroom[pair[1]],
            reverse=True,
        )
    result: set[tuple[float, ...]] = set()
    for receiver, donor in directions:
        maximum = center[donor] - minimum_component
        delta = min(scale, maximum)
        if delta <= 0:
            continue
        proposed = list(center)
        proposed[receiver] += delta
        proposed[donor] -= delta
        normalized = normalize_simplex(proposed)
        if normalized != center:
            result.add(normalized)
    return tuple(sorted(result))
