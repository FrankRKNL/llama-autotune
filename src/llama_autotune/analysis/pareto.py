from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TypeVar

T = TypeVar("T")


def pareto_front(
    items: Iterable[T],
    objectives: tuple[Callable[[T], float], ...],
    *,
    maximize: tuple[bool, ...] | None = None,
) -> list[T]:
    values = list(items)
    directions = maximize or tuple(True for _ in objectives)
    if len(directions) != len(objectives):
        raise ValueError("maximize must match objective count")

    def dominates(left: T, right: T) -> bool:
        weak = True
        strict = False
        for objective, higher in zip(objectives, directions, strict=True):
            a, b = objective(left), objective(right)
            if (a < b) if higher else (a > b):
                weak = False
                break
            strict |= (a > b) if higher else (a < b)
        return weak and strict

    return [
        candidate
        for candidate in values
        if not any(other is not candidate and dominates(other, candidate) for other in values)
    ]
