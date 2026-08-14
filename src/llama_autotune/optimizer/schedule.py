from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Collection


@dataclass(frozen=True)
class ScheduledExecution:
    randomization_block: int
    sequence_position: int
    candidate_fingerprint: str
    workload_definition_fingerprint: str
    repetition_index: int
    schedule_reason: str
    seed: int
    trial_id: int | None = None


def build_candidate_schedule(
    *,
    candidate_fingerprint: str,
    trial_id: int,
    workload_missing_indices: dict[str, list[int]],
    seed: int,
    schedule_reason: str,
    deferred_workload_fingerprints: Collection[str] | None = None,
) -> list[ScheduledExecution]:
    """Build deterministic randomized repetition blocks with optional late gates.

    Ordinary scored workloads are randomized inside their repetition block. Expensive
    gate workloads (currently the long-context sentinel) can be deferred until every
    ordinary repetition has completed.  This preserves randomization among comparable
    measurements while giving sequential racing a chance to reject a clearly dominated
    candidate before spending time on a zero-weight qualification sentinel.
    """
    rng = random.Random(seed)
    deferred = {str(item) for item in (deferred_workload_fingerprints or ())}
    repetitions = sorted(
        {
            repetition
            for values in workload_missing_indices.values()
            for repetition in values
        }
    )
    output: list[ScheduledExecution] = []
    position = 0
    block_number = 0

    def append_block(workloads: list[str], repetition: int, block: int) -> None:
        nonlocal position
        rng.shuffle(workloads)
        for fingerprint in workloads:
            output.append(
                ScheduledExecution(
                    randomization_block=block,
                    sequence_position=position,
                    candidate_fingerprint=candidate_fingerprint,
                    workload_definition_fingerprint=fingerprint,
                    repetition_index=repetition,
                    schedule_reason=schedule_reason,
                    seed=seed,
                    trial_id=trial_id,
                )
            )
            position += 1

    # Cheap/scored evidence first. Each repetition remains its own racing boundary.
    for repetition in repetitions:
        regular = sorted(
            fingerprint
            for fingerprint, values in workload_missing_indices.items()
            if repetition in values and fingerprint not in deferred
        )
        if regular:
            append_block(regular, repetition, block_number)
            block_number += 1

    # Zero-weight or otherwise explicitly deferred gates run only after the useful
    # evidence above survives all earlier sequential-pruning boundaries.
    for repetition in repetitions:
        late = sorted(
            fingerprint
            for fingerprint, values in workload_missing_indices.items()
            if repetition in values and fingerprint in deferred
        )
        if late:
            append_block(late, repetition, block_number)
            block_number += 1
    return output


def build_confirmation_schedule(
    *,
    candidates: dict[str, dict[str, list[int]]],
    seed: int,
    anchor_candidate_fingerprint: str | None = None,
) -> list[ScheduledExecution]:
    """Build balanced candidate/repetition blocks with randomized placement."""
    rng = random.Random(seed)
    repetitions = sorted(
        {
            repetition
            for workloads in candidates.values()
            for indices in workloads.values()
            for repetition in indices
        }
    )
    output: list[ScheduledExecution] = []
    position = 0
    prior_first: str | None = None
    for block_number, repetition in enumerate(repetitions):
        candidate_order = sorted(candidates)
        rng.shuffle(candidate_order)
        if len(candidate_order) > 1 and candidate_order[0] == prior_first:
            candidate_order = [*candidate_order[1:], candidate_order[0]]
        prior_first = candidate_order[0] if candidate_order else None
        for candidate in candidate_order:
            workload_order = sorted(
                fingerprint
                for fingerprint, indices in candidates[candidate].items()
                if repetition in indices
            )
            rng.shuffle(workload_order)
            for fingerprint in workload_order:
                reason = (
                    "baseline-anchor"
                    if candidate == anchor_candidate_fingerprint
                    else "candidate-confirmation"
                )
                output.append(
                    ScheduledExecution(
                        randomization_block=block_number,
                        sequence_position=position,
                        candidate_fingerprint=candidate,
                        workload_definition_fingerprint=fingerprint,
                        repetition_index=repetition,
                        schedule_reason=reason,
                        seed=seed,
                    )
                )
                position += 1
    return output


def validate_schedule(entries: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    positions = [int(item["sequence_position"]) for item in entries]
    if len(positions) != len(set(positions)):
        errors.append("duplicate sequence positions")
    if positions and sorted(positions) != list(range(min(positions), max(positions) + 1)):
        errors.append("non-contiguous sequence positions")
    identities = [
        (
            item.get("candidate_fingerprint"),
            item.get("workload_definition_fingerprint"),
            item.get("repetition_index"),
            item.get("schedule_reason"),
        )
        for item in entries
    ]
    if len(identities) != len(set(identities)):
        errors.append("duplicate schedule entries")
    valid_status = {"pending", "running", "completed", "failed", "skipped"}
    if any(str(item.get("status")) not in valid_status for item in entries):
        errors.append("invalid schedule status")
    if any(int(item.get("randomization_block", -1)) < 0 for item in entries):
        errors.append("invalid randomization block")
    return errors
