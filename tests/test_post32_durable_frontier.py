from __future__ import annotations

from collections import deque
from pathlib import Path

from llama_autotune.optimizer.racing import _candidate_fingerprint
from llama_autotune.types import Candidate, Fidelity, ProposalReason

from test_post29_work_conserving_budget import _config, _optimizer


def _live_queue(optimizer):
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    layer = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer"
    )
    row = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "row"
    )
    f1a = Candidate(dict(base.parameters), ProposalReason.TENSOR_SPLIT_REFINEMENT, Fidelity.CORE)
    f1b_params = dict(base.parameters)
    f1b_params["tensor_split"] = (0.62, 0.38)
    f1b = Candidate(f1b_params, ProposalReason.TENSOR_SPLIT_REFINEMENT, Fidelity.CORE)
    f2 = Candidate(dict(base.parameters), ProposalReason.BASELINE, Fidelity.EXTENDED)
    return f1a, f1b, f2, layer, row


def test_compaction_never_deletes_durable_queue_work_because_seen_is_stale(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_queue(optimizer)
    optimizer.queue = deque([f1a, f1b, f2, layer, row])

    # Exact post31 contradiction: pending durable work may carry stale/provisional
    # seen markers after interrupted/deferred scheduling.  Queue membership wins.
    optimizer.seen.update({
        _candidate_fingerprint(f1a),
        _candidate_fingerprint(f1b),
        _candidate_fingerprint(f2),
        _candidate_fingerprint(layer),
        _candidate_fingerprint(row),
    })

    optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=9.458333333333336,
        durable_pending_authoritative=True,
    )

    queued = {_candidate_fingerprint(c) for c in optimizer.queue}
    for candidate in (f1a, f1b, f2, layer, row):
        fp = _candidate_fingerprint(candidate)
        assert fp in queued
        assert fp not in optimizer.seen


def test_live_post31_starvation_shape_reaches_f0_even_with_stale_seen(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_queue(optimizer)
    optimizer.queue = deque([f1a, f1b, f2, layer, row])
    optimizer.seen.update(_candidate_fingerprint(c) for c in optimizer.queue)

    blocked = {
        _candidate_fingerprint(f1a),
        _candidate_fingerprint(f1b),
        _candidate_fingerprint(f2),
    }
    candidate = optimizer.propose_frontier(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=blocked,
    )

    assert candidate is not None
    assert candidate.fidelity == Fidelity.SMOKE
    assert candidate.reason == ProposalReason.BRANCH_SEED
    assert candidate.parameters.get("split_mode") in {"layer", "row"}


def test_duplicate_pending_candidates_compact_without_losing_unique_branches(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, _f1b, _f2, layer, row = _live_queue(optimizer)
    optimizer.queue = deque([f1a, f1a, f1a, layer, layer, row])
    optimizer.seen.update(_candidate_fingerprint(c) for c in optimizer.queue)

    result = optimizer.prioritize_queue(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        durable_pending_authoritative=True,
    )

    fps = [_candidate_fingerprint(c) for c in optimizer.queue]
    assert fps.count(_candidate_fingerprint(f1a)) == 1
    assert fps.count(_candidate_fingerprint(layer)) == 1
    assert fps.count(_candidate_fingerprint(row)) == 1
    assert result["dropped_duplicates"] >= 3
