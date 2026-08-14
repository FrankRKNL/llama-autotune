from __future__ import annotations

from collections import deque
from pathlib import Path

from llama_autotune.optimizer.racing import _candidate_fingerprint
from llama_autotune.types import Candidate, Fidelity, ProposalReason

from test_post29_work_conserving_budget import _config, _optimizer


def test_random_fallback_honors_excluded_fingerprint(tmp_path: Path, monkeypatch) -> None:
    """Regression for the live post29 8,548-event busy loop.

    post29 filtered excluded fingerprints while draining the durable queue, but
    its random-exploration fallback did not.  Once defer_budget_blocked removed
    a candidate from ``seen``, the fallback could synthesize the same candidate
    again forever.  The exclusion contract must apply to fallback proposals too.
    """
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    blocked = Candidate(dict(base.parameters), ProposalReason.LOCAL_NEIGHBOR, Fidelity.SMOKE)
    blocked_fp = _candidate_fingerprint(blocked)

    optimizer.queue = deque()
    optimizer.finalist_pool.clear()
    optimizer.completed.clear()
    optimizer.seen.clear()

    # Force every random fallback sample to reproduce exactly the excluded work.
    monkeypatch.setattr(optimizer, "_choose_parent_parameters", lambda: dict(blocked.parameters))
    monkeypatch.setattr(type(optimizer.search_space), "sample", lambda self, rng, base: dict(blocked.parameters))

    candidate = optimizer.propose(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.45833,
        excluded_fingerprints={blocked_fp},
    )
    assert candidate is None
    assert blocked_fp not in optimizer.seen


def test_multiple_expensive_frontier_items_do_not_block_affordable_f0(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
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

    blocked = {_candidate_fingerprint(f1a), _candidate_fingerprint(f1b), _candidate_fingerprint(f2)}
    optimizer.queue = deque([f1a, f1b, f2, layer, row])
    optimizer.seen.clear()

    candidate = optimizer.propose(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=9.45833,
        excluded_fingerprints=blocked,
    )
    assert candidate is not None
    assert candidate.fidelity == Fidelity.SMOKE
    assert candidate.parameters.get("split_mode") in {"layer", "row"}
    assert _candidate_fingerprint(candidate) not in blocked


def test_defer_budget_blocked_plus_exclusion_cannot_return_same_candidate(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    expensive = Candidate(dict(base.parameters), ProposalReason.TENSOR_SPLIT_REFINEMENT, Fidelity.CORE)
    fp = _candidate_fingerprint(expensive)

    optimizer.queue = deque()
    optimizer.seen.add(fp)
    optimizer.defer_budget_blocked(expensive)
    second = optimizer.propose(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.45833,
        excluded_fingerprints={fp},
    )
    assert second is None or _candidate_fingerprint(second) != fp
