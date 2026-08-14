from __future__ import annotations

from collections import deque
from pathlib import Path

from llama_autotune.optimizer.racing import _candidate_fingerprint
from llama_autotune.types import Candidate, Fidelity, ProposalReason

from test_post29_work_conserving_budget import _config, _optimizer


def _live_frontier(optimizer):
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


def test_restore_reconciles_post29_queue_pollution_and_stale_seen(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_frontier(optimizer)

    # Reproduce the two kinds of persisted damage seen in the live post29/post30
    # study: thousands of duplicate deferred proposals plus pending branch seeds
    # that are also provisionally marked seen.
    optimizer.queue = deque([f1a] * 50 + [f1b, f2, layer, row])
    optimizer.seen.update({_candidate_fingerprint(layer), _candidate_fingerprint(row)})
    state = optimizer.state_dict()

    restored = _optimizer(config)
    restored.load_state_dict(state)

    fps = [_candidate_fingerprint(candidate) for candidate in restored.queue]
    assert fps.count(_candidate_fingerprint(f1a)) == 1
    assert _candidate_fingerprint(layer) in fps
    assert _candidate_fingerprint(row) in fps
    assert _candidate_fingerprint(layer) not in restored.seen
    assert _candidate_fingerprint(row) not in restored.seen


def test_frontier_first_reaches_affordable_mandatory_branch_with_live_budget(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_frontier(optimizer)
    optimizer.queue = deque([f1a, f1b, f2, layer, row])
    optimizer.seen.clear()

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


def test_frontier_first_does_not_invoke_random_fallback(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    _f1a, _f1b, _f2, layer, row = _live_frontier(optimizer)
    optimizer.queue = deque([layer, row])
    optimizer.seen.clear()

    def explode():
        raise AssertionError("frontier scan must not invoke fallback parent generation")

    monkeypatch.setattr(optimizer, "_choose_parent_parameters", explode)
    candidate = optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=set(),
    )
    assert candidate is not None
    assert candidate.reason == ProposalReason.BRANCH_SEED


def test_defer_then_frontier_scan_makes_monotonic_progress(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    f1a, f1b, f2, layer, row = _live_frontier(optimizer)
    optimizer.queue = deque([f1a, f1b, f2, layer, row])
    optimizer.seen.clear()

    excluded: set[str] = set()
    first = optimizer.propose_frontier(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=excluded,
    )
    assert first is not None

    # Depending on information-priority ordering the first proposal may already be
    # the mandatory F0 branch.  If it is expensive, defer it exactly as StudyRunner
    # does and prove the next scan cannot return that same fingerprint.
    first_fp = _candidate_fingerprint(first)
    if first.fidelity > Fidelity.SMOKE:
        excluded.add(first_fp)
        optimizer.defer_budget_blocked(first)
        second = optimizer.propose_frontier(
            max_fidelity=Fidelity.EXTENDED,
            remaining_normalized_cost=9.458333333333336,
            excluded_fingerprints=excluded,
        )
        assert second is not None
        assert _candidate_fingerprint(second) != first_fp
