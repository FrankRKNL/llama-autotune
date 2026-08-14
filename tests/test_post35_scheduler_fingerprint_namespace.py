from __future__ import annotations

from collections import deque
from pathlib import Path

from llama_autotune.phases import PhaseName
from llama_autotune.study import StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason

from test_post29_work_conserving_budget import _config, _optimizer


def _live_frontier(optimizer):
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    valid_tensor_seed = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED
        and c.parameters.get("split_mode") == "tensor"
        and optimizer.validator.validate(c).valid
    )
    layer = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer"
    )
    row = next(
        c for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "row"
    )
    f1a_params = dict(valid_tensor_seed.parameters)
    f1a_params["tensor_split"] = (0.62, 0.38)
    f1a = Candidate(f1a_params, ProposalReason.TENSOR_SPLIT_REFINEMENT, fidelity=Fidelity.CORE)
    f1b_params = dict(valid_tensor_seed.parameters)
    f1b_params["tensor_split"] = (0.29514719, 0.70485281)
    f1b = Candidate(f1b_params, ProposalReason.TENSOR_SPLIT_REFINEMENT, fidelity=Fidelity.CORE)
    f2 = Candidate(dict(base.parameters), ProposalReason.BASELINE, fidelity=Fidelity.EXTENDED)
    return f1a, f1b, f2, layer, row


def _runner(tmp_path: Path):
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.optimizer = optimizer
    runner.search_space = optimizer.search_space
    runner.discovery = {}
    runner.phase = PhaseName.QUICK
    return runner


def test_scheduler_exclusion_uses_optimizer_identity_not_execution_identity(tmp_path: Path) -> None:
    """Regression for live post34 defer_count=6452.

    StudyRunner's DB/execution fingerprint and RacingOptimizer's proposal fingerprint
    intentionally describe different layers.  Using the former in
    excluded_fingerprints means propose_frontier cannot recognize the exclusion.
    """
    runner = _runner(tmp_path)
    f1, *_ = _live_frontier(runner.optimizer)

    db_execution_fp = runner._candidate_fingerprint(f1)
    scheduler_fp = runner._scheduler_exclusion_fingerprint(f1)
    optimizer_fp = runner.optimizer.proposal_fingerprint(f1)

    assert scheduler_fp == optimizer_fp
    assert scheduler_fp != db_execution_fp


def test_live_post34_frontier_advances_after_each_budget_block(tmp_path: Path, monkeypatch) -> None:
    """Exact live queue shape: F1, F1, F2, F0-layer, F0-row.

    Freeze priority ordering so this regression cannot accidentally pass because a
    synthetic test has less incumbent evidence than the real acceptance study.  Each
    unaffordable F1 is deferred in the optimizer identity namespace; F2 is above the
    QUICK max fidelity; the third proposal must therefore be affordable F0 branch work.
    """
    runner = _runner(tmp_path)
    f1a, f1b, f2, layer, row = _live_frontier(runner.optimizer)
    runner.optimizer.queue = deque([f1a, f1b, f2, layer, row])
    runner.optimizer.seen.clear()

    # Preserve the exact durable frontier order captured by the live post34 artifact.
    monkeypatch.setattr(
        runner.optimizer,
        "prioritize_queue",
        lambda **kwargs: {"count": len(runner.optimizer.queue)},
    )

    excluded: set[str] = set()

    first = runner.optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=excluded,
    )
    assert first is not None and first.fidelity == Fidelity.CORE
    excluded.add(runner._scheduler_exclusion_fingerprint(first))
    runner.optimizer.defer_budget_blocked(first)

    second = runner.optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=excluded,
    )
    assert second is not None and second.fidelity == Fidelity.CORE
    assert runner.optimizer.proposal_fingerprint(second) not in excluded
    excluded.add(runner._scheduler_exclusion_fingerprint(second))
    runner.optimizer.defer_budget_blocked(second)

    third = runner.optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=excluded,
    )
    assert third is not None
    assert third.fidelity == Fidelity.SMOKE
    assert third.reason == ProposalReason.BRANCH_SEED
    assert third.parameters.get("split_mode") == "layer"


def test_execution_fingerprint_would_reproduce_post34_busy_loop(tmp_path: Path, monkeypatch) -> None:
    """Document the exact failure mode so the two identities cannot be mixed again."""
    runner = _runner(tmp_path)
    f1a, f1b, f2, layer, row = _live_frontier(runner.optimizer)
    runner.optimizer.queue = deque([f1a, f1b, f2, layer, row])
    runner.optimizer.seen.clear()
    monkeypatch.setattr(
        runner.optimizer,
        "prioritize_queue",
        lambda **kwargs: {"count": len(runner.optimizer.queue)},
    )

    first = runner.optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints=set(),
    )
    assert first is not None
    wrong_execution_fp = runner._candidate_fingerprint(first)
    runner.optimizer.defer_budget_blocked(first)
    # Isolate the rejected proposal: the wrong namespace cannot exclude it even
    # when it is the only durable frontier item.
    runner.optimizer.queue = deque([first])

    repeated = runner.optimizer.propose_frontier(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.458333333333336,
        excluded_fingerprints={wrong_execution_fp},
    )
    assert repeated is not None
    assert runner.optimizer.proposal_fingerprint(repeated) == runner.optimizer.proposal_fingerprint(first)
