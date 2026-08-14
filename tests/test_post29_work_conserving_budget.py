from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from helpers import capabilities, config_mapping
from llama_autotune.config.schema import StudyConfig
from llama_autotune.optimizer.racing import RacingOptimizer, _candidate_fingerprint
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason


def _config(tmp_path: Path) -> StudyConfig:
    data = config_mapping(tmp_path / "model.gguf")
    data["study"]["mode"] = "quick"
    data["study"]["normalized_cost_budget"] = 500.0
    data["gpu_topology"] = {
        "policy": "fixed",
        "devices": [0, 1],
        "allow_reordering": False,
        "split_modes": ["tensor", "layer", "row"],
        "tune_tensor_split": True,
        "minimum_tensor_split_share": 0.25,
        "tune_main_gpu": True,
        "tune_mtp_draft_device": True,
    }
    data["gpu_occupancy"] = {"policy": "wait"}
    data["workloads"] = [
        {
            "name": "short-chat",
            "prompt_tokens": 1024,
            "generation_tokens": 512,
            "weight": 0.2,
            "min_fidelity": 0,
            "content_profile": "english",
        },
        {
            "name": "small-chat",
            "prompt_tokens": 4096,
            "generation_tokens": 512,
            "weight": 0.1,
            "min_fidelity": 0,
            "content_profile": "dutch",
        },
        {
            "name": "normal-chat",
            "prompt_tokens": 8192,
            "generation_tokens": 768,
            "weight": 0.12,
            "min_fidelity": 1,
            "content_profile": "dutch",
        },
        {
            "name": "medium-context",
            "prompt_tokens": 16384,
            "generation_tokens": 512,
            "weight": 0.12,
            "min_fidelity": 1,
            "content_profile": "retrieval",
        },
        {
            "name": "long-context",
            "prompt_tokens": 65536,
            "generation_tokens": 256,
            "weight": 0.36,
            "min_fidelity": 2,
            "content_profile": "long-document",
        },
        {
            "name": "near-full",
            "prompt_tokens": 0,
            "generation_tokens": 512,
            "weight": 0.10,
            "min_fidelity": 4,
            "content_profile": "long-document",
            "qualification_gate": True,
            "target_utilization": 0.98,
        },
    ]
    data["benchmark"]["runs_by_fidelity"] = [1, 2, 3, 3, 3, 7]
    data["long_context_sentinel"] = {"enabled": False}
    data.setdefault("phases", {})["quick"] = {
        "enabled": True,
        "max_trials": 24,
        "max_active_hours": 2.0,
        "normalized_cost_budget": 40.0,
        "early_stopping": {
            "enabled": True,
            "minimum_trials": 10,
            "patience_trials": 8,
            "minimum_relative_improvement": 0.01,
        },
    }
    return StudyConfig.from_mapping(data)


def _caps():
    caps = capabilities()
    enum_values = dict(caps.enum_values)
    enum_values["--split-mode"] = ("none", "layer", "row", "tensor")
    return replace(caps, enum_values=enum_values)


def _optimizer(config: StudyConfig) -> RacingOptimizer:
    caps = _caps()
    space = build_search_space(config, caps, {
        "cpu": {"logical_count": 24, "thread_siblings": {}},
        "gpu": {"devices": [{}, {}, {}, {}]},
    })
    validator = CandidateValidator(config, caps, space)
    return RacingOptimizer(config, space, validator)


def test_budget_blocked_f1_is_deferred_and_cheaper_f0_can_pass(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    cheap = next(
        c
        for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer"
    )
    expensive = Candidate(
        dict(base.parameters),
        ProposalReason.BASELINE,
        fidelity=Fidelity.CORE,
    )
    optimizer.queue = deque([cheap])
    optimizer.seen.clear()

    # Model the study runner already having received the expensive proposal.
    expensive_fp = _candidate_fingerprint(expensive)
    optimizer.seen.add(expensive_fp)
    optimizer.defer_budget_blocked(expensive)
    assert expensive_fp not in optimizer.seen

    next_candidate = optimizer.propose(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.45833,
        excluded_fingerprints={expensive_fp},
    )
    assert next_candidate is not None
    assert next_candidate.fidelity == Fidelity.SMOKE
    assert next_candidate.parameters["split_mode"] == "layer"
    assert any(_candidate_fingerprint(item) == expensive_fp for item in optimizer.queue)


def test_excluded_budget_candidate_is_not_lost_or_marked_seen(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    cheap = next(
        c
        for c in optimizer.queue
        if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "row"
    )
    expensive = Candidate(
        dict(base.parameters),
        ProposalReason.PROMOTION,
        fidelity=Fidelity.CORE,
    )
    expensive_fp = _candidate_fingerprint(expensive)
    optimizer.queue = deque([expensive, cheap])
    optimizer.seen.clear()

    candidate = optimizer.propose(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=9.45833,
        excluded_fingerprints={expensive_fp},
    )
    assert candidate is not None
    assert candidate.parameters["split_mode"] == "row"
    assert expensive_fp not in optimizer.seen
    assert any(_candidate_fingerprint(item) == expensive_fp for item in optimizer.queue)


def test_real_quick_cost_shape_makes_f1_unaffordable_but_f0_affordable(tmp_path: Path) -> None:
    config = _config(tmp_path)
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.search_space = build_search_space(config, _caps(), {
        "cpu": {"logical_count": 24, "thread_siblings": {}},
        "gpu": {"devices": [{}, {}, {}, {}]},
    })
    runner.optimizer = SimpleNamespace(config=config, search_space=runner.search_space)
    runner.study_id = "study"
    runner.paths = StudyPaths(tmp_path / "study")
    runner.paths.root.mkdir(parents=True)
    runner.phase = PhaseName.QUICK
    runner.phase_policy = PHASE_POLICIES[PhaseName.QUICK]
    runner.discovery = {}

    with StudyDatabase(runner.paths.database) as database:
        database.create_study(
            study_id=runner.study_id,
            name="Study",
            config=config.to_dict(),
            config_fingerprint="config",
        )
        runner._remaining_phase_normalized_cost = lambda *args, **kwargs: 9.45833  # type: ignore[method-assign]
        runner._remaining_study_normalized_cost = lambda *args, **kwargs: 450.0  # type: ignore[method-assign]

        opt = _optimizer(config)
        base = next(c for c in opt.queue if c.reason == ProposalReason.BASELINE)
        f0 = next(
            c
            for c in opt.queue
            if c.reason == ProposalReason.BRANCH_SEED and c.parameters.get("split_mode") == "layer"
        )
        f1 = Candidate(dict(base.parameters), ProposalReason.BASELINE, fidelity=Fidelity.CORE)
        f1_decision = runner._budget_admission_decision(database, f1)
        f0_decision = runner._budget_admission_decision(database, f0)

    assert f1_decision.required_cost == pytest.approx(10.416666666666666)
    assert f1_decision.allowed is False
    assert f0_decision.required_cost == pytest.approx(1.0)
    assert f0_decision.allowed is True


def test_deferred_candidate_can_be_reconsidered_on_later_phase_invocation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    base = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    candidate = Candidate(
        dict(base.parameters),
        ProposalReason.BASELINE,
        fidelity=Fidelity.CORE,
    )
    optimizer.queue = deque()
    optimizer.seen.add(_candidate_fingerprint(candidate))
    optimizer.defer_budget_blocked(candidate)

    reconsidered = optimizer.propose(
        max_fidelity=Fidelity.CORE,
        remaining_normalized_cost=40.0,
        excluded_fingerprints=set(),
    )
    assert reconsidered is not None
    assert _candidate_fingerprint(reconsidered) == _candidate_fingerprint(candidate)


def test_phase_budget_planner_warns_when_quick_cannot_meet_minimum_at_f1_only(tmp_path: Path) -> None:
    from llama_autotune.cli import _phase_budget_planning

    config = _config(tmp_path)
    planning = _phase_budget_planning(config)
    quick = planning["phases"]["quick"]

    assert planning["ok"] is True
    assert quick["full_fidelity_normalized_cost"] == pytest.approx(10.416666666666666)
    assert quick["normalized_cost_budget"] == pytest.approx(40.0)
    assert quick["minimum_informative_trials"] == 10
    assert quick["maximum_full_fidelity_trials_by_budget"] == 3
    assert quick["full_fidelity_only_minimum_feasible"] is False
    assert quick["lower_fidelity_evidence_allowed"] is True
    assert planning["warnings"][0]["phase"] == "quick"
