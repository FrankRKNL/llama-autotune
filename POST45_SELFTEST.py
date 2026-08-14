from __future__ import annotations

import json
from collections import deque
from types import SimpleNamespace

from llama_autotune.benchmark.protocol_cost import BenchmarkProtocolContract
from llama_autotune.benchmark.workloads import workload_cost_breakdown
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.study import StudyRunner, _appended_log_segment
from llama_autotune.types import Candidate, Fidelity, ProposalReason, Workload


def main() -> None:
    # 1) Near-full pool release: the mechanical POST44 starvation condition.
    optimizer = RacingOptimizer.__new__(RacingOptimizer)
    optimizer.config = SimpleNamespace(
        optimizer=SimpleNamespace(prioritize_near_full_finalists=True)
    )
    breadth = Candidate(
        {"split_mode": "layer", "batch_size": 2048},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    finalist = Candidate(
        {"split_mode": "layer", "batch_size": 4096},
        ProposalReason.PROMOTION,
        parent_trial_id=20,
        fidelity=Fidelity.NEAR_FULL,
    )
    optimizer.queue = deque([breadth])
    optimizer.finalist_pool = [finalist]
    released = optimizer._release_eligible_finalists(max_fidelity=Fidelity.NEAR_FULL)
    assert released == 1
    assert optimizer.finalist_pool == []
    assert finalist in optimizer.queue

    # 2) Workload-scoped Docker-log delta fails closed on rotation/truncation.
    assert _appended_log_segment("abc\n", "abc\ndef\n") == "def\n"
    assert _appended_log_segment("old\n", "new\n") == ""

    # 3) Conservative cache repeat threshold: two explicit fallbacks required.
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = SimpleNamespace(
        cached_workloads=SimpleNamespace(
            stop_after_explicit_fallback_repetitions=2
        )
    )
    workload = Workload(
        name="cached-short-followup",
        prompt_tokens=256,
        generation_tokens=512,
        weight=0.0,
        min_fidelity=Fidelity.EXTENDED,
        content_profile="english",
        prefix_cached=True,
        workload_type="cached_followup",
        cached_prefix_tokens=32768,
        new_prompt_tokens=256,
        cache_reuse_expected=True,
        required=False,
    )

    def row(index: int) -> dict:
        return {
            "repetition_index": index,
            "derived_evidence_classification": {
                "evidence": {
                    "cache_reuse_status": "fallback",
                    "fallback_full_reprocessing_detected": True,
                    "cache_semantic_valid": False,
                }
            },
        }

    one = runner._cache_repeat_suppression_state(
        workload, [row(0)], target_repetitions=3
    )
    two = runner._cache_repeat_suppression_state(
        workload, [row(0), row(1)], target_repetitions=3
    )
    assert one["suppress"] is False
    assert two["suppress"] is True
    assert two["suppressed_indices"] == [2]

    print(json.dumps({
        "ok": True,
        "near_full_finalist_released": released,
        "cache_fallback_threshold": 2,
        "cache_suppressed_after_two": two["suppressed_indices"],
        "log_delta_fail_closed": True,
    }, indent=2))


if __name__ == "__main__":
    main()
