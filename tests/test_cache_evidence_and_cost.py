from __future__ import annotations

import copy
from pathlib import Path

import pytest
from helpers import config_mapping
from test_v022_cache_metrics import cached_workload, report

from llama_autotune.benchmark.benchy_adapter import parse_benchy_report
from llama_autotune.benchmark.cache_evidence import (
    CacheReuseStatus,
    cache_semantic_valid,
    parse_server_cache_events,
    reclassify_cache_evidence,
)
from llama_autotune.benchmark.protocol_cost import (
    BenchmarkProtocolContract,
    ProtocolChargeScope,
    ProtocolTokenLeg,
    content_probe_request_specs,
    resolve_protocol_request_specs,
)
from llama_autotune.benchmark.workloads import (
    UnknownCacheReserve,
    fidelity_cost_breakdown,
    normalized_fidelity_logical_cost,
    normalized_fidelity_physical_cost,
    workload_cost_breakdown,
)
from llama_autotune.config.schema import StudyConfig
from llama_autotune.types import Fidelity, Workload

FALLBACK_LOG = """\
2026-08-13T12:26:37.723355401Z I slot update_slots: MTP partial-prefix rollback: \
searching atomic checkpoint lcp=32762 cached_tokens=33281 request_tokens=33025
2026-08-13T12:26:37.723361022Z W slot update_slots: forcing full prompt re-processing \
due to lack of cache data
"""


def _cost_config() -> StudyConfig:
    value = config_mapping(Path.cwd() / "model.gguf")
    value["workloads"][0]["weight"] = 0.4
    value["workloads"][1]["weight"] = 0.3
    value["workloads"][2]["weight"] = 0.1
    value["workloads"].append(
        {
            "name": "cached",
            "prompt_tokens": 256,
            "generation_tokens": 64,
            "weight": 0.2,
            "min_fidelity": 2,
            "content_profile": "english",
            "workload_type": "cached_short_followup",
            "cached_prefix_tokens": 32768,
            "new_prompt_tokens": 256,
            "cache_reuse_expected": True,
        }
    )
    return StudyConfig.from_mapping(value)


def _protocol_contract(
    *,
    main_warmup_runs: int = 0,
    token_legs: tuple[ProtocolTokenLeg, ...] = (),
    cache_prefill_probe_tokens: int = 1,
) -> BenchmarkProtocolContract:
    return BenchmarkProtocolContract(
        protocol="test-explicit-request-sequence-v1",
        main_warmup_runs=main_warmup_runs,
        token_legs=token_legs,
        cache_prefill_probe_tokens=cache_prefill_probe_tokens,
    )


def _protocol_contracts(
    config: StudyConfig,
    fidelity: Fidelity,
) -> dict[str, BenchmarkProtocolContract]:
    return {
        workload.name: _protocol_contract()
        for workload in config.workloads
        if workload.min_fidelity <= fidelity
    }


def test_server_fallback_overrides_direct_hit_and_protocol_completion() -> None:
    value = report()
    rows = value["benchmarks"]
    assert isinstance(rows, list)
    rows[2]["cache_hit_tokens"] = 32768
    rows[2]["uncached_prompt_tokens"] = 256
    metric = parse_benchy_report(
        value,
        cached_workload(),
        expected_concurrency=1,
        cache_evidence_policy="protocol",
        server_log_text=FALLBACK_LOG,
    )
    evidence = metric.raw["cache_evidence"]
    # The request completed correctly; cache semantics are classified on their
    # own axis and keep this row out of cache-specific scoring.
    assert metric.correctness_passed
    assert evidence["prefix_cache_protocol_completed"]
    assert evidence["cache_reuse_status"] == CacheReuseStatus.FALLBACK.value
    assert evidence["fallback_full_reprocessing_detected"]
    assert not evidence["cache_semantic_valid"]
    assert evidence["ordinary_full_context_semantic_valid"]
    assert evidence["scoring_disposition"] == "ordinary_full_context_only"


def test_historical_reclassification_is_deterministic_and_non_mutating() -> None:
    original = {
        "prefix_cache_protocol_requested": True,
        "prefix_cache_protocol_completed": True,
        "cache_reuse_inferred": True,
        "cache_reuse_confirmed": False,
        "cache_evidence_policy": "protocol",
        "cached_prefix_tokens_requested": 32768,
        "new_prompt_tokens_requested": 256,
    }
    pristine = copy.deepcopy(original)
    first = reclassify_cache_evidence(original, server_log_text=FALLBACK_LOG)
    second = reclassify_cache_evidence(original, server_log_text=FALLBACK_LOG)
    assert original == pristine
    assert first == second
    assert first["cache_reuse_status"] == "fallback"
    assert first["classification_provenance"]["matched_events"][0]["request_tokens"] == 33025
    assert first["classification_provenance"]["server_log_sha256"]


def test_unrelated_fallback_in_whole_trial_log_is_not_attributed() -> None:
    existing = {
        "prefix_cache_protocol_requested": True,
        "prefix_cache_protocol_completed": True,
        "cache_evidence_policy": "protocol",
        "cached_prefix_tokens_requested": 32768,
        "new_prompt_tokens_requested": 4096,
    }
    classified = reclassify_cache_evidence(existing, server_log_text=FALLBACK_LOG)
    assert classified["cache_reuse_status"] == "unconfirmed"
    assert not classified["fallback_full_reprocessing_detected"]


def test_explicit_server_hit_is_confirmed_and_scoring_valid() -> None:
    existing = {
        "prefix_cache_protocol_requested": True,
        "prefix_cache_protocol_completed": True,
        "cache_evidence_policy": "server_logs",
        "cached_prefix_tokens_requested": 32768,
        "new_prompt_tokens_requested": 256,
    }
    classified = reclassify_cache_evidence(
        existing,
        server_log_text="slot cache hit tokens=32768",
        log_scope_is_workload=True,
    )
    assert classified["cache_reuse_status"] == "confirmed"
    assert classified["evidence_policy_satisfied"]
    assert cache_semantic_valid(classified)


def test_protocol_failure_is_distinct_from_unconfirmed() -> None:
    classified = reclassify_cache_evidence(
        {
            "prefix_cache_protocol_requested": True,
            "prefix_cache_protocol_completed": False,
            "cache_evidence_policy": "protocol",
            "cached_prefix_tokens_requested": 32768,
            "new_prompt_tokens_requested": 256,
            "failure_reason": "context-prefill row is missing",
        }
    )
    assert classified["cache_reuse_status"] == "protocol_failure"
    assert classified["failure_reason"] == "context-prefill row is missing"
    assert classified["scoring_disposition"] == "exclude"


def test_server_event_parser_does_not_treat_partial_rollback_as_failure() -> None:
    events = parse_server_cache_events(FALLBACK_LOG.splitlines()[0])
    assert [event.kind for event in events] == ["partial_rollback"]


def test_cache_cost_has_mandatory_prefill_and_fallback_reserve() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    reuse = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
        cache_status=CacheReuseStatus.CONFIRMED,
    )
    fallback = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
        cache_status=CacheReuseStatus.FALLBACK,
    )
    unknown = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
    )
    assert reuse.planned_repetitions == 3
    assert reuse.physical_tokens_full == 3 * (32768 + 1 + 64 + 256 + 64)
    assert fallback.physical_tokens_full == 3 * (32768 + 1 + 64 + 32768 + 256 + 64)
    assert unknown.physical_tokens_full == fallback.physical_tokens_full
    assert unknown.physical_assumption == "fallback_reserve_unconfirmed"


def test_unknown_reserve_is_configurable_but_conservative_by_default() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    conservative = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
    )
    optimistic = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
        unknown_cache_reserve=UnknownCacheReserve.REUSE,
    )
    assert conservative.physical_tokens_reserved - optimistic.physical_tokens_reserved == (
        3 * workload.cached_prefix_tokens
    )


def test_reused_evidence_is_zero_charge_and_avoided_cost_stays_separate() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
        reused_repetitions=3,
        cache_status=CacheReuseStatus.CONFIRMED,
    )
    assert cost.executions_to_run == 0
    assert cost.logical_tokens_to_run == 0
    assert cost.physical_tokens_reserved == 0
    assert cost.reuse_avoided_logical_tokens == cost.logical_tokens_full
    assert cost.reuse_avoided_physical_tokens == cost.physical_tokens_full
    with pytest.raises(ValueError, match="reused evidence"):
        workload_cost_breakdown(
            config,
            Fidelity.EXTENDED,
            workload,
            protocol_contract=_protocol_contract(),
            reused_repetitions=3,
            cache_status=CacheReuseStatus.CONFIRMED,
            observed_prompt_tokens=1,
            observed_generation_tokens=0,
        )


def test_fallback_cache_row_cannot_be_reused_as_cache_specific_evidence() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    with pytest.raises(ValueError, match="cache-specific reuse"):
        workload_cost_breakdown(
            config,
            Fidelity.EXTENDED,
            workload,
            protocol_contract=_protocol_contract(),
            reused_repetitions=1,
            cache_status=CacheReuseStatus.FALLBACK,
        )


def test_fidelity_api_separates_historical_logical_and_physical_cost() -> None:
    config = _cost_config()
    contracts = _protocol_contracts(config, Fidelity.EXTENDED)
    breakdown = fidelity_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        protocol_contracts=contracts,
    )
    assert normalized_fidelity_logical_cost(config, Fidelity.EXTENDED) == pytest.approx(
        breakdown.normalized_logical_cost_full
    )
    assert normalized_fidelity_physical_cost(
        config,
        Fidelity.EXTENDED,
        protocol_contracts=contracts,
    ) == pytest.approx(breakdown.normalized_physical_cost_reserved)
    assert breakdown.normalized_physical_cost_reserved > breakdown.normalized_logical_cost_full


def test_observed_totals_replace_modelled_compute_without_double_charge() -> None:
    config = _cost_config()
    workload: Workload = next(item for item in config.workloads if item.name == "cached")
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=_protocol_contract(),
        reused_repetitions=2,
        cache_status=CacheReuseStatus.FALLBACK,
        reused_cache_status=CacheReuseStatus.CONFIRMED,
        observed_prompt_tokens=66000,
        observed_generation_tokens=128,
        observed_auxiliary_tokens=12,
    )
    assert cost.executions_to_run == 1
    assert cost.observed_physical_tokens == 66140
    assert cost.normalized_physical_cost_observed == pytest.approx(66140 / 1088)
    # Observed totals are a parallel reconciled ledger, not added to the model reserve.
    assert cost.physical_tokens_reserved == 65921
    # Avoided work uses the reused row's confirmed status; it is not inferred by
    # subtracting a fallback admission reserve from the hypothetical full plan.
    assert cost.reuse_avoided_physical_tokens == 2 * (32768 + 1 + 64 + 256 + 64)
    assert cost.reuse_avoided_physical_tokens != (
        cost.physical_tokens_full - cost.physical_tokens_reserved
    )


def test_physical_admission_charges_every_invocation_leg_and_probe_once() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "short")
    contract = _protocol_contract(
        main_warmup_runs=1,
        token_legs=(
            ProtocolTokenLeg(
                "benchy.calibration.user",
                ProtocolChargeScope.PER_INVOCATION,
                prompt_tokens=12,
                generation_tokens=1,
            ),
            ProtocolTokenLeg(
                "benchy.calibration.context",
                ProtocolChargeScope.PER_INVOCATION,
                prompt_tokens=18,
                generation_tokens=1,
            ),
            ProtocolTokenLeg(
                "benchy.coherence",
                ProtocolChargeScope.PER_INVOCATION,
                prompt_tokens=15,
                generation_tokens=100,
            ),
            ProtocolTokenLeg(
                "benchy.latency.generation",
                ProtocolChargeScope.PER_INVOCATION,
                prompt_tokens=3,
                generation_tokens=1,
                request_count=3,
            ),
            ProtocolTokenLeg(
                "content_probe.primary",
                ProtocolChargeScope.PER_WORKLOAD,
                prompt_tokens=1030,
                generation_tokens=64,
            ),
            ProtocolTokenLeg(
                "content_probe.fallback_retry",
                ProtocolChargeScope.PER_WORKLOAD,
                prompt_tokens=1033,
                generation_tokens=256,
                conditional_reserve=True,
            ),
        ),
    )
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
    )
    main = 1024 + 64
    per_invocation_auxiliary = 13 + 19 + 115 + (3 * 4)
    once_per_workload_probe = (1030 + 64) + (1033 + 256)
    assert cost.physical_tokens_full == (
        3 * ((2 * main) + per_invocation_auxiliary) + once_per_workload_probe
    )
    assert cost.component_tokens_to_run["main_warmup.workload_prompt"] == 3 * 1024
    assert cost.component_tokens_to_run["protocol.benchy.coherence"] == 3 * 115
    assert cost.component_tokens_to_run["protocol.content_probe.primary"] == 1094
    assert cost.benchmark_protocol_contract["per_workload_tokens"] == (once_per_workload_probe)


def test_cache_main_warmup_has_independent_conservative_fallback_reserve() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    contract = _protocol_contract(main_warmup_runs=1)
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        cache_status=CacheReuseStatus.CONFIRMED,
    )
    measured_hit = 32768 + 1 + 64 + 256 + 64
    discarded_warmup_fallback = 32768 + 1 + 64 + 32768 + 256 + 64
    assert cost.physical_tokens_full == 3 * (measured_hit + discarded_warmup_fallback)
    assert cost.physical_assumption == "confirmed_reuse"
    assert cost.main_warmup_physical_assumption == "fallback_reserve_unconfirmed"
    assert cost.main_warmup_cache_status == CacheReuseStatus.UNCONFIRMED.value


def test_once_per_workload_probe_is_not_multiplied_or_hidden_by_reuse() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "short")
    contract = _protocol_contract(
        main_warmup_runs=1,
        token_legs=(
            ProtocolTokenLeg(
                "benchy.calibration",
                ProtocolChargeScope.PER_INVOCATION,
                prompt_tokens=9,
                generation_tokens=1,
            ),
            ProtocolTokenLeg(
                "content_probe.primary",
                ProtocolChargeScope.PER_WORKLOAD,
                prompt_tokens=100,
                generation_tokens=10,
            ),
        ),
    )
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        reused_repetitions=3,
    )
    main = 1024 + 64
    # A once-per-workload probe belongs to the fresh workload execution path.
    # Fully reused evidence must not run or charge that probe again.
    assert cost.physical_tokens_reserved == 0
    assert cost.reuse_avoided_physical_tokens == 3 * ((2 * main) + 10) + 110
    assert cost.physical_tokens_full == cost.reuse_avoided_physical_tokens


def test_content_probe_contract_reserves_bounded_retry_with_exact_counts() -> None:
    specs = content_probe_request_specs("probe text", 64)
    assert [spec.generation_tokens for spec in specs] == [64, 256, 256]
    assert specs[1].conditional_reserve and specs[2].conditional_reserve
    assert {spec.template_mode for spec in specs[1:]} == {
        "enable_thinking_false",
        "default",
    }
    with pytest.raises(ValueError, match="fallback_retry"):
        resolve_protocol_request_specs(specs, {"content_probe.primary": 9})
    legs = resolve_protocol_request_specs(
        specs,
        {
            "content_probe.primary": 9,
            "content_probe.fallback_retry.thinking_disabled": 12,
            "content_probe.fallback_retry.default_template": 14,
        },
    )
    contract = _protocol_contract(token_legs=legs)
    assert contract.per_workload_tokens == (9 + 64) + (12 + 256) + (14 + 256)
    assert all(leg.scope == ProtocolChargeScope.PER_WORKLOAD for leg in legs)


def test_fidelity_physical_api_fails_closed_on_missing_contract() -> None:
    config = _cost_config()
    contracts = _protocol_contracts(config, Fidelity.EXTENDED)
    contracts.pop("cached")
    with pytest.raises(ValueError, match="cached"):
        fidelity_cost_breakdown(
            config,
            Fidelity.EXTENDED,
            protocol_contracts=contracts,
        )


def test_trial_auxiliary_inference_is_part_of_physical_fidelity_budget() -> None:
    config = _cost_config()
    contracts = _protocol_contracts(config, Fidelity.EXTENDED)
    base = fidelity_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        protocol_contracts=contracts,
    )
    leg = ProtocolTokenLeg(
        name="correctness_sentinel.primary",
        scope=ProtocolChargeScope.PER_WORKLOAD,
        prompt_tokens=17,
        generation_tokens=64,
        source_protocol="test-correctness-sentinel-v1",
    )
    with_probe = fidelity_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        protocol_contracts=contracts,
        trial_auxiliary_legs=(leg,),
    )
    expected_delta = leg.total_tokens / with_probe.baseline_tokens
    assert with_probe.normalized_physical_cost_reserved == pytest.approx(
        base.normalized_physical_cost_reserved + expected_delta
    )
    assert with_probe.normalized_physical_cost_full == pytest.approx(
        base.normalized_physical_cost_full + expected_delta
    )
    assert with_probe.to_dict()["trial_auxiliary_tokens"] == leg.total_tokens


def test_semantically_unusable_durable_cache_repetitions_are_not_recharged() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    contract = _protocol_contract(main_warmup_runs=1)
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        reused_repetitions=0,
        occupied_unusable_repetitions=3,
    )
    assert cost.occupied_unusable_repetitions == 3
    assert cost.executions_to_run == 0
    assert cost.physical_tokens_reserved == 0
    assert cost.reuse_avoided_physical_tokens == 0
    assert cost.logical_tokens_to_run == 0


def test_unusable_occupied_cache_rows_and_valid_reuse_share_target_without_overlap() -> None:
    config = _cost_config()
    workload = next(item for item in config.workloads if item.name == "cached")
    contract = _protocol_contract(main_warmup_runs=1)
    cost = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        reused_repetitions=1,
        occupied_unusable_repetitions=1,
        reused_cache_status=CacheReuseStatus.CONFIRMED,
    )
    assert cost.reused_repetitions == 1
    assert cost.occupied_unusable_repetitions == 1
    assert cost.executions_to_run == 1
    assert cost.physical_tokens_reserved > 0
    assert cost.reuse_avoided_physical_tokens > 0


def test_legacy_cache_aggregate_cannot_bypass_derived_semantic_classification() -> None:
    from types import MethodType

    from llama_autotune.study import StudyRunner
    from llama_autotune.types import Candidate, ProposalReason, WorkloadMetrics

    config = _cost_config()
    runner = object.__new__(StudyRunner)
    runner.config = config
    runner.study_id = "cache-reuse-hardening"
    runner.phase = type("Phase", (), {"value": "deep"})()
    runner.discovery = {"environment_fingerprint": "env"}
    runner.current_environment = None
    runner._candidate_fingerprint = MethodType(lambda self, candidate: "candidate", runner)
    runner._benchmark_definition_fingerprint = MethodType(lambda self: "bench", runner)

    invalid = WorkloadMetrics(
        workload="cached",
        prompt_tokens_requested=256,
        prompt_tps=100.0,
        generation_tps=50.0,
        ttfr_ms=10.0,
        correctness_passed=True,
        raw={
            "_measurement_runs": 3,
            "cache_evidence": {
                "cache_reuse_status": CacheReuseStatus.FALLBACK.value,
                "cache_semantic_valid": False,
            },
        },
    )
    runner._persisted_candidate_metrics = MethodType(
        lambda self, database, candidate: [invalid], runner
    )

    class FakeDatabase:
        reuse_events = 0

        def reusable_workload_metrics(self, *args, **kwargs):
            return {
                "cached": {
                    "trial_id": 17,
                    "prompt_tokens_requested": 256,
                    "prompt_tokens_actual": 33024,
                    "generated_tokens": 64,
                    "prompt_tps": 100.0,
                    "generation_tps": 50.0,
                    "ttfr_ms": 10.0,
                    "correctness_passed": True,
                    "measurement_runs": 3,
                    "raw": {
                        # This legacy aggregate is exactly the unsafe side door:
                        # pre-POST42 metadata claimed protocol-level inference.
                        "cache_evidence": {
                            "cache_reuse_status": CacheReuseStatus.INFERRED.value,
                            "cache_semantic_valid": True,
                        }
                    },
                }
            }

        def record_reuse(self, *args, **kwargs):
            self.reuse_events += 1

    database = FakeDatabase()
    candidate = Candidate(
        parameters=dict(config.baseline),
        reason=ProposalReason.PROMOTION,
        fidelity=Fidelity.EXTENDED,
    )
    reusable = runner._reusable_metrics(database, candidate)
    assert "cached" not in reusable
    assert database.reuse_events == 0
