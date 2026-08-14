from __future__ import annotations

import importlib.metadata
import json
import math
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from ..config.schema import BenchmarkSettings
from ..errors import BenchmarkError, RequestTimeout
from ..types import Fidelity, Workload, WorkloadMetrics
from ..util import atomic_write_json, run_command
from .cache_evidence import reclassify_cache_evidence
from .protocol_cost import (
    LLAMA_BENCHY_040_REQUEST_PROTOCOL,
    ProtocolChargeScope,
    ProtocolRequestSequence,
    ProtocolRequestSpec,
)

_FLAG = re.compile(r"(?<![\w-])(--[a-zA-Z0-9][a-zA-Z0-9-]*)")
METRIC_SCHEMA_VERSION = 3
PARSER_VERSION = "0.2.2.post13"

_BENCHY_WARMUP_TEXT = "Warmup " * 10
_BENCHY_CONTEXT_LOAD_USER_MESSAGE = "."
_BENCHY_COHERENCE_PROMPT = "What is the capital of France? Please reply with one word only"
_BENCHY_GENERATION_LATENCY_PROMPT = "hello"


@dataclass(frozen=True)
class BenchyCapabilities:
    executable: str
    version: str
    help_text: str
    flags: frozenset[str]
    distribution_version: str | None = None
    package_location: str | None = None
    executable_version_output: str = ""
    help_fingerprint: str = ""
    source_commit: str | None = None

    def supports(self, flag: str) -> bool:
        return flag in self.flags


class BenchyAdapter:
    REQUIRED_FLAGS = frozenset(
        {
            "--base-url",
            "--model",
            "--pp",
            "--tg",
            "--runs",
            "--concurrency",
            "--save-result",
            "--format",
            "--book-url",
        }
    )

    def __init__(
        self,
        settings: BenchmarkSettings,
        capabilities: BenchyCapabilities,
        *,
        cache_evidence_policy: str = "protocol",
    ) -> None:
        self.settings = settings
        self.capabilities = capabilities
        self.cache_evidence_policy = cache_evidence_policy
        missing = sorted(self.REQUIRED_FLAGS - capabilities.flags)
        if missing:
            raise BenchmarkError("llama-benchy lacks required flags: " + ", ".join(missing))

    @classmethod
    def inspect(cls, executable: str) -> BenchyCapabilities:
        resolved = _resolve_executable(executable)
        version = run_command([resolved, "--version"], timeout=60)
        help_result = run_command([resolved, "--help"], timeout=60)
        if help_result.returncode:
            raise BenchmarkError(f"cannot inspect llama-benchy: {help_result.stderr[-1000:]}")
        help_text = help_result.stdout + "\n" + help_result.stderr
        distribution_version, package_location = _distribution_metadata(resolved)
        version_output = (version.stdout + version.stderr).strip()
        executable_version = _extract_version(version_output)
        if (
            distribution_version
            and executable_version
            and Version(distribution_version) != Version(executable_version)
        ):
            raise BenchmarkError(
                "llama-benchy package/executable version disagreement: "
                f"metadata={distribution_version}, executable={executable_version}"
            )
        return BenchyCapabilities(
            executable=resolved,
            version=distribution_version or version_output,
            help_text=help_text,
            flags=frozenset(_FLAG.findall(help_text)),
            distribution_version=distribution_version,
            package_location=package_location,
            executable_version_output=version_output,
            help_fingerprint=_sha256_text(help_text),
            source_commit=_extract_commit(version_output),
        )

    def build_command(
        self,
        *,
        endpoint: str,
        model: str,
        workload: Workload,
        prompt_tokens: int,
        runs: int,
        artifact_dir: Path,
        tokenizer: str | None = None,
        book_url: str | None = None,
        artifact_stem: str | None = None,
    ) -> list[str]:
        stem = artifact_stem or workload.name
        result_path = artifact_dir / f"{stem}.benchy.json"
        progress_path = artifact_dir / f"{stem}.progress.jsonl"
        args = [
            self.capabilities.executable,
            "--base-url",
            endpoint.rstrip("/") + "/v1",
            "--model",
            model,
            "--pp",
            str(prompt_tokens),
            "--tg",
            str(workload.generation_tokens),
            "--runs",
            str(runs),
            "--concurrency",
            "1",
            "--format",
            "json",
            "--save-result",
            str(result_path),
        ]
        if self.capabilities.supports("--served-model-name"):
            args.extend(["--served-model-name", model])
        main_warmup_runs = self._effective_main_warmup_runs()
        if self.capabilities.supports("--warmup-runs"):
            args.extend(["--warmup-runs", str(self.settings.warmup_runs)])
        elif main_warmup_runs == 0 and self.capabilities.supports("--no-warmup"):
            args.append("--no-warmup")
        if self.capabilities.supports("--latency-mode"):
            args.extend(["--latency-mode", self.settings.latency_mode])
        if self.capabilities.supports("--exit-on-first-fail"):
            args.append("--exit-on-first-fail")
        if book_url:
            args.extend(["--book-url", book_url])
        if tokenizer and tokenizer != "auto" and self.capabilities.supports("--tokenizer"):
            args.extend(["--tokenizer", tokenizer])
        if self.settings.coherence_test is False and self.capabilities.supports("--skip-coherence"):
            args.append("--skip-coherence")
        if self.settings.save_timeseries:
            if self.capabilities.supports("--save-total-throughput-timeseries"):
                args.append("--save-total-throughput-timeseries")
            if self.capabilities.supports("--save-all-throughput-timeseries"):
                args.append("--save-all-throughput-timeseries")
        if self.capabilities.supports("--emit-progress"):
            args.extend(["--emit-progress", str(progress_path)])
        if (
            workload.cache_reuse_expected
            and self.capabilities.supports("--enable-prefix-caching")
            and self.capabilities.supports("--depth")
        ):
            args.extend(
                [
                    "--enable-prefix-caching",
                    "--depth",
                    str(workload.cached_prefix_tokens),
                ]
            )
        elif self.capabilities.supports("--no-cache"):
            args.append("--no-cache")
        return args

    def protocol_request_sequence(
        self,
        *,
        tokenizer_available: bool,
    ) -> ProtocolRequestSequence:
        """Describe the audited llama-benchy 0.4.0 inference request sequence.

        Request prompt counts are intentionally unresolved: chat-template and
        special-token overhead must be measured with the effective tokenizer by
        the caller. This method records every source-defined request and its
        maximum generation budget without inventing model-independent constants.
        """

        actual = self.capabilities.distribution_version or _extract_version(
            self.capabilities.version
        )
        if actual is None or Version(actual) != Version("0.4.0"):
            raise BenchmarkError(
                "the exact request contract is audited only for llama-benchy 0.4.0; "
                f"found {actual or 'an unqualified executable'}"
            )

        specs: list[ProtocolRequestSpec] = []
        # In 0.4.0 adapt_prompt defaults true, which forces this calibration even
        # when --no-warmup disables the discarded main-loop warmup run.
        specs.append(
            ProtocolRequestSpec(
                name="benchy.calibration.user",
                scope=ProtocolChargeScope.PER_INVOCATION,
                messages=(("user", _BENCHY_WARMUP_TEXT),),
                generation_tokens=1,
                source_protocol=LLAMA_BENCHY_040_REQUEST_PROTOCOL,
                reserve_reason="prompt_adaptation_calibration",
            )
        )
        if tokenizer_available:
            specs.append(
                ProtocolRequestSpec(
                    name="benchy.calibration.context",
                    scope=ProtocolChargeScope.PER_INVOCATION,
                    messages=(
                        ("system", _BENCHY_WARMUP_TEXT),
                        ("user", _BENCHY_CONTEXT_LOAD_USER_MESSAGE),
                    ),
                    generation_tokens=1,
                    source_protocol=LLAMA_BENCHY_040_REQUEST_PROTOCOL,
                    reserve_reason="context_prompt_adaptation_calibration",
                )
            )
        if self._effective_coherence_test():
            specs.append(
                ProtocolRequestSpec(
                    name="benchy.coherence",
                    scope=ProtocolChargeScope.PER_INVOCATION,
                    messages=(("user", _BENCHY_COHERENCE_PROMPT),),
                    generation_tokens=100,
                    source_protocol=LLAMA_BENCHY_040_REQUEST_PROTOCOL,
                    reserve_reason="mandatory_coherence_gate",
                )
            )
        latency_mode = self._effective_latency_mode()
        if latency_mode == "generation":
            specs.append(
                ProtocolRequestSpec(
                    name="benchy.latency.generation",
                    scope=ProtocolChargeScope.PER_INVOCATION,
                    messages=(("user", _BENCHY_GENERATION_LATENCY_PROMPT),),
                    generation_tokens=1,
                    request_count=3,
                    source_protocol=LLAMA_BENCHY_040_REQUEST_PROTOCOL,
                    reserve_reason="generation_latency_measurement",
                )
            )
        elif latency_mode not in {"api", "none"}:
            raise BenchmarkError(f"unsupported llama-benchy latency mode {latency_mode!r}")
        return ProtocolRequestSequence(
            protocol=LLAMA_BENCHY_040_REQUEST_PROTOCOL,
            main_warmup_runs=self._effective_main_warmup_runs(),
            request_specs=tuple(specs),
            cache_prefill_probe_text=_BENCHY_CONTEXT_LOAD_USER_MESSAGE,
        )

    def _effective_main_warmup_runs(self) -> int:
        requested = self.settings.warmup_runs
        if self.capabilities.supports("--warmup-runs"):
            return requested
        if self.capabilities.supports("--no-warmup"):
            if requested not in {0, 1}:
                raise BenchmarkError(
                    "this llama-benchy exposes only --no-warmup and can honor "
                    "benchmark.warmup_runs values 0 or 1"
                )
            return requested
        if requested != 1:
            raise BenchmarkError(
                "llama-benchy has no supported warmup control; only its default "
                "single main-loop warmup can be represented"
            )
        return 1

    def _effective_coherence_test(self) -> bool:
        return self.settings.coherence_test or not self.capabilities.supports("--skip-coherence")

    def _effective_latency_mode(self) -> str:
        if self.capabilities.supports("--latency-mode"):
            return self.settings.latency_mode
        # Audited llama-benchy 0.4.0 CLI default when no override is possible.
        return "api"

    def run(
        self,
        *,
        endpoint: str,
        model: str,
        workload: Workload,
        prompt_tokens: int,
        fidelity: Fidelity,
        artifact_dir: Path,
        timeout_seconds: int,
        tokenizer: str | None = None,
        book_url: str | None = None,
        runs_override: int | None = None,
        artifact_stem: str | None = None,
    ) -> WorkloadMetrics:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        runs = runs_override or self.settings.repetitions_for(fidelity)
        stem = artifact_stem or workload.name
        args = self.build_command(
            endpoint=endpoint,
            model=model,
            workload=workload,
            prompt_tokens=prompt_tokens,
            runs=runs,
            artifact_dir=artifact_dir,
            tokenizer=tokenizer,
            book_url=book_url,
            artifact_stem=stem,
        )
        atomic_write_json(artifact_dir / f"{stem}.command.json", {"args": args})
        result = run_command(args, timeout=timeout_seconds)
        process_path = artifact_dir / f"{stem}.process.json"
        atomic_write_json(process_path, result.to_dict())
        if result.timed_out:
            raise RequestTimeout(
                f"llama-benchy timed out after {timeout_seconds}s for {workload.name}"
            )
        if result.returncode:
            raise BenchmarkError(
                f"llama-benchy failed for {workload.name} "
                f"(returncode={result.returncode}, timed_out={result.timed_out}); "
                f"process artifact: {process_path}\n{_process_failure_output(result)}"
            )
        result_path = artifact_dir / f"{stem}.benchy.json"
        try:
            report = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise BenchmarkError(
                f"llama-benchy did not produce valid JSON for {workload.name}: {exc}"
            ) from exc
        metric = parse_benchy_report(
            report,
            workload,
            expected_concurrency=1,
            cache_evidence_policy=self.cache_evidence_policy,
        )
        metric.raw["_artifact_stem"] = stem
        metric.raw["_command"] = args
        return metric


def _process_failure_output(result: Any, *, limit: int = 4000) -> str:
    """Render both subprocess streams; many CLI tools report errors on stdout."""
    sections: list[str] = []
    for label, value in (("stdout", result.stdout), ("stderr", result.stderr)):
        text = str(value or "").strip()
        if len(text) > limit:
            text = "... [truncated] " + text[-limit:]
        sections.append(f"--- {label} ---\n{text or '<empty>'}")
    return "\n".join(sections)


def benchmark_client_capability_model(
    capabilities: BenchyCapabilities,
) -> dict[str, Any]:
    """Inspect executable and installed report models instead of trusting a version."""
    run_fields: list[str] = []
    report_fields: list[str] = []
    schema_error: str | None = None
    try:
        from llama_benchy.results import (  # type: ignore[import-untyped]
            BenchmarkReport,
            BenchmarkRun,
        )

        run_fields = sorted(BenchmarkRun.model_fields)
        report_fields = sorted(BenchmarkReport.model_fields)
    except (ImportError, AttributeError) as exc:
        schema_error = f"{type(exc).__name__}: {exc}"
    run_set = set(run_fields)
    required_protocol = {
        "context_size",
        "prompt_size",
        "response_size",
        "is_context_prefill_phase",
    }
    direct_fields = sorted(
        run_set
        & {
            "cache_hit_tokens",
            "cached_tokens",
            "prompt_tokens_cached",
            "prefix_cache_hit_tokens",
            "newly_evaluated_tokens",
        }
    )
    latency_metrics = [
        name
        for name in (
            "ttfr",
            "est_ppt",
            "e2e_ttft",
            "total_request_latency_ms",
        )
        if name in run_set
    ]
    return {
        "distribution_version": capabilities.distribution_version,
        "executable": capabilities.executable,
        "executable_version_output": capabilities.executable_version_output,
        "help_fingerprint": capabilities.help_fingerprint,
        "supported_arguments": sorted(capabilities.flags),
        "package_location": capabilities.package_location,
        "source_commit": capabilities.source_commit,
        "report_schema_source": ("installed-python-models" if not schema_error else "unavailable"),
        "report_schema_fields": run_fields,
        "report_metadata_fields": report_fields,
        "report_schema_error": schema_error,
        "cache_protocol_support": (
            required_protocol.issubset(run_set)
            and capabilities.supports("--enable-prefix-caching")
            and capabilities.supports("--depth")
        ),
        "missing_cache_protocol_fields": sorted(required_protocol - run_set),
        "direct_cache_telemetry_support": bool(direct_fields),
        "direct_cache_telemetry_fields": direct_fields,
        "latency_metrics": latency_metrics,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "parser_version": PARSER_VERSION,
    }


def parse_benchy_report(
    report: Any,
    workload: Workload,
    *,
    expected_concurrency: int,
    cache_evidence_policy: str = "protocol",
    server_log_text: str | None = None,
    server_log_scope_is_workload: bool = False,
) -> WorkloadMetrics:
    if not isinstance(report, dict) or not isinstance(report.get("benchmarks"), list):
        raise BenchmarkError("llama-benchy JSON lacks a benchmarks array")
    rows = [
        item
        for item in report["benchmarks"]
        if isinstance(item, dict)
        and _optional_int(item.get("concurrency")) == expected_concurrency
        and not _is_summary_row(item)
    ]
    candidates = [item for item in rows if not bool(item.get("is_context_prefill_phase", False))]
    if not candidates:
        raise BenchmarkError("llama-benchy JSON contains no concurrency=1 benchmark")
    matching = [
        item
        for item in candidates
        if _optional_int(item.get("prompt_size")) == workload.effective_new_prompt_tokens
        and _optional_int(item.get("response_size")) == workload.generation_tokens
        and (
            not workload.cache_reuse_expected
            or _optional_int(item.get("context_size")) == workload.cached_prefix_tokens
        )
    ]
    if len(matching) != 1:
        raise BenchmarkError(
            "llama-benchy JSON does not contain exactly one matching raw workload row "
            f"for {workload.name!r}; found {len(matching)}"
        )
    selected = matching[0]
    cache_evidence = _cache_evidence(
        report,
        rows,
        selected,
        workload,
        policy=cache_evidence_policy,
        server_log_text=server_log_text,
        server_log_scope_is_workload=server_log_scope_is_workload,
    )
    row_completed = _row_completed(selected)
    # Request correctness and cache semantics are deliberately independent.
    # A cache-labelled request can complete correctly while the server falls
    # back to full prompt processing.  That row remains truthful ordinary
    # full-context evidence, but ``cache_semantic_valid`` keeps it out of the
    # cache-specific score.
    cache_protocol_failed = (
        str(cache_evidence.get("cache_reuse_status")) == "protocol_failure"
    )
    correctness_failure = (
        "matching benchmark row did not complete successfully"
        if not row_completed
        else (
            str(cache_evidence.get("failure_reason") or "cache protocol failed")
            if cache_protocol_failed
            else None
        )
    )
    correctness_passed = row_completed and not cache_protocol_failed
    return WorkloadMetrics(
        workload=workload.name,
        prompt_tokens_requested=workload.prompt_tokens,
        prompt_tokens_actual=_optional_int(selected.get("prompt_size")),
        generated_tokens=_optional_int(selected.get("response_size")),
        prompt_tps=_metric_mean(selected.get("pp_req_throughput"))
        or _metric_mean(selected.get("pp_throughput")),
        generation_tps=_metric_mean(selected.get("tg_req_throughput"))
        or _metric_mean(selected.get("tg_throughput")),
        ttfr_ms=_metric_ms(selected.get("ttfr"), source_name="ttfr"),
        estimated_prompt_processing_ms=_metric_ms(selected.get("est_ppt"), source_name="est_ppt"),
        e2e_ttft_ms=_metric_ms(selected.get("e2e_ttft")),
        prompt_processing_ms=None,
        generation_duration_ms=_metric_ms(
            selected.get("generation_duration_ms") or selected.get("generation_time")
        ),
        total_request_latency_ms=_metric_ms(
            selected.get("total_request_latency_ms"),
            source_name="total_request_latency_ms",
        ),
        inter_token_latency_mean_ms=_metric_ms(
            selected.get("inter_token_latency_mean_ms") or selected.get("itl")
        ),
        inter_token_latency_p50_ms=_metric_percentile_ms(
            selected.get("inter_token_latency"), "p50"
        ),
        inter_token_latency_p95_ms=_metric_percentile_ms(
            selected.get("inter_token_latency"), "p95"
        ),
        total_tokens_per_second=_metric_mean(
            selected.get("total_tokens_per_second") or selected.get("total_throughput")
        ),
        correctness_passed=correctness_passed,
        correctness_failure_reason=(str(correctness_failure) if correctness_failure else None),
        metric_schema_version=METRIC_SCHEMA_VERSION,
        parser_version=PARSER_VERSION,
        source_metric_name="llama-benchy.benchmarks",
        raw={
            "benchy": report,
            "selected_benchmark": selected,
            "source_metric_names": sorted(selected),
            "metric_schema_version": METRIC_SCHEMA_VERSION,
            "parser_version": PARSER_VERSION,
            "source_metric_name": "llama-benchy.benchmarks",
            "source_units": _source_units(selected),
            "cache_evidence": cache_evidence,
        },
    )


def _metric_mean(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("mean")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    measured = float(value)
    if not math.isfinite(measured) or measured < 0:
        return None
    return measured


def _metric_ms(value: Any, *, source_name: str = "") -> float | None:
    measured = _metric_mean(value)
    if measured is None:
        return None
    unit = str(value.get("unit", "ms")).strip().lower() if isinstance(value, dict) else "ms"
    if unit in {"ms", "millisecond", "milliseconds"}:
        return measured
    if unit in {"s", "sec", "second", "seconds"}:
        return measured * 1000
    if unit in {"us", "µs", "microsecond", "microseconds"}:
        return measured / 1000
    # llama-benchy 0.4.0 omits units in JSON; its schema documents milliseconds.
    if not unit and source_name in {"ttfr", "est_ppt", "e2e_ttft"}:
        return measured
    return None


def _metric_percentile_ms(value: Any, percentile: str) -> float | None:
    if not isinstance(value, dict):
        return None
    raw = value.get(percentile)
    if not isinstance(raw, (int, float)):
        return None
    return _metric_ms({"mean": raw, "unit": value.get("unit", "ms")})


def _cache_evidence(
    report: dict[str, Any],
    rows: list[dict[str, Any]],
    selected: dict[str, Any],
    workload: Workload,
    *,
    policy: str,
    server_log_text: str | None,
    server_log_scope_is_workload: bool,
) -> dict[str, Any]:
    hit, hit_source = _first_cache_int(
        report,
        selected,
        (
            "cache_hit_tokens",
            "cached_tokens",
            "prompt_tokens_cached",
            "prefix_cache_hit_tokens",
        ),
    )
    newly_processed, processed_source = _first_cache_int(
        report,
        selected,
        (
            "newly_evaluated_tokens",
            "new_prompt_tokens",
            "prompt_tokens_processed",
            "uncached_prompt_tokens",
        ),
    )
    requested = workload.cached_prefix_tokens
    requested_new = workload.effective_new_prompt_tokens
    direct_available = hit is not None or newly_processed is not None
    ratio = hit / requested if hit is not None and requested > 0 else None
    protocol_requested = bool(workload.cache_reuse_expected)
    matching_prefill = [
        row
        for row in rows
        if bool(row.get("is_context_prefill_phase", False)) and _same_case(row, selected)
    ]
    prefill = matching_prefill[0] if len(matching_prefill) == 1 else None
    metadata_enabled = report.get("prefix_caching_enabled") is True
    prefill_ok = prefill is not None and _row_completed(prefill)
    followup_ok = _row_completed(selected)
    context_matches = (
        _optional_int(selected.get("context_size")) == requested
        and prefill is not None
        and _optional_int(prefill.get("context_size")) == requested
    )
    sizes_match = (
        _optional_int(selected.get("prompt_size")) == requested_new
        and _optional_int(selected.get("response_size")) == workload.generation_tokens
        and prefill is not None
        and _optional_int(prefill.get("prompt_size")) == requested_new
        and _optional_int(prefill.get("response_size")) == workload.generation_tokens
    )
    reset_detected = _reported_truth(
        selected,
        "context_reset",
        "cache_reset",
        "prompt_truncated",
        "truncated",
    )
    protocol_completed = bool(
        protocol_requested
        and metadata_enabled
        and len(matching_prefill) == 1
        and prefill_ok
        and followup_ok
        and context_matches
        and sizes_match
        and not reset_detected
    )
    failure_reasons: list[str] = []
    if protocol_requested:
        if not metadata_enabled:
            failure_reasons.append("report does not mark prefix caching enabled")
        if not matching_prefill:
            failure_reasons.append("context-prefill row is missing")
        elif len(matching_prefill) > 1:
            failure_reasons.append("context-prefill row is ambiguous")
        elif not prefill_ok:
            failure_reasons.append("context-prefill phase did not complete successfully")
        if not followup_ok:
            failure_reasons.append("follow-up phase did not complete successfully")
        if not context_matches:
            failure_reasons.append("cached context depth does not match the request")
        if not sizes_match:
            failure_reasons.append("prompt or generation lengths do not match the workload")
        if reset_detected:
            failure_reasons.append("context reset or truncation invalidated cache protocol")
    direct_source = hit_source or processed_source or ""
    base_evidence = {
        "prefix_cache_protocol_requested": protocol_requested,
        "prefix_cache_protocol_completed": protocol_completed,
        "context_prefill_observed": prefill is not None,
        "followup_observed": selected is not None,
        "context_depth_matches": context_matches,
        "direct_cache_telemetry_available": direct_available,
        "direct_cache_hit_tokens": hit,
        "cache_reuse_inferred": False,
        "cache_reuse_confirmed": False,
        "cache_evidence_source": "unavailable",
        "cache_direct_source": direct_source,
        "cache_evidence_policy": policy,
        "evidence_policy_satisfied": False,
        "cached_prefix_tokens_requested": requested,
        "cached_prefix_tokens_reported": _optional_int(selected.get("context_size")),
        "new_prompt_tokens_requested": requested_new,
        "new_prompt_tokens_reported": _optional_int(selected.get("prompt_size")),
        # Backwards-compatible field names now derived from the truthful status.
        "requested_cached_depth": requested,
        "actual_cache_hit_tokens": hit,
        "newly_processed_prompt_tokens": newly_processed,
        "cache_reuse_ratio": ratio,
        "cache_reuse_expected": workload.cache_reuse_expected,
        "cache_protocol_completed": protocol_completed,
        "cache_evidence_detail": {
            "matching_prefill_rows": len(matching_prefill),
            "metadata_prefix_caching_enabled": metadata_enabled,
            "prefill_completed": prefill_ok,
            "followup_completed": followup_ok,
            "sizes_match": sizes_match,
            "context_reset_or_truncation": reset_detected,
        },
        "failure_reason": "; ".join(failure_reasons) if failure_reasons else None,
    }
    return reclassify_cache_evidence(
        base_evidence,
        server_log_text=server_log_text,
        log_scope_is_workload=server_log_scope_is_workload,
        policy=policy,
    )


def _first_int(mapping: dict[str, Any], names: tuple[str, ...]) -> int | None:
    for name in names:
        value = _optional_int(mapping.get(name))
        if value is not None:
            return value
    return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    measured = float(value)
    return int(measured) if math.isfinite(measured) and measured >= 0 else None


def _is_summary_row(row: dict[str, Any]) -> bool:
    return bool(
        row.get("is_summary")
        or row.get("aggregate")
        or str(row.get("row_type", "")).lower() in {"summary", "aggregate"}
    )


def _same_case(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(
        _optional_int(left.get(name)) == _optional_int(right.get(name))
        for name in ("concurrency", "context_size", "prompt_size", "response_size")
    )


def _row_completed(row: dict[str, Any]) -> bool:
    if row.get("success") is False or row.get("failed") is True or row.get("error"):
        return False
    return any(
        _metric_mean(row.get(name)) is not None
        for name in (
            "pp_req_throughput",
            "pp_throughput",
            "tg_req_throughput",
            "tg_throughput",
            "ttfr",
            "est_ppt",
            "e2e_ttft",
        )
    )


def _reported_truth(mapping: dict[str, Any], *names: str) -> bool:
    for name in names:
        value = mapping.get(name)
        if value is True or (
            isinstance(value, str) and value.strip().lower() in {"true", "yes", "1"}
        ):
            return True
    return False


def _first_cache_int(
    report: dict[str, Any],
    selected: dict[str, Any],
    names: tuple[str, ...],
) -> tuple[int | None, str | None]:
    sources: tuple[tuple[dict[str, Any], str], ...] = (
        (selected, "llama-benchy-direct-token-field"),
        (_nested_dict(selected, "server_metrics"), "server_metrics"),
        (_nested_dict(report, "server_metrics"), "server_metrics"),
        (_nested_dict(selected, "server_logs"), "server_logs"),
        (_nested_dict(report, "server_logs"), "server_logs"),
    )
    for mapping, source in sources:
        value = _first_int(mapping, names)
        if value is not None:
            return value, source
    return None, None


def _nested_dict(mapping: dict[str, Any], name: str) -> dict[str, Any]:
    value = mapping.get(name)
    return value if isinstance(value, dict) else {}


def _source_units(selected: dict[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name in ("ttfr", "est_ppt", "e2e_ttft", "total_request_latency_ms"):
        value = selected.get(name)
        if value is not None:
            result[name] = str(value.get("unit", "ms")) if isinstance(value, dict) else "ms"
    return result


def _resolve_executable(executable: str) -> str:
    candidate = Path(executable).expanduser()
    if candidate.parent != Path(".") and candidate.is_file():
        return str(candidate.resolve())
    located = shutil.which(executable)
    if located:
        return str(Path(located).resolve())
    sibling = Path(sys.prefix) / "bin" / executable
    if sibling.is_file():
        return str(sibling)
    raise BenchmarkError(
        f"llama-benchy executable {executable!r} was not found on PATH or beside "
        f"the active Python interpreter ({sibling})"
    )


def validate_benchy_version(
    capabilities: BenchyCapabilities,
    requirement: str,
) -> None:
    try:
        specifier = SpecifierSet(requirement)
    except InvalidSpecifier as exc:
        raise BenchmarkError(f"invalid llama-benchy version requirement {requirement!r}") from exc
    if not capabilities.distribution_version:
        raise BenchmarkError(
            "llama-benchy distribution metadata is unavailable; the executable "
            "cannot be reproducibly version-qualified"
        )
    try:
        actual = Version(capabilities.distribution_version)
    except InvalidVersion as exc:
        raise BenchmarkError(
            f"invalid installed llama-benchy version {capabilities.distribution_version!r}"
        ) from exc
    if actual not in specifier:
        raise BenchmarkError(f"llama-benchy {actual} does not satisfy {requirement}")


def _distribution_metadata(executable: str) -> tuple[str | None, str | None]:
    # Prefer the active environment's authoritative metadata. If the executable
    # sits in another environment, absence is reported instead of guessing from
    # a filename or free-form --version string.
    try:
        distribution = importlib.metadata.distribution("llama-benchy")
    except importlib.metadata.PackageNotFoundError:
        return None, None
    location = str(Path(str(distribution.locate_file(""))).resolve())
    executable_path = Path(executable).resolve()
    try:
        executable_path.relative_to(Path(sys.prefix).resolve())
    except ValueError:
        return None, location
    if "bin" in executable_path.parts:
        environment_root = executable_path.parent.parent
        try:
            Path(location).relative_to(environment_root)
        except ValueError:
            return None, location
    return distribution.version, location


def _extract_version(text: str) -> str | None:
    match = re.search(r"(?<!\d)(\d+\.\d+(?:\.\d+)?(?:[+.-][0-9A-Za-z.-]+)?)", text)
    if not match:
        return None
    candidate = match.group(1)
    try:
        return str(Version(candidate))
    except InvalidVersion:
        return None


def _extract_commit(text: str) -> str | None:
    match = re.search(r"\b(?:commit[=:\s.-]+)?([0-9a-f]{7,40})\b", text, re.IGNORECASE)
    return match.group(1).lower() if match else None


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
