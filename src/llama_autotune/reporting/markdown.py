from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from ..analysis.profiles import pareto_rankings, profile_rankings
from ..benchmark.workloads import normalized_cost_consumed, normalized_fidelity_cost
from ..config.schema import StudyConfig
from ..storage.database import StudyDatabase
from ..types import Fidelity, ProposalReason, TrialStatus
from ..util import atomic_write_json, atomic_write_text, utc_now
from .plots import optimization_history_svg, scatter_svg


def generate_report(config: StudyConfig, study_dir: Path) -> dict[str, Path]:
    database_path = study_dir / "study.sqlite3"
    discovery = json.loads((study_dir / "discovery.json").read_text(encoding="utf-8"))
    study_id = config.study.name.lower()
    # IDs are slugged; use the only study row if punctuation changed.
    with StudyDatabase(database_path) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if not row:
            raise ValueError("study database contains no study")
        study_id = str(row["id"])
        summary = database.summary(study_id)
        trials = database.list_trials(study_id)
        summary["budget"] = {
            "normalized_cost_consumed": normalized_cost_consumed(config, trials),
            "normalized_cost_budget": config.study.normalized_cost_budget,
            "active_runtime_seconds": database.active_runtime_seconds(study_id),
            "wall_time_budget_hours": config.study.wall_time_budget_hours,
        }
        metrics = [
            metric for trial in trials for metric in database.workload_metrics(int(trial["id"]))
        ]
        events = database.list_events(study_id)
        executions = [
            dict(row)
            for row in database.connection.execute(
                """
                SELECT * FROM workload_executions
                WHERE study_id=? ORDER BY execution_id
                """,
                (study_id,),
            )
        ]

    report_dir = study_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    points = [
        (int(trial["id"]), float(trial["score"]))
        for trial in trials
        if trial.get("score") is not None
    ]
    optimization_history_svg(points, report_dir / "optimization-history.svg")
    scatter_svg(
        [
            (
                float(metric["prompt_tokens_requested"]),
                float(metric["prompt_tps"]),
                f"trial {metric['trial_id']} / {metric['workload']}",
            )
            for metric in metrics
            if isinstance(metric.get("prompt_tps"), (int, float))
        ],
        report_dir / "prefill-vs-context.svg",
        title="Prompt processing speed versus requested context depth",
        x_label="Requested prompt tokens",
        y_label="Prompt tokens/s",
    )
    scatter_svg(
        [
            (
                float(metric["ttfr_ms"]),
                float(metric["generation_tps"]),
                f"trial {metric['trial_id']} / {metric['workload']}",
            )
            for metric in metrics
            if isinstance(metric.get("ttfr_ms"), (int, float))
            and isinstance(metric.get("generation_tps"), (int, float))
        ],
        report_dir / "generation-vs-ttfr.svg",
        title="Generation speed versus time to first response",
        x_label="TTFR ms",
        y_label="Generated tokens/s",
    )
    _write_csv(report_dir / "trials.csv", trials)
    _write_csv(report_dir / "workload-metrics.csv", metrics)
    _write_jsonl(report_dir / "trials.jsonl", trials)
    _write_jsonl(report_dir / "events.jsonl", events)
    _write_csv(report_dir / "workload-executions.csv", executions)
    _write_jsonl(report_dir / "workload-executions.jsonl", executions)
    workload_confidence_rows = _workload_confidence_rows(trials)
    _write_csv(report_dir / "workload-confidence.csv", workload_confidence_rows)
    _write_jsonl(report_dir / "workload-confidence.jsonl", workload_confidence_rows)
    profiles = profile_rankings(config, trials, metrics)
    pareto = pareto_rankings(trials, metrics)
    warm_start_path = study_dir / "warm-start.json"
    warm_start = (
        json.loads(warm_start_path.read_text(encoding="utf-8"))
        if warm_start_path.is_file()
        else {"enabled": False, "accepted": [], "rejected": []}
    )
    historical_trials = [
        trial
        for trial in trials
        if trial.get("proposal_reason") == ProposalReason.HISTORICAL_PRIOR.value
    ]

    baseline = max(
        (
            trial
            for trial in trials
            if trial.get("score") is not None
            and isinstance(
                dict(trial.get("resource", {})).get("score_reference"), dict
            )
            and bool(
                dict(trial.get("resource", {}))["score_reference"].get(
                    "candidate_is_canonical_baseline"
                )
            )
        ),
        key=lambda trial: (int(trial["fidelity"]), int(trial["id"])),
        default=None,
    )
    best = summary.get("best_qualified")
    improvement = None
    if baseline and best and baseline.get("score"):
        improvement = (float(best["score"]) / float(baseline["score"]) - 1) * 100
    report_data = {
        "generated_at": utc_now(),
        "summary": summary,
        "baseline": baseline,
        "improvement_percent": improvement,
        "profiles": profiles,
        "pareto_frontiers": pareto,
        "workloads": [
            {
                "name": workload.name,
                "prompt_tokens": workload.prompt_tokens,
                "generation_tokens": workload.generation_tokens,
                "weight": workload.weight,
                "minimum_fidelity": int(workload.min_fidelity),
                "qualification_gate": workload.qualification_gate,
            }
            for workload in config.workloads
        ],
        "optimizer": {
            "method": config.optimizer.method,
            "practical_improvement_percent": (config.optimizer.practical_improvement_percent),
            "minimum_repetitions_for_prune": (config.optimizer.minimum_repetitions_for_prune),
            "rationale": (
                "deterministic capability gates plus confidence-aware racing, "
                "multi-fidelity promotion, ordered probes, diverse finalists, and anchors"
            ),
        },
        "warm_start": {
            "evidence": warm_start,
            "executed_historical_priors": len(historical_trials),
            "best_historical_prior_score": max(
                (
                    float(trial["score"])
                    for trial in historical_trials
                    if trial.get("score") is not None
                ),
                default=None,
            ),
            "causal_efficiency_claim": None,
        },
        "constraints": {
            "ctx_size": config.immutable.ctx_size,
            "parallel": config.immutable.parallel,
            "benchmark_concurrency": config.immutable.benchmark_concurrency,
        },
        "efficiency": {
            "executions_reused": summary.get("reused_executions", 0),
            "executions_incrementally_added": summary.get(
                "new_executions_added_during_promotion", 0
            ),
            "estimated_executions_avoided": summary.get("duplicate_executions_avoided", 0),
            "estimated_benchmark_time_avoided_seconds": (
                (
                    float(summary.get("time_spent_benchmarking_seconds", 0.0))
                    / max(1, int(summary.get("completed_benchmark_executions", 0)))
                    * int(summary.get("duplicate_executions_avoided", 0))
                )
                if summary.get("completed_benchmark_executions")
                else None
            ),
            "time_savings_is_estimated": True,
            "candidates_pruned_before_long_context": summary.get(
                "candidates_pruned_before_long_context", 0
            ),
        },
        "environment": {
            "model_fingerprint": discovery["model"].get("fingerprint"),
            "image_id": discovery["image"].get("image_id"),
            "image_digests": discovery["image"].get("repo_digests"),
            "llama_version": _llama_version_display(discovery["image"].get("version")),
            "llama_binary_sha256": discovery["image"].get("binary_sha256"),
            "benchy_version": discovery["llama_benchy"].get("version"),
            "environment_fingerprint": discovery.get("environment_fingerprint"),
            "chat_template_policy": discovery.get("chat_template_policy"),
        },
    }
    atomic_write_json(report_dir / "summary.json", report_data)
    atomic_write_text(
        report_dir / "REPORT.md",
        _render_markdown(
            config,
            discovery,
            summary,
            trials,
            profiles,
            pareto,
            improvement,
        ),
    )
    return {
        "markdown": report_dir / "REPORT.md",
        "json": report_dir / "summary.json",
        "trials_csv": report_dir / "trials.csv",
        "metrics_csv": report_dir / "workload-metrics.csv",
        "trials_jsonl": report_dir / "trials.jsonl",
        "events_jsonl": report_dir / "events.jsonl",
        "executions_csv": report_dir / "workload-executions.csv",
        "executions_jsonl": report_dir / "workload-executions.jsonl",
        "history_svg": report_dir / "optimization-history.svg",
        "context_svg": report_dir / "prefill-vs-context.svg",
        "pareto_svg": report_dir / "generation-vs-ttfr.svg",
    }


def _render_markdown(
    config: StudyConfig,
    discovery: dict[str, Any],
    summary: dict[str, Any],
    trials: list[dict[str, Any]],
    profiles: dict[str, dict[str, Any]],
    pareto: dict[str, list[int]],
    improvement: float | None,
) -> str:
    best = summary.get("best_qualified")
    if best:
        result = (
            f"Qualified universal winner: trial {best['id']} with balanced score "
            f"{float(best['score']):.5f}."
        )
    else:
        result = "No candidate has completed all finalist qualification gates."
    if improvement is not None:
        result += f" Its measured improvement over the persisted baseline is {improvement:.2f}%."
    counts = summary.get("counts", {})
    count_rows = (
        "\n".join(f"| {status} | {count} |" for status, count in sorted(counts.items()))
        or "| none | 0 |"
    )
    image = discovery["image"]
    model = discovery["model"]
    benchy = discovery["llama_benchy"]
    template = discovery.get("chat_template_policy", {})
    failure_rows = (
        "\n".join(
            f"| {trial['id']} | {trial['status']} | "
            f"{_cell(trial.get('error_class'))} | {_cell(trial.get('error_message'))} |"
            for trial in trials
            if trial["status"]
            not in {
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            }
        )
        or "| — | — | — | — |"
    )
    qualification_exclusion_rows = (
        "\n".join(
            f"| {trial['id']} | {_cell(trial.get('status'))} | "
            f"{_cell('; '.join(_qualification_exclusions(trial)))} |"
            for trial in trials
            if _qualification_exclusions(trial)
        )
        or "| — | — | — |"
    )
    profile_rows = "\n".join(
        f"| {name} | {_profile_winner(value)} | "
        f"{_percentage(value.get('winner_vs_baseline_percent'))} | "
        f"{value['direction']} | {value['unit']} |"
        for name, value in profiles.items()
    )
    pareto_rows = "\n".join(
        f"| {name.replace('_', ' ')} | {', '.join(str(item) for item in trial_ids) or '—'} |"
        for name, trial_ids in pareto.items()
    )
    best_confidence = (
        best.get("resource", {}).get("score_confidence", {}) if isinstance(best, dict) else {}
    )
    confidence_text = (
        f"{float(best_confidence['low']):.5f}–{float(best_confidence['high']):.5f} "
        f"from {int(best_confidence['repetitions'])} run-level observations "
        f"({best_confidence.get('uncertainty_kind', 'legacy interval')}; "
        f"coverage claim: {'yes' if best_confidence.get('coverage_claim') is True else 'no'})"
        if isinstance(best_confidence, dict)
        and all(
            isinstance(best_confidence.get(key), (int, float))
            for key in ("low", "high", "repetitions")
        )
        else "unavailable"
    )
    budget = summary.get("budget", {})
    stop_reason = summary.get("study", {}).get("stop_reason") or "study still active"
    best_cost = (
        float(
            best.get("resource", {}).get(
                "normalized_cost_actual",
                normalized_fidelity_cost(config, Fidelity(int(best["fidelity"]))),
            )
        )
        if isinstance(best, dict)
        else None
    )
    phase_rows = (
        "\n".join(
            "| {id} | {status} | {trials} | {reason} |".format(
                id=_cell(phase.get("id")),
                status=_cell(phase.get("status")),
                trials=summary.get("phase_trial_counts", {}).get(phase.get("id"), 0),
                reason=_cell(phase.get("stop_reason")),
            )
            for phase in summary.get("phases", [])
        )
        or "| — | — | 0 | — |"
    )
    reuse_rows = (
        "\n".join(
            f"| {kind.replace('_', ' ')} | {count} |"
            for kind, count in sorted(summary.get("reuse", {}).items())
        )
        or "| none yet | 0 |"
    )
    avoided_cost = sum(
        float(trial.get("resource", {}).get("normalized_cost_avoided", 0.0))
        for trial in trials
        if isinstance(trial.get("resource"), dict)
    )
    mtp = best.get("resource", {}).get("mtp_evidence", {}) if isinstance(best, dict) else {}
    mtp_text = _mtp_summary(mtp)
    cache = summary.get("cached_workloads", {})
    metric_availability = summary.get("metric_availability", {})
    sentinels = summary.get("sentinels", {})
    randomization = summary.get("randomization", {})
    tokenizer_resume = summary.get("tokenizer_resume") or {}
    tokenizer_evidence = (
        tokenizer_resume.get("evidence", {}) if isinstance(tokenizer_resume, dict) else {}
    )
    stress = summary.get("stress") or {}
    metric_ttfr = metric_availability.get("ttfr", 0)
    metric_prompt = metric_availability.get("estimated_prompt_processing", 0)
    metric_e2e = metric_availability.get("e2e_ttft", 0)
    metric_total = metric_availability.get("total_request_latency", 0)
    next_schedule = _cell(randomization.get("next_scheduled_execution")) or "unavailable"
    tokenizer_library = (
        _cell(tokenizer_evidence.get("library_version_compatibility")) or "unavailable"
    )
    tokenizer_self_test = _cell(tokenizer_evidence.get("self_test_verified")) or "unavailable"
    return f"""# llama-autotune study report

Generated: {utc_now()}

## Executive summary

{result}

This report contains only persisted executions. It does not infer or fabricate
performance for candidates that were not run.

## Immutable comparison contract

- Every valid candidate used `--ctx-size {config.immutable.ctx_size}`.
- Every valid candidate used `--parallel {config.immutable.parallel}`.
- Every llama-benchy invocation used `--concurrency {config.immutable.benchmark_concurrency}`.
- Actual prompt length varied by workload while server capacity remained fixed.
- Near-full context was a separate qualification gate.
- Lower-context or concurrent-request results were not eligible to win.

## Environment

| Item | Persisted value |
|---|---|
| Model | `{config.model.host_path.name}` |
| Model SHA-256 | `{model.get("fingerprint", {}).get("sha256", "unavailable")}` |
| Image | `{config.llama_cpp.image}` |
| Image ID | `{image.get("image_id", "unavailable")}` |
| llama.cpp binary SHA-256 | `{image.get("binary_sha256", "unavailable")}` |
| llama.cpp version | `{_cell(_llama_version_display(image.get("version")))}` |
| llama-benchy version | `{_cell(benchy.get("version"))}` |
| Chat-template mode | `{template.get("effective_mode", "unresolved")}` |
| Environment fingerprint | `{discovery.get("environment_fingerprint", "unavailable")}` |

## Trial accounting

| Status | Count |
|---|---:|
{count_rows}

### Progressive campaign phases

| Phase | Status | Trials | Stop/pause reason |
|---|---|---:|---|
{phase_rows}

Quick, standard, and deep are phases of this single campaign. Compatible
observations and the optimizer checkpoint carry forward automatically.

### Reused evidence

| Reuse type | Count |
|---|---:|
{reuse_rows}

Normalized benchmark cost avoided by workload-level reuse:
{_number(avoided_cost)} F0 units.

| Sample-level efficiency measure | Persisted value |
|---|---:|
| Completed benchmark executions | {summary.get("completed_benchmark_executions", 0)} |
| Executions reused during promotion | {summary.get("reused_executions", 0)} |
| New executions incrementally added | {summary.get("new_executions_added_during_promotion", 0)} |
| Duplicate executions avoided | {summary.get("duplicate_executions_avoided", 0)} |
| Long-context sentinel executions | {summary.get("long_context_sentinel_executions", 0)} |
| Candidates pruned before long context | \
{summary.get("candidates_pruned_before_long_context", 0)} |

Any time saving derived from these counters is explicitly an estimate based on
observed execution durations, not a real-hardware claim for work that was never run.

## Budgets and resource cost

| Measure | Persisted value |
|---|---:|
| Stop reason | {_cell(stop_reason)} |
| Active runtime | {_duration(budget.get("active_runtime_seconds"))} |
| Wall-clock budget | {_number(budget.get("wall_time_budget_hours"))} hours |
| Normalized cost consumed | {_number(budget.get("normalized_cost_consumed"))} F0 units |
| Normalized cost budget | {_number(budget.get("normalized_cost_budget"))} F0 units |
| Qualified winner cost | {_number(best_cost)} F0 units |
| Budget interpretation | Maximum; early stopping may finish sooner |

Normalized cost uses configured prompt/output token volume and repetitions; one
F0 execution is exactly 1.0. It never lowers server context capacity.

## Optimizer and statistical policy

The configured method is `{config.optimizer.method}`. Promotion uses persisted
run-level values, estimator-consistent descriptive bootstrap dispersion, a
{config.optimizer.practical_improvement_percent:.2f}% practical-effect threshold,
and at least {config.optimizer.minimum_repetitions_for_prune} balanced observations before
ordinary inferiority pruning. During exploratory phases, complete randomized repetition
blocks may stop early when the candidate is confidence-dominated; an intentionally strict
one-round guard is reserved for candidates that are at most half the incumbent on both
throughput objectives across every scored workload with no latency advantage. Baselines,
controls, anchors, confirmation, and stress evidence are exempt. The qualified winner's
score uncertainty range is {confidence_text}. Unless its persisted
`coverage_claim` is true, this range describes sensitivity across the observed
benchmark repetitions and is not an inferential 95% population confidence interval.

## Workload policy

| Workload | Prompt tokens | Generation tokens | Weight | Gate |
|---|---:|---:|---:|---|
{_workload_rows(config)}

### Cached-prefix evidence

llama-benchy 0.4.0 cache testing is a paired context-prefill/follow-up
protocol. Protocol completion is inferred reuse, not a direct cache-hit-token
measurement. The configured evidence policy is
`{config.cached_workloads.evidence_policy}`.

| Evidence classification | Executions |
|---|---:|
| Protocol completed (inferred) | {cache.get("protocol_completed", 0)} |
| Direct telemetry available (measured) | {cache.get("direct_telemetry_available", 0)} |
| Reuse inferred from protocol | {cache.get("reuse_inferred", 0)} |
| Reuse directly confirmed | {cache.get("reuse_confirmed", 0)} |

Exact cache-hit tokens remain **unavailable** when the benchmark and server do
not publish them.

### Latency metric semantics

The configured latency objective is `{config.objectives.latency.metric}`.

| Metric | Semantic classification | Persisted samples |
|---|---|---:|
| TTFR | measured when reported | {metric_ttfr} |
| Estimated prompt-processing time | calculated when reported | {metric_prompt} |
| End-to-end TTFT | measured/calculated by source | {metric_e2e} |
| Total request latency | unavailable unless measured | {metric_total} |

TTFR is not labeled TTFT, and E2E-TTFT is not relabeled as total request
latency.

### Sentinel validation

| Sentinel event | Count |
|---|---:|
| Scheduled by cadence | {sentinels.get("scheduled_by_cadence", 0)} |
| Scheduled after new-incumbent scoring | {sentinels.get("scheduled_by_new_incumbent", 0)} |
| Scheduled by measured memory boundary | {sentinels.get("scheduled_by_memory_boundary", 0)} |
| Completed | {sentinels.get("completed", 0)} |
| Reused | {sentinels.get("reused", 0)} |
| Failed | {sentinels.get("failed", 0)} |
| Skipped by sequential racing | {sentinels.get("skipped", 0)} |

### Randomization and resume

| Schedule field | Persisted value |
|---|---|
| Current randomization block | {_cell(randomization.get("current_block")) or "—"} |
| Completed positions | {randomization.get("completed_schedule_positions", 0)} |
| Pending positions | {randomization.get("pending_positions", 0)} |
| Next scheduled execution | `{next_schedule}` |

### Tokenizer resume verification

| Evidence | Persisted value |
|---|---|
| Manifest fingerprint | `{_cell(tokenizer_resume.get("manifest_fingerprint")) or "unavailable"}` |
| Resolved revision | `{_cell(tokenizer_evidence.get("resolved_revision")) or "unavailable"}` |
| Compatibility | `{_cell(tokenizer_resume.get("compatibility")) or "unavailable"}` |
| Library versions | `{tokenizer_library}` |
| Deterministic self-test | `{tokenizer_self_test}` |

### Independent near-full stress gate

| Stress evidence | Persisted value |
|---|---:|
| Near-full attempted | {stress.get("near_full_attempted", 0)} |
| Near-full successful | {stress.get("near_full_successful", 0)} |
| Required near-full cycles | {_cell(stress.get("required_near_full_cycles")) or "unavailable"} |
| Independent gate passed | `{stress.get("independent_gate_passed") if stress else "unavailable"}` |

## Workload-specific rankings

These are descriptive rankings over persisted evidence. A production export
still requires `qualified = true`.

| Profile | Best measured trial | Versus baseline | Direction | Unit |
|---|---:|---:|---|---|
{profile_rows}

## MTP evidence

{mtp_text}

## Pareto frontiers

| Trade-off | Non-dominated trial IDs |
|---|---|
{pareto_rows}

## Qualification exclusions

A high score is not sufficient for finalization. These persisted gates explain
why an otherwise competitive trial was excluded from qualification.

| Trial | Status | Qualification blocker |
|---:|---|---|
{qualification_exclusion_rows}

## Failures and rejected evidence

| Trial | Status | Class | Evidence |
|---:|---|---|---|
{failure_rows}

## Artifacts

- `summary.json`: machine-readable result.
- `trials.csv`, `workload-metrics.csv`, and `trials.jsonl`: flat analysis tables.
- `workload-executions.csv` and `workload-executions.jsonl`: individual compatible samples.
- `workload-confidence.csv` and `workload-confidence.jsonl`: per-workload uncertainty
  semantics, range, and evidence depth (legacy filenames retained for compatibility).
- `events.jsonl`: ordered study state transitions.
- `optimization-history.svg`: raw scores plus incumbent history.
- `prefill-vs-context.svg` and `generation-vs-ttfr.svg`: raw unsmoothed points.
- `../study.sqlite3`: authoritative study database.
- `../trials/`: exact commands, logs, benchmark JSON, progress, and telemetry.

## Qualification boundary

A production profile is exported only from a trial marked qualified after
near-full-context, correctness, MTP-policy, cleanup, and stability gates.
Experimental tensor-parallel profiles remain labeled experimental.

## Limitations

Energy-efficiency rankings are omitted when power telemetry is unavailable.
No result is portable across a changed model hash, image/binary, driver,
hardware topology, tokenizer, dataset, objective, or chat template; resume
validation blocks such mixing.

Parameter-interaction candidates are measured and labeled, but this report does
not claim causal interaction effects unless the persisted study contains enough
matched observations.
"""


def _qualification_exclusions(trial: dict[str, Any]) -> list[str]:
    resource = trial.get("resource")
    if not isinstance(resource, dict):
        return []
    values = resource.get("disqualifications")
    result = [str(item) for item in values] if isinstance(values, list) else []
    sentinel = resource.get("long_context_sentinel")
    if isinstance(sentinel, dict):
        if sentinel.get("post_score_passed") is False:
            message = "long-context sentinel failed; candidate excluded from finalization"
            if message not in result:
                result.append(message)
    return result


def _workload_confidence_rows(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for trial in trials:
        resource = trial.get("resource")
        if not isinstance(resource, dict):
            continue
        confidence = resource.get("workload_score_confidence")
        if not isinstance(confidence, dict):
            continue
        for workload, value in sorted(confidence.items()):
            if not isinstance(value, dict):
                continue
            rows.append(
                {
                    "trial_id": trial.get("id"),
                    "workload": workload,
                    "median": value.get("median"),
                    "estimate": value.get("estimate"),
                    "uncertainty_low": value.get("low"),
                    "uncertainty_high": value.get("high"),
                    "repetitions": value.get("repetitions"),
                    "uncertainty_kind": value.get("uncertainty_kind"),
                    "coverage_claim": value.get("coverage_claim"),
                    "protocol": value.get("protocol"),
                }
            )
    return rows


def _workload_rows(config: StudyConfig) -> str:
    return "\n".join(
        f"| {item.name} | {'dynamic' if item.prompt_tokens == 0 else item.prompt_tokens} | "
        f"{item.generation_tokens} | {item.weight:.3f} | "
        f"{'yes' if item.qualification_gate else 'no'} |"
        for item in config.workloads
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, sort_keys=True)
                        if isinstance(value, (dict, list))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows),
    )


def _profile_winner(profile: dict[str, Any]) -> str:
    winner = profile.get("winner")
    if not isinstance(winner, dict):
        return "—"
    suffix = " (qualified)" if winner.get("qualified") else ""
    return f"{winner['trial_id']} @ {float(winner['value']):.5g}{suffix}"


def _percentage(value: Any) -> str:
    return f"{float(value):+.2f}%" if isinstance(value, (int, float)) else "—"


def _number(value: Any) -> str:
    return f"{float(value):.3f}" if isinstance(value, (int, float)) else "—"


def _duration(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    seconds = max(0.0, float(value))
    return f"{seconds / 3600:.3f} hours ({seconds:.1f} seconds)"


def _mtp_summary(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return "No qualified winner exists, so no winner-specific MTP evidence is available."
    proposed = value.get("proposed_tokens")
    accepted = value.get("accepted_tokens")
    rejected = value.get("rejected_tokens")
    ratio = value.get("acceptance_ratio")
    ratio_percent = float(ratio) * 100 if isinstance(ratio, (int, float)) else None
    return (
        f"Persisted counters recorded {_number(proposed)} proposed, "
        f"{_number(accepted)} accepted, and {_number(rejected)} rejected draft tokens. "
        f"Acceptance was {_percentage(ratio_percent)}. "
        f"Qualification evidence verified: `{value.get('verified') is True}`."
    )


def _llama_version_display(value: Any) -> str:
    """Keep build identity while dropping volatile ROCm startup diagnostics."""

    raw = " ".join(str(value or "").split())
    if not raw:
        return ""
    version = re.search(
        r"\bversion\s*:\s*([^\s]+(?:\s+\([^)]*\))?)",
        raw,
        flags=re.IGNORECASE,
    )
    toolchain = re.search(
        r"\bbuilt\s+with\s+.+?\s+for\s+[^\s]+(?:\s+[^\s]+)?",
        raw,
        flags=re.IGNORECASE,
    )
    parts: list[str] = []
    if version:
        parts.append(f"version: {version.group(1)}")
    if toolchain:
        parts.append(toolchain.group(0))
    return "; ".join(parts) if parts else raw


def _cell(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")[:500]
