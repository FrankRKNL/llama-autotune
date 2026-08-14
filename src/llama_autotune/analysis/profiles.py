from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Any

from ..config.schema import StudyConfig
from ..types import TrialStatus
from .pareto import pareto_front

_MEASURED = {
    TrialStatus.COMPLETED.value,
    TrialStatus.PROMOTED.value,
    TrialStatus.PRUNED.value,
}


def profile_rankings(
    config: StudyConfig,
    trials: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_trial: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for metric in metrics:
        by_trial[int(metric["trial_id"])].append(metric)
    workload_by_name = {workload.name: workload for workload in config.workloads}
    definitions: tuple[tuple[str, str, str], ...] = (
        ("balanced-default", "maximize", "balanced score"),
        ("interactive-chat", "minimize", "milliseconds TTFT"),
        ("max-generation", "maximize", "generated tokens/s"),
        ("max-prefill", "maximize", "prompt tokens/s"),
        ("ordinary-mixed-chat", "maximize", "mixed utility"),
        ("code-json", "maximize", "code/JSON utility"),
        ("long-context", "maximize", "long-context utility"),
        ("long-context-generation", "maximize", "generated tokens/s at 64K+"),
        ("near-full-context", "maximize", "near-full utility"),
        ("memory-safe", "maximize", "minimum free VRAM MiB"),
        ("stability-margin", "maximize", "qualification and resource margin"),
        ("mtp-effectiveness", "maximize", "accepted/proposed draft tokens"),
        ("energy-efficient", "maximize", "generated tokens/s per peak watt"),
    )
    rankings: dict[str, dict[str, Any]] = {}
    for name, direction, unit in definitions:
        rows: list[dict[str, Any]] = []
        for trial in trials:
            if trial["status"] not in _MEASURED:
                continue
            score_reference = dict(trial.get("resource", {})).get("score_reference")
            value = _profile_value(
                name,
                trial,
                by_trial.get(int(trial["id"]), []),
                workload_by_name,
            )
            if value is None or not math.isfinite(value):
                continue
            rows.append(
                {
                    "trial_id": int(trial["id"]),
                    "value": value,
                    "status": trial["status"],
                    "fidelity": int(trial["fidelity"]),
                    "qualified": bool(trial.get("qualified")),
                    "proposal_reason": trial.get("proposal_reason"),
                    "candidate_is_canonical_baseline": (
                        isinstance(score_reference, dict)
                        and bool(score_reference.get("candidate_is_canonical_baseline"))
                    ),
                }
            )
        rows.sort(key=lambda row: float(row["value"]), reverse=direction == "maximize")
        baseline = max(
            (row for row in rows if row["candidate_is_canonical_baseline"]),
            key=lambda row: (int(row["fidelity"]), int(row["trial_id"])),
            default=None,
        )
        winner = rows[0] if rows else None
        qualified_winner = next((row for row in rows if row["qualified"]), None)
        rankings[name] = {
            "direction": direction,
            "unit": unit,
            "winner": winner,
            "qualified_winner": qualified_winner,
            "baseline": baseline,
            "winner_vs_baseline_percent": _improvement_percent(
                winner,
                baseline,
                direction,
            ),
            "qualified_winner_vs_baseline_percent": _improvement_percent(
                qualified_winner,
                baseline,
                direction,
            ),
            "ranking": rows,
            "available": bool(rows),
        }
    return rankings


def pareto_rankings(
    trials: list[dict[str, Any]],
    metrics: list[dict[str, Any]],
) -> dict[str, list[int]]:
    by_trial: dict[int, list[dict[str, Any]]] = defaultdict(list)
    trial_by_id = {int(trial["id"]): trial for trial in trials}
    for metric in metrics:
        by_trial[int(metric["trial_id"])].append(metric)
    points: list[dict[str, float | int]] = []
    for trial_id, rows in by_trial.items():
        trial = trial_by_id.get(trial_id)
        if not trial or trial["status"] not in _MEASURED:
            continue
        generation = _mean(rows, "generation_tps")
        prompt = _mean(rows, "prompt_tps")
        ttfr = _mean(rows, "ttfr_ms")
        headroom = _memory_headroom(trial)
        point: dict[str, float | int] = {"trial_id": trial_id}
        if generation is not None:
            point["generation_tps"] = generation
        if prompt is not None:
            point["prompt_tps"] = prompt
        if ttfr is not None:
            point["ttfr_ms"] = ttfr
        if headroom is not None:
            point["headroom_mib"] = headroom
        points.append(point)

    def front(
        required: tuple[str, ...],
        objectives: tuple[Any, ...],
        directions: tuple[bool, ...],
    ) -> list[int]:
        eligible = [point for point in points if all(key in point for key in required)]
        return [
            int(point["trial_id"])
            for point in pareto_front(eligible, objectives, maximize=directions)
        ]

    return {
        "generation_vs_ttfr": front(
            ("generation_tps", "ttfr_ms"),
            (
                lambda point: float(point["generation_tps"]),
                lambda point: float(point["ttfr_ms"]),
            ),
            (True, False),
        ),
        "prefill_vs_generation": front(
            ("prompt_tps", "generation_tps"),
            (
                lambda point: float(point["prompt_tps"]),
                lambda point: float(point["generation_tps"]),
            ),
            (True, True),
        ),
        "performance_vs_headroom": front(
            ("generation_tps", "headroom_mib"),
            (
                lambda point: float(point["generation_tps"]),
                lambda point: float(point["headroom_mib"]),
            ),
            (True, True),
        ),
    }


def _profile_value(
    profile: str,
    trial: dict[str, Any],
    metrics: list[dict[str, Any]],
    workloads: dict[str, Any],
) -> float | None:
    if profile == "balanced-default":
        value = trial.get("score")
        return float(value) if isinstance(value, (int, float)) else None
    if profile == "interactive-chat":
        return _mean(
            [metric for metric in metrics if metric.get("prompt_tokens_requested", 0) <= 4096],
            "ttfr_ms",
        )
    if profile == "max-generation":
        return _mean(metrics, "generation_tps")
    if profile == "long-context-generation":
        return _mean(
            [metric for metric in metrics if metric.get("prompt_tokens_requested", 0) >= 65536],
            "generation_tps",
        )
    if profile == "max-prefill":
        return _mean(metrics, "prompt_tps")
    if profile == "ordinary-mixed-chat":
        rows = [metric for metric in metrics if metric.get("prompt_tokens_requested", 0) <= 32768]
        return _utility(rows)
    if profile == "code-json":
        rows = [
            metric
            for metric in metrics
            if getattr(workloads.get(str(metric.get("workload"))), "content_profile", None)
            == "code-json"
        ]
        return _utility(rows)
    if profile == "long-context":
        rows = [metric for metric in metrics if metric.get("prompt_tokens_requested", 0) >= 65536]
        return _utility(rows)
    if profile == "near-full-context":
        rows = [
            metric
            for metric in metrics
            if getattr(workloads.get(str(metric.get("workload"))), "qualification_gate", False)
        ]
        return _utility(rows)
    if profile == "memory-safe":
        return _memory_headroom(trial)
    if profile == "stability-margin":
        resource = trial.get("resource", {})
        if not isinstance(resource, dict):
            return None
        headroom = _memory_headroom(trial) or 0.0
        restart = resource.get("restart_validation", {})
        restart_bonus = (
            1_000_000.0 if isinstance(restart, dict) and restart.get("passed") is True else 0.0
        )
        qualification_bonus = 2_000_000.0 if trial.get("qualified") else 0.0
        return qualification_bonus + restart_bonus + headroom
    if profile == "mtp-effectiveness":
        proposed = sum(
            int(metric["mtp_proposed"])
            for metric in metrics
            if isinstance(metric.get("mtp_proposed"), (int, float))
        )
        accepted = sum(
            int(metric["mtp_accepted"])
            for metric in metrics
            if isinstance(metric.get("mtp_accepted"), (int, float))
        )
        return accepted / proposed if proposed > 0 else None
    if profile == "energy-efficient":
        generation = _mean(metrics, "generation_tps")
        powers = _peak_powers(trial)
        if generation is None or not powers or max(powers) <= 0:
            return None
        return generation / max(powers)
    return None


def _improvement_percent(
    candidate: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
    direction: str,
) -> float | None:
    if candidate is None or baseline is None:
        return None
    candidate_value = float(candidate["value"])
    baseline_value = float(baseline["value"])
    if candidate_value <= 0 or baseline_value <= 0:
        return None
    if direction == "minimize":
        return (baseline_value / candidate_value - 1) * 100
    return (candidate_value / baseline_value - 1) * 100


def _utility(rows: list[dict[str, Any]]) -> float | None:
    generation = _mean(rows, "generation_tps")
    prompt = _mean(rows, "prompt_tps")
    ttfr = _mean(rows, "ttfr_ms")
    values = [
        value
        for value in (
            generation,
            math.sqrt(prompt) if prompt is not None and prompt > 0 else None,
            1000 / ttfr if ttfr is not None and ttfr > 0 else None,
        )
        if value is not None and value > 0
    ]
    if not values:
        return None
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), (int, float)) and float(row[key]) > 0
    ]
    return statistics.fmean(values) if values else None


def _memory_headroom(trial: dict[str, Any]) -> float | None:
    resource = trial.get("resource", {})
    telemetry = resource.get("telemetry", {}) if isinstance(resource, dict) else {}
    gpu = telemetry.get("gpu", {}) if isinstance(telemetry, dict) else {}
    values = [
        float(item["minimum_free_vram_mib"])
        for item in gpu.values()
        if isinstance(item, dict) and isinstance(item.get("minimum_free_vram_mib"), (int, float))
    ]
    return min(values) if values else None


def _peak_powers(trial: dict[str, Any]) -> list[float]:
    resource = trial.get("resource", {})
    telemetry = resource.get("telemetry", {}) if isinstance(resource, dict) else {}
    gpu = telemetry.get("gpu", {}) if isinstance(telemetry, dict) else {}
    return [
        float(item["peak_power_w"])
        for item in gpu.values()
        if isinstance(item, dict) and isinstance(item.get("peak_power_w"), (int, float))
    ]
