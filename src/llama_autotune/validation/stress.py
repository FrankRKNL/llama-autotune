from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

from ..config.schema import StressSettings
from ..telemetry.sampler import assess_gpu_thermal_policy


@dataclass(frozen=True)
class ResourceSlope:
    initial: float | None
    final: float | None
    maximum: float | None
    slope_per_hour: float | None
    sample_count: int


def linear_resource_slope(
    samples: list[tuple[float, float]],
) -> ResourceSlope:
    clean = [
        (float(timestamp), float(value))
        for timestamp, value in samples
        if math.isfinite(float(timestamp)) and math.isfinite(float(value))
    ]
    if not clean:
        return ResourceSlope(None, None, None, None, 0)
    clean.sort()
    xs = [(timestamp - clean[0][0]) / 3600 for timestamp, _value in clean]
    ys = [value for _timestamp, value in clean]
    slope = None
    if len(clean) >= 2 and len(set(xs)) > 1:
        x_mean = statistics.fmean(xs)
        y_mean = statistics.fmean(ys)
        denominator = sum((value - x_mean) ** 2 for value in xs)
        if denominator > 0:
            slope = (
                sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)) / denominator
            )
    return ResourceSlope(
        initial=ys[0],
        final=ys[-1],
        maximum=max(ys),
        slope_per_hour=slope,
        sample_count=len(ys),
    )


def assess_stress_samples(
    samples: list[dict[str, Any]],
    settings: StressSettings,
    *,
    completed_cycles: int,
    restart_cycles: int,
    duration_minutes: float,
    request_failures: int,
    unexpected_server_restarts: int,
    memory_reclaimed_after_restart: bool,
    near_full_attempted: int = 0,
    near_full_request_succeeded: int = 0,
    near_full_correctness_passed: int = 0,
    near_full_qualification_passed: int = 0,
    near_full_completed_successfully: int = 0,
    error_markers: list[str] | None = None,
) -> dict[str, Any]:
    stable = [sample for sample in samples if sample.get("stable_checkpoint")]
    ram_series = [
        (float(sample["elapsed_seconds"]), float(sample["ram_mib"]))
        for sample in stable
        if isinstance(sample.get("ram_mib"), (int, float))
    ]
    cards = sorted(
        {
            str(card)
            for sample in stable
            for card in (
                sample.get("vram_by_gpu", {}).keys()
                if isinstance(sample.get("vram_by_gpu"), dict)
                else ()
            )
        }
    )
    vram_slopes = {
        card: linear_resource_slope(
            [
                (
                    float(sample["elapsed_seconds"]),
                    float(sample["vram_by_gpu"][card]),
                )
                for sample in stable
                if isinstance(sample.get("vram_by_gpu"), dict)
                and isinstance(sample["vram_by_gpu"].get(card), (int, float))
            ]
        )
        for card in cards
    }
    ram_slope = linear_resource_slope(ram_series)
    temperatures = [
        float(value)
        for sample in samples
        if isinstance(sample.get("temperature_by_gpu"), dict)
        for value in sample["temperature_by_gpu"].values()
        if isinstance(value, (int, float))
    ]
    thermal_cards = {
        str(card)
        for sample in samples
        for field in (
            "temperature_by_gpu",
            "temperature_edge_by_gpu",
            "temperature_junction_by_gpu",
            "temperature_memory_by_gpu",
        )
        for card in (sample.get(field, {}).keys() if isinstance(sample.get(field), dict) else ())
    }
    thermal_states: dict[str, dict[str, float]] = {card: {} for card in thermal_cards}
    for sample in samples:
        for sensor in ("edge", "junction", "memory"):
            values = sample.get(f"temperature_{sensor}_by_gpu")
            if not isinstance(values, dict):
                continue
            for card, value in values.items():
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    continue
                key = f"temperature_{sensor}_c"
                state = thermal_states.setdefault(str(card), {})
                state[key] = max(float(value), state.get(key, -math.inf))
    thermal_assessment = assess_gpu_thermal_policy(
        thermal_states,
        settings.maximum_thermal_thresholds(),
    )
    clock_ratios = [
        float(value)
        for sample in samples
        if isinstance(sample.get("clock_stability_ratio"), (int, float))
        for value in [sample["clock_stability_ratio"]]
    ]
    failures: list[str] = []
    if completed_cycles < settings.minimum_completed_cycles:
        failures.append("minimum completed cycle count not reached")
    if restart_cycles < settings.restart_cycles:
        failures.append("minimum clean restart count not reached")
    if duration_minutes < settings.minimum_duration_minutes:
        failures.append("minimum stress duration not reached")
    if request_failures > settings.maximum_request_failures:
        failures.append("request failure threshold exceeded")
    if near_full_completed_successfully < settings.near_full_cycles:
        failures.append("mandatory successful near-full stress cycle count not reached")
    if unexpected_server_restarts > settings.maximum_server_restarts:
        failures.append("unexpected server restart threshold exceeded")
    if (
        ram_slope.slope_per_hour is not None
        and ram_slope.slope_per_hour > settings.maximum_ram_growth_mib_per_hour
    ):
        failures.append("host RAM steady-state growth threshold exceeded")
    if any(
        slope.slope_per_hour is not None
        and slope.slope_per_hour > settings.maximum_vram_growth_mib_per_hour
        for slope in vram_slopes.values()
    ):
        failures.append("GPU VRAM steady-state growth threshold exceeded")
    failures.extend(thermal_assessment.violations)
    if clock_ratios and min(clock_ratios) < settings.minimum_clock_stability_ratio:
        failures.append("GPU clock stability threshold violated")
    if not memory_reclaimed_after_restart:
        failures.append("memory was not reclaimed after clean restart")
    if error_markers:
        failures.append("driver or server error markers were detected")
    return {
        "passed": not failures,
        "failures": failures,
        "duration_minutes": duration_minutes,
        "completed_cycles": completed_cycles,
        "restart_cycles": restart_cycles,
        "request_failures": request_failures,
        "near_full_attempted": near_full_attempted,
        "near_full_request_succeeded": near_full_request_succeeded,
        "near_full_correctness_passed": near_full_correctness_passed,
        "near_full_qualification_passed": near_full_qualification_passed,
        "near_full_completed_successfully": near_full_completed_successfully,
        "required_near_full_cycles": settings.near_full_cycles,
        "near_full_independent_gate_passed": (
            near_full_completed_successfully >= settings.near_full_cycles
        ),
        "unexpected_server_restarts": unexpected_server_restarts,
        "memory_reclaimed_after_restart": memory_reclaimed_after_restart,
        "ram": ram_slope.__dict__,
        "vram_by_gpu": {card: slope.__dict__ for card, slope in vram_slopes.items()},
        "maximum_temperature_c": max(temperatures) if temperatures else None,
        "thermal_policy_assessment": thermal_assessment.to_dict(),
        "minimum_clock_stability_ratio": min(clock_ratios) if clock_ratios else None,
        "stable_sample_count": len(stable),
        "error_markers": error_markers or [],
    }
