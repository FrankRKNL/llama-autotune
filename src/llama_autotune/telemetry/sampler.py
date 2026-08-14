from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..util import append_jsonl, run_command, utc_now


@dataclass(frozen=True)
class ThermalThresholds:
    """Independent limits for physically distinct GPU thermal sensors."""

    edge_c: float
    junction_c: float
    memory_c: float


@dataclass(frozen=True)
class ThermalAssessment:
    passed: bool
    violations: tuple[str, ...]
    observed_by_gpu: dict[str, dict[str, float]]
    unavailable_by_gpu: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "observed_by_gpu": self.observed_by_gpu,
            "unavailable_by_gpu": {
                card: list(sensors) for card, sensors in self.unavailable_by_gpu.items()
            },
            "policy": "sensor-specific-v1",
        }


class TelemetrySampler:
    def __init__(
        self,
        path: Path,
        *,
        container_id: str | None = None,
        interval_seconds: float = 1.0,
    ) -> None:
        self.path = path
        self.container_id = container_id
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="telemetry-sampler", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(max(timeout, self.interval_seconds + 16))
            if self._thread.is_alive():
                raise RuntimeError("telemetry sampler did not stop cleanly")

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                append_jsonl(self.path, capture_telemetry(self.container_id))
            except Exception as exc:  # telemetry failure must not hide benchmark evidence
                append_jsonl(
                    self.path,
                    {"captured_at": utc_now(), "telemetry_error": f"{type(exc).__name__}: {exc}"},
                )
            delay = max(0.05, self.interval_seconds - (time.monotonic() - started))
            self._stop.wait(delay)

    def __enter__(self) -> TelemetrySampler:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def capture_telemetry(container_id: str | None = None) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_at": utc_now(),
        "load_average": list(os.getloadavg()),
        "memory": _meminfo(),
        "cpu": _cpu_snapshot(),
    }
    if shutil.which("rocm-smi"):
        result = run_command(
            [
                "rocm-smi",
                "--showmeminfo",
                "vram",
                "--showuse",
                "--showtemp",
                "--showpower",
                "--showclocks",
                "--showpids",
                "--json",
            ],
            timeout=15,
        )
        snapshot["rocm"] = _json_or_raw(result.stdout, result.stderr, result.returncode)
    if shutil.which("nvidia-smi"):
        query = (
            "timestamp,index,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm"
        )
        result = run_command(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            timeout=15,
        )
        snapshot["nvidia"] = {
            "returncode": result.returncode,
            "rows": [
                [field.strip() for field in line.split(",")]
                for line in result.stdout.splitlines()
                if line.strip()
            ],
            "stderr": result.stderr,
        }
        processes = run_command(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=15,
        )
        snapshot["nvidia_processes"] = {
            "returncode": processes.returncode,
            "rows": [
                [field.strip() for field in line.split(",")]
                for line in processes.stdout.splitlines()
                if line.strip()
            ],
            "stderr": processes.stderr,
        }
    if container_id and shutil.which("docker"):
        result = run_command(
            [
                "docker",
                "stats",
                "--no-stream",
                "--format",
                "{{json .}}",
                container_id,
            ],
            timeout=15,
        )
        snapshot["container"] = _json_or_raw(
            result.stdout.strip(), result.stderr, result.returncode
        )
    return snapshot


def summarize_telemetry(path: Path) -> dict[str, Any]:
    samples, parse_error = _read_samples(path)
    if parse_error:
        return {"samples": len(samples), "parse_error": True}
    numeric: dict[str, list[float]] = {}
    for sample in samples:
        _collect_numeric(sample, "", numeric)
    peaks = {
        key: max(values)
        for key, values in numeric.items()
        if values and any(marker in key.lower() for marker in ("temp", "power", "memory", "vram"))
    }
    gpu_samples: dict[str, dict[str, list[float]]] = {}
    host_ram_used: list[float] = []
    for sample in samples:
        for card, state_values in gpu_state(sample).items():
            output = gpu_samples.setdefault(card, {})
            for key, value in state_values.items():
                output.setdefault(key, []).append(value)
        memory = sample.get("memory", {})
        if isinstance(memory, dict):
            total, available = memory.get("MemTotal"), memory.get("MemAvailable")
            if isinstance(total, int) and isinstance(available, int):
                host_ram_used.append((total - available) / (1024**3))
    gpu_summary: dict[str, dict[str, float]] = {}
    for card, series in gpu_samples.items():
        summary: dict[str, float] = {}
        for key, observations in series.items():
            if not observations:
                continue
            if key == "vram_free_mib":
                summary["minimum_free_vram_mib"] = min(observations)
            elif key == "vram_used_mib":
                summary["peak_vram_used_mib"] = max(observations)
            elif key == "temperature_c":
                summary["peak_temperature_c"] = max(observations)
            elif key.startswith("temperature_") and key.endswith("_c"):
                summary[f"peak_{key}"] = max(observations)
            elif key == "power_w":
                summary["peak_power_w"] = max(observations)
            elif key == "utilization_percent":
                summary["peak_utilization_percent"] = max(observations)
        gpu_summary[card] = summary
    return {
        "samples": len(samples),
        "started_at": samples[0].get("captured_at") if samples else None,
        "ended_at": samples[-1].get("captured_at") if samples else None,
        "peaks": peaks,
        "gpu": gpu_summary,
        "peak_host_ram_used_gib": max(host_ram_used) if host_ram_used else None,
    }


def summarize_execution_telemetry(
    path: Path,
    *,
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any]:
    """Return null-safe per-execution summaries without inventing samples."""
    samples, parse_error = _read_samples(path)
    before = before or {}
    after = after or {}
    observed = [before, *samples, after]
    states = [gpu_state(sample) for sample in observed]
    cards = sorted({card for state in states for card in state})

    def per_gpu(key: str, reducer: str, *, positions: list[int] | None = None) -> dict[str, float]:
        result: dict[str, float] = {}
        selected_states = (
            [states[index] for index in positions] if positions is not None else states
        )
        for card in cards:
            values = [
                float(state[card][key])
                for state in selected_states
                if card in state and isinstance(state[card].get(key), (int, float))
            ]
            if values:
                if reducer == "min":
                    result[card] = min(values)
                elif reducer == "max":
                    result[card] = max(values)
                elif reducer == "mean":
                    result[card] = sum(values) / len(values)
                else:
                    raise ValueError(f"unknown telemetry reducer {reducer!r}")
        return result

    ram_values = [
        value for sample in observed for value in [_ram_used_mib(sample)] if value is not None
    ]
    gpu_utilization = {
        card: {
            "mean_percent": value,
            "peak_percent": per_gpu("utilization_percent", "max").get(card),
        }
        for card, value in per_gpu("utilization_percent", "mean").items()
    }
    power = {
        card: {
            "mean_w": value,
            "peak_w": per_gpu("power_w", "max").get(card),
        }
        for card, value in per_gpu("power_w", "mean").items()
    }
    vram_total = per_gpu("vram_total_mib", "min")
    vram_peak = per_gpu("vram_used_mib", "max")
    headroom = {
        card: vram_total[card] - vram_peak[card] for card in set(vram_total) & set(vram_peak)
    }
    return {
        "raw_sample_count": len(samples),
        "parse_error": parse_error or None,
        "ram_before_mib": _ram_used_mib(before),
        "ram_after_mib": _ram_used_mib(after),
        "peak_ram_mib": max(ram_values) if ram_values else None,
        "vram_before_by_gpu": per_gpu("vram_used_mib", "max", positions=[0]),
        "vram_after_by_gpu": per_gpu("vram_used_mib", "max", positions=[len(states) - 1]),
        "peak_vram_by_gpu": vram_peak,
        "temperature_before_by_gpu": per_gpu("temperature_c", "max", positions=[0]),
        "temperature_after_by_gpu": per_gpu("temperature_c", "max", positions=[len(states) - 1]),
        "peak_temperature_by_gpu": per_gpu("temperature_c", "max"),
        "temperature_edge_before_by_gpu": per_gpu(
            "temperature_edge_c", "max", positions=[0]
        ),
        "temperature_edge_after_by_gpu": per_gpu(
            "temperature_edge_c", "max", positions=[len(states) - 1]
        ),
        "peak_temperature_edge_by_gpu": per_gpu("temperature_edge_c", "max"),
        "temperature_junction_before_by_gpu": per_gpu(
            "temperature_junction_c", "max", positions=[0]
        ),
        "temperature_junction_after_by_gpu": per_gpu(
            "temperature_junction_c", "max", positions=[len(states) - 1]
        ),
        "peak_temperature_junction_by_gpu": per_gpu("temperature_junction_c", "max"),
        "temperature_memory_before_by_gpu": per_gpu(
            "temperature_memory_c", "max", positions=[0]
        ),
        "temperature_memory_after_by_gpu": per_gpu(
            "temperature_memory_c", "max", positions=[len(states) - 1]
        ),
        "peak_temperature_memory_by_gpu": per_gpu("temperature_memory_c", "max"),
        "clock_before_by_gpu": per_gpu("clock_mhz", "max", positions=[0]),
        "clock_after_by_gpu": per_gpu("clock_mhz", "max", positions=[len(states) - 1]),
        "minimum_clock_by_gpu": per_gpu("clock_mhz", "min"),
        "average_clock_by_gpu": per_gpu("clock_mhz", "mean"),
        "gpu_utilization_summary": gpu_utilization,
        "cpu_utilization_summary": None,
        "power_summary": power,
        "minimum_vram_headroom_mib": min(headroom.values()) if headroom else None,
        "vram_headroom_by_gpu": headroom,
    }


def _temperature_sensor_name(lowered_key: str) -> str:
    if "edge" in lowered_key:
        return "edge"
    if "junction" in lowered_key or "hotspot" in lowered_key or "hot spot" in lowered_key:
        return "junction"
    if "memory" in lowered_key or "hbm" in lowered_key or "mem" in lowered_key:
        return "memory"
    cleaned = re.sub(r"[^a-z0-9]+", "_", lowered_key).strip("_")
    return cleaned or "unknown"


def gpu_state(snapshot: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Extract comparable per-card numbers from varying rocm-smi keys."""
    rocm = snapshot.get("rocm")
    result: dict[str, dict[str, float]] = {}
    if isinstance(rocm, dict):
        payload = rocm.get("value", rocm)
        if isinstance(payload, dict):
            for card, values in payload.items():
                if not isinstance(values, dict):
                    continue
                normalized: dict[str, float] = {}
                temperature_sensors: dict[str, float] = {}
                for key, value in values.items():
                    number = _number(value)
                    if number is None:
                        continue
                    lowered = key.lower()
                    if "temperature" in lowered or "temp" in lowered:
                        sensor = _temperature_sensor_name(lowered)
                        temperature_sensors[sensor] = number
                    elif "vram" in lowered and "total" in lowered and "used" not in lowered:
                        if "(b)" in lowered or "byte" in lowered:
                            number /= 1024 * 1024
                        normalized["vram_total_mib"] = number
                    elif "vram" in lowered and ("used" in lowered or "use" in lowered):
                        if "(b)" in lowered or "byte" in lowered:
                            number /= 1024 * 1024
                        normalized["vram_used_mib"] = number
                    elif "power" in lowered:
                        normalized["power_w"] = number
                    elif "gpu use" in lowered or "util" in lowered:
                        normalized["utilization_percent"] = number
                    elif "clock" in lowered and (
                        "sclk" in lowered or "gfx" in lowered or "current" in lowered
                    ):
                        normalized["clock_mhz"] = number
                if temperature_sensors:
                    for sensor, number in temperature_sensors.items():
                        normalized[f"temperature_{sensor}_c"] = number
                    # Backward-compatible generic temperature now has one clear
                    # meaning: the hottest observed sensor.  Safety decisions use
                    # the explicit sensor fields and their independent thresholds.
                    normalized["temperature_c"] = max(temperature_sensors.values())
                    normalized["temperature_max_c"] = normalized["temperature_c"]
                if "vram_total_mib" in normalized and "vram_used_mib" in normalized:
                    normalized["vram_free_mib"] = (
                        normalized["vram_total_mib"] - normalized["vram_used_mib"]
                    )
                result[str(card)] = normalized
    nvidia = snapshot.get("nvidia")
    if isinstance(nvidia, dict) and isinstance(nvidia.get("rows"), list):
        for row in nvidia["rows"]:
            if not isinstance(row, list) or len(row) < 8:
                continue
            values = [_number(item) for item in row]
            nvidia_state: dict[str, float] = {}
            for key, index in (
                ("vram_used_mib", 3),
                ("utilization_percent", 4),
                ("temperature_edge_c", 5),
                ("power_w", 6),
                ("clock_mhz", 7),
            ):
                number = values[index]
                if number is not None:
                    nvidia_state[key] = number
            if "temperature_edge_c" in nvidia_state:
                nvidia_state["temperature_c"] = nvidia_state["temperature_edge_c"]
                nvidia_state["temperature_max_c"] = nvidia_state["temperature_edge_c"]
            result[f"card{row[1]}"] = nvidia_state
    return result


def assess_gpu_thermal_policy(
    states: dict[str, dict[str, float]],
    thresholds: ThermalThresholds,
    *,
    require_all_sensors: bool = False,
) -> ThermalAssessment:
    """Evaluate edge, junction/hotspot, and memory temperatures independently.

    Missing sensors remain explicit.  They are not silently replaced by a
    different sensor or compared with that sensor's limit.  Environments that
    require complete observability can fail closed with ``require_all_sensors``;
    portable environments may retain the missing-sensor diagnostics instead.
    """
    limits = {
        "edge": float(thresholds.edge_c),
        "junction": float(thresholds.junction_c),
        "memory": float(thresholds.memory_c),
    }
    if any(not math.isfinite(value) or value <= 0 for value in limits.values()):
        raise ValueError("thermal thresholds must be finite and positive")
    violations: list[str] = []
    observed: dict[str, dict[str, float]] = {}
    unavailable: dict[str, tuple[str, ...]] = {}
    for card, state in sorted(states.items()):
        card_observed: dict[str, float] = {}
        card_missing: list[str] = []
        for sensor, limit in limits.items():
            value = state.get(f"temperature_{sensor}_c")
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                card_missing.append(sensor)
                if require_all_sensors:
                    violations.append(f"{card} {sensor} temperature unavailable")
                continue
            measured = float(value)
            card_observed[sensor] = measured
            if measured > limit:
                violations.append(
                    f"{card} {sensor} temperature {measured:.1f} C exceeds {limit:.1f} C"
                )
        observed[card] = card_observed
        if card_missing:
            unavailable[card] = tuple(card_missing)
    return ThermalAssessment(
        passed=not violations,
        violations=tuple(violations),
        observed_by_gpu=observed,
        unavailable_by_gpu=unavailable,
    )


def active_gpu_pids(snapshot: dict[str, Any]) -> dict[str, list[int]]:
    result: dict[str, set[int]] = {}
    rocm = snapshot.get("rocm")
    if isinstance(rocm, dict):
        payload = rocm.get("value", rocm)
        if isinstance(payload, dict):
            for card, values in payload.items():
                found: set[int] = set()
                _collect_pids(values, found)
                if found:
                    result[str(card)] = found
    nvidia = snapshot.get("nvidia_processes")
    if isinstance(nvidia, dict) and isinstance(nvidia.get("rows"), list):
        uuid_to_card: dict[str, str] = {}
        telemetry = snapshot.get("nvidia")
        if isinstance(telemetry, dict) and isinstance(telemetry.get("rows"), list):
            for row in telemetry["rows"]:
                if isinstance(row, list) and len(row) >= 3:
                    uuid_to_card[str(row[2])] = f"card{row[1]}"
        for row in nvidia["rows"]:
            if not isinstance(row, list) or len(row) < 2:
                continue
            try:
                pid = int(row[1])
            except ValueError:
                continue
            result.setdefault(uuid_to_card.get(str(row[0]), str(row[0])), set()).add(pid)
    return {card: sorted(pids) for card, pids in result.items()}


def _meminfo() -> dict[str, int]:
    result: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, raw = line.split(":", 1)
            fields = raw.split()
            result[key] = int(fields[0]) * (1024 if len(fields) > 1 else 1)
    except (OSError, ValueError):
        pass
    return result


def _read_samples(path: Path) -> tuple[list[dict[str, Any]], bool]:
    samples: list[dict[str, Any]] = []
    parse_error = False
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            if isinstance(value, dict):
                samples.append(value)
    except (OSError, json.JSONDecodeError):
        parse_error = True
    return samples, parse_error


def _ram_used_mib(snapshot: dict[str, Any]) -> float | None:
    memory = snapshot.get("memory")
    if not isinstance(memory, dict):
        return None
    total, available = memory.get("MemTotal"), memory.get("MemAvailable")
    if isinstance(total, int) and isinstance(available, int):
        return (total - available) / (1024 * 1024)
    return None


def _cpu_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {}
    with suppress(OSError, TypeError):
        result["proc_stat"] = (
            Path("/proc/stat").read_text().splitlines()[: (os.cpu_count() or 1) + 1]
        )
    frequencies: dict[str, int] = {}
    for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            frequencies[path.parent.parent.name] = int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    result["frequency_khz"] = frequencies
    return result


def _json_or_raw(stdout: str, stderr: str, returncode: int) -> dict[str, Any]:
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError:
        value = stdout
    return {"returncode": returncode, "value": value, "stderr": stderr}


def _collect_numeric(value: Any, prefix: str, output: dict[str, list[float]]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _collect_numeric(child, f"{prefix}.{key}" if prefix else str(key), output)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _collect_numeric(child, f"{prefix}[{index}]", output)
    else:
        number = _number(value)
        if number is not None:
            output.setdefault(prefix, []).append(number)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = "".join(char for char in value if char.isdigit() or char in ".-")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


_LINUX_PID_MAX = 4_194_304


def _collect_pids(value: Any, output: set[int], key: str = "") -> None:
    if isinstance(value, dict):
        for child_key, child in value.items():
            _collect_pids(child, output, str(child_key))
    elif isinstance(value, list):
        for child in value:
            _collect_pids(child, output, key)
    elif _is_pid_key(key):
        pid = _pid_from_rocm_value(value)
        if pid is not None:
            output.add(pid)


def _is_pid_key(key: str) -> bool:
    words = re.findall(r"[a-z]+", key.lower())
    return "pid" in words or ("process" in words and "id" in words)


def _pid_from_rocm_value(value: Any) -> int | None:
    """Return only the process ID from a scalar ROCm SMI PID value.

    ``rocm-smi --showpids --json`` can place an entire display row below a
    ``PID`` key, for example ``"1142178 llama-server 2 35339673600 ..."``.
    The later numbers are the GPU count and byte counters, not process IDs.
    Parse the leading PID only and reject values outside Linux's PID range.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, float):
        if not value.is_integer():
            return None
        candidate = int(value)
    elif isinstance(value, str):
        match = re.match(r"\s*(\d+)\b", value)
        if match is None:
            return None
        candidate = int(match.group(1))
    else:
        return None
    return candidate if 0 < candidate <= _LINUX_PID_MAX else None
