from __future__ import annotations

import json
import os
import platform
import re
import shutil
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..util import run_command, utc_now


def discover_host() -> dict[str, Any]:
    """Return a structured, side-effect-free host snapshot."""
    snapshot: dict[str, Any] = {
        "captured_at": utc_now(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "hostname": platform.node(),
        },
        "os_release": _parse_os_release(Path("/etc/os-release")),
        "cpu": _discover_cpu(),
        "memory": _discover_memory(),
        "gpu": _discover_gpus(),
        "storage": _capture_json_command(["lsblk", "--json", "-O"]),
        "docker": _discover_docker(),
        "commands": {},
    }
    commands: dict[str, Any] = snapshot["commands"]
    for name, args, timeout in (
        ("uname", ["uname", "-a"], 10),
        ("uptime", ["uptime"], 10),
        ("numactl", ["numactl", "--hardware"], 10),
        ("rocminfo", ["rocminfo"], 30),
        ("rocm_smi_version", ["rocm-smi", "--showdriverversion"], 30),
        (
            "nvidia_driver",
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            30,
        ),
        ("nvidia_smi", ["nvidia-smi", "-q", "-x"], 30),
        ("docker_info", ["docker", "info", "--format", "{{json .}}"], 30),
    ):
        if shutil.which(args[0]):
            commands[name] = run_command(args, timeout=timeout).to_dict()
    rocminfo = commands.get("rocminfo")
    if isinstance(rocminfo, dict) and isinstance(snapshot.get("gpu"), dict):
        snapshot["gpu"]["runtime_order"] = _rocm_runtime_order(
            snapshot["gpu"].get("devices"), str(rocminfo.get("stdout", ""))
        )
    return snapshot


def _parse_os_release(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            result[key] = value.strip().strip('"')
    except OSError:
        pass
    return result


def _discover_cpu() -> dict[str, Any]:
    data = _capture_json_command(["lscpu", "--json", "--extended=CPU,CORE,SOCKET,NODE,ONLINE"])
    summary = _capture_json_command(["lscpu", "--json"])
    siblings: dict[str, list[int]] = {}
    sysfs = Path("/sys/devices/system/cpu")
    for cpu_dir in sorted(sysfs.glob("cpu[0-9]*")):
        cpu_id = cpu_dir.name[3:]
        sibling_path = cpu_dir / "topology/thread_siblings_list"
        try:
            siblings[cpu_id] = _expand_cpu_list(sibling_path.read_text().strip())
        except OSError:
            continue
    governor: dict[str, str] = {}
    for cpu_dir in sorted(sysfs.glob("cpu[0-9]*")):
        path = cpu_dir / "cpufreq/scaling_governor"
        try:
            governor[cpu_dir.name] = path.read_text().strip()
        except OSError:
            continue
    return {
        "logical_count": os.cpu_count(),
        "summary": summary,
        "topology": data,
        "thread_siblings": siblings,
        "governors": governor,
    }


def _expand_cpu_list(value: str) -> list[int]:
    result: list[int] = []
    for part in value.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            result.extend(range(int(start), int(end) + 1))
        elif part:
            result.append(int(part))
    return result


def _discover_memory() -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, raw = line.split(":", 1)
            fields = raw.strip().split()
            value = int(fields[0])
            result[key] = value * 1024 if len(fields) > 1 and fields[1] == "kB" else value
    except (OSError, ValueError):
        pass
    for name, path in (
        ("transparent_hugepage_enabled", "/sys/kernel/mm/transparent_hugepage/enabled"),
        ("transparent_hugepage_defrag", "/sys/kernel/mm/transparent_hugepage/defrag"),
    ):
        with suppress(OSError):
            result[name] = Path(path).read_text().strip()
    return result


def _discover_gpus() -> dict[str, Any]:
    result: dict[str, Any] = {"backend": "none", "devices": [], "raw": {}}
    if shutil.which("rocm-smi"):
        result["backend"] = "rocm"
        command = run_command(
            [
                "rocm-smi",
                "--showuniqueid",
                "--showserial",
                "--showproductname",
                "--showmeminfo",
                "vram",
                "--showuse",
                "--showtemp",
                "--showpower",
                "--showclocks",
                "--showpids",
                "--json",
            ],
            timeout=30,
        )
        result["raw"]["rocm_smi"] = command.to_dict()
        try:
            payload = json.loads(command.stdout)
            result["devices"] = _normalize_rocm_devices(payload)
        except json.JSONDecodeError:
            result["parse_error"] = "rocm-smi did not return JSON"
        topology = run_command(["rocm-smi", "--showtopo", "--json"], timeout=30)
        result["raw"]["rocm_topology"] = topology.to_dict()
        try:
            result["topology"] = json.loads(topology.stdout)
        except json.JSONDecodeError:
            result["topology"] = topology.stdout
    if shutil.which("nvidia-smi"):
        if result["backend"] == "none":
            result["backend"] = "nvidia"
        query = (
            "index,uuid,pci.bus_id,name,memory.total,memory.used,temperature.gpu,"
            "power.draw,clocks.sm,utilization.gpu"
        )
        command = run_command(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            timeout=30,
        )
        result["raw"]["nvidia_smi"] = command.to_dict()
        result["nvidia_device_order"] = "PCI_BUS_ID"
        result["nvidia_devices"] = [
            [field.strip() for field in line.split(",")]
            for line in command.stdout.splitlines()
            if line.strip()
        ]
    return result


def _normalize_rocm_devices(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    devices: list[dict[str, Any]] = []
    for key, value in sorted(payload.items()):
        if isinstance(value, dict):
            devices.append({"runtime_key": key, **value})
    return devices


def _normalize_gpu_uuid(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    text = re.sub(r"^(?:gpu-|0x)", "", text)
    text = re.sub(r"[^0-9a-f]", "", text)
    return text or None


def _rocm_runtime_order(devices: Any, rocminfo_stdout: str) -> list[dict[str, Any]]:
    """Map HIP/HSA runtime indices to stable rocm-smi physical-card identities.

    ``HIP_VISIBLE_DEVICES`` indexes the runtime/HSA enumeration, while telemetry from
    ``rocm-smi`` is keyed as cardN and can use a different ordering. Match both sides
    by UUID/Unique ID so safety checks can target the actual physical cards.
    """
    if not isinstance(devices, list) or not rocminfo_stdout:
        return []
    by_uuid: dict[str, dict[str, Any]] = {}
    for device in devices:
        if not isinstance(device, dict):
            continue
        unique = next(
            (
                value
                for key, value in device.items()
                if str(key).replace("_", " ").lower() in {"unique id", "uuid"}
            ),
            None,
        )
        normalized = _normalize_gpu_uuid(unique)
        if normalized:
            by_uuid[normalized] = device

    agents: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in rocminfo_stdout.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw_line)
        match = re.match(r"\s*Agent\s+(\d+)\s*$", line)
        if match:
            if current and current.get("device_type") == "GPU":
                agents.append(current)
            current = {"agent": int(match.group(1))}
            continue
        if current is None:
            continue
        field = re.match(r"\s*([^:]+):\s*(.*?)\s*$", line)
        if not field:
            continue
        key = " ".join(field.group(1).strip().lower().split())
        value = field.group(2).strip()
        if key == "uuid":
            current["uuid"] = value
        elif key == "node":
            with suppress(ValueError):
                current["node"] = int(value)
        elif key == "bdfid":
            with suppress(ValueError):
                current["bdfid"] = int(value.split("(", 1)[0].strip())
        elif key == "device type":
            current["device_type"] = value
        elif key == "marketing name":
            current["name"] = value
    if current and current.get("device_type") == "GPU":
        agents.append(current)

    result: list[dict[str, Any]] = []
    for runtime_index, agent in enumerate(agents):
        normalized = _normalize_gpu_uuid(agent.get("uuid"))
        physical = by_uuid.get(normalized or "", {})
        runtime_key = physical.get("runtime_key") if isinstance(physical, dict) else None
        unique_id = next(
            (
                value
                for key, value in physical.items()
                if str(key).replace("_", " ").lower() in {"unique id", "uuid"}
            ),
            None,
        ) if isinstance(physical, dict) else None
        result.append(
            {
                "runtime_index": runtime_index,
                "runtime_key": runtime_key,
                "uuid": agent.get("uuid"),
                "unique_id": unique_id,
                "node": agent.get("node"),
                "bdfid": agent.get("bdfid"),
                "name": agent.get("name"),
                "matched": bool(runtime_key),
                "mapping_method": "uuid" if runtime_key else "runtime-index-fallback",
            }
        )
    return result


def _discover_docker() -> dict[str, Any]:
    if not shutil.which("docker"):
        return {"available": False}
    version = run_command(["docker", "version", "--format", "{{json .}}"], timeout=30)
    info = run_command(["docker", "info", "--format", "{{json .}}"], timeout=30)
    return {
        "available": version.returncode == 0,
        "version": _parse_json_or_raw(version.stdout),
        "info": _parse_json_or_raw(info.stdout),
        "version_command": version.to_dict(),
        "info_command": info.to_dict(),
    }


def _capture_json_command(args: list[str]) -> Any:
    if not shutil.which(args[0]):
        return None
    result = run_command(args, timeout=30)
    return _parse_json_or_raw(result.stdout)


def _parse_json_or_raw(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text
