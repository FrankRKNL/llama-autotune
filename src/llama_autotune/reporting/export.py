from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from ..analysis.profiles import profile_rankings
from ..config.schema import StudyConfig
from ..errors import AutotuneError
from ..storage.database import StudyDatabase
from ..types import Fidelity, TrialStatus
from ..util import atomic_write_json, atomic_write_text, slugify, utc_now


def export_profiles(config: StudyConfig, study_dir: Path) -> dict[str, Path]:
    with StudyDatabase(study_dir / "study.sqlite3") as database:
        study = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if not study:
            raise AutotuneError("study database contains no study")
        trials = database.list_trials(str(study["id"]))
        metrics = [
            metric for trial in trials for metric in database.workload_metrics(int(trial["id"]))
        ]
    metrics_by_trial: dict[int, list[dict[str, Any]]] = {}
    for metric in metrics:
        metrics_by_trial.setdefault(int(metric["trial_id"]), []).append(metric)
    qualified = [
        trial
        for trial in trials
        if _is_export_qualified(
            config,
            trial,
            metrics_by_trial.get(int(trial["id"]), []),
        )
    ]
    if not qualified:
        raise AutotuneError("no qualified finalist exists; production export is blocked")
    rankings = profile_rankings(config, trials, metrics)
    balanced = max(qualified, key=lambda trial: float(trial["score"]))
    by_id = {int(trial["id"]): trial for trial in qualified}
    profiles_by_trial: dict[int, list[str]] = {int(balanced["id"]): ["balanced-default"]}
    for name, ranking in rankings.items():
        winner = ranking.get("qualified_winner")
        if isinstance(winner, dict) and int(winner["trial_id"]) in by_id:
            profiles_by_trial.setdefault(int(winner["trial_id"]), []).append(name)
    profiles_by_trial = {
        trial_id: sorted(set(names)) for trial_id, names in profiles_by_trial.items()
    }
    discovery = json.loads((study_dir / "discovery.json").read_text(encoding="utf-8"))
    image_reference = _pinned_image_reference(config, discovery)
    outputs: dict[str, Path] = {}
    for trial_id, applicable_profiles in profiles_by_trial.items():
        winner = by_id[trial_id]
        export_name = (
            "balanced-default"
            if trial_id == int(balanced["id"])
            else slugify(applicable_profiles[0])
        )
        command_path = study_dir / "trials" / f"trial-{trial_id:06d}" / "docker-command.json"
        command_data = json.loads(command_path.read_text(encoding="utf-8"))
        args = _production_args(
            command_data["args"],
            profile_name=export_name,
            bind_host=config.production.bind_host,
            host_port=config.production.host_port,
            container_port=config.container.server_port,
            restart_policy=config.production.restart_policy,
            configured_image=config.llama_cpp.image,
            image_reference=image_reference,
        )
        export_dir = study_dir / "exports" / export_name
        export_dir.mkdir(parents=True, exist_ok=True)
        trial_metrics = [metric for metric in metrics if int(metric["trial_id"]) == trial_id]
        profile = {
            "profile": export_name,
            "applicable_workload_profiles": applicable_profiles,
            "qualified": True,
            "source_trial": trial_id,
            "score": winner["score"],
            "score_uncertainty": winner.get("resource", {}).get("score_confidence"),
            "parameters": winner["parameters"],
            "expected_metrics": trial_metrics,
            "tested_max_actual_context_depth": max(
                (
                    int(metric["prompt_tokens_actual"])
                    for metric in trial_metrics
                    if metric.get("prompt_tokens_actual") is not None
                ),
                default=None,
            ),
            "memory_headroom": winner.get("resource", {}).get("telemetry", {}).get("gpu", {}),
            "mtp_evidence": winner.get("resource", {}).get("mtp_evidence"),
            "restart_validation": winner.get("resource", {}).get("restart_validation"),
            "model_fingerprint": discovery["model"]["fingerprint"],
            "image_id": discovery["image"]["image_id"],
            "image_digests": discovery["image"]["repo_digests"],
            "image_reference": image_reference,
            "environment_fingerprint": discovery["environment_fingerprint"],
            "validation_timestamp": winner["ended_at"],
            "exported_at": utc_now(),
            "experimental": winner["parameters"].get("split_mode") == "tensor",
            "docker_args": args,
        }
        atomic_write_json(export_dir / "profile.json", profile)
        script = export_dir / "docker-run.sh"
        atomic_write_text(
            script,
            "#!/usr/bin/env bash\nset -euo pipefail\n\n" + shlex.join(args) + "\n",
        )
        script.chmod(0o700)
        atomic_write_text(
            export_dir / "compose.yaml",
            _compose_yaml(
                config,
                winner,
                args,
                profile_name=export_name,
                image_reference=image_reference,
            ),
        )
        environment = _environment_from_args(args)
        if environment:
            atomic_write_text(
                export_dir / "environment.env",
                "".join(f"{key}={value}\n" for key, value in sorted(environment.items())),
            )
            outputs[f"{export_name}.environment"] = export_dir / "environment.env"
        atomic_write_text(
            export_dir / "ROLLBACK.md",
            "# Rollback\n\n"
            "Stop this service and recreate the previously persisted production baseline. "
            "Do not change the model, image digest, or 256K/one-slot constraints while "
            "comparing rollback behavior.\n",
        )
        outputs.update(
            {
                f"{export_name}.profile": export_dir / "profile.json",
                f"{export_name}.docker_run": script,
                f"{export_name}.compose": export_dir / "compose.yaml",
                f"{export_name}.rollback": export_dir / "ROLLBACK.md",
            }
        )
    return outputs


def _production_args(
    args: list[str],
    *,
    profile_name: str,
    bind_host: str,
    host_port: int,
    container_port: int,
    restart_policy: str,
    configured_image: str,
    image_reference: str,
) -> list[str]:
    result = list(args)
    if "--name" in result:
        result[result.index("--name") + 1] = f"llama-autotune-{slugify(profile_name)}"
    if "--restart" in result:
        result[result.index("--restart") + 1] = restart_policy
    if "-p" in result:
        result[result.index("-p") + 1] = f"{bind_host}:{host_port}:{container_port}"
    try:
        result[result.index(configured_image)] = image_reference
    except ValueError as exc:
        raise AutotuneError(
            "persisted Docker command does not contain the configured image"
        ) from exc
    # Trial ownership labels must not be copied to production.
    cleaned: list[str] = []
    index = 0
    while index < len(result):
        if (
            result[index] == "--label"
            and index + 1 < len(result)
            and result[index + 1].startswith("ai.llama-autotune.")
        ):
            index += 2
            continue
        cleaned.append(result[index])
        index += 1
    return cleaned


def _compose_yaml(
    config: StudyConfig,
    winner: dict[str, Any],
    args: list[str],
    *,
    profile_name: str,
    image_reference: str,
) -> str:
    # JSON is valid YAML 1.2 and avoids lossy hand-quoting of device/env values.
    server_index = args.index(image_reference) + 1
    environment = _environment_from_args(args)
    service_name = f"llama-{slugify(profile_name)}"
    container_name = f"llama-autotune-{slugify(profile_name)}"
    service = {
        "services": {
            service_name: {
                "image": image_reference,
                "container_name": container_name,
                "restart": config.production.restart_policy,
                "devices": list(config.container.devices),
                "group_add": list(config.container.groups),
                "cpuset": str(winner["parameters"].get("cpuset_cpus", "")),
                "mem_limit": config.container.memory_limit,
                "memswap_limit": config.container.memory_swap_limit,
                "ports": [
                    f"{config.production.bind_host}:{config.production.host_port}:"
                    f"{config.container.server_port}"
                ],
                "volumes": [
                    f"{mount.source}:{mount.target}:ro" for mount in config.container.mounts
                ],
                "environment": environment,
                "entrypoint": [config.llama_cpp.server_binary],
                "command": args[server_index:],
            }
        }
    }
    if not service["services"][service_name]["cpuset"]:
        del service["services"][service_name]["cpuset"]
    return json.dumps(service, indent=2) + "\n"


def _environment_from_args(args: list[str]) -> dict[str, str]:
    environment: dict[str, str] = {}
    for index, value in enumerate(args):
        if value == "-e" and index + 1 < len(args) and "=" in args[index + 1]:
            key, item = args[index + 1].split("=", 1)
            environment[key] = item
    return environment


def _pinned_image_reference(
    config: StudyConfig,
    discovery: dict[str, Any],
) -> str:
    image = discovery.get("image", {})
    digests = image.get("repo_digests", []) if isinstance(image, dict) else []
    if isinstance(digests, list):
        for digest in digests:
            if isinstance(digest, str) and "@sha256:" in digest:
                return digest
    image_id = image.get("image_id") if isinstance(image, dict) else None
    if isinstance(image_id, str) and image_id.startswith("sha256:"):
        return image_id
    raise AutotuneError(
        f"cannot export mutable image reference {config.llama_cpp.image!r} "
        "without a discovered digest or image ID"
    )


def _is_export_qualified(
    config: StudyConfig,
    trial: dict[str, Any],
    metrics: list[dict[str, Any]],
) -> bool:
    if (
        not trial.get("qualified")
        or trial.get("score") is None
        or int(trial.get("fidelity", -1)) < int(Fidelity.FINALIST)
        or trial.get("status") not in {TrialStatus.COMPLETED.value, TrialStatus.PROMOTED.value}
    ):
        return False
    resource = trial.get("resource", {})
    if not isinstance(resource, dict):
        return False
    restart = resource.get("restart_validation", {})
    if not isinstance(restart, dict) or restart.get("passed") is not True:
        return False
    if config.stress.enabled:
        stress = resource.get("stress_validation", {})
        if not isinstance(stress, dict) or stress.get("passed") is not True:
            return False
        if stress.get("near_full_independent_gate_passed") is not True:
            return False
        completed = stress.get("near_full_completed_successfully")
        required = stress.get("required_near_full_cycles")
        if (
            not isinstance(completed, int)
            or isinstance(completed, bool)
            or not isinstance(required, int)
            or isinstance(required, bool)
            or completed < required
        ):
            return False
        if resource.get("qualification_state") != "production-qualified":
            return False
        if resource.get("prior_confirmation_qualified") is not True:
            return False
    parameters = trial.get("parameters", {})
    mtp_enabled = (
        parameters.get("mtp_enabled", config.mtp.policy != "disabled")
        if isinstance(parameters, dict)
        else config.mtp.policy != "disabled"
    )
    mtp = resource.get("mtp_evidence", {})
    if mtp_enabled:
        if not isinstance(mtp, dict) or mtp.get("verified") is not True:
            return False
        proposed = mtp.get("proposed_tokens")
        accepted = mtp.get("accepted_tokens")
        if (
            not isinstance(proposed, int)
            or isinstance(proposed, bool)
            or proposed <= 0
            or not isinstance(accepted, int)
            or isinstance(accepted, bool)
            or not 0 <= accepted <= proposed
        ):
            return False
    qualification_names = {
        workload.name for workload in config.workloads if workload.qualification_gate
    }
    qualified_metrics = [
        metric for metric in metrics if metric.get("workload") in qualification_names
    ]
    if {str(metric.get("workload")) for metric in qualified_metrics} != qualification_names:
        return False
    if not qualified_metrics:
        return False
    for metric in qualified_metrics:
        raw = metric.get("raw")
        evidence = raw.get("near_full_qualification") if isinstance(raw, dict) else None
        if (
            not isinstance(evidence, dict)
            or evidence.get("qualification_passed") is not True
            or not bool(metric.get("correctness_passed"))
        ):
            return False
    return True
