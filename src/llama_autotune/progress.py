from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, _filelock
from .analysis.scoring import SCORE_PROTOCOL
from .config.schema import StudyConfig
from .discovery.llama_cpp import capabilities_from_inspection
from .errors import AutotuneError
from .optimizer.racing import (
    COMPARISON_EVIDENCE_PROTOCOL,
    CONVERGENCE_EVIDENCE_PROTOCOL,
    convergence_lane_statistics,
    select_convergence_lane,
    strategic_gpu_subsets,
)
from .runtime.docker_runner import DockerClient
from .search_space.schema import build_search_space
from .storage.database import StudyDatabase
from .types import ProposalReason, TrialStatus
from .util import canonical_json

_INTERESTING_LOG = re.compile(
    r"prompt processing|n_decoded\s*=|prompt eval time\s*=|eval time\s*=",
    re.IGNORECASE,
)


def _mandatory_branch_gaps(
    paths: Any,
    config: StudyConfig,
    trials: list[dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Reproduce the runner's durable split/topology convergence gate."""
    evidence_statuses = {
        TrialStatus.COMPLETED.value,
        TrialStatus.PROMOTED.value,
        TrialStatus.PRUNED.value,
        TrialStatus.STATICALLY_INVALID.value,
        TrialStatus.UNSUPPORTED.value,
        TrialStatus.INFEASIBLE.value,
        TrialStatus.POLICY_INELIGIBLE.value,
        TrialStatus.OOM.value,
        TrialStatus.THERMAL_VIOLATION.value,
        TrialStatus.RESOURCE_VIOLATION.value,
        TrialStatus.CORRECTNESS_FAILURE.value,
    }
    attempted = [
        trial
        for trial in trials
        if trial.get("status") in evidence_statuses
        and not (
            trial.get("status") == TrialStatus.OOM.value
            and trial.get("proposal_reason") != ProposalReason.OOM_RETRY.value
        )
    ]
    try:
        discovery = json.loads(paths.discovery.read_text(encoding="utf-8"))
        space = build_search_space(
            config,
            capabilities_from_inspection(discovery["image"]),
            discovery.get("host"),
        )
    except (OSError, KeyError, TypeError, ValueError, AutotuneError):
        return None
    gaps: list[dict[str, Any]] = []
    for spec in space.parameters:
        if spec.name not in {"split_mode", "gpu_subset"}:
            continue
        observed = {
            canonical_json(trial.get("parameters", {}).get(spec.name))
            for trial in attempted
            if spec.name in trial.get("parameters", {})
        }
        values = spec.values
        if spec.name == "gpu_subset":
            values = strategic_gpu_subsets(values, config.baseline.get("hip_visible_devices"))
        for value in values:
            if canonical_json(value) not in observed:
                gaps.append({"parameter": spec.name, "value": value})
    return gaps


def optimizer_lock_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"active": False, "owner": None}
    descriptor = os.open(path, os.O_RDWR)
    try:
        if os.fstat(descriptor).st_size == 0:
            # No owner payload was ever written; a holder always records itself.
            return {"active": False, "owner": None}
        try:
            _filelock.lock_exclusive_nonblocking(descriptor)
        except BlockingIOError:
            raw = _filelock.read_owner_payload(descriptor)
            try:
                owner = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                owner = {"raw": raw}
            return {"active": True, "owner": owner}
        finally:
            # Unlock only when this process successfully acquired the lock.
            pass
        _filelock.unlock(descriptor)
        return {"active": False, "owner": None}
    finally:
        os.close(descriptor)


def progress_snapshot(
    paths: Any,
    config: StudyConfig,
    *,
    include_runtime: bool = True,
) -> dict[str, Any]:
    with StudyDatabase(paths.database) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if row is None:
            raise ValueError("study database contains no study")
        study_id = str(row["id"])
        study = database.get_study(study_id) or {}
        phase_id = str(study.get("active_phase_id") or "")
        phase = database.get_phase(study_id, phase_id) if phase_id else None
        trials = database.list_trials(study_id)
        phase_trials = [trial for trial in trials if str(trial.get("phase_id")) == phase_id]
        attempted = database.phase_trial_count(study_id, phase_id) if phase_id else 0
        total_records = len(phase_trials)
        phase_budget = config.phases.get(phase_id)
        maximum_trials = (
            int(phase_budget.max_trials)
            if phase_budget is not None and phase_budget.max_trials > 0
            else None
        )
        maximum_seconds = (
            float(phase_budget.max_active_hours) * 3600
            if phase_budget is not None and phase_budget.max_active_hours > 0
            else None
        )
        phase_runtime = database.phase_active_runtime_seconds(study_id, phase_id)

        convergence_evidence = {
            TrialStatus.COMPLETED,
            TrialStatus.PROMOTED,
            TrialStatus.PRUNED,
        }
        stale_score_trial_ids = [
            int(trial["id"])
            for trial in trials
            if TrialStatus(str(trial["status"])) in convergence_evidence
            and isinstance(trial.get("score"), (int, float))
            and dict(trial.get("resource", {})).get("score_protocol") != SCORE_PROTOCOL
        ]
        score_migration_required = bool(stale_score_trial_ids)
        early = phase_budget.early_stopping if phase_budget is not None else None
        meaningful = max(
            config.optimizer.practical_improvement_percent / 100,
            (
                float(early.minimum_relative_improvement)
                if early is not None and early.enabled
                else 0.0
            ),
        )
        lane_statistics = (
            {}
            if score_migration_required
            else convergence_lane_statistics(
                config,
                phase_trials,
                meaningful_fraction=meaningful,
            )
        )
        informative_trials = sum(
            int(lane.get("informative", 0)) for lane in lane_statistics.values()
        )
        without_improvement_by_evidence = {
            signature: int(lane.get("without_improvement", 0))
            for signature, lane in lane_statistics.items()
        }
        failure_counts: dict[str, int] = {}
        for trial in phase_trials:
            status = TrialStatus(str(trial["status"]))
            if (
                status.terminal
                and status not in convergence_evidence
                and status is not TrialStatus.SUPERSEDED
            ):
                failure_counts[status.value] = failure_counts.get(status.value, 0) + 1

        active_trial_rows = database.connection.execute(
            """
            SELECT id, phase_id, fidelity, proposal_reason, started_at
            FROM trials WHERE study_id=? AND status='running' ORDER BY id
            """,
            (study_id,),
        ).fetchall()
        active_trials = [dict(item) for item in active_trial_rows]
        active_execution = database.connection.execute(
            """
            SELECT execution.execution_id, execution.trial_id, execution.started_at,
                   execution.repetition_index, execution.prompt_tokens_requested,
                   execution.generation_tokens_requested, definition.name,
                   definition.definition_json
            FROM workload_executions AS execution
            LEFT JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=? AND execution.status='running'
            ORDER BY execution.execution_id DESC LIMIT 1
            """,
            (study_id,),
        ).fetchone()
        active_execution_model = dict(active_execution) if active_execution else None
        if active_execution_model and active_execution_model.get("definition_json"):
            try:
                active_execution_model["definition"] = json.loads(
                    str(active_execution_model.pop("definition_json"))
                )
            except json.JSONDecodeError:
                active_execution_model.pop("definition_json", None)

        phase_cost = float(database.effective_cost_breakdown(study_id, config, phase_id=phase_id)["physical_compute_cost"])
        phase_cost_budget = (
            float(phase_budget.normalized_cost_budget)
            if phase_budget is not None and phase_budget.normalized_cost_budget > 0
            else None
        )
        phase_recovery_allowance = (
            database.recovery_budget_allowance_total(study_id, phase_id)
            if phase_id
            else 0.0
        )
        phase_budget_extension = (
            database.budget_extension_total(
                study_id,
                scope="phase",
                phase_id=phase_id,
            )
            if phase_id
            else 0.0
        )
        phase_effective_cost_budget = (
            phase_cost_budget + phase_budget_extension + phase_recovery_allowance
            if phase_cost_budget is not None
            else None
        )
        phase_recovery_allowances = (
            database.recovery_budget_allowances(study_id, phase_id)
            if phase_id
            else []
        )
        study_cost = float(database.effective_cost_breakdown(study_id, config)["physical_compute_cost"])
        study_cost_budget = float(config.study.normalized_cost_budget)
        study_budget_extension = database.budget_extension_total(
            study_id,
            scope="study",
        )
        study_effective_cost_budget = study_cost_budget + study_budget_extension
        budget_extensions = database.budget_extensions(study_id)
        phase_comparison_feasibility = None
        for event in reversed(database.list_events(study_id)):
            if event.get("event") != "phase_comparison_feasibility_evaluated":
                continue
            payload = event.get("payload")
            if not isinstance(payload, dict) or payload.get("phase") != phase_id:
                continue
            phase_comparison_feasibility = {
                "evaluated_at": event.get("created_at"),
                **payload,
                "budget_snapshot_current": (
                    float(payload.get("phase_budget_extension") or 0.0)
                    == phase_budget_extension
                    and float(payload.get("study_budget_extension") or 0.0)
                    == study_budget_extension
                ),
            }
            break

    lock = optimizer_lock_state(paths.run_lock)
    live_runtime_increment = 0.0
    if lock.get("active") and active_trials:
        started_at = active_trials[-1].get("started_at")
        if isinstance(started_at, str) and started_at:
            try:
                started = datetime.fromisoformat(started_at)
                if started.tzinfo is None:
                    started = started.replace(tzinfo=UTC)
                live_runtime_increment = max(
                    0.0,
                    (datetime.now(UTC) - started.astimezone(UTC)).total_seconds(),
                )
            except ValueError:
                live_runtime_increment = 0.0
    runtime: dict[str, Any] = {
        "managed_containers": [],
        "running_container": None,
        "last_benchmark_lines": [],
        "error": None,
    }
    if include_runtime:
        try:
            client = DockerClient()
            container_ids = client.list_owned(study_id)
            runtime["managed_containers"] = container_ids
            for container_id in container_ids:
                inspected = client.inspect(container_id) or {}
                state = inspected.get("State") or {}
                if state.get("Running"):
                    labels = (inspected.get("Config") or {}).get("Labels") or {}
                    runtime["running_container"] = {
                        "id": container_id,
                        "name": str(inspected.get("Name") or "").lstrip("/"),
                        "status": state.get("Status"),
                        "health": (state.get("Health") or {}).get("Status"),
                        "trial": labels.get("ai.llama-autotune.trial"),
                    }
                    log = client.logs_tail(container_id, lines=250)
                    runtime["last_benchmark_lines"] = [
                        line.strip() for line in log.splitlines() if _INTERESTING_LOG.search(line)
                    ][-4:]
                    break
        except (AutotuneError, OSError, ValueError, RuntimeError) as exc:
            runtime["error"] = f"{type(exc).__name__}: {exc}"

    adaptive_search: dict[str, Any] = {}
    adaptive_path = getattr(paths, "adaptive_search", paths.root / "adaptive-search.json")
    if adaptive_path.is_file():
        try:
            loaded = json.loads(adaptive_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                adaptive_search = loaded
        except (OSError, json.JSONDecodeError):
            adaptive_search = {}

    queued_branch_seeds: list[dict[str, Any]] = []
    optimizer_state_path = getattr(paths, "optimizer_state", paths.root / "optimizer-state.json")
    if optimizer_state_path.is_file():
        try:
            optimizer_state = json.loads(optimizer_state_path.read_text(encoding="utf-8"))
            queue = optimizer_state.get("queue", []) if isinstance(optimizer_state, dict) else []
            seen_branches: set[str] = set()
            for item in queue:
                if not isinstance(item, dict) or item.get("reason") != "branch_seed":
                    continue
                parameters = item.get("parameters", {})
                if not isinstance(parameters, dict):
                    continue
                branch = {
                    "split_mode": parameters.get("split_mode"),
                    "gpu_subset": parameters.get("gpu_subset"),
                }
                identity = json.dumps(branch, sort_keys=True, separators=(",", ":"))
                if identity not in seen_branches:
                    seen_branches.add(identity)
                    queued_branch_seeds.append(branch)
        except (OSError, json.JSONDecodeError):
            queued_branch_seeds = []

    mandatory_branch_gaps = _mandatory_branch_gaps(paths, config, trials)
    minimum_trials = int(early.minimum_trials) if early is not None and early.enabled else 0
    patience = (
        int(early.patience_trials)
        if early is not None and early.enabled and early.patience_trials > 0
        else int(config.optimizer.max_no_improvement_trials)
    )
    convergence_lane = select_convergence_lane(
        lane_statistics,
        minimum_trials=minimum_trials,
    )
    tracking_lane = convergence_lane
    if tracking_lane is None and lane_statistics:
        tracking_lane = max(
            lane_statistics.values(),
            key=lambda lane: (
                int(lane.get("informative", 0)),
                int(lane.get("fidelity", -1)),
                str(lane.get("signature", "")),
            ),
        )
    without_improvement = (
        int(tracking_lane.get("without_improvement", 0))
        if tracking_lane is not None
        else 0
    )
    minimum_met = convergence_lane is not None
    patience_met = (
        convergence_lane is not None
        and int(convergence_lane.get("without_improvement", 0)) >= patience
    )
    branch_coverage_met = (
        None if mandatory_branch_gaps is None else not mandatory_branch_gaps
    )
    gates_ready = minimum_met and patience_met and branch_coverage_met is True
    historical_convergence_invalidated = bool(
        phase
        and str(phase.get("status")) == "completed"
        and "credible convergence" in str(phase.get("stop_reason") or "").lower()
        and not gates_ready
    )

    return {
        "kind": "compact_progress",
        "study_id": study_id,
        "study_status": study.get("status"),
        "study_stop_reason": study.get("stop_reason"),
        "phase": phase_id or None,
        "phase_status": phase.get("status") if phase else None,
        "phase_stop_reason": phase.get("stop_reason") if phase else None,
        "score_protocol": SCORE_PROTOCOL,
        "comparison_evidence_protocol": COMPARISON_EVIDENCE_PROTOCOL,
        "convergence_evidence_protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
        "score_protocol_valid": not score_migration_required,
        "score_migration_required": score_migration_required,
        "stale_score_trial_ids": stale_score_trial_ids,
        "attempted_trials": attempted,
        "informative_trials": informative_trials,
        "failed_trials_by_category": failure_counts,
        "phase_trial_records": total_records,
        "maximum_trials": maximum_trials,
        "trials_without_meaningful_improvement": without_improvement,
        "trials_without_meaningful_improvement_by_evidence": (
            without_improvement_by_evidence
        ),
        "convergence_lane_statistics": lane_statistics,
        "early_stopping_evidence_lane": tracking_lane,
        "early_stopping_eligible_lane": convergence_lane,
        "early_stopping_minimum_trials": minimum_trials,
        "early_stopping_patience": patience,
        "early_stopping_gates": {
            "minimum_trials_met": minimum_met,
            "patience_met": patience_met,
            "mandatory_branch_coverage_met": branch_coverage_met,
            "ready": gates_ready,
        },
        "historical_convergence_invalidated": historical_convergence_invalidated,
        "mandatory_branch_gaps": mandatory_branch_gaps or [],
        "mandatory_branch_coverage_observable": mandatory_branch_gaps is not None,
        "queued_branch_seeds": queued_branch_seeds,
        "phase_active_runtime_seconds": phase_runtime,
        "phase_active_runtime_effective_seconds": phase_runtime + live_runtime_increment,
        "phase_active_runtime_is_estimated": live_runtime_increment > 0,
        "phase_active_runtime_limit_seconds": maximum_seconds,
        "study_active_runtime_seconds": float(study.get("active_runtime_seconds") or 0.0),
        "phase_normalized_cost": phase_cost,
        "phase_normalized_cost_budget": phase_cost_budget,
        "phase_normalized_cost_budget_extension": phase_budget_extension,
        "phase_recovery_budget_allowance": phase_recovery_allowance,
        "phase_effective_normalized_cost_budget": phase_effective_cost_budget,
        "phase_recovery_budget_allowances": phase_recovery_allowances,
        "study_normalized_cost": study_cost,
        "study_normalized_cost_budget": study_cost_budget,
        "study_normalized_cost_budget_extension": study_budget_extension,
        "study_effective_normalized_cost_budget": study_effective_cost_budget,
        "study_normalized_cost_remaining": max(
            0.0, study_effective_cost_budget - study_cost
        ),
        "budget_extensions": budget_extensions,
        "phase_comparison_feasibility": phase_comparison_feasibility,
        "optimizer": lock,
        "active_trials": active_trials,
        "active_execution": active_execution_model,
        "runtime": runtime,
        "adaptive_search": adaptive_search,
        "gpu_topology": {
            "policy": config.gpu_topology.policy,
            "devices": list(config.gpu_topology.devices),
            "expected_physical_ids": list(config.gpu_topology.expected_physical_ids),
            "allow_reordering": config.gpu_topology.allow_reordering,
            "split_modes": list(config.gpu_topology.split_modes),
            "tune_tensor_split": config.gpu_topology.tune_tensor_split,
            "tune_main_gpu": config.gpu_topology.tune_main_gpu,
            "tune_mtp_draft_device": config.gpu_topology.tune_mtp_draft_device,
        },
    }


def format_progress(snapshot: dict[str, Any]) -> str:
    def duration(seconds: float | int | None) -> str:
        if seconds is None:
            return "—"
        value = max(0, int(float(seconds)))
        hours, remainder = divmod(value, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    attempted = snapshot.get("attempted_trials", 0)
    maximum = snapshot.get("maximum_trials")
    trial_text = f"{attempted} / {maximum}" if maximum is not None else str(attempted)
    informative = int(snapshot.get("informative_trials", 0))
    minimum = int(snapshot.get("early_stopping_minimum_trials", 0))
    evidence_lane_for_count = snapshot.get("early_stopping_evidence_lane")
    if minimum > 0 and isinstance(evidence_lane_for_count, dict):
        lane_count = int(evidence_lane_for_count.get("informative", 0))
        lane_fidelity = evidence_lane_for_count.get("fidelity")
        lane_name = (
            f"F{int(lane_fidelity)}" if isinstance(lane_fidelity, int) else "lane"
        )
        informative_text = f"{informative} total; {lane_name}={lane_count} / {minimum}"
    else:
        informative_text = f"{informative} / {minimum}" if minimum > 0 else str(informative)
    no_improvement = snapshot.get("trials_without_meaningful_improvement", 0)
    patience = snapshot.get("early_stopping_patience")
    evidence_lane = snapshot.get("early_stopping_evidence_lane")
    lane_label = ""
    if isinstance(evidence_lane, dict) and isinstance(evidence_lane.get("fidelity"), int):
        lane_label = f" (F{int(evidence_lane['fidelity'])})"
    no_improvement_text = (
        f"{no_improvement} / {patience}{lane_label}"
        if patience is not None
        else f"{no_improvement}{lane_label}"
    )
    phase_runtime = duration(
        snapshot.get("phase_active_runtime_effective_seconds")
        if snapshot.get("phase_active_runtime_effective_seconds") is not None
        else snapshot.get("phase_active_runtime_seconds")
    )
    if snapshot.get("phase_active_runtime_is_estimated"):
        phase_runtime = f"~{phase_runtime}"
    runtime_limit = snapshot.get("phase_active_runtime_limit_seconds")
    runtime_text = (
        f"{phase_runtime} / {duration(runtime_limit)}"
        if runtime_limit is not None
        else phase_runtime
    )
    phase_cost = float(snapshot.get("phase_normalized_cost") or 0.0)
    configured_cost_limit = snapshot.get("phase_normalized_cost_budget")
    budget_extension = float(
        snapshot.get("phase_normalized_cost_budget_extension") or 0.0
    )
    recovery_allowance = float(snapshot.get("phase_recovery_budget_allowance") or 0.0)
    effective_cost_limit = snapshot.get("phase_effective_normalized_cost_budget")
    display_limit = (
        effective_cost_limit
        if (budget_extension > 0 or recovery_allowance > 0)
        and effective_cost_limit is not None
        else configured_cost_limit
    )
    cost_text = (
        f"{phase_cost:g} / {float(display_limit):g}"
        if display_limit is not None
        else f"{phase_cost:g}"
    )
    if (budget_extension > 0 or recovery_allowance > 0) and configured_cost_limit is not None:
        additions = []
        if budget_extension > 0:
            additions.append(f"verlenging +{budget_extension:g}")
        if recovery_allowance > 0:
            additions.append(f"herstel +{recovery_allowance:g}")
        cost_text += f" (normaal {float(configured_cost_limit):g}; {'; '.join(additions)})"
    study_cost = float(snapshot.get("study_normalized_cost") or 0.0)
    study_configured_limit = snapshot.get("study_normalized_cost_budget")
    study_extension = float(
        snapshot.get("study_normalized_cost_budget_extension") or 0.0
    )
    study_effective_limit = snapshot.get("study_effective_normalized_cost_budget")
    study_display_limit = (
        study_effective_limit
        if study_extension > 0 and study_effective_limit is not None
        else study_configured_limit
    )
    study_cost_text = (
        f"{study_cost:g} / {float(study_display_limit):g}"
        if study_display_limit is not None
        else f"{study_cost:g}"
    )
    if study_extension > 0 and study_configured_limit is not None:
        study_cost_text += (
            f" (normaal {float(study_configured_limit):g}; "
            f"verlenging +{study_extension:g})"
        )
    optimizer = snapshot.get("optimizer", {})
    optimizer_text = "actief" if optimizer.get("active") else "gestopt"
    owner = optimizer.get("owner") or {}
    if optimizer.get("active") and owner.get("pid"):
        optimizer_text += f" (PID {owner['pid']})"

    lines = [
        f"LLAMA-AUTOTUNE {__version__} — LIVE VOORTGANG",
        "",
        f"Studie:               {snapshot.get('study_status') or '—'}",
        "Fase:                 "
        f"{snapshot.get('phase') or '—'} ({snapshot.get('phase_status') or '—'})",
        f"Optimizer:             {optimizer_text}",
        f"Uitgevoerde trials:    {trial_text}",
        f"Informatieve trials:   {informative_text}",
        f"Alle faserecords:      {snapshot.get('phase_trial_records', 0)}",
        f"Patience:              {no_improvement_text}",
        f"Actieve fasetijd:      {runtime_text}",
        f"Fasekosten:            {cost_text}",
        f"Studiekosten:          {study_cost_text}",
    ]
    comparison_feasibility = snapshot.get("phase_comparison_feasibility")
    if isinstance(comparison_feasibility, dict):
        if comparison_feasibility.get("budget_snapshot_current") is False:
            lines.append(
                "Vergelijkingsplan:     verouderd na budgetwijziging; "
                "optimize/resume herberekent"
            )
        else:
            feasible = bool(comparison_feasibility.get("scientific_purpose_feasible"))
            fidelity = comparison_feasibility.get("comparison_fidelity")
            fidelity_text = f"F{int(fidelity)}" if fidelity is not None else "geen plan"
            lines.append(
                "Vergelijkingsplan:     "
                f"{'haalbaar' if feasible else 'niet haalbaar'} ({fidelity_text})"
            )
    topology = snapshot.get("gpu_topology") or {}
    if topology.get("policy") == "fixed":
        devices = ",".join(str(item) for item in topology.get("devices", []))
        split_modes = topology.get("split_modes") or ["auto-safe"]
        lines.append(
            "GPU-topologie:         "
            f"fixed [{devices}] | reorder="
            f"{'ja' if topology.get('allow_reordering') else 'nee'} | "
            f"split={','.join(str(item) for item in split_modes)}"
        )
    if snapshot.get("score_migration_required"):
        lines.extend(
            [
                "",
                "SCOREMIGRATIE VEREIST: incumbent- en convergentieclaims zijn onderdrukt ",
                "totdat optimize/resume de afgeleide scores en optimizerstate herbouwt.",
            ]
        )
    if snapshot.get("historical_convergence_invalidated"):
        lines.extend(
            [
                "",
                "LET OP: de historische stopreden 'credible convergence' is onder POST36",
                "niet meer onderbouwd; reuse-only bevestigingen tellen niet langer als verse",
                "convergentie-evidence. De geldige benchmarkmetingen blijven behouden.",
            ]
        )
    adaptive = snapshot.get("adaptive_search") or {}
    dimensions = adaptive.get("dimensions", []) if isinstance(adaptive, dict) else []
    active_dimensions = [
        item for item in dimensions
        if isinstance(item, dict) and item.get("observations")
    ]
    comparison_ready: list[dict[str, Any]] = []
    singleton = 0
    for item in active_dimensions:
        observations = item.get("observations", [])
        if not isinstance(observations, list):
            continue
        sample_count = sum(
            max(1, int(observation.get("samples", 1)))
            for observation in observations
            if isinstance(observation, dict)
        )
        ready = item.get("comparison_ready")
        required_confirmations = max(
            1,
            int(item.get("required_confirmations", 2)),
        )
        if ready is True or (
            ready is None
            and len(observations) >= 2
            and sample_count >= 2 * required_confirmations
        ):
            comparison_ready.append(item)
        if sample_count <= 1:
            singleton += 1
    if active_dimensions:
        lines.extend(
            [
                "",
                "Adaptive evidence:     "
                f"{len(comparison_ready)} comparison-ready / "
                f"{len(active_dimensions)} active slice(s); {singleton} singleton",
            ]
        )
        for item in active_dimensions[:4]:
            nxt = item.get("next") or {}
            next_text = (
                f" -> {nxt.get('value')} ({nxt.get('reason')})"
                if isinstance(nxt, dict) and nxt.get("value") is not None
                else ""
            )
            best_status = item.get("best_status")
            item_ready = item.get("comparison_ready")
            if item_ready is None:
                item_ready = (
                    len(observations) >= 2
                    and sample_count >= 2 * required_confirmations
                )
            if item_ready is False and best_status != "unobserved":
                evidence_text = "observed; awaiting comparison/confirmation"
                if next_text:
                    next_text = " -> held until evidence is comparison-ready"
            elif best_status == "leader":
                evidence_text = f"leader={item.get('best_value')}"
            elif best_status == "indistinguishable":
                evidence_text = (
                    "indistinguishable="
                    f"{item.get('practical_best_values') or []}"
                )
            elif best_status == "observed":
                evidence_text = "observed; awaiting comparison/confirmation"
            else:
                evidence_text = "unobserved"
            lines.append(
                "  "
                f"{item.get('parameter')}[{item.get('lane', 'balanced')}]: "
                f"{evidence_text}{next_text}"
            )
    gates = snapshot.get("early_stopping_gates") or {}
    gaps = snapshot.get("mandatory_branch_gaps") or []
    lines.extend(
        [
            "",
            "Stopping gates:",
            "  minimum informative evidence: "
            + ("met" if gates.get("minimum_trials_met") else "pending"),
            "  no-improvement patience:       "
            + ("met" if gates.get("patience_met") else "pending"),
            "  mandatory branch coverage:     "
            + (
                "met"
                if gates.get("mandatory_branch_coverage_met") is True
                else (
                    "pending"
                    if gates.get("mandatory_branch_coverage_met") is False
                    else "unknown"
                )
            ),
        ]
    )
    if gaps:
        rendered_gaps = ", ".join(
            f"{item.get('parameter')}={item.get('value')}"
            for item in gaps[:6]
            if isinstance(item, dict)
        )
        lines.append(f"  missing branches: {rendered_gaps}")
    failures = snapshot.get("failed_trials_by_category") or {}
    if failures:
        lines.append(
            "Niet-informatieve uitkomsten: "
            + ", ".join(f"{name}={count}" for name, count in sorted(failures.items()))
        )
    active_trials = snapshot.get("active_trials") or []
    execution = snapshot.get("active_execution")
    if active_trials:
        active = active_trials[-1]
        lines.extend(
            [
                "",
                f"Actieve trial:         {active.get('id')} (fidelity {active.get('fidelity')})",
            ]
        )
    if execution:
        lines.append(
            "Workload:              "
            f"{execution.get('name') or 'onbekend'} | "
            f"pp={execution.get('prompt_tokens_requested')} "
            f"tg={execution.get('generation_tokens_requested')} "
            f"run={int(execution.get('repetition_index') or 0) + 1}"
        )
        definition = execution.get("definition")
        if isinstance(definition, dict) and definition.get("cache_reuse_expected"):
            prefix = int(definition.get("cached_prefix_tokens") or 0)
            new_prompt = int(
                definition.get("new_prompt_tokens")
                or execution.get("prompt_tokens_requested")
                or 0
            )
            lines.append(
                "Cacheprotocol:         "
                f"prefix={prefix} + nieuw={new_prompt} | "
                "pp hierboven is alleen de nieuwe follow-up"
            )
    container = (snapshot.get("runtime") or {}).get("running_container")
    if container:
        health = f", {container.get('health')}" if container.get("health") else ""
        lines.append(
            f"Container:             {container.get('name')} ({container.get('status')}{health})"
        )
    recent = (snapshot.get("runtime") or {}).get("last_benchmark_lines") or []
    if recent:
        lines.extend(["", "Laatste benchmarkactiviteit:", *[f"  {line}" for line in recent]])
    if not optimizer.get("active") and (
        snapshot.get("study_status") == "running" or snapshot.get("phase_status") == "running"
    ):
        lines.extend(
            [
                "",
                "LET OP: database zegt 'running', maar de optimizerlock is vrij.",
                "Voer eerst 'llama-autotune repair-study --study-dir ...' uit.",
            ]
        )
    reason = snapshot.get("phase_stop_reason") or snapshot.get("study_stop_reason")
    if reason:
        lines.extend(["", f"Reden: {reason}"])
    return "\n".join(lines)
