from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from . import __version__
from .analysis.profiles import profile_rankings
from .analysis.scoring import SCORE_PROTOCOL
from .benchmark import workloads as workload_costing
from .benchmark.benchy_adapter import (
    BenchyAdapter,
    BenchyCapabilities,
    benchmark_client_capability_model,
    validate_benchy_version,
)
from .benchmark.contract_resolver import (
    resolve_benchmark_protocol_contracts,
    resolve_trial_auxiliary_protocol_legs,
)
from .benchmark.workloads import normalized_fidelity_cost
from .config.loader import config_fingerprint, load_study_config
from .discovery.host import discover_host
from .discovery.llama_cpp import capabilities_from_inspection, inspect_llama_image
from .discovery.model import inspect_gguf
from .discovery.tokenizer import verify_tokenizer_manifest
from .errors import AutotuneError
from .lifecycle import backup_database, recover_stale_lifecycle, recovery_state
from .optimizer.racing import (
    COMPARISON_EVIDENCE_PROTOCOL,
    CONVERGENCE_EVIDENCE_PROTOCOL,
    convergence_lane_statistics,
    select_convergence_lane,
    trial_comparison_signature,
)
from .optimizer.schedule import validate_schedule
from .parameter_registry import audit_parameters
from .phases import PHASE_POLICIES, PhaseName
from .progress import _mandatory_branch_gaps, format_progress, progress_snapshot
from .reporting.export import export_profiles
from .reporting.markdown import generate_report
from .runtime.docker_runner import DockerClient
from .search_space.schema import build_search_space
from .simulator.harness import run_simulation
from .storage.database import StudyDatabase
from .study import (
    StudyPaths,
    StudyRunner,
    collect_discovery,
    create_study,
)
from .telemetry.sampler import active_gpu_pids, capture_telemetry, gpu_state
from .types import Fidelity, TrialStatus, Workload
from .util import atomic_write_json, exclusive_file_lock, executable_exists, json_fingerprint, slugify, utc_now


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llama-autotune",
        description="Capability-aware Docker autotuning for llama.cpp",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="validate local prerequisites")
    doctor.add_argument("--config", type=Path)
    doctor.add_argument("--study-dir", type=Path)

    inspect_benchmark = sub.add_parser(
        "inspect-benchmark-client",
        help="inspect llama-benchy executable, arguments, and report schema",
    )
    inspect_benchmark.add_argument("--config", type=Path, required=True)

    discover = sub.add_parser("discover", help="capture host, image, model, and benchy state")
    discover.add_argument("--config", type=Path, required=True)
    discover.add_argument("--output", type=Path, default=Path("discovery"))

    image = sub.add_parser("inspect-image", help="inspect exact llama.cpp image capabilities")
    image.add_argument("--config", type=Path, required=True)
    image.add_argument("--output", type=Path)

    model = sub.add_parser("inspect-model", help="inspect and fingerprint GGUF metadata")
    model.add_argument("--config", type=Path, required=True)
    model.add_argument("--no-hash", action="store_true")
    model.add_argument("--output", type=Path)

    create = sub.add_parser("create-study", help="discover and create a durable study")
    create.add_argument("--config", type=Path, required=True)
    create.add_argument("--study-dir", type=Path)

    optimize = sub.add_parser("optimize", help="run or continue a study")
    optimize.add_argument("--study-dir", type=Path, required=True)
    optimize.add_argument(
        "--phase",
        choices=[phase.value for phase in PhaseName if phase is not PhaseName.LEGACY],
        required=True,
        help="campaign phase to run; compatible evidence and optimizer state are reused",
    )
    optimize.add_argument("--dry-run", action="store_true")
    optimize.add_argument(
        "--confirm-tokenizer-library-change",
        action="store_true",
        help=(
            "accept changed tokenizer library versions only when the persisted "
            "deterministic tokenizer self-test remains identical"
        ),
    )

    pause = sub.add_parser("pause", help="request a graceful pause")
    pause.add_argument("--study-dir", type=Path, required=True)

    resume = sub.add_parser("resume", help="clear pause state and continue")
    resume.add_argument("--study-dir", type=Path, required=True)
    resume.add_argument("--dry-run", action="store_true")
    resume.add_argument(
        "--confirm-tokenizer-library-change",
        action="store_true",
        help=(
            "accept changed tokenizer library versions only when the persisted "
            "deterministic tokenizer self-test remains identical"
        ),
    )

    status = sub.add_parser("status", help="show study and trial status")
    status.add_argument("--study-dir", type=Path, required=True)

    watch = sub.add_parser("watch", help="show compact live phase and benchmark progress")
    watch.add_argument("--study-dir", type=Path, required=True)
    watch.add_argument("--interval", type=float, default=5.0)
    watch.add_argument("--once", action="store_true")
    watch.add_argument("--no-runtime", action="store_true")

    search_status = sub.add_parser(
        "search-status",
        help="show tested parameter coverage and post22 adaptive learning state",
    )
    search_status.add_argument("--study-dir", type=Path, required=True)

    parameter_status = sub.add_parser(
        "parameter-status",
        help="audit every llama-server option and the capability-derived active search space",
    )
    parameter_status.add_argument("--config", type=Path, required=True)

    repair = sub.add_parser(
        "repair-study",
        help="inspect or transactionally recover stale running lifecycle state",
    )
    repair.add_argument("--study-dir", type=Path, required=True)
    repair.add_argument("--apply", action="store_true")
    repair.add_argument("--close-active-phase", action="store_true")
    repair.add_argument(
        "--reason",
        default="unclean optimizer exit recovered by post11",
    )

    recovery_plan = sub.add_parser(
        "recovery-budget-plan",
        help="calculate a read-only MissingBaselineEvidence recovery allowance plan",
    )
    recovery_plan.add_argument("--study-dir", type=Path, required=True)
    recovery_plan.add_argument(
        "--phase",
        choices=[phase.value for phase in PhaseName if phase is not PhaseName.LEGACY],
        required=True,
    )
    recovery_plan.add_argument("--source-trial-id", type=int, required=True)

    grant_recovery = sub.add_parser(
        "grant-recovery-budget",
        help="persist an auditable, target-scoped software recovery allowance",
    )
    grant_recovery.add_argument("--study-dir", type=Path, required=True)
    grant_recovery.add_argument(
        "--phase",
        choices=[phase.value for phase in PhaseName if phase is not PhaseName.LEGACY],
        required=True,
    )
    grant_recovery.add_argument("--source-trial-id", type=int, required=True)
    grant_recovery.add_argument(
        "--reason",
        default="POST37 MissingBaselineEvidence software recovery",
    )

    recovery_status = sub.add_parser(
        "recovery-budget-status",
        help="show durable recovery allowances without changing the study",
    )
    recovery_status.add_argument("--study-dir", type=Path, required=True)
    recovery_status.add_argument("--phase", choices=[p.value for p in PhaseName if p is not PhaseName.LEGACY])

    reconcile = sub.add_parser(
        "reconcile-study",
        help=(
            "append POST42 cache/cost/promotion interpretations to a study copy "
            "without rewriting raw evidence"
        ),
    )
    reconcile.add_argument("--study-dir", type=Path, required=True)
    reconcile.add_argument(
        "--output-copy",
        type=Path,
        help="copy the study here first and reconcile only the copy",
    )
    reconcile.add_argument(
        "--apply-in-place",
        action="store_true",
        help="explicitly allow derived-state reconciliation in the supplied study",
    )

    extend_budget = sub.add_parser(
        "extend-budget",
        help="persist an auditable phase/study normalized physical-compute budget extension",
    )
    extend_budget.add_argument("--study-dir", type=Path, required=True)
    extend_budget.add_argument("--scope", choices=["study", "phase"], required=True)
    extend_budget.add_argument(
        "--phase",
        choices=[p.value for p in PhaseName if p is not PhaseName.LEGACY],
    )
    extend_budget.add_argument("--amount", type=float, required=True)
    extend_budget.add_argument("--key", help="idempotent extension key")
    extend_budget.add_argument("--reason", required=True)

    validate = sub.add_parser("validate", help="show the top candidates awaiting/meeting gates")
    validate.add_argument("--study-dir", type=Path, required=True)
    validate.add_argument("--top", type=int, default=10)

    report = sub.add_parser("report", help="generate Markdown, JSON, CSV, and SVG reports")
    report.add_argument("--study-dir", type=Path, required=True)

    export = sub.add_parser("export", help="export the best qualified production profile")
    export.add_argument("--study-dir", type=Path, required=True)

    compare = sub.add_parser("compare", help="compare two persisted studies")
    compare.add_argument("study_a", type=Path)
    compare.add_argument("study_b", type=Path)

    cleanup = sub.add_parser("cleanup", help="remove only verified containers owned by a study")
    cleanup.add_argument("--study-dir", type=Path, required=True)

    simulate = sub.add_parser("simulate", help="exercise optimizer logic without Docker")
    simulate.add_argument("--trials", type=int, default=120)
    simulate.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (AutotuneError, OSError, ValueError, KeyError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": type(exc).__name__, "message": str(exc)}))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 2
    if result is not None:
        if args.json:
            print(json.dumps(_jsonable(result), indent=2, sort_keys=True))
        else:
            print(_human(result))
    if args.command == "doctor" and isinstance(result, dict) and result.get("ok") is False:
        return 1
    if (
        args.command in {"optimize", "resume"}
        and isinstance(result, dict)
        and isinstance(result.get("phase_outcome"), dict)
        and result["phase_outcome"].get("ok") is False
    ):
        return 1
    return 0


def dispatch(args: argparse.Namespace) -> Any:
    command = args.command
    if command == "doctor":
        return doctor(args.config, args.study_dir)
    if command == "inspect-benchmark-client":
        config = load_study_config(args.config)
        capabilities = BenchyAdapter.inspect(config.benchmark.executable)
        validate_benchy_version(
            capabilities,
            config.benchmark.version_requirement,
        )
        return benchmark_client_capability_model(capabilities)
    if command == "discover":
        config = load_study_config(args.config)
        return collect_discovery(config, args.output.resolve())
    if command == "inspect-image":
        config = load_study_config(args.config)
        return inspect_llama_image(config, args.output.resolve() if args.output else None)
    if command == "inspect-model":
        config = load_study_config(args.config)
        result = inspect_gguf(config.model.host_path, hash_file=not args.no_hash)
        if args.output:
            atomic_write_json(args.output.resolve(), result)
        return result
    if command == "create-study":
        config = load_study_config(args.config)
        paths = create_study(config, study_dir=args.study_dir)
        return {"study_dir": paths.root, "database": paths.database}
    if command in {"optimize", "resume"}:
        paths, config = _load_existing(args.study_dir)
        runner = StudyRunner(
            config,
            paths,
            dry_run=args.dry_run,
            phase=(args.phase if command == "optimize" else None),
            confirm_tokenizer_library_change=args.confirm_tokenizer_library_change,
        )
        result = runner.run(clear_pause=command == "resume")
        if not args.dry_run:
            result["phase_outcome"] = _phase_outcome(paths, runner.phase.value)
        return result
    if command == "pause":
        paths, _ = _load_existing(args.study_dir)
        paths.pause_marker.write_text("pause requested\n", encoding="utf-8")
        return {"status": "pause_requested", "study_dir": paths.root}
    if command == "status":
        paths, _ = _load_existing(args.study_dir)
        return _study_summary(paths)
    if command == "watch":
        paths, config = _load_existing(args.study_dir)
        if args.interval < 1:
            raise ValueError("watch interval must be at least 1 second")
        if args.once:
            return progress_snapshot(paths, config, include_runtime=not args.no_runtime)
        try:
            while True:
                snapshot = progress_snapshot(
                    paths,
                    config,
                    include_runtime=not args.no_runtime,
                )
                if sys.stdout.isatty():
                    print("\033[2J\033[H", end="")
                print(format_progress(snapshot), flush=True)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return None
    if command == "search-status":
        paths, _ = _load_existing(args.study_dir)
        return _search_status(paths)
    if command == "parameter-status":
        config = load_study_config(args.config)
        inspection = inspect_llama_image(config)
        capabilities = capabilities_from_inspection(inspection)
        search_space = build_search_space(config, capabilities, discover_host())
        return audit_parameters(capabilities, search_space)
    if command == "repair-study":
        return repair_study(
            args.study_dir,
            apply=args.apply,
            close_active_phase=args.close_active_phase,
            reason=args.reason,
        )
    if command in {"recovery-budget-plan", "grant-recovery-budget"}:
        paths, config = _load_existing(args.study_dir)
        runner = StudyRunner(
            config,
            paths,
            dry_run=True,
            phase=args.phase,
        )
        with StudyDatabase(paths.database) as database:
            plan = runner._missing_baseline_recovery_budget_plan(
                database, int(args.source_trial_id)
            )
            if command == "recovery-budget-plan":
                return {"ok": True, "study_dir": paths.root, "plan": plan}
            amount = float(plan["recovery_allowance_required"])
            if amount <= 0:
                return {
                    "ok": True,
                    "study_dir": paths.root,
                    "granted": False,
                    "reason": "no recovery allowance is required",
                    "plan": plan,
                }
            existing = [
                row
                for row in database.recovery_budget_allowances(
                    runner.study_id, args.phase, include_revoked=True
                )
                if str(row.get("kind")) == "missing-baseline-prerequisite"
                and int(row.get("source_trial_id") or -1) == int(args.source_trial_id)
                and row.get("revoked_at") is None
            ]
            if existing:
                row = existing[-1]
                if abs(float(row.get("amount") or 0.0) - amount) > 1e-8:
                    raise AutotuneError(
                        "an active recovery allowance already exists with a different amount"
                    )
                return {
                    "ok": True,
                    "study_dir": paths.root,
                    "granted": False,
                    "already_exists": True,
                    "allowance": row,
                    "plan": plan,
                }
            allowance = database.grant_recovery_budget_allowance(
                runner.study_id,
                args.phase,
                kind="missing-baseline-prerequisite",
                source_trial_id=int(args.source_trial_id),
                amount=amount,
                reason=str(args.reason),
                evidence=plan,
            )
            return {
                "ok": True,
                "study_dir": paths.root,
                "granted": True,
                "allowance": allowance,
                "plan": plan,
            }
    if command == "recovery-budget-status":
        paths, _config = _load_existing(args.study_dir)
        with StudyDatabase(paths.database) as database:
            row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
            if row is None:
                raise AutotuneError("study database contains no study")
            phase_id = args.phase
            allowances = database.recovery_budget_allowances(
                str(row["id"]), phase_id, include_revoked=True
            )
            return {
                "ok": True,
                "study_dir": paths.root,
                "phase": phase_id,
                "allowances": allowances,
            }
    if command == "reconcile-study":
        source = args.study_dir.resolve()
        if args.output_copy is not None and args.apply_in_place:
            raise ValueError("choose --output-copy or --apply-in-place, not both")
        if args.output_copy is None and not args.apply_in_place:
            raise ValueError(
                "reconciliation is intentionally copy-first; provide --output-copy "
                "or explicitly pass --apply-in-place"
            )
        target = source
        if args.output_copy is not None:
            target = args.output_copy.resolve()
            if target.exists():
                raise ValueError(f"reconciliation output already exists: {target}")
            shutil.copytree(source, target, symlinks=True)
        paths, config = _load_existing(target)
        runner = StudyRunner(config, paths, dry_run=True)
        with StudyDatabase(paths.database) as database:
            report = runner.reconcile_derived_state(database)
        return {
            "ok": True,
            "source_study_dir": source,
            "study_dir": paths.root,
            "copy_created": target != source,
            "report": report,
        }
    if command == "extend-budget":
        if args.scope == "phase" and not args.phase:
            raise ValueError("--phase is required for a phase budget extension")
        if args.scope == "study" and args.phase:
            raise ValueError("--phase is invalid for a study budget extension")
        if not math.isfinite(float(args.amount)) or float(args.amount) <= 0:
            raise ValueError("--amount must be finite and positive")
        paths, config = _load_existing(args.study_dir)
        with StudyDatabase(paths.database) as database:
            study_row = database.connection.execute(
                "SELECT id FROM studies ORDER BY created_at LIMIT 1"
            ).fetchone()
            if study_row is None:
                raise AutotuneError("study database contains no study")
            study_id = str(study_row["id"])
            key = args.key or (
                "post42-"
                + json_fingerprint(
                    {
                        "scope": args.scope,
                        "phase": args.phase,
                        "amount": float(args.amount),
                        "reason": args.reason,
                    }
                )[:20]
            )
            row = database.grant_budget_extension(
                study_id,
                extension_key=key,
                scope=args.scope,
                phase_id=args.phase if args.scope == "phase" else None,
                amount=float(args.amount),
                protocol="post42-auditable-budget-extension-v1",
                reason=str(args.reason),
                evidence={
                    "config_fingerprint": config_fingerprint(config),
                    "original_config_unchanged": True,
                },
            )
            return {
                "ok": True,
                "study_dir": paths.root,
                "extension": row,
                "effective_study_budget": (
                    float(config.study.normalized_cost_budget)
                    + database.budget_extension_total(study_id, scope="study")
                ),
                "effective_phase_budget": (
                    (
                        float(config.phases[args.phase].normalized_cost_budget)
                        + database.budget_extension_total(
                            study_id, scope="phase", phase_id=args.phase
                        )
                    )
                    if args.scope == "phase" and args.phase in config.phases
                    else None
                ),
            }
    if command == "validate":
        paths, _ = _load_existing(args.study_dir)
        return _top_candidates(paths, args.top)
    if command == "report":
        paths, config = _load_existing(args.study_dir)
        return generate_report(config, paths.root)
    if command == "export":
        paths, config = _load_existing(args.study_dir)
        return export_profiles(config, paths.root)
    if command == "compare":
        return compare_studies(args.study_a, args.study_b)
    if command == "cleanup":
        paths, _ = _load_existing(args.study_dir)
        return cleanup_study_containers(paths)
    if command == "simulate":
        return asdict(run_simulation(trials=args.trials, seed=args.seed))
    raise AssertionError(command)


def _physical_phase_planning_cost(
    config: Any,
    fidelity: Fidelity,
    protocol_contracts: dict[str, Any] | None,
) -> tuple[float | None, float | None, str | None]:
    """Return complete physical candidate/sentinel reserves when contracts exist.

    llama-benchy's mandatory calibration, coherence, warmup, and probe requests
    depend on exact effective-template token counts.  A config-only doctor cannot
    safely invent those counts, so absence of resolved contracts is an explicit
    unavailable result rather than a fallback to logical evidence volume.
    """

    physical_cost = getattr(
        workload_costing,
        "normalized_fidelity_physical_cost",
        None,
    )
    workload_physical_cost = getattr(
        workload_costing,
        "normalized_workload_physical_cost",
        None,
    )
    protocol = str(
        getattr(workload_costing, "PHYSICAL_COST_PROTOCOL", "unavailable")
    )
    if not callable(physical_cost) or not callable(workload_physical_cost):
        return None, None, "the physical protocol-cost API is unavailable"
    if protocol_contracts is None:
        return (
            None,
            None,
            "exact tokenizer/chat-template protocol contracts are required before "
            f"{protocol} physical feasibility can be calculated",
        )
    try:
        candidate_cost = float(
            physical_cost(
                config,
                fidelity,
                protocol_contracts=protocol_contracts,
                trial_auxiliary_legs=tuple(
                    protocol_contracts.get("__trial_auxiliary__", ())
                ),
            )
        )
        sentinel_cost = 0.0
        if config.long_context_sentinel.enabled:
            sentinel = Workload(
                name="long-context-sentinel",
                prompt_tokens=config.long_context_sentinel.prompt_tokens,
                generation_tokens=config.long_context_sentinel.generation_tokens,
                weight=0.0,
                min_fidelity=fidelity,
                content_profile="long-document",
                workload_type="long_context_sentinel",
            )
            sentinel_contract = protocol_contracts.get(sentinel.name)
            if sentinel_contract is None:
                raise ValueError(
                    "a tokenizer-resolved long-context-sentinel protocol contract is required"
                )
            repetitions = max(1, config.benchmark.repetitions_for(fidelity))
            sentinel_cost = float(
                workload_physical_cost(
                    config,
                    fidelity,
                    sentinel,
                    protocol_contract=sentinel_contract,
                    reused_repetitions=repetitions - 1,
                )
            )
    except (KeyError, TypeError, ValueError) as exc:
        return None, None, f"physical protocol contracts are incomplete: {exc}"
    return candidate_cost, sentinel_cost, None


def _phase_budget_planning(
    config: Any,
    *,
    protocol_contracts: dict[str, Any] | None = None,
    protocol_contracts_by_phase: dict[str, dict[str, Any]] | None = None,
    physical_unavailable_reason: str | None = None,
    phase_budget_extensions: dict[str, float] | None = None,
    informational_only: bool = False,
) -> dict[str, Any]:
    phases: dict[str, Any] = {}
    for phase_name, phase_settings in config.phases.items():
        if not phase_settings.enabled:
            continue
        try:
            phase = PhaseName(phase_name)
        except ValueError:
            continue
        max_fidelity = PHASE_POLICIES[phase].max_fidelity
        full_fidelity_cost = normalized_fidelity_cost(config, max_fidelity)
        phase_contracts = (
            protocol_contracts_by_phase.get(phase_name)
            if protocol_contracts_by_phase is not None
            else protocol_contracts
        )
        physical_cost, physical_sentinel_cost, physical_error = (
            _physical_phase_planning_cost(
                config,
                max_fidelity,
                phase_contracts,
            )
        )
        if physical_error is not None and physical_unavailable_reason:
            physical_error = physical_unavailable_reason
        configured_budget = float(phase_settings.normalized_cost_budget)
        budget_extension = float(
            (phase_budget_extensions or {}).get(phase_name, 0.0)
        )
        # A non-positive configured phase budget means unconstrained; an extension
        # must not accidentally turn it into a finite cap.
        budget = (
            configured_budget + budget_extension
            if configured_budget > 0
            else configured_budget
        )
        early = phase_settings.early_stopping
        minimum_trials = (
            int(early.minimum_trials)
            if early is not None and early.enabled
            else 0
        )
        maximum_full_fidelity_trials = (
            math.floor((budget + 1e-12) / full_fidelity_cost)
            if budget > 0 and full_fidelity_cost > 0
            else None
        )
        full_fidelity_minimum_feasible = (
            True
            if minimum_trials <= 0 or maximum_full_fidelity_trials is None
            else maximum_full_fidelity_trials >= minimum_trials
        )
        baseline_sentinel_required = bool(
            config.long_context_sentinel.enabled
            and (
                config.long_context_sentinel.run_for_baseline
                or config.long_context_sentinel.run_for_new_incumbent
            )
        )
        challenger_sentinel_required = bool(
            config.long_context_sentinel.enabled
            and (
                config.long_context_sentinel.run_for_first_candidate_in_branch
                or config.long_context_sentinel.run_for_new_incumbent
            )
        )
        baseline_overhead = (
            physical_sentinel_cost
            if baseline_sentinel_required and physical_sentinel_cost is not None
            else (0.0 if physical_cost is not None else None)
        )
        challenger_overhead = (
            physical_sentinel_cost
            if challenger_sentinel_required and physical_sentinel_cost is not None
            else (0.0 if physical_cost is not None else None)
        )
        baseline_required = (
            physical_cost + float(baseline_overhead)
            if physical_cost is not None and baseline_overhead is not None
            else None
        )
        comparison_required = (
            2.0 * physical_cost
            + float(baseline_overhead)
            + float(challenger_overhead)
            if physical_cost is not None
            and baseline_overhead is not None
            and challenger_overhead is not None
            else None
        )
        baseline_feasible = (
            None
            if baseline_required is None
            else budget <= 0 or baseline_required <= budget + 1e-12
        )
        scientific_feasible = (
            None
            if comparison_required is None
            else budget <= 0 or comparison_required <= budget + 1e-12
        )
        maximum_physical_trials = (
            math.floor((budget + 1e-12) / physical_cost)
            if budget > 0 and physical_cost is not None and physical_cost > 0
            else (None if physical_cost is None or budget <= 0 else 0)
        )
        physical_minimum_feasible = (
            None
            if physical_cost is None
            else (
                True
                if minimum_trials <= 0 or maximum_physical_trials is None
                else maximum_physical_trials >= minimum_trials
            )
        )
        detail_warnings: list[str] = []
        detail: dict[str, Any] = {
            "ok": scientific_feasible is not False,
            "max_fidelity": int(max_fidelity),
            "cost_units": "normalized physical protocol tokens relative to logical F0",
            "physical_cost_protocol": getattr(
                workload_costing,
                "PHYSICAL_COST_PROTOCOL",
                None,
            ),
            "physical_cost_complete": physical_error is None,
            "physical_cost_unavailable_reason": physical_error,
            "full_fidelity_normalized_cost": full_fidelity_cost,
            "full_fidelity_logical_evidence_cost": full_fidelity_cost,
            "full_fidelity_physical_cost": physical_cost,
            "benchmark_protocol_overhead_included": physical_error is None,
            "configured_normalized_cost_budget": configured_budget,
            "normalized_cost_budget_extension": budget_extension,
            "effective_normalized_cost_budget": budget,
            "normalized_cost_budget": budget,
            "baseline_only_mandatory_overhead_physical_cost": baseline_overhead,
            "baseline_only_required_physical_cost": baseline_required,
            "baseline_only_feasible": baseline_feasible,
            "baseline_challenger_candidate_count": 2,
            "baseline_challenger_mandatory_overhead_physical_cost": (
                float(baseline_overhead) + float(challenger_overhead)
                if baseline_overhead is not None and challenger_overhead is not None
                else None
            ),
            "baseline_challenger_required_physical_cost": comparison_required,
            "baseline_challenger_scientific_feasible": scientific_feasible,
            "baseline_plus_challenger_required_physical_cost": comparison_required,
            "baseline_plus_challenger_feasible": scientific_feasible,
            "minimum_scientific_comparison_physical_cost": comparison_required,
            "scientific_purpose_feasible": scientific_feasible,
            "minimum_informative_trials": minimum_trials,
            "maximum_full_fidelity_trials_by_budget": maximum_full_fidelity_trials,
            "maximum_full_fidelity_trials_by_physical_budget": maximum_physical_trials,
            "full_fidelity_only_minimum_feasible": full_fidelity_minimum_feasible,
            "full_fidelity_only_minimum_feasibility_basis": (
                "historical logical evidence cost"
            ),
            "physical_full_fidelity_minimum_feasible": physical_minimum_feasible,
            "lower_fidelity_evidence_allowed": True,
        }
        if not full_fidelity_minimum_feasible:
            detail_warnings.append(
                "full-fidelity-only completion cannot satisfy the configured "
                "minimum informative trials within this phase budget; the phase "
                "must rely on lower-fidelity evidence and selective promotion"
            )
        if physical_error is not None:
            detail_warnings.append(physical_error)
        else:
            if physical_minimum_feasible is False:
                detail_warnings.append(
                    "the complete physical protocol cost cannot satisfy the configured "
                    "minimum informative trials within this phase budget"
                )
            if not scientific_feasible:
                if baseline_feasible:
                    detail_warnings.append(
                        "the phase budget can admit at most an orphan full-fidelity result; "
                        "it cannot fund a baseline plus protected challenger and mandatory overhead"
                    )
                else:
                    detail_warnings.append(
                        "the phase budget cannot fund even the full-fidelity baseline "
                        "with mandatory overhead, and therefore cannot make a scientific comparison"
                    )
        if detail_warnings:
            detail["warning"] = detail_warnings[0]
            detail["warnings"] = detail_warnings
        phases[phase_name] = detail
    static_ok = all(detail["ok"] for detail in phases.values())
    return {
        # For an existing study this is a conservative from-zero planning view.
        # Historical evidence and durable comparison reservations are evaluated by
        # StudyRunner at admission time, so static infeasibility is informational
        # rather than a reason for doctor to reject an otherwise safe resume.
        "ok": True if informational_only else static_ok,
        "blocking": not informational_only,
        "informational_only": informational_only,
        "static_plan_ok": static_ok,
        "physical_cost_complete": all(
            detail["physical_cost_complete"] for detail in phases.values()
        ),
        "scientific_purpose_feasible": (
            None
            if any(
                detail["scientific_purpose_feasible"] is None
                for detail in phases.values()
            )
            else all(
                detail["scientific_purpose_feasible"] for detail in phases.values()
            )
        ),
        "interpretation": (
            "informational conservative from-zero planning for an existing study; "
            "runtime incremental comparison feasibility is the blocking admission gate"
            if informational_only
            else "blocking static planning for a new/unstarted configuration"
        ),
        "phases": phases,
        "warnings": [
            {"phase": name, "warning": warning}
            for name, detail in phases.items()
            for warning in detail.get("warnings", [])
        ],
    }


def _resolved_phase_planning_contracts(
    config: Any,
    discovery: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    benchy_discovery = discovery["llama_benchy"]
    capabilities = BenchyCapabilities(
        executable=str(benchy_discovery["executable"]),
        version=str(benchy_discovery["version"]),
        help_text=str(benchy_discovery["help"]),
        flags=frozenset(benchy_discovery["flags"]),
        distribution_version=benchy_discovery.get("distribution_version"),
        package_location=benchy_discovery.get("package_location"),
        executable_version_output=str(
            benchy_discovery.get("executable_version_output", "")
        ),
        help_fingerprint=str(benchy_discovery.get("help_fingerprint", "")),
        source_commit=benchy_discovery.get("source_commit"),
    )
    adapter = BenchyAdapter(
        config.benchmark,
        capabilities,
        cache_evidence_policy=config.cached_workloads.evidence_policy,
    )
    tokenizer_policy = discovery.get("tokenizer_policy", {})
    tokenizer_path = tokenizer_policy.get("value") or tokenizer_policy.get(
        "local_snapshot"
    )
    if not tokenizer_path:
        raise ValueError("the study discovery has no immutable tokenizer path")
    result: dict[str, dict[str, Any]] = {}
    for phase_name, phase_settings in config.phases.items():
        if not phase_settings.enabled:
            continue
        try:
            fidelity = PHASE_POLICIES[PhaseName(phase_name)].max_fidelity
        except ValueError:
            continue
        contracts = resolve_benchmark_protocol_contracts(
            config,
            fidelity,
            discovery=discovery,
            benchy=adapter,
            tokenizer_path=tokenizer_path,
        )
        if config.long_context_sentinel.enabled:
            sentinel = Workload(
                name="long-context-sentinel",
                prompt_tokens=config.long_context_sentinel.prompt_tokens,
                generation_tokens=config.long_context_sentinel.generation_tokens,
                weight=0.0,
                min_fidelity=fidelity,
                content_profile="long-document",
                workload_type="long_context_sentinel",
            )
            sentinel_contract = resolve_benchmark_protocol_contracts(
                replace(config, workloads=(sentinel,)),
                fidelity,
                discovery=discovery,
                benchy=adapter,
                tokenizer_path=tokenizer_path,
            )[sentinel.name]
            contracts = {**contracts, sentinel.name: sentinel_contract}
        selected = [
            workload
            for workload in config.workloads
            if workload.min_fidelity <= fidelity
        ]
        trial_auxiliary = resolve_trial_auxiliary_protocol_legs(
            config,
            discovery=discovery,
            tokenizer_path=tokenizer_path,
            include_structured_sentinel=any(
                workload.content_profile == "code-json" for workload in selected
            ),
        )
        contracts = {**contracts, "__trial_auxiliary__": trial_auxiliary}
        result[phase_name] = contracts
    return result


def _latest_phase_comparison_feasibility(
    database: StudyDatabase,
    study_id: str,
    phase_id: str | None,
) -> dict[str, Any] | None:
    if phase_id is None:
        return None
    for event in reversed(database.list_events(study_id)):
        if event.get("event") != "phase_comparison_feasibility_evaluated":
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict) or payload.get("phase") != phase_id:
            continue
        return {"evaluated_at": event.get("created_at"), **payload}
    return None


def doctor(
    config_path: Path | None,
    study_dir: Path | None = None,
) -> dict[str, Any]:
    checks: dict[str, Any] = {
        "python": {"ok": sys.version_info >= (3, 11), "version": sys.version},
        "docker": {"ok": executable_exists("docker")},
    }
    if config_path:
        config = load_study_config(config_path)
        checks["model"] = {
            "ok": config.model.host_path.is_file(),
            "path": str(config.model.host_path),
        }
        checks["llama_benchy"] = {
            "ok": True,
            "executable": config.benchmark.executable,
        }
        checks["tokenizer"] = {
            "ok": config.tokenizer.source in {"huggingface", "local"},
            "configured": config.tokenizer.__dict__,
            "error": (
                None
                if config.tokenizer.source in {"huggingface", "local"}
                else "configure an explicit Hugging Face repository or local tokenizer path"
            ),
        }
        checks["phase_budget_planning"] = _phase_budget_planning(config)
        template = config.model.chat_template
        if template.mode == "external":
            mapped = _container_path_on_host(
                template.external_container_path,
                config.container.mounts,
            )
            checks["chat_template"] = {
                "ok": bool(mapped and mapped.is_file()),
                "container_path": template.external_container_path,
                "host_path": str(mapped) if mapped else None,
            }
        for device in config.container.devices:
            checks[f"device:{device}"] = {"ok": Path(device).exists()}
        for mount in config.container.mounts:
            checks[f"mount:{mount.source}"] = {
                "ok": mount.source.exists(),
                "read_only": mount.read_only,
            }
        if checks["docker"]["ok"]:
            image = DockerClient().command(["image", "inspect", config.llama_cpp.image], timeout=30)
            checks["image"] = {
                "ok": image.returncode == 0,
                "name": config.llama_cpp.image,
            }
        try:
            capabilities = BenchyAdapter.inspect(config.benchmark.executable)
            capability_model = benchmark_client_capability_model(capabilities)
            checks["llama_benchy"]["resolved_executable"] = capabilities.executable
            checks["llama_benchy"]["version"] = capabilities.version
            checks["llama_benchy"]["flags"] = len(capabilities.flags)
            checks["llama_benchy"]["capability_model"] = capability_model
            requirement = config.benchmark.version_requirement.strip()
            if not requirement:
                checks["llama_benchy"]["ok"] = False
                checks["llama_benchy"]["error"] = (
                    "benchmark.version_requirement is empty; discover and pin "
                    "the validated release or commit"
                )
            else:
                normalized = (
                    requirement
                    if any(char in requirement for char in "<>=!~")
                    else f"=={requirement}"
                )
                try:
                    validate_benchy_version(capabilities, normalized)
                except AutotuneError as exc:
                    checks["llama_benchy"]["ok"] = False
                    checks["llama_benchy"]["error"] = str(exc)
            required_latency_source = {
                "ttfr_ms": "ttfr",
                "e2e_ttft_ms": "e2e_ttft",
            }[config.objectives.latency.metric]
            capability_errors: list[str] = []
            if not capability_model["cache_protocol_support"]:
                capability_errors.append(
                    "installed report schema or CLI lacks the required cache protocol"
                )
            if required_latency_source not in capability_model["latency_metrics"]:
                capability_errors.append(
                    f"objective requires unavailable metric {required_latency_source}"
                )
            if (
                config.cached_workloads.evidence_policy
                in {"server_metrics", "server_logs", "strict_direct"}
                and not capability_model["direct_cache_telemetry_support"]
            ):
                capability_errors.append(
                    f"cache evidence policy {config.cached_workloads.evidence_policy!r} "
                    "is unsupported by the detected direct telemetry"
                )
            if capability_model["report_schema_error"]:
                capability_errors.append("llama-benchy report schema could not be inspected")
            if capability_errors:
                checks["llama_benchy"]["ok"] = False
                checks["llama_benchy"]["capability_errors"] = capability_errors
        except AutotuneError as exc:
            checks["llama_benchy"]["ok"] = False
            checks["llama_benchy"]["error"] = str(exc)
    if study_dir:
        paths, study_config = _load_existing(study_dir)
        checks["study"] = {"ok": True, "path": str(paths.root)}
        study_discovery: dict[str, Any] | None = None
        try:
            study_discovery = json.loads(paths.discovery.read_text(encoding="utf-8"))
            verification = verify_tokenizer_manifest(
                study_discovery.get("tokenizer_policy", {}),
                allow_library_version_change_with_identical_self_test=(
                    study_config.tokenizer.allow_library_version_change_with_identical_self_test
                ),
            )
            checks["study_tokenizer"] = {
                "ok": True,
                **verification,
            }
        except (OSError, ValueError, AutotuneError) as exc:
            checks["study_tokenizer"] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if study_discovery is not None:
            try:
                resolved_contracts = _resolved_phase_planning_contracts(
                    study_config,
                    study_discovery,
                )
                checks["phase_budget_planning"] = _phase_budget_planning(
                    study_config,
                    protocol_contracts_by_phase=resolved_contracts,
                )
            except (OSError, KeyError, TypeError, ValueError, AutotuneError) as exc:
                checks["phase_budget_planning"] = _phase_budget_planning(
                    study_config,
                    physical_unavailable_reason=(
                        "the immutable study protocol contracts could not be resolved: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                )
        else:
            checks.setdefault(
                "phase_budget_planning",
                _phase_budget_planning(
                    study_config,
                    physical_unavailable_reason=(
                        "study discovery is unavailable; exact physical feasibility "
                        "cannot be calculated"
                    ),
                ),
            )
        with StudyDatabase(paths.database) as database:
            study_row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
            if study_row:
                study_id = str(study_row["id"])
                phase_extensions = {
                    phase_name: database.budget_extension_total(
                        study_id,
                        scope="phase",
                        phase_id=phase_name,
                    )
                    for phase_name in study_config.phases
                }
                if study_discovery is not None:
                    try:
                        study_contracts = _resolved_phase_planning_contracts(
                            study_config,
                            study_discovery,
                        )
                        checks["phase_budget_planning"] = _phase_budget_planning(
                            study_config,
                            protocol_contracts_by_phase=study_contracts,
                            phase_budget_extensions=phase_extensions,
                            informational_only=True,
                        )
                    except (
                        OSError,
                        KeyError,
                        TypeError,
                        ValueError,
                        AutotuneError,
                    ) as exc:
                        checks["phase_budget_planning"] = _phase_budget_planning(
                            study_config,
                            physical_unavailable_reason=(
                                "the immutable study protocol contracts could not be resolved: "
                                f"{type(exc).__name__}: {exc}"
                            ),
                            phase_budget_extensions=phase_extensions,
                            informational_only=True,
                        )
                entries = database.schedule_entries(study_id, "confirmation")
                schedule_errors = validate_schedule(entries)
                running_stress = database.connection.execute(
                    """
                    SELECT stress.id, stress.trial_id, trial.status AS trial_status
                    FROM stress_runs AS stress
                    LEFT JOIN trials AS trial ON trial.id=stress.trial_id
                    WHERE stress.study_id=? AND stress.status='running'
                    """,
                    (study_id,),
                ).fetchall()
                stale = [
                    dict(row)
                    for row in running_stress
                    if row["trial_status"]
                    not in {
                        TrialStatus.PROPOSED.value,
                        TrialStatus.RUNNING.value,
                    }
                ]
                checks["study_schedule"] = {
                    "ok": not schedule_errors,
                    "entries": len(entries),
                    "errors": schedule_errors,
                }
                checks["study_stress_state"] = {
                    "ok": not stale,
                    "running": len(running_stress),
                    "stale": stale,
                }
                study = database.get_study(study_id) or {}
                active_phase = str(study.get("active_phase_id") or "") or None
                feasibility = _latest_phase_comparison_feasibility(
                    database,
                    study_id,
                    active_phase,
                )
                if feasibility is None:
                    checks["study_phase_comparison_feasibility"] = {
                        "ok": True,
                        "available": False,
                        "phase": active_phase,
                        "warning": (
                            "no runtime phase-comparison-feasibility snapshot exists; "
                            "optimize/resume will evaluate it before admitting new work"
                        ),
                    }
                else:
                    current_phase_extension = database.budget_extension_total(
                        study_id,
                        scope="phase",
                        phase_id=active_phase,
                    )
                    current_study_extension = database.budget_extension_total(
                        study_id,
                        scope="study",
                    )
                    budget_snapshot_current = (
                        float(feasibility.get("phase_budget_extension") or 0.0)
                        == current_phase_extension
                        and float(feasibility.get("study_budget_extension") or 0.0)
                        == current_study_extension
                    )
                    scientifically_feasible = bool(
                        feasibility.get("scientific_purpose_feasible")
                    )
                    checks["study_phase_comparison_feasibility"] = {
                        **feasibility,
                        "ok": scientifically_feasible and budget_snapshot_current,
                        "available": True,
                        "budget_snapshot_current": budget_snapshot_current,
                        "current_phase_budget_extension": current_phase_extension,
                        "current_study_budget_extension": current_study_extension,
                    }
    checks["ok"] = all(
        bool(value.get("ok")) for value in checks.values() if isinstance(value, dict)
    )
    return checks


def _container_path_on_host(
    container_path: str | None,
    mounts: tuple[Any, ...],
) -> Path | None:
    if not container_path:
        return None
    for mount in mounts:
        target = str(mount.target).rstrip("/")
        if container_path == target or container_path.startswith(target + "/"):
            return Path(mount.source) / container_path[len(target) :].lstrip("/")
    return None


def compare_studies(left: Path, right: Path) -> dict[str, Any]:
    left_paths, _ = _load_existing(left)
    right_paths, _ = _load_existing(right)
    a, b = _study_summary(left_paths), _study_summary(right_paths)
    best_a = a.get("best_qualified")
    best_b = b.get("best_qualified")
    signature_a = a.get("best_qualified_comparison_signature")
    signature_b = b.get("best_qualified_comparison_signature")
    delta = None
    if (
        best_a
        and best_b
        and best_a.get("score")
        and signature_a is not None
        and signature_a == signature_b
    ):
        delta = (float(best_b["score"]) / float(best_a["score"]) - 1) * 100
    return {
        "study_a": a,
        "study_b": b,
        "b_vs_a_percent": delta,
        "comparison_evidence_compatible": (
            signature_a is not None and signature_a == signature_b
        ),
    }


def cleanup_study_containers(paths: StudyPaths) -> dict[str, Any]:
    config = load_study_config(paths.configuration)
    study_id = slugify(config.study.name)
    client = DockerClient()
    with exclusive_file_lock(
        paths.run_lock,
        purpose=f"cleanup for study {study_id}",
    ):
        removed: list[str] = []
        refused: list[str] = []
        for container_id in client.list_owned(study_id):
            inspected = client.inspect(container_id)
            labels = inspected.get("Config", {}).get("Labels", {}) if inspected else {}
            trial_id = labels.get("ai.llama-autotune.trial")
            if not trial_id:
                refused.append(container_id)
                continue
            try:
                client.stop_and_remove(
                    container_id,
                    study_id=study_id,
                    trial_id=trial_id,
                    grace_seconds=min(30, config.safety.cleanup_timeout_seconds),
                )
                removed.append(container_id)
            except AutotuneError:
                refused.append(container_id)
        return {"removed": removed, "refused": refused}


def repair_study(
    study_dir: Path,
    *,
    apply: bool,
    close_active_phase: bool,
    reason: str,
) -> dict[str, Any]:
    paths, config = _load_existing(study_dir)
    study_id = slugify(config.study.name)
    if not apply:
        with StudyDatabase(paths.database) as database:
            return {
                "mode": "dry-run",
                "close_active_phase": close_active_phase,
                "reason": reason,
                "state": recovery_state(database, study_id),
                "note": "no database rows or evidence files were changed",
            }

    with exclusive_file_lock(
        paths.run_lock,
        purpose=f"stale lifecycle repair for study {study_id}",
    ):
        owned = DockerClient().list_owned(study_id)
        if owned:
            raise AutotuneError(
                "refusing lifecycle repair while managed containers still exist: "
                + ", ".join(owned)
            )
        stamp = utc_now().replace(":", "").replace("-", "").replace("+00:00", "Z")
        destination = paths.database.with_name(
            f"{paths.database.name}.before-post11-repair-{stamp}"
        )
        backup_database(paths.database, destination)
        with StudyDatabase(paths.database) as database:
            result = recover_stale_lifecycle(
                database,
                study_id,
                close_active_phase=close_active_phase,
                reason=reason,
            )
        result["database_backup"] = destination
        return result


def _load_existing(path: Path) -> tuple[StudyPaths, Any]:
    paths = StudyPaths(path.resolve())
    if not paths.database.is_file() or not paths.configuration.is_file():
        raise AutotuneError(f"not a study directory: {paths.root}")
    return paths, load_study_config(paths.configuration)


def _study_summary(paths: StudyPaths) -> dict[str, Any]:
    config = load_study_config(paths.configuration)
    with StudyDatabase(paths.database) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if not row:
            raise AutotuneError("study database contains no study")
        study_id = str(row["id"])
        summary = database.summary(study_id)
        if isinstance(summary.get("stress"), dict):
            stress_summary = summary["stress"]
            if stress_summary.get("required_near_full_cycles") is None:
                stress_summary["required_near_full_cycles"] = config.stress.near_full_cycles
                stress_summary["independent_gate_passed"] = (
                    int(stress_summary.get("near_full_successful", 0))
                    >= config.stress.near_full_cycles
                )
        trials = database.list_trials(study_id)
        all_metrics = [
            metric for trial in trials for metric in database.workload_metrics(int(trial["id"]))
        ]
        persisted_scored = [
            trial
            for trial in trials
            if isinstance(trial.get("score"), (int, float))
            and math.isfinite(float(trial["score"]))
            and trial.get("status")
            in {
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            }
        ]
        stale_score_trial_ids = [
            int(trial["id"])
            for trial in persisted_scored
            if dict(trial.get("resource", {})).get("score_protocol") != SCORE_PROTOCOL
        ]
        score_migration_required = bool(stale_score_trial_ids)
        scored = (
            []
            if score_migration_required
            else [
                trial
                for trial in persisted_scored
                if trial_comparison_signature(config, trial) is not None
            ]
        )
        incumbent_fidelity = max(
            (int(trial["fidelity"]) for trial in scored),
            default=None,
        )
        incumbent_lane = [
            trial
            for trial in scored
            if incumbent_fidelity is not None
            and int(trial["fidelity"]) == incumbent_fidelity
        ]
        incumbent = max(
            incumbent_lane,
            key=lambda trial: float(trial["score"]),
            default=None,
        )
        incumbent_signature = (
            trial_comparison_signature(config, incumbent) if incumbent else None
        )
        baselines = [
            trial
            for trial in incumbent_lane
            if isinstance(
                dict(trial.get("resource", {})).get("score_reference"), dict
            )
            and bool(
                dict(trial.get("resource", {}))["score_reference"].get(
                    "candidate_is_canonical_baseline"
                )
            )
        ]
        baseline = max(
            baselines,
            key=lambda trial: int(trial["id"]),
            default=None,
        )
        improvement = None
        if incumbent and baseline and float(baseline["score"]) != 0:
            improvement = (float(incumbent["score"]) / float(baseline["score"]) - 1) * 100
        success = {
            TrialStatus.COMPLETED.value,
            TrialStatus.PROMOTED.value,
            TrialStatus.PRUNED.value,
            TrialStatus.PROPOSED.value,
            TrialStatus.RUNNING.value,
            TrialStatus.SUPERSEDED.value,
        }
        failed = {
            status: count
            for status, count in summary.get("counts", {}).items()
            if status not in success
        }
        pending_finalists = sum(
            1
            for trial in trials
            if int(trial["fidelity"]) >= 3
            and (
                trial["status"]
                in {
                    TrialStatus.PROPOSED.value,
                    TrialStatus.RUNNING.value,
                }
                or not bool(trial.get("qualified"))
            )
        )
        fingerprints = {
            trial.get("candidate_fingerprint")
            for trial in trials
            if trial.get("candidate_fingerprint")
        }
        completed_fingerprints = {
            trial.get("candidate_fingerprint")
            for trial in trials
            if trial.get("candidate_fingerprint")
            and trial.get("status")
            in {
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            }
        }
        comparable_measured = [
            trial
            for trial in trials
            if trial.get("status")
            in {
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            }
            and trial_comparison_signature(config, trial) is not None
        ]
        ranking_fidelity = max(
            (int(trial["fidelity"]) for trial in comparable_measured),
            default=None,
        )
        ranking_trials = [
            trial
            for trial in comparable_measured
            if ranking_fidelity is not None
            and int(trial["fidelity"]) == ranking_fidelity
        ]
        ranking_ids = {int(trial["id"]) for trial in ranking_trials}
        rankings = (
            {}
            if score_migration_required
            else profile_rankings(
                config,
                ranking_trials,
                [metric for metric in all_metrics if int(metric["trial_id"]) in ranking_ids],
            )
        )
        incumbent_by_profile = {
            name: ranking.get("qualified_winner") or ranking.get("experimental_winner")
            for name, ranking in rankings.items()
        }
        active_phase = summary.get("study", {}).get("active_phase_id")
        phase_config = config.phases.get(str(active_phase)) if active_phase else None
        phase_threshold = max(
            config.optimizer.practical_improvement_percent / 100,
            (
                phase_config.early_stopping.minimum_relative_improvement
                if phase_config is not None and phase_config.early_stopping.enabled
                else 0.0
            ),
        )
        phase_count = database.phase_trial_count(study_id, str(active_phase)) if active_phase else 0
        phase_record_count = summary.get("phase_trial_counts", {}).get(str(active_phase), 0)
        minimum_trials = (
            int(phase_config.early_stopping.minimum_trials)
            if phase_config is not None and phase_config.early_stopping.enabled
            else 0
        )
        patience = (
            int(phase_config.early_stopping.patience_trials)
            if phase_config is not None
            and phase_config.early_stopping.enabled
            and phase_config.early_stopping.patience_trials > 0
            else int(config.optimizer.max_no_improvement_trials)
        )
        phase_trials = [
            trial
            for trial in trials
            if str(trial.get("phase_id")) == str(active_phase)
        ]
        lane_statistics = (
            {}
            if score_migration_required
            else convergence_lane_statistics(
                config,
                phase_trials,
                meaningful_fraction=phase_threshold,
            )
        )
        informative_trials = sum(
            int(lane.get("informative", 0)) for lane in lane_statistics.values()
        )
        since_improvement_by_evidence = {
            signature: int(lane.get("without_improvement", 0))
            for signature, lane in lane_statistics.items()
        }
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
        since_improvement = (
            int(tracking_lane.get("without_improvement", 0))
            if tracking_lane is not None
            else 0
        )
        minimum_trials_met = convergence_lane is not None
        patience_met = (
            convergence_lane is not None
            and int(convergence_lane.get("without_improvement", 0)) >= patience
        )
        best_qualified = max(
            (trial for trial in incumbent_lane if bool(trial.get("qualified"))),
            key=lambda trial: float(trial["score"]),
            default=None,
        )
        branch_gaps = _mandatory_branch_gaps(paths, config, trials)
        summary.update(
            {
                "current_phase": summary.get("study", {}).get("active_phase_id"),
                "score_protocol": SCORE_PROTOCOL,
                "comparison_evidence_protocol": COMPARISON_EVIDENCE_PROTOCOL,
                "convergence_evidence_protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
                "score_protocol_valid": not score_migration_required,
                "score_migration_required": score_migration_required,
                "stale_score_trial_ids": stale_score_trial_ids,
                "current_incumbent": incumbent,
                "current_incumbent_comparison_signature": incumbent_signature,
                "best_qualified": best_qualified,
                "best_qualified_comparison_signature": (
                    trial_comparison_signature(config, best_qualified)
                    if best_qualified
                    else None
                ),
                "improvement_over_baseline_percent": improvement,
                "trials_since_meaningful_improvement": since_improvement,
                "trials_since_meaningful_improvement_by_evidence": (
                    since_improvement_by_evidence
                ),
                "failed_trials_by_category": failed,
                "completed_trials": summary.get("counts", {}).get(
                    TrialStatus.COMPLETED.value,
                    0,
                ),
                "pruned_trials": summary.get("counts", {}).get(
                    TrialStatus.PRUNED.value,
                    0,
                ),
                "promoted_trials": summary.get("counts", {}).get(
                    TrialStatus.PROMOTED.value,
                    0,
                ),
                "reused_trials": sum(summary.get("reuse", {}).values()),
                "duplicate_trials_avoided": summary.get("reuse", {}).get(
                    "exact_duplicate_avoided",
                    0,
                ),
                "pending_finalist_validations": pending_finalists,
                "estimated_search_coverage": {
                    "unique_candidates": len(fingerprints),
                    "observed_fidelity_levels": len(summary.get("fidelity_distribution", {})),
                    "note": (
                        "coverage is descriptive; no precise completion-time estimate is claimed"
                    ),
                },
                "completed_unique_candidates": len(completed_fingerprints),
                "current_incumbent_by_profile": incumbent_by_profile,
                "phase_stop_condition_progress": {
                    "phase": active_phase,
                    "completed_or_attempted_trials": phase_count,
                    "informative_trials": informative_trials,
                    "all_phase_trial_records": phase_record_count,
                    "maximum_trials": (
                        phase_config.max_trials
                        if phase_config and phase_config.max_trials > 0
                        else None
                    ),
                    "trials_since_meaningful_improvement": since_improvement,
                    "minimum_informative_trials": minimum_trials,
                    "early_stopping_patience": patience,
                    "minimum_trials_met": minimum_trials_met,
                    "patience_met": patience_met,
                    "mandatory_branch_coverage_met": (
                        None if branch_gaps is None else not branch_gaps
                    ),
                    "mandatory_branch_gaps": branch_gaps or [],
                    "mandatory_branch_coverage_observable": branch_gaps is not None,
                    "ready": (
                        minimum_trials_met
                        and patience_met
                        and branch_gaps is not None
                        and not branch_gaps
                    ),
                },
                "pause_reason": summary.get("study", {}).get("stop_reason"),
            }
        )
        telemetry = capture_telemetry()
        summary["gpu_availability"] = {
            "state": gpu_state(telemetry),
            "active_processes": active_gpu_pids(telemetry),
        }
        active_seconds = database.active_runtime_seconds(study_id)
        wall_budget_seconds = config.study.wall_time_budget_hours * 3600
        normalized = float(
            database.effective_cost_breakdown(study_id, config)["physical_compute_cost"]
        )
        study_budget_extension = database.budget_extension_total(
            study_id,
            scope="study",
        )
        effective_study_budget = (
            float(config.study.normalized_cost_budget) + study_budget_extension
        )
        phase_budget_extension = (
            database.budget_extension_total(
                study_id,
                scope="phase",
                phase_id=str(active_phase),
            )
            if active_phase
            else 0.0
        )
        phase_recovery_allowance = (
            database.recovery_budget_allowance_total(study_id, str(active_phase))
            if active_phase
            else 0.0
        )
        configured_phase_budget = (
            float(phase_config.normalized_cost_budget)
            if phase_config is not None and phase_config.normalized_cost_budget > 0
            else None
        )
        summary["budget"] = {
            "normalized_cost_consumed": normalized,
            "normalized_cost_budget": config.study.normalized_cost_budget,
            "normalized_cost_budget_extension": study_budget_extension,
            "effective_normalized_cost_budget": effective_study_budget,
            "normalized_cost_remaining": max(
                0.0,
                effective_study_budget - normalized,
            ),
            "phase": active_phase,
            "phase_normalized_cost_budget": configured_phase_budget,
            "phase_normalized_cost_budget_extension": phase_budget_extension,
            "phase_recovery_budget_allowance": phase_recovery_allowance,
            "phase_effective_normalized_cost_budget": (
                configured_phase_budget
                + phase_budget_extension
                + phase_recovery_allowance
                if configured_phase_budget is not None
                else None
            ),
            "budget_extensions": database.budget_extensions(study_id),
            "active_runtime_seconds": active_seconds,
            "wall_time_budget_hours": config.study.wall_time_budget_hours,
            "wall_time_remaining_seconds": max(
                0.0,
                wall_budget_seconds - active_seconds,
            ),
            "budget_is_maximum": True,
            "note": "the optimizer may stop early when confidence or coverage is sufficient",
        }
        phase_comparison_feasibility = _latest_phase_comparison_feasibility(
            database,
            study_id,
            str(active_phase) if active_phase else None,
        )
        if phase_comparison_feasibility is not None:
            phase_comparison_feasibility["budget_snapshot_current"] = (
                float(
                    phase_comparison_feasibility.get("phase_budget_extension") or 0.0
                )
                == phase_budget_extension
                and float(
                    phase_comparison_feasibility.get("study_budget_extension") or 0.0
                )
                == study_budget_extension
            )
            summary["phase_comparison_feasibility"] = phase_comparison_feasibility
        return summary


def _phase_outcome(paths: StudyPaths, phase_id: str) -> dict[str, Any]:
    successful_statuses = {
        TrialStatus.COMPLETED.value,
        TrialStatus.PROMOTED.value,
        TrialStatus.PRUNED.value,
    }
    nonterminal_statuses = {
        TrialStatus.PROPOSED.value,
        TrialStatus.RUNNING.value,
        TrialStatus.SUPERSEDED.value,
    }
    with StudyDatabase(paths.database) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if not row:
            raise AutotuneError("study database contains no study")
        study_id = str(row["id"])
        trials = [
            trial
            for trial in database.list_trials(study_id)
            if str(trial.get("phase_id")) == phase_id
        ]
        counts: dict[str, int] = {}
        for trial in trials:
            status = str(trial.get("status"))
            counts[status] = counts.get(status, 0) + 1
        successful = sum(counts.get(status, 0) for status in successful_statuses)
        failed = sum(
            count
            for status, count in counts.items()
            if status not in successful_statuses and status not in nonterminal_statuses
        )
        phase = next(
            (item for item in database.list_phases(study_id) if str(item.get("id")) == phase_id),
            None,
        )
    return {
        "phase": phase_id,
        "ok": not (failed > 0 and successful == 0),
        "successful_trials": successful,
        "failed_trials": failed,
        "trial_status_counts": counts,
        "phase_status": phase.get("status") if phase else None,
        "phase_stop_reason": phase.get("stop_reason") if phase else None,
    }


def _top_candidates(paths: StudyPaths, limit: int) -> dict[str, Any]:
    with StudyDatabase(paths.database) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if not row:
            raise AutotuneError("study database contains no study")
        trials = database.list_trials(
            str(row["id"]),
            statuses=[TrialStatus.COMPLETED, TrialStatus.PROMOTED],
        )
    trials = [trial for trial in trials if trial.get("score") is not None]
    trials.sort(key=lambda trial: float(trial["score"]), reverse=True)
    return {"candidates": trials[: max(1, limit)]}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _search_status(paths: StudyPaths) -> dict[str, Any]:
    config = load_study_config(paths.configuration)
    executed_statuses = {
        TrialStatus.COMPLETED.value,
        TrialStatus.PROMOTED.value,
        TrialStatus.PRUNED.value,
        TrialStatus.OOM.value,
        TrialStatus.THERMAL_VIOLATION.value,
        TrialStatus.RESOURCE_VIOLATION.value,
        TrialStatus.CORRECTNESS_FAILURE.value,
        TrialStatus.REQUEST_TIMEOUT.value,
        TrialStatus.HTTP_FAILURE.value,
        TrialStatus.BENCHMARK_TOOL_FAILURE.value,
    }
    with StudyDatabase(paths.database) as database:
        row = database.connection.execute("SELECT id FROM studies LIMIT 1").fetchone()
        if row is None:
            raise ValueError("study database contains no study")
        study_id = str(row["id"])
        trials = [
            trial for trial in database.list_trials(study_id)
            if str(trial.get("status")) in executed_statuses
        ]

    parameter_names = (
        "split_mode",
        "gpu_subset",
        "tensor_split",
        "batch_size",
        "ubatch_size",
        "threads",
        "threads_batch",
        "gpu_layers",
        "cache_type_k",
        "cache_type_v",
        "flash_attention",
        "poll",
        "poll_batch",
        "gpu_max_hw_queues",
        "mtp_enabled",
        "mtp_draft_tokens",
        "mtp_min_tokens",
        "mtp_p_split",
        "mtp_p_min",
        "mtp_draft_device",
        "mtp_draft_gpu_layers",
        "mtp_draft_cache_type_k",
        "mtp_draft_cache_type_v",
    )

    def key(value: Any) -> str:
        return json.dumps(_jsonable(value), sort_keys=True, ensure_ascii=False)

    coverage: dict[str, Any] = {}
    for name in parameter_names:
        counts: Counter[str] = Counter()
        rendered: dict[str, Any] = {}
        for trial in trials:
            parameters = trial.get("parameters") or {}
            if not isinstance(parameters, dict) or name not in parameters:
                continue
            value = parameters[name]
            token = key(value)
            counts[token] += 1
            rendered[token] = value
        if counts:
            def sort_value(token: str) -> tuple[int, Any]:
                item = rendered[token]
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    return (0, float(item))
                if isinstance(item, str):
                    return (1, item)
                return (2, token)

            ordered = sorted(counts, key=sort_value)
            coverage[name] = {
                "unique_count": len(counts),
                "values": [
                    {"value": rendered[token], "trials": counts[token]} for token in ordered
                ],
            }

    mtp_names = (
        "mtp_enabled",
        "mtp_draft_tokens",
        "mtp_min_tokens",
        "mtp_p_split",
        "mtp_p_min",
        "mtp_draft_device",
        "mtp_draft_gpu_layers",
        "mtp_draft_cache_type_k",
        "mtp_draft_cache_type_v",
    )
    mtp_varied = any(coverage.get(name, {}).get("unique_count", 0) > 1 for name in mtp_names)

    adaptive: dict[str, Any] = {}
    if paths.adaptive_search.is_file():
        try:
            value = json.loads(paths.adaptive_search.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                adaptive = value
        except (OSError, json.JSONDecodeError):
            adaptive = {}

    queue: dict[str, Any] = {}
    queue_path = paths.root / "optimizer-queue-priority.json"
    if queue_path.is_file():
        try:
            value = json.loads(queue_path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                queue = value
        except (OSError, json.JSONDecodeError):
            queue = {}

    return {
        "kind": "search_status",
        "study_id": study_id,
        "executed_trials": len(trials),
        "coverage": coverage,
        "mtp_configuration_varied": mtp_varied,
        "adaptive_search": adaptive,
        "queue_front": queue.get("front", []),
        "gpu_topology": {
            "policy": config.gpu_topology.policy,
            "devices": list(config.gpu_topology.devices),
            "expected_physical_ids": list(config.gpu_topology.expected_physical_ids),
            "allow_reordering": config.gpu_topology.allow_reordering,
            "split_modes": list(config.gpu_topology.split_modes),
            "tune_tensor_split": config.gpu_topology.tune_tensor_split,
            "minimum_tensor_split_share": config.gpu_topology.minimum_tensor_split_share,
            "tune_main_gpu": config.gpu_topology.tune_main_gpu,
            "tune_mtp_draft_device": config.gpu_topology.tune_mtp_draft_device,
        },
        "search_filters": {
            "include_parameters": list(config.search.include_parameters),
            "exclude_parameters": list(config.search.exclude_parameters),
        },
    }


def _format_search_status(value: dict[str, Any]) -> str:
    lines = [
        "LLAMA-AUTOTUNE — TESTED SPACE + ADAPTIVE SEARCH",
        "",
        f"Uitgevoerde benchmarktrials: {value.get('executed_trials', 0)}",
        f"MTP-configuratie gevarieerd: {'ja' if value.get('mtp_configuration_varied') else 'nee'}",
    ]
    topology = value.get("gpu_topology") or {}
    if topology.get("policy") == "fixed":
        devices = ",".join(str(item) for item in topology.get("devices", []))
        lines.extend([
            f"GPU-topologie: fixed [{devices}] (reorder={'ja' if topology.get('allow_reordering') else 'nee'})",
            "Tensor-split tuning: "
            + ("aan" if topology.get("tune_tensor_split") else "uit"),
        ])
    lines.extend(["", "WERKELIJK GETESTE WAARDEN"])
    coverage = value.get("coverage") or {}
    for name, model in coverage.items():
        values = model.get("values", []) if isinstance(model, dict) else []
        rendered = ", ".join(
            f"{item.get('value')} ({item.get('trials')}x)"
            for item in values
            if isinstance(item, dict)
        )
        lines.append(f"  {name}: {rendered}")

    adaptive = value.get("adaptive_search") or {}
    dimensions = adaptive.get("dimensions", []) if isinstance(adaptive, dict) else []
    learned = [item for item in dimensions if isinstance(item, dict) and item.get("observations")]
    lines.extend(["", f"ADAPTIVE LEARNING ({len(learned)} slices)"])
    if not learned:
        lines.append("  Nog geen post22 adaptive observations.")
    for item in learned:
        next_model = item.get("next") or {}
        next_text = (
            f" | next={next_model.get('value')} ({next_model.get('reason')})"
            if isinstance(next_model, dict) and next_model.get("value") is not None
            else ""
        )
        observations = ", ".join(
            f"{obs.get('value')}→{float(obs.get('median_utility')):.4g}"
            for obs in item.get("observations", [])
            if isinstance(obs, dict) and isinstance(obs.get("median_utility"), (int, float))
        )
        lines.append(
            f"  {item.get('parameter')}[{item.get('lane', 'balanced')}]: "
            f"{observations} | best={item.get('best_value')}{next_text}"
        )

    queue = value.get("queue_front") or []
    if queue:
        lines.extend(["", "QUEUE FRONT"])
        for index, candidate in enumerate(queue[:8], 1):
            if not isinstance(candidate, dict):
                continue
            parameters = candidate.get("parameters") or {}
            lines.append(
                f"  {index:02d}. F{candidate.get('fidelity')} {candidate.get('reason')} "
                f"parent={candidate.get('parent_trial_id')} "
                f"split={parameters.get('split_mode')} "
                f"batch={parameters.get('batch_size')}/{parameters.get('ubatch_size')} "
                f"mtp_n={parameters.get('mtp_draft_tokens')} "
                f"mtp_p={parameters.get('mtp_p_split')}"
            )
    return "\n".join(lines)


def _format_parameter_status(value: dict[str, Any]) -> str:
    counts = value.get("counts") or {}
    lines = [
        "LLAMA-AUTOTUNE — CAPABILITY-DERIVED A-Z PARAMETER AUDIT",
        "",
        f"llama-server SHA256:       {value.get('binary_sha256') or 'unknown'}",
        f"Raw flags:                 {value.get('raw_flags', 0)}",
        f"Semantische groepen:       {value.get('semantic_groups', 0)}",
        f"Actieve search-dimensies:  {value.get('active_search_dimensions', 0)}",
        f"Adaptive:                  {counts.get('adaptive', 0)}",
        f"Conditional:               {counts.get('conditional', 0)}",
        f"Guarded:                   {counts.get('guarded', 0)}",
        f"Immutable:                 {counts.get('immutable', 0)}",
        f"Excluded:                  {counts.get('excluded', 0)}",
        f"Unclassified:              {value.get('unclassified', 0)}",
        f"Fail-closed audit:         {value.get('fail_closed')}",
        "",
        "ACTIEVE SEARCH-DIMENSIES",
    ]
    for item in value.get("search_dimensions", []):
        if not isinstance(item, dict):
            continue
        bounds = ""
        if item.get("lower_bound") is not None:
            bounds = (
                f" bounds=[{item.get('lower_bound')},{item.get('upper_bound')}] "
                f"q={item.get('quantum')}"
            )
        lines.append(
            f"  {item.get('name')}: {item.get('kind')} flag={item.get('runtime_flag')} "
            f"default={item.get('default')}{bounds} values={item.get('values')}"
        )
    lines.extend(["", "GUARDED / IMMUTABLE / EXCLUDED AUDIT"])
    for item in value.get("parameters", []):
        if not isinstance(item, dict) or item.get("search_dimension"):
            continue
        lines.append(
            f"  {item.get('canonical')}: {item.get('disposition')} — {item.get('reason')}"
        )
    return "\\n".join(lines)


def _human(value: Any) -> str:
    if isinstance(value, dict) and value.get("kind") == "compact_progress":
        return format_progress(value)
    if isinstance(value, dict) and value.get("kind") == "search_status":
        return _format_search_status(value)
    if isinstance(value, dict) and value.get("kind") == "parameter_status":
        return _format_parameter_status(value)
    return json.dumps(_jsonable(value), indent=2, sort_keys=True, ensure_ascii=False)
