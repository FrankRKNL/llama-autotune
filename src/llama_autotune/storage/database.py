from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..optimizer.schedule import ScheduledExecution
from ..phases import PHASE_POLICIES, PhaseName
from ..types import Candidate, ProposalReason, TrialOutcome, TrialStatus, WorkloadMetrics
from ..util import (
    atomic_write_text,
    canonical_json,
    chunked_file_fingerprint,
    json_fingerprint,
    utc_now,
)

SCHEMA_VERSION = 9

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS studies (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        status TEXT NOT NULL,
        config_json TEXT NOT NULL,
        config_fingerprint TEXT NOT NULL,
        environment_fingerprint TEXT,
        stop_reason TEXT,
        active_runtime_seconds REAL NOT NULL DEFAULT 0,
        active_phase_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS phases (
        study_id TEXT NOT NULL REFERENCES studies(id),
        id TEXT NOT NULL,
        rank INTEGER NOT NULL,
        status TEXT NOT NULL,
        max_fidelity INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        started_at TEXT,
        ended_at TEXT,
        updated_at TEXT NOT NULL,
        stop_reason TEXT,
        active_runtime_seconds REAL NOT NULL DEFAULT 0,
        PRIMARY KEY(study_id, id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS environment_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        captured_at TEXT NOT NULL,
        kind TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        snapshot_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS trials (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT,
        status TEXT NOT NULL,
        fidelity INTEGER NOT NULL,
        proposal_reason TEXT NOT NULL,
        parent_trial_id INTEGER REFERENCES trials(id),
        diagnostic_only INTEGER NOT NULL DEFAULT 0,
        parameters_json TEXT NOT NULL,
        parameters_fingerprint TEXT NOT NULL,
        candidate_fingerprint TEXT,
        configuration_fingerprint TEXT,
        environment_fingerprint TEXT,
        model_fingerprint TEXT,
        llama_cpp_fingerprint TEXT,
        docker_image_fingerprint TEXT,
        benchmark_definition_fingerprint TEXT,
        promotion_status TEXT NOT NULL DEFAULT 'none',
        source_of_suggestion TEXT,
        optimizer_generation INTEGER NOT NULL DEFAULT 0,
        schedule_target_repetitions INTEGER,
        randomization_block INTEGER,
        proposed_at TEXT NOT NULL,
        started_at TEXT,
        ended_at TEXT,
        score REAL,
        qualified INTEGER NOT NULL DEFAULT 0,
        error_class TEXT,
        error_message TEXT,
        resource_json TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS trials_study_status
    ON trials(study_id, status, fidelity)
    """,
    """
    CREATE TABLE IF NOT EXISTS workload_metrics (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trial_id INTEGER NOT NULL REFERENCES trials(id) ON DELETE CASCADE,
        workload TEXT NOT NULL,
        repetition INTEGER NOT NULL DEFAULT 0,
        measurement_runs INTEGER NOT NULL DEFAULT 1,
        source_trial_id INTEGER REFERENCES trials(id),
        reused INTEGER NOT NULL DEFAULT 0,
        benchmark_definition_fingerprint TEXT,
        prompt_tokens_requested INTEGER NOT NULL,
        prompt_tokens_actual INTEGER,
        generated_tokens INTEGER,
        prompt_tps REAL,
        generation_tps REAL,
        ttfr_ms REAL,
        estimated_prompt_processing_ms REAL,
        ttft_ms REAL,
        e2e_ttft_ms REAL,
        prompt_processing_ms REAL,
        generation_duration_ms REAL,
        total_request_latency_ms REAL,
        inter_token_latency_mean_ms REAL,
        inter_token_latency_p50_ms REAL,
        inter_token_latency_p95_ms REAL,
        total_tokens_per_second REAL,
        e2e_ms REAL,
        inter_token_ms REAL,
        mtp_proposed INTEGER,
        mtp_accepted INTEGER,
        correctness_passed INTEGER NOT NULL,
        correctness_failure_reason TEXT,
        metric_schema_version INTEGER,
        parser_version TEXT,
        source_metric_name TEXT,
        raw_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workload_definitions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        name TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        definition_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(study_id, fingerprint)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workload_executions (
        execution_id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER NOT NULL REFERENCES trials(id),
        phase_id TEXT NOT NULL,
        candidate_fingerprint TEXT NOT NULL,
        workload_definition_fingerprint TEXT NOT NULL,
        benchmark_environment_fingerprint TEXT NOT NULL,
        fidelity_requested INTEGER NOT NULL,
        repetition_index INTEGER NOT NULL,
        randomization_block INTEGER NOT NULL DEFAULT 0,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        status TEXT NOT NULL,
        raw_artifact_path TEXT,
        prompt_tokens_requested INTEGER NOT NULL,
        prompt_tokens_actual INTEGER,
        generation_tokens_requested INTEGER NOT NULL,
        generation_tokens_actual INTEGER,
        prompt_tps REAL,
        generation_tps REAL,
        ttfr_ms REAL,
        estimated_prompt_processing_ms REAL,
        ttft_ms REAL,
        e2e_ttft_ms REAL,
        prompt_processing_ms REAL,
        generation_duration_ms REAL,
        total_request_latency_ms REAL,
        inter_token_latency_mean_ms REAL,
        inter_token_latency_p50_ms REAL,
        inter_token_latency_p95_ms REAL,
        total_tokens_per_second REAL,
        correctness_passed INTEGER,
        correctness_failure_reason TEXT,
        peak_ram_mib REAL,
        ram_before_mib REAL,
        ram_after_mib REAL,
        peak_vram_by_gpu_json TEXT,
        vram_before_by_gpu_json TEXT,
        vram_after_by_gpu_json TEXT,
        temperature_by_gpu_json TEXT,
        temperature_before_by_gpu_json TEXT,
        temperature_after_by_gpu_json TEXT,
        peak_temperature_by_gpu_json TEXT,
        clocks_by_gpu_json TEXT,
        clock_before_by_gpu_json TEXT,
        clock_after_by_gpu_json TEXT,
        minimum_clock_by_gpu_json TEXT,
        average_clock_by_gpu_json TEXT,
        gpu_utilization_summary_json TEXT,
        cpu_utilization_summary_json TEXT,
        power_summary_json TEXT,
        contamination_status TEXT NOT NULL DEFAULT 'clean',
        contamination_reason TEXT,
        excluded_sample_reason TEXT,
        source_metric_names_json TEXT,
        metric_schema_version INTEGER,
        parser_version TEXT,
        source_metric_name TEXT,
        cache_evidence_json TEXT,
        raw_telemetry_artifact TEXT,
        server_log_artifact TEXT,
        raw_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS workload_execution_completed_unique
    ON workload_executions(
        study_id, candidate_fingerprint, workload_definition_fingerprint,
        benchmark_environment_fingerprint, repetition_index
    ) WHERE status='completed'
    """,
    """
    CREATE INDEX IF NOT EXISTS workload_execution_compatibility
    ON workload_executions(
        study_id, candidate_fingerprint, workload_definition_fingerprint,
        benchmark_environment_fingerprint, status
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workload_aggregates (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        candidate_fingerprint TEXT NOT NULL,
        workload_definition_fingerprint TEXT NOT NULL,
        benchmark_environment_fingerprint TEXT NOT NULL,
        computed_at TEXT NOT NULL,
        sample_count INTEGER NOT NULL,
        raw_aggregate_json TEXT NOT NULL,
        filtered_aggregate_json TEXT NOT NULL,
        outlier_policy TEXT NOT NULL,
        UNIQUE(
            study_id, candidate_fingerprint, workload_definition_fingerprint,
            benchmark_environment_fingerprint
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS qualification_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        qualification_state TEXT NOT NULL,
        passed INTEGER NOT NULL,
        historical INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        evidence_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tokenizer_manifests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT REFERENCES studies(id),
        created_at TEXT NOT NULL,
        manifest_fingerprint TEXT NOT NULL,
        manifest_json TEXT NOT NULL,
        UNIQUE(study_id, manifest_fingerprint)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stress_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT,
        status TEXT NOT NULL,
        report_path TEXT,
        summary_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stress_samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        stress_run_id INTEGER NOT NULL REFERENCES stress_runs(id) ON DELETE CASCADE,
        restart_cycle INTEGER NOT NULL,
        request_cycle INTEGER NOT NULL,
        captured_at TEXT NOT NULL,
        stable_checkpoint INTEGER NOT NULL DEFAULT 0,
        ram_mib REAL,
        vram_by_gpu_json TEXT,
        temperature_by_gpu_json TEXT,
        clocks_by_gpu_json TEXT,
        throughput REAL,
        request_succeeded INTEGER NOT NULL,
        evidence_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS phase_schedules (
        schedule_id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        randomization_block INTEGER NOT NULL,
        sequence_position INTEGER NOT NULL,
        trial_id INTEGER REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        workload_definition_fingerprint TEXT NOT NULL,
        repetition_index INTEGER NOT NULL,
        schedule_reason TEXT NOT NULL,
        seed INTEGER NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        created_at TEXT NOT NULL,
        started_at TEXT,
        completed_at TEXT,
        UNIQUE(study_id, phase_id, sequence_position),
        UNIQUE(
            study_id, phase_id, candidate_fingerprint,
            workload_definition_fingerprint, repetition_index, schedule_reason
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS phase_schedules_pending
    ON phase_schedules(study_id, phase_id, status, sequence_position)
    """,
    """
    CREATE TABLE IF NOT EXISTS sentinel_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        sentinel_reason TEXT NOT NULL,
        sentinel_scheduled INTEGER NOT NULL,
        sentinel_completed INTEGER NOT NULL DEFAULT 0,
        sentinel_result_fingerprint TEXT,
        status TEXT NOT NULL,
        evidence_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        completed_at TEXT,
        UNIQUE(study_id, candidate_fingerprint, sentinel_reason)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tokenizer_resume_verifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        verified_at TEXT NOT NULL,
        compatibility TEXT NOT NULL,
        manifest_fingerprint TEXT,
        evidence_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS stress_cycle_results (
        cycle_id INTEGER PRIMARY KEY AUTOINCREMENT,
        stress_run_id INTEGER NOT NULL REFERENCES stress_runs(id) ON DELETE CASCADE,
        restart_index INTEGER NOT NULL,
        cycle_index INTEGER NOT NULL,
        cycle_type TEXT NOT NULL,
        attempted INTEGER NOT NULL,
        request_succeeded INTEGER NOT NULL,
        correctness_passed INTEGER NOT NULL,
        target_prompt_tokens INTEGER,
        actual_prompt_tokens INTEGER,
        generation_tokens INTEGER,
        near_full_qualification_passed INTEGER NOT NULL,
        contamination_status TEXT NOT NULL DEFAULT 'clean',
        failure_reason TEXT,
        telemetry_artifact TEXT,
        server_log_artifact TEXT,
        evidence_json TEXT NOT NULL DEFAULT '{}',
        completed_at TEXT NOT NULL,
        UNIQUE(stress_run_id, restart_index, cycle_index)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS phase_budgets (
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        configured_json TEXT NOT NULL,
        consumed_json TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY(study_id, phase_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS recovery_budget_allowances (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        source_trial_id INTEGER REFERENCES trials(id),
        amount REAL NOT NULL,
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL,
        revoked_at TEXT,
        evidence_json TEXT NOT NULL DEFAULT '{}',
        UNIQUE(study_id, phase_id, kind, source_trial_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS phase_stop_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        reason TEXT NOT NULL,
        evidence_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS artifacts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trial_id INTEGER REFERENCES trials(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        path TEXT NOT NULL,
        sha256 TEXT,
        size_bytes INTEGER,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS artifacts_trial_path
    ON artifacts(trial_id, path)
    """,
    """
    CREATE TABLE IF NOT EXISTS reuse_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        source_trial_id INTEGER NOT NULL REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        fidelity INTEGER NOT NULL,
        kind TEXT NOT NULL,
        created_at TEXT NOT NULL,
        detail_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS events (
        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER REFERENCES trials(id),
        created_at TEXT NOT NULL,
        event TEXT NOT NULL,
        payload_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workload_evidence_classifications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        execution_id INTEGER NOT NULL REFERENCES workload_executions(execution_id),
        protocol TEXT NOT NULL,
        source_fingerprint TEXT NOT NULL,
        classification TEXT NOT NULL,
        semantic_valid INTEGER NOT NULL,
        source_artifact TEXT,
        evidence_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(study_id, execution_id, protocol, source_fingerprint)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS workload_evidence_classification_latest
    ON workload_evidence_classifications(study_id, execution_id, id DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS trial_cost_accounting (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER NOT NULL REFERENCES trials(id),
        phase_id TEXT NOT NULL,
        protocol TEXT NOT NULL,
        event_key TEXT NOT NULL,
        basis TEXT NOT NULL,
        logical_evidence_cost REAL NOT NULL,
        physical_compute_cost REAL NOT NULL,
        avoided_compute_cost REAL NOT NULL DEFAULT 0,
        observed INTEGER NOT NULL DEFAULT 0,
        evidence_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(study_id, event_key)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS trial_cost_accounting_latest
    ON trial_cost_accounting(study_id, trial_id, id DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS sentinel_attempts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER REFERENCES trials(id),
        candidate_fingerprint TEXT NOT NULL,
        attempt_key TEXT NOT NULL,
        event_key TEXT NOT NULL,
        sentinel_reason TEXT NOT NULL,
        contract_fingerprint TEXT,
        benchmark_environment_fingerprint TEXT,
        status TEXT NOT NULL,
        scheduled INTEGER NOT NULL,
        completed INTEGER NOT NULL DEFAULT 0,
        result_fingerprint TEXT,
        satisfying_execution_id INTEGER REFERENCES workload_executions(execution_id),
        evidence_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        completed_at TEXT,
        UNIQUE(study_id, event_key)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS sentinel_attempt_candidate
    ON sentinel_attempts(study_id, candidate_fingerprint, created_at, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS comparison_reservations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        phase_id TEXT NOT NULL,
        comparison_key TEXT NOT NULL,
        fidelity INTEGER NOT NULL,
        state TEXT NOT NULL,
        protocol TEXT NOT NULL,
        reserved_cost REAL NOT NULL,
        plan_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        released_at TEXT,
        release_reason TEXT,
        UNIQUE(study_id, phase_id, comparison_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS comparison_reservation_members (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        reservation_id INTEGER NOT NULL REFERENCES comparison_reservations(id) ON DELETE CASCADE,
        member_key TEXT NOT NULL,
        role TEXT NOT NULL,
        candidate_fingerprint TEXT NOT NULL,
        parent_trial_id INTEGER REFERENCES trials(id),
        required_cost REAL NOT NULL,
        state TEXT NOT NULL,
        trial_id INTEGER REFERENCES trials(id),
        detail_json TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL,
        UNIQUE(reservation_id, member_key)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS comparison_reservation_member_candidate
    ON comparison_reservation_members(candidate_fingerprint, state)
    """,
    """
    CREATE TABLE IF NOT EXISTS candidate_lineage (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        candidate_fingerprint TEXT NOT NULL,
        trial_id INTEGER REFERENCES trials(id),
        branch_id TEXT NOT NULL,
        lane TEXT NOT NULL,
        root_trial_id INTEGER REFERENCES trials(id),
        source_trial_id INTEGER REFERENCES trials(id),
        generation INTEGER NOT NULL DEFAULT 0,
        protected INTEGER NOT NULL DEFAULT 0,
        protocol TEXT NOT NULL,
        evidence_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        UNIQUE(study_id, candidate_fingerprint, lane, protocol)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS candidate_lineage_trial
    ON candidate_lineage(study_id, trial_id, lane)
    """,
    """
    CREATE TABLE IF NOT EXISTS trial_assessments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        trial_id INTEGER NOT NULL REFERENCES trials(id),
        protocol TEXT NOT NULL,
        evidence_fingerprint TEXT NOT NULL,
        score REAL,
        score_kind TEXT,
        qualified INTEGER NOT NULL,
        promotion_eligible INTEGER NOT NULL,
        reasons_json TEXT NOT NULL,
        evidence_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(study_id, trial_id, protocol, evidence_fingerprint)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS trial_assessment_latest
    ON trial_assessments(study_id, trial_id, id DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS budget_extensions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        extension_key TEXT NOT NULL,
        scope TEXT NOT NULL,
        phase_id TEXT,
        amount REAL NOT NULL,
        protocol TEXT NOT NULL,
        reason TEXT NOT NULL,
        evidence_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        revoked_at TEXT,
        UNIQUE(study_id, extension_key)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reconciliation_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        study_id TEXT NOT NULL REFERENCES studies(id),
        protocol TEXT NOT NULL,
        source_fingerprint TEXT NOT NULL,
        status TEXT NOT NULL,
        report_json TEXT NOT NULL DEFAULT '{}',
        started_at TEXT NOT NULL,
        completed_at TEXT,
        UNIQUE(study_id, protocol, source_fingerprint)
    )
    """,
)


class StudyDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA busy_timeout=30000")
        self._events_dirty = False
        self.migrate()

    def close(self) -> None:
        # SQLite is authoritative.  Rebuild the JSONL mirror only when no
        # transaction is active, so a crash/rollback can make the mirror lag but
        # can never make it lead the DB with phantom events.  Never commit merely
        # for the sake of the mirror.
        with suppress(Exception):
            if self._events_dirty and not self.connection.in_transaction:
                self._rebuild_event_mirror()
        self.connection.close()

    def __enter__(self) -> StudyDatabase:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def migrate(self) -> None:
        previous = self._stored_schema_version()
        if previous > SCHEMA_VERSION:
            raise RuntimeError(
                f"study schema {previous} is newer than supported schema {SCHEMA_VERSION}; "
                "destructive downgrade is refused"
            )
        if self.path.exists() and self.path.stat().st_size and 0 < previous < SCHEMA_VERSION:
            self._backup_before_migration(previous)
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA_STATEMENTS:
                self.connection.execute(statement)
            self._ensure_column(
                "studies",
                "active_phase_id",
                "TEXT",
            )
            self._ensure_column(
                "studies",
                "active_runtime_seconds",
                "REAL NOT NULL DEFAULT 0",
            )
            trial_columns = {
                "phase_id": "TEXT",
                "candidate_fingerprint": "TEXT",
                "configuration_fingerprint": "TEXT",
                "environment_fingerprint": "TEXT",
                "model_fingerprint": "TEXT",
                "llama_cpp_fingerprint": "TEXT",
                "docker_image_fingerprint": "TEXT",
                "benchmark_definition_fingerprint": "TEXT",
                "promotion_status": "TEXT NOT NULL DEFAULT 'none'",
                "source_of_suggestion": "TEXT",
                "optimizer_generation": "INTEGER NOT NULL DEFAULT 0",
                "schedule_target_repetitions": "INTEGER",
                "randomization_block": "INTEGER",
            }
            for name, declaration in trial_columns.items():
                self._ensure_column("trials", name, declaration)
            self.connection.execute(
                """
                CREATE INDEX IF NOT EXISTS trials_candidate
                ON trials(
                    study_id, candidate_fingerprint,
                    environment_fingerprint, fidelity
                )
                """
            )
            self.connection.execute(
                """
                CREATE INDEX IF NOT EXISTS trials_phase
                ON trials(study_id, phase_id, status)
                """
            )
            self._ensure_column(
                "workload_metrics",
                "measurement_runs",
                "INTEGER NOT NULL DEFAULT 1",
            )
            self._ensure_column(
                "workload_metrics",
                "source_trial_id",
                "INTEGER REFERENCES trials(id)",
            )
            self._ensure_column(
                "workload_metrics",
                "reused",
                "INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                "workload_metrics",
                "benchmark_definition_fingerprint",
                "TEXT",
            )
            for name in (
                "ttfr_ms",
                "estimated_prompt_processing_ms",
                "e2e_ttft_ms",
                "prompt_processing_ms",
                "generation_duration_ms",
                "total_request_latency_ms",
                "inter_token_latency_mean_ms",
                "inter_token_latency_p50_ms",
                "inter_token_latency_p95_ms",
                "total_tokens_per_second",
            ):
                self._ensure_column("workload_metrics", name, "REAL")
            for name, declaration in {
                "correctness_failure_reason": "TEXT",
                "metric_schema_version": "INTEGER",
                "parser_version": "TEXT",
                "source_metric_name": "TEXT",
            }.items():
                self._ensure_column("workload_metrics", name, declaration)
            self._ensure_column(
                "workload_metrics",
                "legacy_aggregate",
                "INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column("workload_metrics", "original_metric_name", "TEXT")
            self._ensure_column("workload_metrics", "source_metadata_json", "TEXT")
            execution_columns = {
                "ttfr_ms": "REAL",
                "estimated_prompt_processing_ms": "REAL",
                "correctness_passed": "INTEGER",
                "correctness_failure_reason": "TEXT",
                "ram_before_mib": "REAL",
                "ram_after_mib": "REAL",
                "vram_before_by_gpu_json": "TEXT",
                "vram_after_by_gpu_json": "TEXT",
                "temperature_before_by_gpu_json": "TEXT",
                "temperature_after_by_gpu_json": "TEXT",
                "peak_temperature_by_gpu_json": "TEXT",
                "clock_before_by_gpu_json": "TEXT",
                "clock_after_by_gpu_json": "TEXT",
                "minimum_clock_by_gpu_json": "TEXT",
                "average_clock_by_gpu_json": "TEXT",
                "gpu_utilization_summary_json": "TEXT",
                "cpu_utilization_summary_json": "TEXT",
                "power_summary_json": "TEXT",
                "contamination_reason": "TEXT",
                "metric_schema_version": "INTEGER",
                "parser_version": "TEXT",
                "source_metric_name": "TEXT",
                "cache_evidence_json": "TEXT",
                "raw_telemetry_artifact": "TEXT",
                "server_log_artifact": "TEXT",
            }
            for name, declaration in execution_columns.items():
                self._ensure_column("workload_executions", name, declaration)
            for name, declaration in {
                "consumed_at": "TEXT",
                "consumed_by_trial_id": "INTEGER REFERENCES trials(id)",
            }.items():
                self._ensure_column("recovery_budget_allowances", name, declaration)
            for name, declaration in {
                "target_trial_id": "INTEGER REFERENCES trials(id)",
                "event_key": "TEXT",
            }.items():
                self._ensure_column("reuse_events", name, declaration)
            self.connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS reuse_events_idempotency
                ON reuse_events(study_id, event_key) WHERE event_key IS NOT NULL
                """
            )
            if previous and previous < 5:
                self.connection.execute(
                    """
                    UPDATE workload_metrics
                    SET legacy_aggregate=1,
                        original_metric_name=CASE
                            WHEN e2e_ms IS NOT NULL THEN 'e2e_ttft'
                            ELSE original_metric_name
                        END,
                        source_metadata_json=COALESCE(
                            source_metadata_json,
                            '{"migration":"v5","sample_reconstruction":"unavailable"}'
                        )
                    """
                )
            if previous and previous < 6:
                # v5 called the llama-benchy ``ttfr`` value ``ttft_ms``.
                # Preserve the old column and copy only rows whose raw source
                # metadata proves that the original field was actually ttfr.
                self.connection.execute(
                    """
                    UPDATE workload_executions
                    SET ttfr_ms=ttft_ms,
                        metric_schema_version=2,
                        parser_version='0.2.1',
                        source_metric_name='ttfr'
                    WHERE ttfr_ms IS NULL
                      AND ttft_ms IS NOT NULL
                      AND source_metric_names_json LIKE '%"ttfr"%'
                    """
                )
                self.connection.execute(
                    """
                    UPDATE workload_metrics
                    SET ttfr_ms=ttft_ms,
                        metric_schema_version=COALESCE(metric_schema_version, 2),
                        parser_version=COALESCE(parser_version, '0.2.1'),
                        source_metric_name=COALESCE(source_metric_name, 'ttfr')
                    WHERE ttfr_ms IS NULL
                      AND ttft_ms IS NOT NULL
                      AND raw_json LIKE '%"ttfr"%'
                    """
                )
                self.connection.execute(
                    """
                    UPDATE workload_executions
                    SET cache_evidence_json=json_set(
                            json_extract(raw_json, '$.cache_evidence'),
                            '$.legacy_evidence', 1,
                            '$.legacy_parser_version', '0.2.1'
                        )
                    WHERE cache_evidence_json IS NULL
                      AND json_valid(raw_json)
                      AND json_type(raw_json, '$.cache_evidence')='object'
                    """
                )
            if previous and previous < 7:
                self.connection.execute(
                    """
                    UPDATE workload_executions
                    SET status='invalid',
                        excluded_sample_reason=COALESCE(
                            excluded_sample_reason,
                            correctness_failure_reason,
                            contamination_reason,
                            'post13 invalid-sample normalization'
                        )
                    WHERE status='completed'
                      AND (
                        correctness_passed IS NOT 1
                        OR contamination_status != 'clean'
                        OR excluded_sample_reason IS NOT NULL
                      )
                    """
                )
                self.connection.execute(
                    """
                    UPDATE phase_schedules
                    SET status='failed'
                    WHERE status='completed'
                      AND EXISTS (
                        SELECT 1 FROM workload_executions AS execution
                        WHERE execution.trial_id=phase_schedules.trial_id
                          AND execution.candidate_fingerprint=
                              phase_schedules.candidate_fingerprint
                          AND execution.workload_definition_fingerprint=
                              phase_schedules.workload_definition_fingerprint
                          AND execution.repetition_index=phase_schedules.repetition_index
                          AND execution.status='invalid'
                      )
                    """
                )
            if previous and previous < 9:
                # Preserve the lossy pre-v9 sentinel projection verbatim as legacy
                # attempts.  These rows are historical observations, not proof that
                # their evidence satisfies the stricter post42 semantic contract.
                self.connection.execute(
                    """
                    INSERT OR IGNORE INTO sentinel_attempts(
                        study_id, trial_id, candidate_fingerprint, attempt_key, event_key,
                        sentinel_reason, contract_fingerprint,
                        benchmark_environment_fingerprint, status, scheduled,
                        completed, result_fingerprint, satisfying_execution_id,
                        evidence_json, created_at, completed_at
                    )
                    SELECT study_id, trial_id, candidate_fingerprint,
                           'legacy-sentinel-event:' || id,
                           'legacy-sentinel-event:' || id || ':snapshot',
                           sentinel_reason, NULL, NULL, status,
                           sentinel_scheduled, sentinel_completed,
                           sentinel_result_fingerprint, NULL,
                           json_set(
                               CASE WHEN json_valid(evidence_json)
                                    THEN evidence_json ELSE '{}' END,
                               '$.migration_protocol', 'post42-sentinel-history-v1',
                               '$.legacy_sentinel_event_id', id,
                               '$.semantic_compatibility_unverified', 1
                           ),
                           created_at, completed_at
                    FROM sentinel_events
                    """
                )
            self.connection.execute(
                """
                INSERT OR IGNORE INTO phases(
                    study_id, id, rank, status, max_fidelity, created_at, updated_at
                )
                SELECT id, 'legacy', -1, 'completed', 3, created_at, updated_at
                FROM studies
                """
            )
            self.connection.execute("UPDATE trials SET phase_id='legacy' WHERE phase_id IS NULL")
            self.connection.execute(
                """
                UPDATE trials
                SET candidate_fingerprint=parameters_fingerprint
                WHERE candidate_fingerprint IS NULL
                """
            )
            self.connection.execute(
                """
                UPDATE trials
                SET configuration_fingerprint=parameters_fingerprint
                WHERE configuration_fingerprint IS NULL
                """
            )
            self.connection.execute(
                """
                UPDATE trials
                SET source_of_suggestion=proposal_reason
                WHERE source_of_suggestion IS NULL
                """
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def _stored_schema_version(self) -> int:
        row = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if not row:
            return 0
        version = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if not version:
            return 1
        try:
            return int(version["value"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError("study database has an invalid schema_version") from exc

    def _backup_before_migration(self, previous: int) -> Path:
        # Preserve the public/operational filename convention used by older
        # releases and by recovery tooling: ``*.backup-vN-*``.  The generic
        # online-backup helper is also used for derived-evidence migrations,
        # where labels such as ``derived-score`` are appropriate, but schema
        # migrations have historically been discoverable by the shorter vN
        # label.  Changing that name silently makes existing backup discovery
        # and restore procedures miss the safety copy even though one exists.
        return self.create_online_backup(f"v{previous}")

    def create_online_backup(self, label: str) -> Path:
        """Create a transactionally consistent SQLite backup beside the study DB."""
        if self.connection.in_transaction:
            raise RuntimeError("cannot back up a study while a transaction is active")
        safe_label = "".join(
            character if character.isalnum() or character in {"-", "_"} else "-"
            for character in label.strip()
        ).strip("-") or "snapshot"
        stamp = utc_now().replace(":", "").replace("-", "")
        destination = self.path.with_name(
            f"{self.path.name}.backup-{safe_label}-{stamp}"
        )
        backup = sqlite3.connect(destination)
        try:
            self.connection.backup(backup)
        finally:
            backup.close()
        return destination

    def _ensure_column(self, table: str, name: str, declaration: str) -> None:
        columns = {
            str(row["name"])
            for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if name not in columns:
            self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    def create_study(
        self,
        *,
        study_id: str,
        name: str,
        config: dict[str, Any],
        config_fingerprint: str,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO studies(
                    id, name, created_at, updated_at, status, config_json, config_fingerprint
                ) VALUES(?, ?, ?, ?, 'created', ?, ?)
                """,
                (study_id, name, now, now, canonical_json(config), config_fingerprint),
            )
            self._event(
                study_id,
                None,
                "study_created",
                {"name": name, "provenance": dict(provenance or {})},
            )

    def get_study(self, study_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM studies WHERE id = ?", (study_id,)).fetchone()
        return dict(row) if row else None

    def set_study_status(self, study_id: str, status: str, stop_reason: str | None = None) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE studies SET status=?, stop_reason=?, updated_at=? WHERE id=?",
                (status, stop_reason, utc_now(), study_id),
            )
            self._event(study_id, None, "study_status", {"status": status, "reason": stop_reason})

    def ensure_phase(self, study_id: str, phase: PhaseName) -> dict[str, Any]:
        policy = PHASE_POLICIES[phase]
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO phases(
                    study_id, id, rank, status, max_fidelity, created_at, updated_at
                ) VALUES(?, ?, ?, 'created', ?, ?, ?)
                """,
                (
                    study_id,
                    phase.value,
                    policy.rank,
                    int(policy.max_fidelity),
                    now,
                    now,
                ),
            )
        result = self.get_phase(study_id, phase)
        if result is None:
            raise RuntimeError(f"phase {phase.value} was not created")
        return result

    def get_phase(
        self,
        study_id: str,
        phase: PhaseName | str,
    ) -> dict[str, Any] | None:
        value = phase.value if isinstance(phase, PhaseName) else phase
        row = self.connection.execute(
            "SELECT * FROM phases WHERE study_id=? AND id=?",
            (study_id, value),
        ).fetchone()
        return dict(row) if row else None

    def list_phases(self, study_id: str) -> list[dict[str, Any]]:
        return [
            dict(row)
            for row in self.connection.execute(
                "SELECT * FROM phases WHERE study_id=? ORDER BY rank, created_at",
                (study_id,),
            ).fetchall()
        ]

    def activate_phase(self, study_id: str, phase: PhaseName) -> None:
        self.ensure_phase(study_id, phase)
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                UPDATE phases
                SET status='running', started_at=COALESCE(started_at, ?),
                    ended_at=NULL, stop_reason=NULL, updated_at=?
                WHERE study_id=? AND id=?
                """,
                (now, now, study_id, phase.value),
            )
            self.connection.execute(
                """
                UPDATE studies
                SET active_phase_id=?, status='running', stop_reason=NULL, updated_at=?
                WHERE id=?
                """,
                (phase.value, now, study_id),
            )
            self._event(
                study_id,
                None,
                "phase_started",
                {"phase": phase.value, "max_fidelity": int(PHASE_POLICIES[phase].max_fidelity)},
            )

    def finish_phase(
        self,
        study_id: str,
        phase: PhaseName,
        *,
        status: str,
        reason: str,
    ) -> None:
        if status not in {"completed", "paused", "failed"}:
            raise ValueError("phase status must be completed, paused, or failed")
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                UPDATE phases SET status=?, stop_reason=?, ended_at=?, updated_at=?
                WHERE study_id=? AND id=?
                """,
                (status, reason, now, now, study_id, phase.value),
            )
            self.connection.execute(
                """
                UPDATE studies SET status=?, stop_reason=?, updated_at=?
                WHERE id=?
                """,
                (
                    (
                        "paused"
                        if status == "paused"
                        else "failed"
                        if status == "failed"
                        else "ready"
                    ),
                    f"{phase.value}: {reason}",
                    now,
                    study_id,
                ),
            )
            self._event(
                study_id,
                None,
                "phase_finished",
                {"phase": phase.value, "status": status, "reason": reason},
            )
            self.connection.execute(
                """
                INSERT INTO phase_stop_events(
                    study_id, phase_id, created_at, reason, evidence_json
                ) VALUES(?, ?, ?, ?, ?)
                """,
                (study_id, phase.value, now, reason, canonical_json({"status": status})),
            )

    def grant_recovery_budget_allowance(
        self,
        study_id: str,
        phase_id: str,
        *,
        kind: str,
        source_trial_id: int | None,
        amount: float,
        reason: str,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist an explicit, auditable one-time phase recovery allowance.

        Recovery allowances do not alter the immutable study configuration and do
        not erase actual compute.  They only expand the *phase admission ceiling*
        for a documented software-recovery case.  The study-level hard budget is
        intentionally unchanged.
        """
        amount = float(amount)
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("recovery budget allowance amount must be finite and positive")
        kind = str(kind).strip()
        reason = str(reason).strip()
        if not kind:
            raise ValueError("recovery budget allowance kind is required")
        if not reason:
            raise ValueError("recovery budget allowance reason is required")
        if source_trial_id is not None:
            trial = self.connection.execute(
                "SELECT study_id, phase_id FROM trials WHERE id=?",
                (int(source_trial_id),),
            ).fetchone()
            if trial is None or str(trial["study_id"]) != str(study_id):
                raise KeyError(f"source trial {source_trial_id} not found in study {study_id}")
            if str(trial["phase_id"] or "") != str(phase_id):
                raise ValueError(
                    f"source trial {source_trial_id} belongs to phase {trial['phase_id']!r}, "
                    f"not {phase_id!r}"
                )
        existing = self.connection.execute(
            """
            SELECT id FROM recovery_budget_allowances
            WHERE study_id=? AND phase_id=? AND kind=?
              AND source_trial_id IS ?
            LIMIT 1
            """,
            (study_id, phase_id, kind, source_trial_id),
        ).fetchone()
        if existing is not None:
            raise ValueError(
                "an allowance for this study/phase/kind/source trial already exists"
            )
        now = utc_now()
        payload = dict(evidence or {})
        with self.connection:
            try:
                self.connection.execute(
                    """
                    INSERT INTO recovery_budget_allowances(
                        study_id, phase_id, kind, source_trial_id, amount, reason,
                        created_at, revoked_at, evidence_json
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        study_id,
                        phase_id,
                        kind,
                        source_trial_id,
                        amount,
                        reason,
                        now,
                        canonical_json(payload),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    "an allowance for this study/phase/kind/source trial already exists"
                ) from exc
            self._event(
                study_id,
                source_trial_id,
                "recovery_budget_allowance_granted",
                {
                    "phase": phase_id,
                    "kind": kind,
                    "source_trial_id": source_trial_id,
                    "amount": amount,
                    "reason": reason,
                    "evidence": payload,
                },
            )
        row = self.connection.execute(
            """
            SELECT * FROM recovery_budget_allowances
            WHERE study_id=? AND phase_id=? AND kind=?
              AND source_trial_id IS ?
            ORDER BY id DESC LIMIT 1
            """,
            (study_id, phase_id, kind, source_trial_id),
        ).fetchone()
        if row is None:
            raise RuntimeError("recovery budget allowance insert was not durable")
        return _decode_row(dict(row))

    def recovery_budget_allowances(
        self,
        study_id: str,
        phase_id: str | None = None,
        *,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        where = ["study_id=?"]
        params: list[Any] = [study_id]
        if phase_id is not None:
            where.append("phase_id=?")
            params.append(phase_id)
        if not include_revoked:
            where.append("revoked_at IS NULL")
            where.append("consumed_at IS NULL")
        rows = self.connection.execute(
            "SELECT * FROM recovery_budget_allowances WHERE "
            + " AND ".join(where)
            + " ORDER BY id",
            tuple(params),
        ).fetchall()
        return [_decode_row(dict(row)) for row in rows]

    def recovery_budget_allowance_total(self, study_id: str, phase_id: str) -> float:
        row = self.connection.execute(
            """
            SELECT COALESCE(SUM(amount), 0.0) AS total
            FROM recovery_budget_allowances
            WHERE study_id=? AND phase_id=? AND revoked_at IS NULL
              AND consumed_at IS NULL
            """,
            (study_id, phase_id),
        ).fetchone()
        return float(row["total"] if row else 0.0)

    def consume_recovery_budget_allowance(
        self,
        study_id: str,
        allowance_id: int,
        *,
        trial_id: int,
    ) -> bool:
        """Consume one scoped recovery allowance exactly once."""
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE recovery_budget_allowances
                SET consumed_at=?, consumed_by_trial_id=?
                WHERE id=? AND study_id=? AND revoked_at IS NULL
                  AND consumed_at IS NULL
                """,
                (utc_now(), int(trial_id), int(allowance_id), study_id),
            )
            if cursor.rowcount:
                self._event(
                    study_id,
                    trial_id,
                    "recovery_budget_allowance_consumed",
                    {"allowance_id": int(allowance_id)},
                )
            return cursor.rowcount == 1

    def revoke_recovery_budget_allowance(
        self,
        study_id: str,
        allowance_id: int,
        *,
        reason: str,
    ) -> bool:
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE recovery_budget_allowances
                SET revoked_at=?
                WHERE id=? AND study_id=? AND revoked_at IS NULL
                """,
                (utc_now(), int(allowance_id), study_id),
            )
            if cursor.rowcount:
                self._event(
                    study_id,
                    None,
                    "recovery_budget_allowance_revoked",
                    {"allowance_id": int(allowance_id), "reason": reason},
                )
            return cursor.rowcount == 1

    def record_workload_evidence_classification(
        self,
        study_id: str,
        *,
        execution_id: int,
        protocol: str,
        source_fingerprint: str,
        classification: str,
        semantic_valid: bool,
        evidence: dict[str, Any],
        source_artifact: str | None = None,
    ) -> dict[str, Any]:
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO workload_evidence_classifications(
                    study_id, execution_id, protocol, source_fingerprint,
                    classification, semantic_valid, source_artifact,
                    evidence_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    int(execution_id),
                    protocol,
                    source_fingerprint,
                    classification,
                    int(semantic_valid),
                    source_artifact,
                    canonical_json(evidence),
                    utc_now(),
                ),
            )
        row = self.connection.execute(
            """
            SELECT * FROM workload_evidence_classifications
            WHERE study_id=? AND execution_id=? AND protocol=?
              AND source_fingerprint=?
            """,
            (study_id, int(execution_id), protocol, source_fingerprint),
        ).fetchone()
        if row is None:
            raise RuntimeError("workload evidence classification was not durable")
        return _decode_row(dict(row))

    def latest_workload_evidence_classifications(
        self,
        study_id: str,
    ) -> dict[int, dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT classification.*
            FROM workload_evidence_classifications AS classification
            JOIN (
                SELECT execution_id, MAX(id) AS latest_id
                FROM workload_evidence_classifications
                WHERE study_id=? GROUP BY execution_id
            ) AS latest ON latest.latest_id=classification.id
            ORDER BY classification.execution_id
            """,
            (study_id,),
        ).fetchall()
        return {
            int(row["execution_id"]): _decode_row(dict(row))
            for row in rows
        }

    def record_trial_cost_accounting(
        self,
        study_id: str,
        *,
        trial_id: int,
        phase_id: str,
        protocol: str,
        event_key: str,
        basis: str,
        logical_evidence_cost: float,
        physical_compute_cost: float,
        avoided_compute_cost: float,
        observed: bool,
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        values = (
            float(logical_evidence_cost),
            float(physical_compute_cost),
            float(avoided_compute_cost),
        )
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("cost accounting values must be finite and non-negative")
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO trial_cost_accounting(
                    study_id, trial_id, phase_id, protocol, event_key, basis,
                    logical_evidence_cost, physical_compute_cost,
                    avoided_compute_cost, observed, evidence_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    int(trial_id),
                    phase_id,
                    protocol,
                    event_key,
                    basis,
                    *values,
                    int(observed),
                    canonical_json(evidence),
                    utc_now(),
                ),
            )
        row = self.connection.execute(
            "SELECT * FROM trial_cost_accounting WHERE study_id=? AND event_key=?",
            (study_id, event_key),
        ).fetchone()
        if row is None:
            raise RuntimeError("trial cost accounting row was not durable")
        return _decode_row(dict(row))

    def latest_trial_cost_accounting(
        self,
        study_id: str,
    ) -> dict[int, dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT accounting.*
            FROM trial_cost_accounting AS accounting
            JOIN (
                SELECT trial_id, MAX(id) AS latest_id
                FROM trial_cost_accounting
                WHERE study_id=? GROUP BY trial_id
            ) AS latest ON latest.latest_id=accounting.id
            ORDER BY accounting.trial_id
            """,
            (study_id,),
        ).fetchall()
        return {int(row["trial_id"]): _decode_row(dict(row)) for row in rows}

    def effective_cost_breakdown(
        self,
        study_id: str,
        config: Any,
        *,
        phase_id: str | None = None,
    ) -> dict[str, Any]:
        """Return physical-budget cost with append-only reconciliation overrides.

        Legacy ``trials.resource_json`` remains untouched.  A latest v9 ledger row
        supersedes only the value used for resource admission/reporting; trials
        without a derived row retain the historical accounting behavior.
        """
        from ..benchmark.workloads import normalized_cost_consumed

        trials = [
            row
            for row in self.list_trials(study_id)
            if phase_id is None or str(row.get("phase_id")) == phase_id
        ]
        latest = self.latest_trial_cost_accounting(study_id)
        rows: list[dict[str, Any]] = []
        total = 0.0
        for trial in trials:
            trial_id = int(trial["id"])
            accounting = latest.get(trial_id)
            if accounting is not None:
                value = float(accounting["physical_compute_cost"])
                source = "trial_cost_accounting"
                protocol = accounting.get("protocol")
            else:
                value = normalized_cost_consumed(config, [trial])
                source = "legacy_trial_resource"
                protocol = (trial.get("resource") or {}).get("normalized_cost_protocol")
            total += value
            rows.append(
                {
                    "trial_id": trial_id,
                    "phase_id": trial.get("phase_id"),
                    "cost": value,
                    "source": source,
                    "protocol": protocol,
                    "accounting": accounting,
                }
            )
        return {
            "physical_compute_cost": total,
            "phase_id": phase_id,
            "trials": rows,
            "derived_trial_count": sum(
                1 for row in rows if row["source"] == "trial_cost_accounting"
            ),
        }

    def grant_budget_extension(
        self,
        study_id: str,
        *,
        extension_key: str,
        scope: str,
        phase_id: str | None,
        amount: float,
        protocol: str,
        reason: str,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        amount = float(amount)
        if scope not in {"study", "phase"}:
            raise ValueError("budget extension scope must be 'study' or 'phase'")
        if scope == "phase" and not phase_id:
            raise ValueError("phase-scoped budget extension requires phase_id")
        if scope == "study" and phase_id is not None:
            raise ValueError("study-scoped budget extension cannot name a phase")
        if not math.isfinite(amount) or amount <= 0:
            raise ValueError("budget extension must be finite and positive")
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO budget_extensions(
                    study_id, extension_key, scope, phase_id, amount, protocol,
                    reason, evidence_json, created_at, revoked_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    study_id,
                    extension_key,
                    scope,
                    phase_id,
                    amount,
                    protocol,
                    reason,
                    canonical_json(evidence or {}),
                    utc_now(),
                ),
            )
        row = self.connection.execute(
            "SELECT * FROM budget_extensions WHERE study_id=? AND extension_key=?",
            (study_id, extension_key),
        ).fetchone()
        if row is None:
            raise RuntimeError("budget extension was not durable")
        return _decode_row(dict(row))

    def budget_extension_total(
        self,
        study_id: str,
        *,
        scope: str,
        phase_id: str | None = None,
    ) -> float:
        where = ["study_id=?", "scope=?", "revoked_at IS NULL"]
        params: list[Any] = [study_id, scope]
        if scope == "phase":
            where.append("phase_id=?")
            params.append(phase_id)
        row = self.connection.execute(
            "SELECT COALESCE(SUM(amount), 0.0) AS total FROM budget_extensions WHERE "
            + " AND ".join(where),
            tuple(params),
        ).fetchone()
        return float(row["total"] if row else 0.0)

    def budget_extensions(
        self,
        study_id: str,
        *,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM budget_extensions WHERE study_id=?"
        if not include_revoked:
            query += " AND revoked_at IS NULL"
        query += " ORDER BY id"
        return [
            _decode_row(dict(row))
            for row in self.connection.execute(query, (study_id,)).fetchall()
        ]

    def create_comparison_reservation(
        self,
        study_id: str,
        phase_id: str,
        *,
        comparison_key: str,
        fidelity: int,
        reserved_cost: float,
        protocol: str,
        plan: dict[str, Any],
        members: list[dict[str, Any]],
    ) -> dict[str, Any]:
        reserved_cost = float(reserved_cost)
        if not math.isfinite(reserved_cost) or reserved_cost <= 0:
            raise ValueError("comparison reservation cost must be finite and positive")
        if not members:
            raise ValueError("comparison reservation requires at least one member")
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO comparison_reservations(
                    study_id, phase_id, comparison_key, fidelity, state,
                    protocol, reserved_cost, plan_json, created_at, updated_at
                ) VALUES(?, ?, ?, ?, 'active', ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    phase_id,
                    comparison_key,
                    int(fidelity),
                    protocol,
                    reserved_cost,
                    canonical_json(plan),
                    now,
                    now,
                ),
            )
            reservation = self.connection.execute(
                """
                SELECT * FROM comparison_reservations
                WHERE study_id=? AND phase_id=? AND comparison_key=?
                """,
                (study_id, phase_id, comparison_key),
            ).fetchone()
            if reservation is None:
                raise RuntimeError("comparison reservation was not durable")
            reservation_id = int(reservation["id"])
            if (
                int(reservation["fidelity"]) != int(fidelity)
                or str(reservation["protocol"]) != protocol
                or abs(float(reservation["reserved_cost"]) - reserved_cost) > 1e-9
                or str(reservation["plan_json"]) != canonical_json(plan)
            ):
                raise ValueError(
                    "comparison reservation key already exists with a different plan"
                )
            for member in members:
                member_key = str(member["member_key"])
                role = str(member["role"])
                fingerprint = str(member["candidate_fingerprint"])
                required_cost = float(member["required_cost"])
                if not math.isfinite(required_cost) or required_cost < 0:
                    raise ValueError("reservation member cost must be finite and non-negative")
                self.connection.execute(
                    """
                    INSERT OR IGNORE INTO comparison_reservation_members(
                        reservation_id, member_key, role, candidate_fingerprint,
                        parent_trial_id, required_cost, state, trial_id,
                        detail_json, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, 'pending', NULL, ?, ?)
                    """,
                    (
                        reservation_id,
                        member_key,
                        role,
                        fingerprint,
                        member.get("parent_trial_id"),
                        required_cost,
                        canonical_json(member.get("detail") or {}),
                        now,
                    ),
                )
                persisted = self.connection.execute(
                    """
                    SELECT * FROM comparison_reservation_members
                    WHERE reservation_id=? AND member_key=?
                    """,
                    (reservation_id, member_key),
                ).fetchone()
                if persisted is None:
                    raise RuntimeError("comparison reservation member was not durable")
                if (
                    str(persisted["role"]) != role
                    or str(persisted["candidate_fingerprint"]) != fingerprint
                    or abs(float(persisted["required_cost"]) - required_cost) > 1e-9
                ):
                    raise ValueError(
                        "comparison reservation member key already has different semantics"
                    )
            self._event(
                study_id,
                None,
                "comparison_reservation_created",
                {
                    "reservation_id": reservation_id,
                    "phase": phase_id,
                    "comparison_key": comparison_key,
                    "fidelity": int(fidelity),
                    "reserved_cost": reserved_cost,
                    "member_count": len(members),
                },
            )
        return self.list_comparison_reservations(
            study_id, phase_id=phase_id, reservation_id=reservation_id
        )[0]

    def list_comparison_reservations(
        self,
        study_id: str,
        phase_id: str | None = None,
        *,
        states: set[str] | None = None,
        reservation_id: int | None = None,
    ) -> list[dict[str, Any]]:
        where = ["study_id=?"]
        params: list[Any] = [study_id]
        if phase_id is not None:
            where.append("phase_id=?")
            params.append(phase_id)
        if reservation_id is not None:
            where.append("id=?")
            params.append(int(reservation_id))
        if states:
            where.append("state IN (" + ",".join("?" for _ in states) + ")")
            params.extend(sorted(states))
        reservations = [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM comparison_reservations WHERE "
                + " AND ".join(where)
                + " ORDER BY id",
                tuple(params),
            ).fetchall()
        ]
        for reservation in reservations:
            members = [
                _decode_row(dict(row))
                for row in self.connection.execute(
                    """
                    SELECT * FROM comparison_reservation_members
                    WHERE reservation_id=? ORDER BY id
                    """,
                    (int(reservation["id"]),),
                ).fetchall()
            ]
            reservation["members"] = members
            reservation["remaining_reserved_cost"] = sum(
                float(member["required_cost"])
                for member in members
                if str(member["state"]) == "pending"
            )
        return reservations

    def bind_comparison_reservation_member(
        self,
        study_id: str,
        reservation_id: int,
        candidate_fingerprint: str,
        trial_id: int,
        required_cost: float,
    ) -> bool:
        now = utc_now()
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE comparison_reservation_members
                SET state='admitted', trial_id=?, required_cost=?, updated_at=?
                WHERE reservation_id=? AND candidate_fingerprint=?
                  AND state='pending'
                  AND EXISTS (
                    SELECT 1 FROM comparison_reservations AS reservation
                    WHERE reservation.id=comparison_reservation_members.reservation_id
                      AND reservation.study_id=? AND reservation.state='active'
                  )
                """,
                (
                    int(trial_id),
                    float(required_cost),
                    now,
                    int(reservation_id),
                    candidate_fingerprint,
                    study_id,
                ),
            )
            if cursor.rowcount:
                self.connection.execute(
                    "UPDATE comparison_reservations SET updated_at=? WHERE id=?",
                    (now, int(reservation_id)),
                )
                self._event(
                    study_id,
                    trial_id,
                    "comparison_reservation_member_admitted",
                    {
                        "reservation_id": int(reservation_id),
                        "candidate_fingerprint": candidate_fingerprint,
                        "required_cost": float(required_cost),
                    },
                )
            return cursor.rowcount == 1

    def transition_comparison_reservation_member(
        self,
        study_id: str,
        reservation_id: int,
        candidate_fingerprint: str,
        state: str,
        reason: str | None = None,
    ) -> bool:
        if state not in {"pending", "admitted", "completed", "invalid", "released"}:
            raise ValueError(f"unsupported reservation member state {state!r}")
        now = utc_now()
        with self.connection:
            row = self.connection.execute(
                """
                SELECT member.detail_json, member.trial_id
                FROM comparison_reservation_members AS member
                JOIN comparison_reservations AS reservation
                  ON reservation.id=member.reservation_id
                WHERE member.reservation_id=? AND member.candidate_fingerprint=?
                  AND reservation.study_id=?
                """,
                (int(reservation_id), candidate_fingerprint, study_id),
            ).fetchone()
            if row is None:
                return False
            detail = json.loads(str(row["detail_json"] or "{}"))
            if reason:
                detail["transition_reason"] = reason
            cursor = self.connection.execute(
                """
                UPDATE comparison_reservation_members
                SET state=?, detail_json=?, updated_at=?
                WHERE reservation_id=? AND candidate_fingerprint=?
                """,
                (
                    state,
                    canonical_json(detail),
                    now,
                    int(reservation_id),
                    candidate_fingerprint,
                ),
            )
            open_row = self.connection.execute(
                """
                SELECT COUNT(*) AS count FROM comparison_reservation_members
                WHERE reservation_id=? AND state IN ('pending', 'admitted')
                """,
                (int(reservation_id),),
            ).fetchone()
            invalid_row = self.connection.execute(
                """
                SELECT COUNT(*) AS count FROM comparison_reservation_members
                WHERE reservation_id=? AND state='invalid'
                """,
                (int(reservation_id),),
            ).fetchone()
            if (
                open_row is not None
                and int(open_row["count"]) == 0
                and invalid_row is not None
                and int(invalid_row["count"]) == 0
            ):
                self.connection.execute(
                    """
                    UPDATE comparison_reservations
                    SET state='completed', updated_at=?
                    WHERE id=? AND state='active'
                    """,
                    (now, int(reservation_id)),
                )
            else:
                self.connection.execute(
                    "UPDATE comparison_reservations SET updated_at=? WHERE id=?",
                    (now, int(reservation_id)),
                )
            if cursor.rowcount:
                self._event(
                    study_id,
                    int(row["trial_id"]) if row["trial_id"] is not None else None,
                    "comparison_reservation_member_transitioned",
                    {
                        "reservation_id": int(reservation_id),
                        "candidate_fingerprint": candidate_fingerprint,
                        "state": state,
                        "reason": reason,
                    },
                )
            return cursor.rowcount == 1

    def release_comparison_reservation(
        self,
        study_id: str,
        reservation_id: int,
        reason: str,
    ) -> bool:
        now = utc_now()
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE comparison_reservations
                SET state='released', updated_at=?, released_at=?, release_reason=?
                WHERE id=? AND study_id=? AND state='active'
                """,
                (now, now, reason, int(reservation_id), study_id),
            )
            if cursor.rowcount:
                self.connection.execute(
                    """
                    UPDATE comparison_reservation_members
                    SET state='released', updated_at=?
                    WHERE reservation_id=? AND state='pending'
                    """,
                    (now, int(reservation_id)),
                )
                self._event(
                    study_id,
                    None,
                    "comparison_reservation_released",
                    {"reservation_id": int(reservation_id), "reason": reason},
                )
            return cursor.rowcount == 1

    def record_candidate_lineage(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        branch_id: str,
        lane: str,
        root_trial_id: int | None,
        source_trial_id: int | None,
        generation: int,
        protected: bool,
        protocol: str,
        trial_id: int | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO candidate_lineage(
                    study_id, candidate_fingerprint, trial_id, branch_id, lane,
                    root_trial_id, source_trial_id, generation, protected,
                    protocol, evidence_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(study_id, candidate_fingerprint, lane, protocol)
                DO UPDATE SET
                    trial_id=COALESCE(excluded.trial_id, candidate_lineage.trial_id),
                    source_trial_id=COALESCE(
                        excluded.source_trial_id, candidate_lineage.source_trial_id
                    ),
                    generation=MAX(candidate_lineage.generation, excluded.generation),
                    protected=MAX(candidate_lineage.protected, excluded.protected),
                    evidence_json=excluded.evidence_json
                """,
                (
                    study_id,
                    candidate_fingerprint,
                    trial_id,
                    branch_id,
                    lane,
                    root_trial_id,
                    source_trial_id,
                    int(generation),
                    int(protected),
                    protocol,
                    canonical_json(evidence or {}),
                    utc_now(),
                ),
            )
        row = self.connection.execute(
            """
            SELECT * FROM candidate_lineage
            WHERE study_id=? AND candidate_fingerprint=? AND lane=? AND protocol=?
            """,
            (study_id, candidate_fingerprint, lane, protocol),
        ).fetchone()
        if row is None:
            raise RuntimeError("candidate lineage was not durable")
        return _decode_row(dict(row))

    def candidate_lineage(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str | None = None,
        trial_id: int | None = None,
    ) -> dict[str, Any] | None:
        if candidate_fingerprint is None and trial_id is None:
            raise ValueError("candidate_fingerprint or trial_id is required")
        where = ["study_id=?"]
        params: list[Any] = [study_id]
        if candidate_fingerprint is not None:
            where.append("candidate_fingerprint=?")
            params.append(candidate_fingerprint)
        if trial_id is not None:
            where.append("trial_id=?")
            params.append(int(trial_id))
        row = self.connection.execute(
            "SELECT * FROM candidate_lineage WHERE "
            + " AND ".join(where)
            + " ORDER BY protected DESC, generation DESC, id DESC LIMIT 1",
            tuple(params),
        ).fetchone()
        return _decode_row(dict(row)) if row else None

    def list_candidate_lineage(self, study_id: str) -> list[dict[str, Any]]:
        return [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM candidate_lineage WHERE study_id=? ORDER BY id",
                (study_id,),
            ).fetchall()
        ]

    def record_trial_assessment(
        self,
        study_id: str,
        *,
        trial_id: int,
        protocol: str,
        evidence_fingerprint: str,
        score: float | None,
        score_kind: str | None,
        qualified: bool,
        promotion_eligible: bool,
        reasons: list[str],
        evidence: dict[str, Any],
    ) -> dict[str, Any]:
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO trial_assessments(
                    study_id, trial_id, protocol, evidence_fingerprint, score,
                    score_kind, qualified, promotion_eligible, reasons_json,
                    evidence_json, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    int(trial_id),
                    protocol,
                    evidence_fingerprint,
                    score,
                    score_kind,
                    int(qualified),
                    int(promotion_eligible),
                    canonical_json(reasons),
                    canonical_json(evidence),
                    utc_now(),
                ),
            )
        row = self.connection.execute(
            """
            SELECT * FROM trial_assessments
            WHERE study_id=? AND trial_id=? AND protocol=?
              AND evidence_fingerprint=?
            """,
            (study_id, int(trial_id), protocol, evidence_fingerprint),
        ).fetchone()
        if row is None:
            raise RuntimeError("trial assessment was not durable")
        return _decode_row(dict(row))

    def latest_trial_assessment(
        self,
        study_id: str,
        trial_id: int,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT * FROM trial_assessments
            WHERE study_id=? AND trial_id=? ORDER BY id DESC LIMIT 1
            """,
            (study_id, int(trial_id)),
        ).fetchone()
        return _decode_row(dict(row)) if row else None

    def begin_reconciliation(
        self,
        study_id: str,
        *,
        protocol: str,
        source_fingerprint: str,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO reconciliation_runs(
                    study_id, protocol, source_fingerprint, status,
                    report_json, started_at, completed_at
                ) VALUES(?, ?, ?, 'running', '{}', ?, NULL)
                """,
                (study_id, protocol, source_fingerprint, now),
            )
        row = self.connection.execute(
            """
            SELECT * FROM reconciliation_runs
            WHERE study_id=? AND protocol=? AND source_fingerprint=?
            """,
            (study_id, protocol, source_fingerprint),
        ).fetchone()
        if row is None:
            raise RuntimeError("reconciliation run was not durable")
        if str(row["status"]) == "failed":
            # A failed process must be restartable without inventing a new source
            # fingerprint. The same durable row becomes the next attempt; completed
            # runs remain immutable/idempotent.
            with self.connection:
                self.connection.execute(
                    """
                    UPDATE reconciliation_runs
                    SET status='running', report_json='{}', started_at=?, completed_at=NULL
                    WHERE id=? AND study_id=? AND status='failed'
                    """,
                    (now, int(row["id"]), study_id),
                )
            row = self.connection.execute(
                "SELECT * FROM reconciliation_runs WHERE id=? AND study_id=?",
                (int(row["id"]), study_id),
            ).fetchone()
        return _decode_row(dict(row))

    def finish_reconciliation(
        self,
        study_id: str,
        reconciliation_id: int,
        *,
        report: dict[str, Any],
        status: str = "completed",
    ) -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("reconciliation status must be completed or failed")
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE reconciliation_runs
                SET status=?, report_json=?, completed_at=?
                WHERE id=? AND study_id=? AND status='running'
                """,
                (
                    status,
                    canonical_json(report),
                    utc_now(),
                    int(reconciliation_id),
                    study_id,
                ),
            )
            if cursor.rowcount != 1:
                existing = self.connection.execute(
                    "SELECT status, report_json FROM reconciliation_runs WHERE id=? AND study_id=?",
                    (int(reconciliation_id), study_id),
                ).fetchone()
                if (
                    existing is None
                    or str(existing["status"]) != status
                    or str(existing["report_json"]) != canonical_json(report)
                ):
                    raise RuntimeError("reconciliation run could not be completed idempotently")

    def active_runtime_seconds(self, study_id: str) -> float:
        row = self.connection.execute(
            "SELECT active_runtime_seconds FROM studies WHERE id=?",
            (study_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"study {study_id} not found")
        return float(row["active_runtime_seconds"])

    def add_active_runtime_seconds(self, study_id: str, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("active runtime increment cannot be negative")
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE studies
                SET active_runtime_seconds=active_runtime_seconds+?, updated_at=?
                WHERE id=?
                """,
                (seconds, utc_now(), study_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"study {study_id} not found")
            self.connection.execute(
                """
                UPDATE phases
                SET active_runtime_seconds=active_runtime_seconds+?, updated_at=?
                WHERE study_id=?
                  AND id=(SELECT active_phase_id FROM studies WHERE id=?)
                """,
                (seconds, utc_now(), study_id, study_id),
            )

    def phase_active_runtime_seconds(self, study_id: str, phase_id: str) -> float:
        row = self.connection.execute(
            """
            SELECT active_runtime_seconds FROM phases
            WHERE study_id=? AND id=?
            """,
            (study_id, phase_id),
        ).fetchone()
        return float(row["active_runtime_seconds"]) if row else 0.0

    def add_environment(
        self,
        study_id: str,
        kind: str,
        fingerprint: str,
        snapshot: dict[str, Any],
        *,
        set_primary: bool = False,
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO environment_snapshots(
                    study_id, captured_at, kind, fingerprint, snapshot_json
                ) VALUES(?, ?, ?, ?, ?)
                """,
                (study_id, utc_now(), kind, fingerprint, canonical_json(snapshot)),
            )
            if set_primary:
                self.connection.execute(
                    "UPDATE studies SET environment_fingerprint=?, updated_at=? WHERE id=?",
                    (fingerprint, utc_now(), study_id),
                )

    def propose_trial(
        self,
        study_id: str,
        candidate: Candidate,
        fingerprint: str,
        *,
        phase_id: str = PhaseName.LEGACY.value,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        metadata = metadata or {}
        repeatable = candidate.reason in {
            ProposalReason.DRIFT_ANCHOR,
            ProposalReason.REGRESSION_VERIFICATION,
            ProposalReason.FINALIST_CONFIRMATION,
            ProposalReason.OOM_RETRY,
        }
        candidate_fp = str(metadata.get("candidate_fingerprint", fingerprint))
        environment_fp = metadata.get("environment_fingerprint")
        if not repeatable:
            existing = self.connection.execute(
                """
                SELECT id FROM trials
                WHERE study_id=? AND candidate_fingerprint=?
                  AND fidelity=? AND status=?
                  AND COALESCE(environment_fingerprint, '')=COALESCE(?, '')
                ORDER BY id DESC LIMIT 1
                """,
                (
                    study_id,
                    candidate_fp,
                    int(candidate.fidelity),
                    TrialStatus.PROPOSED.value,
                    environment_fp,
                ),
            ).fetchone()
            if existing is not None:
                return int(existing["id"])
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT INTO trials(
                    study_id, phase_id, status, fidelity, proposal_reason, parent_trial_id,
                    diagnostic_only, parameters_json, parameters_fingerprint,
                    candidate_fingerprint, configuration_fingerprint,
                    environment_fingerprint, model_fingerprint, llama_cpp_fingerprint,
                    docker_image_fingerprint, benchmark_definition_fingerprint,
                    promotion_status, source_of_suggestion, optimizer_generation,
                    schedule_target_repetitions, randomization_block, proposed_at
                ) VALUES(
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    study_id,
                    phase_id,
                    TrialStatus.PROPOSED.value,
                    int(candidate.fidelity),
                    candidate.reason.value,
                    candidate.parent_trial_id,
                    int(candidate.diagnostic_only),
                    canonical_json(
                        {key: candidate.parameters[key] for key in sorted(candidate.parameters)}
                    ),
                    fingerprint,
                    str(metadata.get("candidate_fingerprint", fingerprint)),
                    str(metadata.get("configuration_fingerprint", fingerprint)),
                    metadata.get("environment_fingerprint"),
                    metadata.get("model_fingerprint"),
                    metadata.get("llama_cpp_fingerprint"),
                    metadata.get("docker_image_fingerprint"),
                    metadata.get("benchmark_definition_fingerprint"),
                    str(
                        metadata.get(
                            "promotion_status", "pending" if candidate.parent_trial_id else "none"
                        )
                    ),
                    str(metadata.get("source_of_suggestion", candidate.reason.value)),
                    int(metadata.get("optimizer_generation", 0)),
                    metadata.get("schedule_target_repetitions"),
                    metadata.get("randomization_block"),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a trial row identifier")
            trial_id = cursor.lastrowid
            self._event(
                study_id,
                trial_id,
                "trial_proposed",
                {
                    "phase": phase_id,
                    "reason": candidate.reason.value,
                    "fidelity": int(candidate.fidelity),
                    "candidate_fingerprint": metadata.get("candidate_fingerprint", fingerprint),
                },
            )
            return trial_id

    def find_compatible_trial(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        environment_fingerprint: str,
        fidelity: int,
    ) -> dict[str, Any] | None:
        row = self.connection.execute(
            """
            SELECT * FROM trials
            WHERE study_id=? AND candidate_fingerprint=?
              AND environment_fingerprint=? AND fidelity=?
              AND status IN (?, ?, ?)
            ORDER BY id DESC LIMIT 1
            """,
            (
                study_id,
                candidate_fingerprint,
                environment_fingerprint,
                fidelity,
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            ),
        ).fetchone()
        return _decode_row(dict(row)) if row else None

    def find_reusable_failure(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        environment_fingerprint: str,
        fidelity: int,
    ) -> dict[str, Any] | None:
        deterministic = (
            TrialStatus.STATICALLY_INVALID.value,
            TrialStatus.UNSUPPORTED.value,
            TrialStatus.INFEASIBLE.value,
            TrialStatus.POLICY_INELIGIBLE.value,
        )
        placeholders = ",".join("?" for _ in deterministic)
        row = self.connection.execute(
            f"""
            SELECT * FROM trials
            WHERE study_id=? AND candidate_fingerprint=?
              AND environment_fingerprint=? AND fidelity=?
              AND (status IN ({placeholders})
                   OR (status=? AND proposal_reason=?))
            ORDER BY id DESC LIMIT 1
            """,
            (
                study_id,
                candidate_fingerprint,
                environment_fingerprint,
                fidelity,
                *deterministic,
                TrialStatus.OOM.value,
                ProposalReason.OOM_RETRY.value,
            ),
        ).fetchone()
        return _decode_row(dict(row)) if row else None

    def record_reuse(
        self,
        study_id: str,
        *,
        phase_id: str,
        source_trial_id: int,
        candidate_fingerprint: str,
        fidelity: int,
        kind: str,
        detail: dict[str, Any] | None = None,
        target_trial_id: int | None = None,
    ) -> None:
        """Record one semantic reuse fact idempotently.

        Pre-POST42 resume loops could append the same reuse observation on every
        pass because the audit row had no stable identity. Schema v9 carries both
        an optional target trial and a deterministic event key; use them so replay
        is audit-preserving rather than audit-amplifying.
        """
        payload = dict(detail or {})
        identity = {
            "phase_id": str(phase_id),
            "source_trial_id": int(source_trial_id),
            "target_trial_id": (
                int(target_trial_id) if target_trial_id is not None else None
            ),
            "candidate_fingerprint": str(candidate_fingerprint),
            "fidelity": int(fidelity),
            "kind": str(kind),
            "detail": payload,
        }
        event_key = json_fingerprint(identity)
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO reuse_events(
                    study_id, phase_id, source_trial_id, target_trial_id,
                    candidate_fingerprint, fidelity, kind, created_at, detail_json,
                    event_key
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    phase_id,
                    source_trial_id,
                    target_trial_id,
                    candidate_fingerprint,
                    fidelity,
                    kind,
                    utc_now(),
                    canonical_json(payload),
                    event_key,
                ),
            )
            if cursor.rowcount:
                self._event(
                    study_id,
                    target_trial_id if target_trial_id is not None else source_trial_id,
                    "trial_reused",
                    {
                        "phase": phase_id,
                        "kind": kind,
                        "source_trial_id": int(source_trial_id),
                        "target_trial_id": target_trial_id,
                        "event_key": event_key,
                        **payload,
                    },
                )

    def start_trial(self, study_id: str, trial_id: int) -> None:
        self._transition(
            study_id,
            trial_id,
            TrialStatus.RUNNING,
            started_at=utc_now(),
            expected=(TrialStatus.PROPOSED,),
        )

    def pause_trial_at_sample_boundary(
        self,
        study_id: str,
        trial_id: int,
        *,
        reason: str,
    ) -> dict[str, int]:
        """Make an interrupted trial resumable without losing committed samples."""

        paused_at = utc_now()
        exclusion_reason = reason.strip() or "trial paused before sample commit"
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE trials
                SET status=?, started_at=NULL, ended_at=NULL, error_class=NULL,
                    error_message=NULL
                WHERE id=? AND study_id=? AND status=?
                """,
                (
                    TrialStatus.PROPOSED.value,
                    trial_id,
                    study_id,
                    TrialStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"running trial {trial_id} was not found in study {study_id}")
            interrupted_executions = self.connection.execute(
                """
                UPDATE workload_executions
                SET completed_at=?, status='interrupted',
                    excluded_sample_reason=COALESCE(excluded_sample_reason, ?)
                WHERE study_id=? AND trial_id=? AND status='running'
                """,
                (paused_at, exclusion_reason, study_id, trial_id),
            ).rowcount
            completed_schedule_entries = self.connection.execute(
                """
                UPDATE phase_schedules AS schedule
                SET status='completed', completed_at=?
                WHERE schedule.study_id=? AND schedule.trial_id=?
                  AND schedule.status='running'
                  AND EXISTS (
                      SELECT 1 FROM workload_executions AS execution
                      WHERE execution.study_id=schedule.study_id
                        AND execution.trial_id=schedule.trial_id
                        AND execution.phase_id=schedule.phase_id
                        AND execution.candidate_fingerprint=schedule.candidate_fingerprint
                        AND execution.workload_definition_fingerprint=
                            schedule.workload_definition_fingerprint
                        AND execution.repetition_index=schedule.repetition_index
                        AND execution.status='completed'
                  )
                """,
                (paused_at, study_id, trial_id),
            ).rowcount
            reset_schedule_entries = self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='pending', started_at=NULL, completed_at=NULL
                WHERE study_id=? AND trial_id=? AND status='running'
                """,
                (study_id, trial_id),
            ).rowcount
            self._event(
                study_id,
                trial_id,
                "trial_paused_at_sample_boundary",
                {
                    "status": TrialStatus.PROPOSED.value,
                    "reason": exclusion_reason,
                    "interrupted_workload_executions": interrupted_executions,
                    "completed_schedule_entries": completed_schedule_entries,
                    "reset_schedule_entries": reset_schedule_entries,
                },
            )
        return {
            "interrupted_workload_executions": interrupted_executions,
            "completed_schedule_entries": completed_schedule_entries,
            "reset_schedule_entries": reset_schedule_entries,
        }

    def reopen_cleanly_interrupted_trial(
        self,
        study_id: str,
        trial_id: int,
        *,
        reason: str,
    ) -> dict[str, int]:
        """Repair a legacy terminal interrupt after cleanup was independently verified.

        Older runners terminalized a clean ``KeyboardInterrupt`` and skipped its
        remaining schedule.  Callers must verify the immutable cleanup artifact
        before using this narrowly-scoped migration.  Completed workload executions
        remain committed; only skipped work without a completed matching execution
        becomes pending again.
        """

        recovered_at = utc_now()
        recovery_reason = reason.strip() or "verified clean sample-boundary interruption"
        with self.connection:
            active = self.connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM workload_executions
                WHERE study_id=? AND trial_id=? AND status='running'
                """,
                (study_id, trial_id),
            ).fetchone()
            if active is not None and int(active["count"]) != 0:
                raise RuntimeError(
                    f"trial {trial_id} still has active workload executions"
                )
            cursor = self.connection.execute(
                """
                UPDATE trials
                SET status=?, started_at=NULL, ended_at=NULL, score=NULL,
                    qualified=0, error_class=NULL, error_message=NULL
                WHERE id=? AND study_id=? AND status=?
                """,
                (
                    TrialStatus.PROPOSED.value,
                    trial_id,
                    study_id,
                    TrialStatus.EXTERNALLY_INTERRUPTED.value,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(
                    f"externally interrupted trial {trial_id} was not found in study {study_id}"
                )
            completed_schedule_entries = self.connection.execute(
                """
                UPDATE phase_schedules AS schedule
                SET status='completed', completed_at=?
                WHERE schedule.study_id=? AND schedule.trial_id=?
                  AND schedule.status='skipped'
                  AND EXISTS (
                      SELECT 1 FROM workload_executions AS execution
                      WHERE execution.study_id=schedule.study_id
                        AND execution.trial_id=schedule.trial_id
                        AND execution.phase_id=schedule.phase_id
                        AND execution.candidate_fingerprint=schedule.candidate_fingerprint
                        AND execution.workload_definition_fingerprint=
                            schedule.workload_definition_fingerprint
                        AND execution.repetition_index=schedule.repetition_index
                        AND execution.status='completed'
                  )
                """,
                (recovered_at, study_id, trial_id),
            ).rowcount
            reset_schedule_entries = self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='pending', started_at=NULL, completed_at=NULL
                WHERE study_id=? AND trial_id=? AND status='skipped'
                """,
                (study_id, trial_id),
            ).rowcount
            self._event(
                study_id,
                trial_id,
                "clean_interrupted_trial_reopened",
                {
                    "status": TrialStatus.PROPOSED.value,
                    "reason": recovery_reason,
                    "completed_schedule_entries": completed_schedule_entries,
                    "reset_schedule_entries": reset_schedule_entries,
                },
            )
        return {
            "completed_schedule_entries": completed_schedule_entries,
            "reset_schedule_entries": reset_schedule_entries,
        }

    def finish_trial(self, study_id: str, trial_id: int, outcome: TrialOutcome) -> None:
        if not outcome.status.terminal:
            raise ValueError("trial outcome must have a terminal status")
        finished_at = utc_now()
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE trials
                SET status=?, ended_at=?, score=?, qualified=?, error_class=?,
                    error_message=?, resource_json=?
                WHERE id=? AND study_id=? AND status IN (?, ?)
                """,
                (
                    outcome.status.value,
                    finished_at,
                    outcome.score,
                    int(outcome.qualified),
                    outcome.error_class,
                    outcome.error_message,
                    canonical_json(outcome.resource_summary),
                    trial_id,
                    study_id,
                    TrialStatus.PROPOSED.value,
                    TrialStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"active trial {trial_id} was not found in study {study_id}")
            # Defensive invariant: a terminal trial must not retain an execution that
            # dashboards and lifecycle repair would continue to treat as active.
            interrupted_executions = self.connection.execute(
                """
                UPDATE workload_executions
                SET completed_at=?, status='interrupted',
                    excluded_sample_reason=COALESCE(
                        excluded_sample_reason,
                        'parent trial terminalized before sample commit'
                    )
                WHERE study_id=? AND trial_id=? AND status='running'
                """,
                (finished_at, study_id, trial_id),
            ).rowcount
            # A terminal trial can never legitimately retain pending/running schedule
            # entries. Mark the remainder skipped immediately so dashboards, resume and
            # reports do not carry orphaned randomized positions after correctness/OOM
            # or other terminal failures.
            self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='skipped', completed_at=?
                WHERE study_id=? AND trial_id=? AND status IN ('pending', 'running')
                """,
                (finished_at, study_id, trial_id),
            )
            for metric in outcome.metrics:
                self.connection.execute(
                    """
                    INSERT INTO workload_metrics(
                        trial_id, workload, measurement_runs, source_trial_id, reused,
                        benchmark_definition_fingerprint, prompt_tokens_requested,
                        prompt_tokens_actual, generated_tokens, prompt_tps, generation_tps,
                        ttfr_ms, estimated_prompt_processing_ms,
                        ttft_ms, e2e_ttft_ms, prompt_processing_ms,
                        generation_duration_ms, total_request_latency_ms,
                        inter_token_latency_mean_ms, inter_token_latency_p50_ms,
                        inter_token_latency_p95_ms, total_tokens_per_second,
                        e2e_ms, inter_token_ms, mtp_proposed, mtp_accepted,
                        correctness_passed, correctness_failure_reason,
                        metric_schema_version, parser_version, source_metric_name,
                        raw_json
                    ) VALUES(
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        trial_id,
                        metric.workload,
                        int(metric.raw.get("_measurement_runs", 1)),
                        metric.raw.get("_source_trial_id"),
                        int(bool(metric.raw.get("_measurement_reused", False))),
                        metric.raw.get("_benchmark_definition_fingerprint"),
                        metric.prompt_tokens_requested,
                        metric.prompt_tokens_actual,
                        metric.generated_tokens,
                        metric.prompt_tps,
                        metric.generation_tps,
                        metric.ttfr_ms,
                        metric.estimated_prompt_processing_ms,
                        metric.ttft_ms,
                        metric.e2e_ttft_ms,
                        metric.prompt_processing_ms,
                        metric.generation_duration_ms,
                        metric.total_request_latency_ms,
                        metric.inter_token_latency_mean_ms,
                        metric.inter_token_latency_p50_ms,
                        metric.inter_token_latency_p95_ms,
                        metric.total_tokens_per_second,
                        metric.e2e_ms,
                        metric.inter_token_ms,
                        metric.mtp_proposed,
                        metric.mtp_accepted,
                        int(metric.correctness_passed),
                        metric.correctness_failure_reason,
                        metric.metric_schema_version,
                        metric.parser_version,
                        metric.source_metric_name,
                        canonical_json(metric.raw),
                    ),
                )
            self._event(
                study_id,
                trial_id,
                "trial_finished",
                {
                    "status": outcome.status.value,
                    "score": outcome.score,
                    "qualified": outcome.qualified,
                    "interrupted_workload_executions": interrupted_executions,
                },
            )

    def supersede_missing_baseline_failure(
        self,
        study_id: str,
        trial_id: int,
        *,
        resource_summary: dict[str, Any],
    ) -> None:
        """Recover a late MissingBaselineEvidence failure without losing samples.

        Raw workload executions remain durable/reusable.  The failed trial itself is
        excluded from racing/convergence and replaced by a fresh proposal after the
        canonical same-fidelity baseline has been measured.
        """
        with self.connection:
            previous = self.connection.execute(
                """
                SELECT status, error_class FROM trials
                WHERE id=? AND study_id=?
                """,
                (trial_id, study_id),
            ).fetchone()
            if previous is None:
                raise KeyError(f"trial {trial_id} not found in study {study_id}")
            if (
                str(previous["status"]) != TrialStatus.INTERNAL_ERROR.value
                or str(previous["error_class"] or "") != "MissingBaselineEvidence"
            ):
                raise ValueError(
                    f"trial {trial_id} is not a recoverable MissingBaselineEvidence failure"
                )
            cursor = self.connection.execute(
                """
                UPDATE trials
                SET status=?, qualified=0, resource_json=?
                WHERE id=? AND study_id=? AND status=? AND error_class=?
                """,
                (
                    TrialStatus.SUPERSEDED.value,
                    canonical_json(resource_summary),
                    trial_id,
                    study_id,
                    TrialStatus.INTERNAL_ERROR.value,
                    "MissingBaselineEvidence",
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"recoverable trial {trial_id} changed during recovery")
            self._event(
                study_id,
                trial_id,
                "missing_baseline_failure_superseded",
                {
                    "status": TrialStatus.SUPERSEDED.value,
                    "raw_workload_executions_preserved": True,
                    "normalized_cost_actual": resource_summary.get(
                        "normalized_cost_actual"
                    ),
                },
            )

    def reopen_superseded_missing_baseline_for_rescore(
        self,
        study_id: str,
        trial_id: int,
        *,
        recovery_detail: dict[str, Any],
    ) -> None:
        """Reopen a salvaged MissingBaselineEvidence row for zero-new-sample scoring.

        The original workload executions stay attached to the same trial id.  This
        is important: the source trial owns the fresh evidence and its historical
        compute cost, so reopening the same row avoids both double counting and
        pretending reused evidence is a second independent observation.
        """
        with self.connection:
            previous = self.connection.execute(
                """
                SELECT status, error_class, resource_json
                FROM trials WHERE id=? AND study_id=?
                """,
                (trial_id, study_id),
            ).fetchone()
            if previous is None:
                raise KeyError(f"trial {trial_id} not found in study {study_id}")
            if str(previous["status"]) != TrialStatus.SUPERSEDED.value:
                raise ValueError(f"trial {trial_id} is not superseded")
            resource = json.loads(str(previous["resource_json"] or "{}"))
            accounting = dict(resource.get("failure_cost_accounting", {}))
            source_error = str(
                accounting.get("source_error_class")
                or previous["error_class"]
                or ""
            )
            if source_error != "MissingBaselineEvidence":
                raise ValueError(
                    f"trial {trial_id} is not a MissingBaselineEvidence salvage row"
                )
            resource["zero_cost_rescore_recovery"] = {
                **dict(recovery_detail),
                "status": "pending",
                "source_error_class": "MissingBaselineEvidence",
                "reopened_at": utc_now(),
            }
            cursor = self.connection.execute(
                """
                UPDATE trials
                SET status=?, started_at=NULL, ended_at=NULL, score=NULL, qualified=0,
                    error_class=NULL, error_message=NULL, resource_json=?
                WHERE id=? AND study_id=? AND status=?
                """,
                (
                    TrialStatus.PROPOSED.value,
                    canonical_json(resource),
                    trial_id,
                    study_id,
                    TrialStatus.SUPERSEDED.value,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"superseded trial {trial_id} changed during reopen")
            self._event(
                study_id,
                trial_id,
                "missing_baseline_superseded_reopened_for_rescore",
                {
                    "status": TrialStatus.PROPOSED.value,
                    "raw_workload_executions_preserved": True,
                    **dict(recovery_detail),
                },
            )

    def record_trial_admission_reservation(
        self,
        study_id: str,
        trial_id: int,
        *,
        required_cost: float,
        base_cost: float,
        sentinel_cost: float,
        planned_full_cost: float | None,
        reusable_cost_avoided: float,
        phase_remaining: float | None,
        study_remaining: float,
    ) -> None:
        """Persist exact reuse-aware reservation for live RUNNING cost reporting."""
        with self.connection:
            row = self.connection.execute(
                "SELECT resource_json FROM trials WHERE id=? AND study_id=?",
                (trial_id, study_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"trial {trial_id} not found in study {study_id}")
            resource = json.loads(str(row["resource_json"] or "{}"))
            resource.update(
                {
                    "normalized_cost_reserved": float(required_cost),
                    "normalized_cost_reservation": {
                        "protocol": "post40-reuse-aware-running-reservation-v1",
                        "required_cost": float(required_cost),
                        "base_cost": float(base_cost),
                        "sentinel_cost": float(sentinel_cost),
                        "planned_full_cost": (
                            float(planned_full_cost)
                            if isinstance(planned_full_cost, (int, float))
                            else None
                        ),
                        "reusable_cost_avoided": float(reusable_cost_avoided),
                        "phase_remaining_at_admission": (
                            float(phase_remaining)
                            if isinstance(phase_remaining, (int, float))
                            else None
                        ),
                        "study_remaining_at_admission": float(study_remaining),
                        "recorded_at": utc_now(),
                    },
                }
            )
            self.connection.execute(
                "UPDATE trials SET resource_json=? WHERE id=? AND study_id=?",
                (canonical_json(resource), trial_id, study_id),
            )

    def reclassify_trial(
        self,
        study_id: str,
        trial_id: int,
        status: TrialStatus,
        *,
        resource_summary: dict[str, Any] | None = None,
    ) -> None:
        if status not in {TrialStatus.COMPLETED, TrialStatus.PROMOTED, TrialStatus.PRUNED}:
            raise ValueError("only successful terminal trials can be reclassified")
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE trials SET status=?, resource_json=COALESCE(?, resource_json)
                WHERE id=? AND study_id=? AND status IN (?, ?, ?)
                """,
                (
                    status.value,
                    (canonical_json(resource_summary) if resource_summary is not None else None),
                    trial_id,
                    study_id,
                    TrialStatus.COMPLETED.value,
                    TrialStatus.PROMOTED.value,
                    TrialStatus.PRUNED.value,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"successful trial {trial_id} not found in study {study_id}")
            self._event(
                study_id,
                trial_id,
                "trial_racing_decision",
                {
                    "status": status.value,
                    "resource_summary_updated": resource_summary is not None,
                },
            )

    def update_trial_derived_evidence(
        self,
        study_id: str,
        trial_id: int,
        *,
        score: float,
        resource_summary: dict[str, Any],
    ) -> None:
        """Replace migrated derived evidence without rewriting raw measurements."""

        if not math.isfinite(score):
            raise ValueError("derived trial score must be finite")
        encoded_resource = canonical_json(resource_summary)
        successful_statuses = (
            TrialStatus.COMPLETED.value,
            TrialStatus.PROMOTED.value,
            TrialStatus.PRUNED.value,
        )
        with self.connection:
            previous = self.connection.execute(
                """
                SELECT status, score, resource_json FROM trials
                WHERE id=? AND study_id=? AND status IN (?, ?, ?)
                """,
                (trial_id, study_id, *successful_statuses),
            ).fetchone()
            if previous is None:
                raise KeyError(f"successful trial {trial_id} not found in study {study_id}")
            cursor = self.connection.execute(
                """
                UPDATE trials SET score=?, resource_json=?
                WHERE id=? AND study_id=? AND status IN (?, ?, ?)
                """,
                (score, encoded_resource, trial_id, study_id, *successful_statuses),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"successful trial {trial_id} not found in study {study_id}")
            previous_resource = json.loads(str(previous["resource_json"]))
            self._event(
                study_id,
                trial_id,
                "trial_derived_evidence_updated",
                {
                    "status": str(previous["status"]),
                    "previous_score": previous["score"],
                    "score": score,
                    "previous_resource_fingerprint": json_fingerprint(previous_resource),
                    "resource_fingerprint": json_fingerprint(resource_summary),
                },
            )

    def register_workload_definition(
        self,
        study_id: str,
        *,
        name: str,
        fingerprint: str,
        definition: dict[str, Any],
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO workload_definitions(
                    study_id, name, fingerprint, definition_json, created_at
                ) VALUES(?, ?, ?, ?, ?)
                """,
                (study_id, name, fingerprint, canonical_json(definition), utc_now()),
            )

    def compatible_workload_executions(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        workload_definition_fingerprint: str,
        benchmark_environment_fingerprint: str,
    ) -> list[dict[str, Any]]:
        rows = [
            _decode_row(dict(row))
            for row in self.connection.execute(
                """
                SELECT * FROM workload_executions
                WHERE study_id=? AND candidate_fingerprint=?
                  AND workload_definition_fingerprint=?
                  AND benchmark_environment_fingerprint=?
                  AND status='completed'
                  AND correctness_passed=1
                  AND contamination_status='clean'
                  AND excluded_sample_reason IS NULL
                ORDER BY repetition_index, execution_id
                """,
                (
                    study_id,
                    candidate_fingerprint,
                    workload_definition_fingerprint,
                    benchmark_environment_fingerprint,
                ),
            ).fetchall()
        ]
        return self._attach_latest_evidence_classification(rows)

    def sentinel_evidence_candidates(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        benchmark_environment_fingerprint: str,
    ) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT execution.*, definition.name AS workload_name,
                   definition.definition_json AS joined_definition_json
            FROM workload_executions AS execution
            JOIN workload_definitions AS definition
              ON definition.study_id=execution.study_id
             AND definition.fingerprint=execution.workload_definition_fingerprint
            WHERE execution.study_id=?
              AND execution.candidate_fingerprint=?
              AND execution.benchmark_environment_fingerprint=?
              AND execution.status='completed'
              AND execution.correctness_passed=1
              AND execution.contamination_status='clean'
              AND execution.excluded_sample_reason IS NULL
            ORDER BY execution.completed_at DESC, execution.execution_id DESC
            """,
            (study_id, candidate_fingerprint, benchmark_environment_fingerprint),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for raw in rows:
            row = _decode_row(dict(raw))
            definition_raw = row.pop("joined_definition_json", "{}")
            try:
                definition = json.loads(str(definition_raw))
            except json.JSONDecodeError:
                definition = {}
            row["workload_definition"] = definition
            result.append(row)
        return self._attach_latest_evidence_classification(result)

    def missing_repetition_indices(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        workload_definition_fingerprint: str,
        benchmark_environment_fingerprint: str,
        target_repetitions: int,
    ) -> list[int]:
        completed = {
            int(row["repetition_index"])
            for row in self.compatible_workload_executions(
                study_id,
                candidate_fingerprint=candidate_fingerprint,
                workload_definition_fingerprint=workload_definition_fingerprint,
                benchmark_environment_fingerprint=benchmark_environment_fingerprint,
            )
        }
        return [index for index in range(target_repetitions) if index not in completed]

    def next_candidate_repetition_index(
        self,
        study_id: str,
        candidate_fingerprint: str,
    ) -> int:
        row = self.connection.execute(
            """
            SELECT MAX(repetition_index) AS maximum
            FROM workload_executions
            WHERE study_id=? AND candidate_fingerprint=?
              AND status='completed' AND correctness_passed=1
              AND contamination_status='clean'
            """,
            (study_id, candidate_fingerprint),
        ).fetchone()
        maximum = row["maximum"] if row else None
        return int(maximum) + 1 if isinstance(maximum, int) else 0

    def next_workload_repetition_index(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        workload_definition_fingerprint: str,
        benchmark_environment_fingerprint: str,
    ) -> int:
        row = self.connection.execute(
            """
            SELECT MAX(repetition_index) AS maximum
            FROM workload_executions
            WHERE study_id=? AND candidate_fingerprint=?
              AND workload_definition_fingerprint=?
              AND benchmark_environment_fingerprint=?
            """,
            (
                study_id,
                candidate_fingerprint,
                workload_definition_fingerprint,
                benchmark_environment_fingerprint,
            ),
        ).fetchone()
        maximum = row["maximum"] if row else None
        return int(maximum) + 1 if isinstance(maximum, int) else 0

    def ensure_trial_schedule_target(
        self,
        study_id: str,
        trial_id: int,
        target_repetitions: int,
    ) -> int:
        if target_repetitions < 1:
            raise ValueError("target_repetitions must be positive")
        with self.connection:
            self.connection.execute(
                """
                UPDATE trials
                SET schedule_target_repetitions=?
                WHERE study_id=? AND id=? AND schedule_target_repetitions IS NULL
                """,
                (target_repetitions, study_id, trial_id),
            )
            row = self.connection.execute(
                """
                SELECT schedule_target_repetitions FROM trials
                WHERE study_id=? AND id=?
                """,
                (study_id, trial_id),
            ).fetchone()
        if row is None:
            raise KeyError(f"trial {trial_id} not found in study {study_id}")
        persisted = row["schedule_target_repetitions"]
        if not isinstance(persisted, int) or persisted < 1:
            raise RuntimeError(f"trial {trial_id} has an invalid repetition target")
        return int(persisted)

    def start_workload_execution(
        self,
        study_id: str,
        *,
        trial_id: int,
        phase_id: str,
        candidate_fingerprint: str,
        workload_definition_fingerprint: str,
        benchmark_environment_fingerprint: str,
        fidelity_requested: int,
        repetition_index: int,
        randomization_block: int,
        prompt_tokens_requested: int,
        generation_tokens_requested: int,
        raw_artifact_path: str,
    ) -> int:
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT INTO workload_executions(
                    study_id, trial_id, phase_id, candidate_fingerprint,
                    workload_definition_fingerprint, benchmark_environment_fingerprint,
                    fidelity_requested, repetition_index, randomization_block,
                    started_at, status, raw_artifact_path, prompt_tokens_requested,
                    generation_tokens_requested
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    study_id,
                    trial_id,
                    phase_id,
                    candidate_fingerprint,
                    workload_definition_fingerprint,
                    benchmark_environment_fingerprint,
                    fidelity_requested,
                    repetition_index,
                    randomization_block,
                    utc_now(),
                    raw_artifact_path,
                    prompt_tokens_requested,
                    generation_tokens_requested,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a workload execution id")
            execution_id = int(cursor.lastrowid)
            self._event(
                study_id,
                trial_id,
                "workload_execution_started",
                {
                    "execution_id": execution_id,
                    "repetition_index": repetition_index,
                    "workload_definition_fingerprint": workload_definition_fingerprint,
                },
            )
            return execution_id

    def finish_workload_execution(
        self,
        execution_id: int,
        metric: WorkloadMetrics,
        *,
        status: str = "completed",
        contamination_status: str = "clean",
        contamination_reason: str | None = None,
        excluded_sample_reason: str | None = None,
        telemetry: dict[str, Any] | None = None,
        raw_telemetry_artifact: str | None = None,
        server_log_artifact: str | None = None,
    ) -> None:
        if status not in {"completed", "failed", "interrupted", "invalid"}:
            raise ValueError("invalid workload execution status")
        if status == "completed" and (
            not metric.correctness_passed
            or contamination_status != "clean"
            or excluded_sample_reason is not None
        ):
            status = "invalid"
            excluded_sample_reason = (
                excluded_sample_reason
                or metric.correctness_failure_reason
                or contamination_reason
                or "sample failed correctness or contamination gates"
            )
        source_names = metric.raw.get("source_metric_names", [])
        telemetry = telemetry or {}

        def json_value(name: str) -> str | None:
            value = telemetry.get(name)
            return canonical_json(value) if value is not None else None

        cache_evidence = metric.raw.get("cache_evidence")
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE workload_executions SET
                    completed_at=?, status=?, prompt_tokens_actual=?,
                    generation_tokens_actual=?, prompt_tps=?, generation_tps=?,
                    ttfr_ms=?, estimated_prompt_processing_ms=?,
                    ttft_ms=?, e2e_ttft_ms=?, prompt_processing_ms=?,
                    generation_duration_ms=?, total_request_latency_ms=?,
                    inter_token_latency_mean_ms=?, inter_token_latency_p50_ms=?,
                    inter_token_latency_p95_ms=?, total_tokens_per_second=?,
                    correctness_passed=?, correctness_failure_reason=?,
                    ram_before_mib=?, ram_after_mib=?, peak_ram_mib=?,
                    vram_before_by_gpu_json=?, vram_after_by_gpu_json=?,
                    peak_vram_by_gpu_json=?,
                    temperature_before_by_gpu_json=?,
                    temperature_after_by_gpu_json=?,
                    peak_temperature_by_gpu_json=?,
                    clock_before_by_gpu_json=?, clock_after_by_gpu_json=?,
                    minimum_clock_by_gpu_json=?, average_clock_by_gpu_json=?,
                    gpu_utilization_summary_json=?, cpu_utilization_summary_json=?,
                    power_summary_json=?, contamination_status=?,
                    contamination_reason=?, excluded_sample_reason=?,
                    source_metric_names_json=?, metric_schema_version=?,
                    parser_version=?, source_metric_name=?, cache_evidence_json=?,
                    raw_telemetry_artifact=?, server_log_artifact=?, raw_json=?
                WHERE execution_id=? AND status='running'
                """,
                (
                    utc_now(),
                    status,
                    metric.prompt_tokens_actual,
                    metric.generated_tokens,
                    metric.prompt_tps,
                    metric.generation_tps,
                    metric.ttfr_ms,
                    metric.estimated_prompt_processing_ms,
                    metric.ttft_ms,
                    metric.e2e_ttft_ms,
                    metric.prompt_processing_ms,
                    metric.generation_duration_ms,
                    metric.total_request_latency_ms,
                    metric.inter_token_latency_mean_ms,
                    metric.inter_token_latency_p50_ms,
                    metric.inter_token_latency_p95_ms,
                    metric.total_tokens_per_second,
                    int(metric.correctness_passed),
                    metric.correctness_failure_reason,
                    telemetry.get("ram_before_mib"),
                    telemetry.get("ram_after_mib"),
                    telemetry.get("peak_ram_mib"),
                    json_value("vram_before_by_gpu"),
                    json_value("vram_after_by_gpu"),
                    json_value("peak_vram_by_gpu"),
                    json_value("temperature_before_by_gpu"),
                    json_value("temperature_after_by_gpu"),
                    json_value("peak_temperature_by_gpu"),
                    json_value("clock_before_by_gpu"),
                    json_value("clock_after_by_gpu"),
                    json_value("minimum_clock_by_gpu"),
                    json_value("average_clock_by_gpu"),
                    json_value("gpu_utilization_summary"),
                    json_value("cpu_utilization_summary"),
                    json_value("power_summary"),
                    contamination_status,
                    contamination_reason,
                    excluded_sample_reason,
                    canonical_json(source_names),
                    metric.metric_schema_version,
                    metric.parser_version,
                    metric.source_metric_name,
                    (canonical_json(cache_evidence) if isinstance(cache_evidence, dict) else None),
                    raw_telemetry_artifact,
                    server_log_artifact,
                    canonical_json(metric.raw),
                    execution_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"running workload execution {execution_id} not found")
            row = self.connection.execute(
                "SELECT study_id, trial_id FROM workload_executions WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            if row:
                self._event(
                    str(row["study_id"]),
                    int(row["trial_id"]),
                    "workload_execution_finished",
                    {"execution_id": execution_id, "status": status},
                )

    def trial_workload_executions(self, study_id: str, trial_id: int) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT * FROM workload_executions
            WHERE study_id=? AND trial_id=?
            ORDER BY execution_id
            """,
            (study_id, trial_id),
        ).fetchall()
        return self._attach_latest_evidence_classification(
            [_decode_row(dict(row)) for row in rows]
        )

    def _attach_latest_evidence_classification(
        self,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        execution_ids = [
            int(row["execution_id"])
            for row in rows
            if isinstance(row.get("execution_id"), int)
        ]
        if not execution_ids:
            return rows
        placeholders = ",".join("?" for _ in execution_ids)
        classifications = self.connection.execute(
            f"""
            SELECT classification.*
            FROM workload_evidence_classifications AS classification
            JOIN (
                SELECT execution_id, MAX(id) AS latest_id
                FROM workload_evidence_classifications
                WHERE execution_id IN ({placeholders})
                GROUP BY execution_id
            ) AS latest ON latest.latest_id=classification.id
            """,
            tuple(execution_ids),
        ).fetchall()
        by_execution = {
            int(row["execution_id"]): _decode_row(dict(row))
            for row in classifications
        }
        for row in rows:
            classification = by_execution.get(int(row.get("execution_id", -1)))
            if classification is not None:
                row["derived_evidence_classification"] = classification
        return rows

    def invalidate_workload_execution_for_contamination(
        self,
        study_id: str,
        execution_id: int,
        *,
        reason: str,
    ) -> bool:
        """Invalidate only the contaminated atomic workload execution."""
        with self.connection:
            row = self.connection.execute(
                """
                SELECT trial_id, workload_definition_fingerprint, repetition_index
                FROM workload_executions
                WHERE study_id=? AND execution_id=? AND status='completed'
                """,
                (study_id, execution_id),
            ).fetchone()
            if row is None:
                return False
            cursor = self.connection.execute(
                """
                UPDATE workload_executions
                SET status='invalid', contamination_status='external-process',
                    contamination_reason=?, excluded_sample_reason=COALESCE(
                        excluded_sample_reason, ?
                    )
                WHERE study_id=? AND execution_id=? AND status='completed'
                """,
                (reason, reason, study_id, execution_id),
            )
            self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='failed', completed_at=COALESCE(completed_at, ?)
                WHERE study_id=? AND trial_id=?
                  AND workload_definition_fingerprint=? AND repetition_index=?
                  AND status='completed'
                """,
                (
                    utc_now(),
                    study_id,
                    int(row["trial_id"]),
                    str(row["workload_definition_fingerprint"]),
                    int(row["repetition_index"]),
                ),
            )
            return cursor.rowcount == 1

    def invalidate_trial_executions_for_contamination(
        self,
        study_id: str,
        trial_id: int,
        *,
        reason: str,
    ) -> int:
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE workload_executions
                SET status='invalid', contamination_status='external-process',
                    contamination_reason=?, excluded_sample_reason=COALESCE(
                        excluded_sample_reason, ?
                    )
                WHERE study_id=? AND trial_id=? AND status='completed'
                """,
                (reason, reason, study_id, trial_id),
            )
            self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='failed', completed_at=COALESCE(completed_at, ?)
                WHERE study_id=? AND trial_id=? AND status='completed'
                """,
                (utc_now(), study_id, trial_id),
            )
            return cursor.rowcount

    def fail_workload_execution(
        self,
        execution_id: int,
        *,
        status: str,
        reason: str,
        telemetry: dict[str, Any] | None = None,
        raw_telemetry_artifact: str | None = None,
        server_log_artifact: str | None = None,
    ) -> None:
        telemetry = telemetry or {}
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE workload_executions
                SET completed_at=?, status=?, correctness_passed=0,
                    correctness_failure_reason=?, excluded_sample_reason=?,
                    ram_before_mib=?, ram_after_mib=?, peak_ram_mib=?,
                    vram_before_by_gpu_json=?, vram_after_by_gpu_json=?,
                    peak_vram_by_gpu_json=?,
                    temperature_before_by_gpu_json=?,
                    temperature_after_by_gpu_json=?,
                    peak_temperature_by_gpu_json=?,
                    clock_before_by_gpu_json=?, clock_after_by_gpu_json=?,
                    minimum_clock_by_gpu_json=?, average_clock_by_gpu_json=?,
                    gpu_utilization_summary_json=?, cpu_utilization_summary_json=?,
                    power_summary_json=?, raw_telemetry_artifact=?,
                    server_log_artifact=?
                WHERE execution_id=? AND status='running'
                """,
                (
                    utc_now(),
                    status,
                    reason,
                    reason,
                    telemetry.get("ram_before_mib"),
                    telemetry.get("ram_after_mib"),
                    telemetry.get("peak_ram_mib"),
                    _json_or_none(telemetry.get("vram_before_by_gpu")),
                    _json_or_none(telemetry.get("vram_after_by_gpu")),
                    _json_or_none(telemetry.get("peak_vram_by_gpu")),
                    _json_or_none(telemetry.get("temperature_before_by_gpu")),
                    _json_or_none(telemetry.get("temperature_after_by_gpu")),
                    _json_or_none(telemetry.get("peak_temperature_by_gpu")),
                    _json_or_none(telemetry.get("clock_before_by_gpu")),
                    _json_or_none(telemetry.get("clock_after_by_gpu")),
                    _json_or_none(telemetry.get("minimum_clock_by_gpu")),
                    _json_or_none(telemetry.get("average_clock_by_gpu")),
                    _json_or_none(telemetry.get("gpu_utilization_summary")),
                    _json_or_none(telemetry.get("cpu_utilization_summary")),
                    _json_or_none(telemetry.get("power_summary")),
                    raw_telemetry_artifact,
                    server_log_artifact,
                    execution_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"running workload execution {execution_id} not found")

    def reconcile_running_workload_executions(self, study_id: str) -> int:
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE workload_executions
                SET completed_at=?, status='interrupted',
                    excluded_sample_reason='optimizer stopped before sample commit'
                WHERE study_id=? AND status='running'
                """,
                (utc_now(), study_id),
            )
            return cursor.rowcount

    def recompute_workload_aggregate(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        workload_definition_fingerprint: str,
        benchmark_environment_fingerprint: str,
        confidence: float = 0.95,
        outlier_policy: str = "none",
    ) -> dict[str, Any]:
        rows = self.compatible_workload_executions(
            study_id,
            candidate_fingerprint=candidate_fingerprint,
            workload_definition_fingerprint=workload_definition_fingerprint,
            benchmark_environment_fingerprint=benchmark_environment_fingerprint,
        )
        metrics = (
            "prompt_tps",
            "generation_tps",
            "ttfr_ms",
            "estimated_prompt_processing_ms",
            "ttft_ms",
            "e2e_ttft_ms",
            "prompt_processing_ms",
            "generation_duration_ms",
            "total_request_latency_ms",
            "inter_token_latency_mean_ms",
            "inter_token_latency_p50_ms",
            "inter_token_latency_p95_ms",
            "total_tokens_per_second",
        )
        raw = {
            name: _aggregate_values(
                [float(row[name]) for row in rows if isinstance(row.get(name), (int, float))],
                confidence=confidence,
            )
            for name in metrics
        }
        excluded: dict[str, list[int]] = {}
        filtered: dict[str, Any] = {}
        for name in metrics:
            values = [
                (int(row["execution_id"]), float(row[name]))
                for row in rows
                if isinstance(row.get(name), (int, float))
            ]
            kept = values
            if outlier_policy == "mad" and len(values) >= 4:
                median = statistics.median(value for _execution, value in values)
                mad = statistics.median(abs(value - median) for _execution, value in values)
                if mad > 0:
                    kept = [item for item in values if abs(item[1] - median) <= 3.5 * mad]
                    excluded[name] = [
                        execution
                        for execution, _value in values
                        if execution not in {item[0] for item in kept}
                    ]
            filtered[name] = _aggregate_values(
                [value for _execution, value in kept],
                confidence=confidence,
            )
        result = {
            "sample_count": len(rows),
            "included_sample_count": len(rows),
            "excluded_sample_count": int(
                self.connection.execute(
                    """
                    SELECT COUNT(*) FROM workload_executions
                    WHERE study_id=? AND candidate_fingerprint=?
                      AND workload_definition_fingerprint=?
                      AND benchmark_environment_fingerprint=?
                      AND NOT (
                        status='completed' AND correctness_passed=1
                        AND contamination_status='clean'
                        AND excluded_sample_reason IS NULL
                      )
                    """,
                    (
                        study_id,
                        candidate_fingerprint,
                        workload_definition_fingerprint,
                        benchmark_environment_fingerprint,
                    ),
                ).fetchone()[0]
            ),
            "raw": raw,
            "filtered": filtered,
            "outlier_policy": outlier_policy,
            "detected_outliers": excluded,
            "excluded_sample_reasons": {
                **{
                    str(row["execution_id"]): (
                        row["excluded_sample_reason"]
                        or row["correctness_failure_reason"]
                        or row["contamination_reason"]
                        or f"status={row['status']}"
                    )
                    for row in self.connection.execute(
                        """
                        SELECT execution_id, status, excluded_sample_reason,
                               correctness_failure_reason, contamination_reason
                        FROM workload_executions
                        WHERE study_id=? AND candidate_fingerprint=?
                          AND workload_definition_fingerprint=?
                          AND benchmark_environment_fingerprint=?
                          AND NOT (
                            status='completed' AND correctness_passed=1
                            AND contamination_status='clean'
                            AND excluded_sample_reason IS NULL
                          )
                        """,
                        (
                            study_id,
                            candidate_fingerprint,
                            workload_definition_fingerprint,
                            benchmark_environment_fingerprint,
                        ),
                    )
                },
                **{
                    str(execution): f"{outlier_policy} outlier for {name}"
                    for name, executions in excluded.items()
                    for execution in executions
                },
            },
        }
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO workload_aggregates(
                    study_id, candidate_fingerprint, workload_definition_fingerprint,
                    benchmark_environment_fingerprint, computed_at, sample_count,
                    raw_aggregate_json, filtered_aggregate_json, outlier_policy
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(
                    study_id, candidate_fingerprint, workload_definition_fingerprint,
                    benchmark_environment_fingerprint
                ) DO UPDATE SET
                    computed_at=excluded.computed_at,
                    sample_count=excluded.sample_count,
                    raw_aggregate_json=excluded.raw_aggregate_json,
                    filtered_aggregate_json=excluded.filtered_aggregate_json,
                    outlier_policy=excluded.outlier_policy
                """,
                (
                    study_id,
                    candidate_fingerprint,
                    workload_definition_fingerprint,
                    benchmark_environment_fingerprint,
                    utc_now(),
                    len(rows),
                    canonical_json(raw),
                    canonical_json(filtered),
                    outlier_policy,
                ),
            )
        return result

    def record_qualification(
        self,
        study_id: str,
        *,
        trial_id: int | None,
        candidate_fingerprint: str,
        state: str,
        passed: bool,
        evidence: dict[str, Any],
        historical: bool = False,
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO qualification_results(
                    study_id, trial_id, candidate_fingerprint, qualification_state,
                    passed, historical, created_at, evidence_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    trial_id,
                    candidate_fingerprint,
                    state,
                    int(passed),
                    int(historical),
                    utc_now(),
                    canonical_json(evidence),
                ),
            )

    def record_tokenizer_resume_verification(
        self,
        study_id: str,
        verification: dict[str, Any],
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO tokenizer_resume_verifications(
                    study_id, verified_at, compatibility,
                    manifest_fingerprint, evidence_json
                ) VALUES(?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    utc_now(),
                    str(verification.get("compatibility", "incompatible")),
                    verification.get("manifest_fingerprint"),
                    canonical_json(verification),
                ),
            )

    def record_sentinel_event(
        self,
        study_id: str,
        *,
        trial_id: int,
        candidate_fingerprint: str,
        reason: str,
        status: str,
        scheduled: bool = True,
        completed: bool = False,
        result_fingerprint: str | None = None,
        evidence: dict[str, Any] | None = None,
        attempt_key: str | None = None,
        event_key: str | None = None,
        contract_fingerprint: str | None = None,
        benchmark_environment_fingerprint: str | None = None,
        satisfying_execution_id: int | None = None,
    ) -> str:
        """Append an auditable sentinel-attempt state transition.

        Pre-v9 ``sentinel_events`` was a lossy current-state projection keyed by
        candidate/reason.  POST42 never updates that projection.  Each transition
        is appended to ``sentinel_attempts`` and related transitions share an
        ``attempt_key``.  A completion without an explicit key attaches to the
        latest incomplete attempt for the same physical trial and reason.
        """
        now = utc_now()
        payload = dict(evidence or {})
        with self.connection:
            if attempt_key is None and completed:
                pending = self.connection.execute(
                    """
                    SELECT attempt_key FROM sentinel_attempts
                    WHERE study_id=? AND trial_id=? AND candidate_fingerprint=?
                      AND sentinel_reason=? AND completed=0
                      AND status IN ('scheduled', 'running')
                    ORDER BY id DESC LIMIT 1
                    """,
                    (study_id, trial_id, candidate_fingerprint, reason),
                ).fetchone()
                if pending is not None:
                    attempt_key = str(pending["attempt_key"])
            # The default identifies the logical sentinel task, not this Python
            # invocation.  Replaying the same migration/resume transition is
            # therefore idempotent.  A caller that intentionally starts a second
            # physical attempt can supply a distinct explicit ``attempt_key``.
            attempt_key = attempt_key or (
                "sentinel-attempt:"
                + json_fingerprint(
                    {
                        "study_id": study_id,
                        "trial_id": trial_id,
                        "candidate_fingerprint": candidate_fingerprint,
                        "sentinel_reason": reason,
                        "contract_fingerprint": contract_fingerprint,
                    }
                )
            )
            event_key = event_key or (
                attempt_key
                + ":transition:"
                + json_fingerprint(
                    {
                        "status": status,
                        "scheduled": bool(scheduled),
                        "completed": bool(completed),
                        "result_fingerprint": result_fingerprint,
                        "contract_fingerprint": contract_fingerprint,
                        "benchmark_environment_fingerprint": (
                            benchmark_environment_fingerprint
                        ),
                        "satisfying_execution_id": satisfying_execution_id,
                        "evidence": payload,
                    }
                )
            )
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO sentinel_attempts(
                    study_id, trial_id, candidate_fingerprint, attempt_key, event_key,
                    sentinel_reason, contract_fingerprint,
                    benchmark_environment_fingerprint, status, scheduled, completed,
                    result_fingerprint, satisfying_execution_id, evidence_json,
                    created_at, completed_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    trial_id,
                    candidate_fingerprint,
                    attempt_key,
                    event_key,
                    reason,
                    contract_fingerprint,
                    benchmark_environment_fingerprint,
                    status,
                    int(scheduled),
                    int(completed),
                    result_fingerprint,
                    satisfying_execution_id,
                    canonical_json(payload),
                    now,
                    now if completed else None,
                ),
            )
            if cursor.rowcount:
                self._event(
                    study_id,
                    trial_id,
                    "sentinel_attempt_state_recorded",
                    {
                        "attempt_key": attempt_key,
                        "event_key": event_key,
                        "status": status,
                        "scheduled": bool(scheduled),
                        "completed": bool(completed),
                        "reason": reason,
                        "contract_fingerprint": contract_fingerprint,
                        "satisfying_execution_id": satisfying_execution_id,
                    },
                )
        return attempt_key

    def sentinel_attempts(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str | None = None,
    ) -> list[dict[str, Any]]:
        where = ["study_id=?"]
        params: list[Any] = [study_id]
        if candidate_fingerprint is not None:
            where.append("candidate_fingerprint=?")
            params.append(candidate_fingerprint)
        rows = self.connection.execute(
            "SELECT * FROM sentinel_attempts WHERE "
            + " AND ".join(where)
            + " ORDER BY id",
            tuple(params),
        ).fetchall()
        return [_decode_row(dict(row)) for row in rows]

    def latest_sentinel_attempt_states(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str | None = None,
    ) -> list[dict[str, Any]]:
        rows = self.sentinel_attempts(
            study_id, candidate_fingerprint=candidate_fingerprint
        )
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            latest[str(row["attempt_key"])] = row
        return sorted(latest.values(), key=lambda row: int(row["id"]))

    def ensure_phase_schedule(
        self,
        study_id: str,
        phase_id: str,
        entries: list[ScheduledExecution],
    ) -> int:
        if not entries:
            return 0
        existing = {
            (
                str(row["candidate_fingerprint"]),
                str(row["workload_definition_fingerprint"]),
                int(row["repetition_index"]),
                str(row["schedule_reason"]),
            ): dict(row)
            for row in self.connection.execute(
                """
                SELECT schedule_id, trial_id, candidate_fingerprint,
                       workload_definition_fingerprint, repetition_index,
                       schedule_reason, status
                FROM phase_schedules WHERE study_id=? AND phase_id=?
                """,
                (study_id, phase_id),
            )
        }
        new_entries: list[ScheduledExecution] = []
        retry_entries: list[tuple[ScheduledExecution, int]] = []
        for entry in entries:
            identity = (
                entry.candidate_fingerprint,
                entry.workload_definition_fingerprint,
                entry.repetition_index,
                entry.schedule_reason,
            )
            prior = existing.get(identity)
            if prior is None:
                new_entries.append(entry)
            elif str(prior["status"]) in {"failed", "skipped"}:
                retry_entries.append((entry, int(prior["schedule_id"])))
        if not new_entries and not retry_entries:
            return 0
        base = int(
            self.connection.execute(
                """
                SELECT COALESCE(MAX(sequence_position) + 1, 0)
                FROM phase_schedules WHERE study_id=? AND phase_id=?
                """,
                (study_id, phase_id),
            ).fetchone()[0]
        )
        changed = 0
        with self.connection:
            for entry, schedule_id in retry_entries:
                cursor = self.connection.execute(
                    """
                    UPDATE phase_schedules
                    SET randomization_block=?, trial_id=?, seed=?, status='pending',
                        started_at=NULL, completed_at=NULL
                    WHERE schedule_id=? AND status IN ('failed', 'skipped')
                    """,
                    (
                        entry.randomization_block,
                        entry.trial_id,
                        entry.seed,
                        schedule_id,
                    ),
                )
                changed += cursor.rowcount
            for offset, entry in enumerate(new_entries):
                cursor = self.connection.execute(
                    """
                    INSERT OR IGNORE INTO phase_schedules(
                        study_id, phase_id, randomization_block,
                        sequence_position, trial_id, candidate_fingerprint,
                        workload_definition_fingerprint, repetition_index,
                        schedule_reason, seed, status, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        study_id,
                        phase_id,
                        entry.randomization_block,
                        base + offset,
                        entry.trial_id,
                        entry.candidate_fingerprint,
                        entry.workload_definition_fingerprint,
                        entry.repetition_index,
                        entry.schedule_reason,
                        entry.seed,
                        utc_now(),
                    ),
                )
                changed += cursor.rowcount
        return changed

    def schedule_entries(
        self,
        study_id: str,
        phase_id: str,
        *,
        trial_id: int | None = None,
        pending_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses = ["study_id=?", "phase_id=?"]
        values: list[Any] = [study_id, phase_id]
        if trial_id is not None:
            clauses.append("trial_id=?")
            values.append(trial_id)
        if pending_only:
            clauses.append("status='pending'")
        return [
            dict(row)
            for row in self.connection.execute(
                f"""
                SELECT * FROM phase_schedules
                WHERE {" AND ".join(clauses)}
                ORDER BY sequence_position
                """,
                values,
            ).fetchall()
        ]

    def transition_schedule_entry(
        self,
        schedule_id: int,
        *,
        from_status: str,
        to_status: str,
    ) -> None:
        updates = ["status=?"]
        values: list[Any] = [to_status]
        if to_status == "running":
            updates.append("started_at=?")
            values.append(utc_now())
        if to_status in {"completed", "failed", "skipped"}:
            updates.append("completed_at=?")
            values.append(utc_now())
        values.extend([schedule_id, from_status])
        with self.connection:
            cursor = self.connection.execute(
                f"""
                UPDATE phase_schedules SET {", ".join(updates)}
                WHERE schedule_id=? AND status=?
                """,
                values,
            )
            if cursor.rowcount != 1:
                raise KeyError(f"schedule entry {schedule_id} is not {from_status!r}")

    def reconcile_running_schedule_entries(
        self,
        study_id: str,
        phase_id: str,
    ) -> int:
        reconciled_at = utc_now()
        with self.connection:
            completed = self.connection.execute(
                """
                UPDATE phase_schedules AS schedule
                SET status='completed', completed_at=?
                WHERE schedule.study_id=? AND schedule.phase_id=?
                  AND schedule.status='running'
                  AND EXISTS (
                      SELECT 1 FROM workload_executions AS execution
                      WHERE execution.study_id=schedule.study_id
                        AND execution.trial_id=schedule.trial_id
                        AND execution.phase_id=schedule.phase_id
                        AND execution.candidate_fingerprint=schedule.candidate_fingerprint
                        AND execution.workload_definition_fingerprint=
                            schedule.workload_definition_fingerprint
                        AND execution.repetition_index=schedule.repetition_index
                        AND execution.status='completed'
                  )
                """,
                (reconciled_at, study_id, phase_id),
            ).rowcount
            reset = self.connection.execute(
                """
                UPDATE phase_schedules
                SET status='pending', started_at=NULL, completed_at=NULL
                WHERE study_id=? AND phase_id=? AND status='running'
                """,
                (study_id, phase_id),
            ).rowcount
            return completed + reset

    def has_qualification_state(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        states: set[str],
    ) -> bool:
        if not states:
            return False
        placeholders = ",".join("?" for _state in states)
        row = self.connection.execute(
            f"""
            SELECT 1
            FROM qualification_results
            WHERE study_id=?
              AND candidate_fingerprint=?
              AND passed=1
              AND historical=0
              AND qualification_state IN ({placeholders})
            LIMIT 1
            """,
            (study_id, candidate_fingerprint, *sorted(states)),
        ).fetchone()
        return row is not None

    def start_stress_run(
        self,
        study_id: str,
        *,
        trial_id: int,
        candidate_fingerprint: str,
        report_path: str,
    ) -> int:
        existing = self.connection.execute(
            """
            SELECT id FROM stress_runs
            WHERE study_id=? AND candidate_fingerprint=? AND status='running'
            ORDER BY id DESC LIMIT 1
            """,
            (study_id, candidate_fingerprint),
        ).fetchone()
        if existing is not None:
            return int(existing["id"])
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT INTO stress_runs(
                    study_id, trial_id, candidate_fingerprint, started_at,
                    status, report_path
                ) VALUES(?, ?, ?, ?, 'running', ?)
                """,
                (
                    study_id,
                    trial_id,
                    candidate_fingerprint,
                    utc_now(),
                    report_path,
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a stress run id")
            return int(cursor.lastrowid)

    def add_stress_cycle_result(
        self,
        stress_run_id: int,
        *,
        restart_index: int,
        cycle_index: int,
        cycle_type: str,
        attempted: bool,
        request_succeeded: bool,
        correctness_passed: bool,
        target_prompt_tokens: int | None,
        actual_prompt_tokens: int | None,
        generation_tokens: int | None,
        near_full_qualification_passed: bool,
        contamination_status: str,
        failure_reason: str | None,
        telemetry_artifact: str | None,
        server_log_artifact: str | None,
        evidence: dict[str, Any],
    ) -> bool:
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO stress_cycle_results(
                    stress_run_id, restart_index, cycle_index, cycle_type,
                    attempted, request_succeeded, correctness_passed,
                    target_prompt_tokens, actual_prompt_tokens, generation_tokens,
                    near_full_qualification_passed, contamination_status,
                    failure_reason, telemetry_artifact, server_log_artifact,
                    evidence_json, completed_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stress_run_id,
                    restart_index,
                    cycle_index,
                    cycle_type,
                    int(attempted),
                    int(request_succeeded),
                    int(correctness_passed),
                    target_prompt_tokens,
                    actual_prompt_tokens,
                    generation_tokens,
                    int(near_full_qualification_passed),
                    contamination_status,
                    failure_reason,
                    telemetry_artifact,
                    server_log_artifact,
                    canonical_json(evidence),
                    utc_now(),
                ),
            )
            return cursor.rowcount == 1

    def stress_cycle_results(self, stress_run_id: int) -> list[dict[str, Any]]:
        return [
            _decode_row(dict(row))
            for row in self.connection.execute(
                """
                SELECT * FROM stress_cycle_results
                WHERE stress_run_id=?
                ORDER BY restart_index, cycle_index
                """,
                (stress_run_id,),
            ).fetchall()
        ]

    def add_stress_sample(
        self,
        stress_run_id: int,
        *,
        restart_cycle: int,
        request_cycle: int,
        stable_checkpoint: bool,
        ram_mib: float | None,
        vram_by_gpu: dict[str, Any],
        temperature_by_gpu: dict[str, Any],
        clocks_by_gpu: dict[str, Any],
        throughput: float | None,
        request_succeeded: bool,
        evidence: dict[str, Any],
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO stress_samples(
                    stress_run_id, restart_cycle, request_cycle, captured_at,
                    stable_checkpoint, ram_mib, vram_by_gpu_json,
                    temperature_by_gpu_json, clocks_by_gpu_json, throughput,
                    request_succeeded, evidence_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stress_run_id,
                    restart_cycle,
                    request_cycle,
                    utc_now(),
                    int(stable_checkpoint),
                    ram_mib,
                    canonical_json(vram_by_gpu),
                    canonical_json(temperature_by_gpu),
                    canonical_json(clocks_by_gpu),
                    throughput,
                    int(request_succeeded),
                    canonical_json(evidence),
                ),
            )

    def finish_stress_run(
        self,
        stress_run_id: int,
        *,
        passed: bool,
        summary: dict[str, Any],
    ) -> None:
        with self.connection:
            cursor = self.connection.execute(
                """
                UPDATE stress_runs
                SET completed_at=?, status=?, summary_json=?
                WHERE id=? AND status='running'
                """,
                (
                    utc_now(),
                    "passed" if passed else "failed",
                    canonical_json(summary),
                    stress_run_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"running stress run {stress_run_id} not found")

    def register_artifacts(
        self,
        trial_id: int,
        directory: Path,
        *,
        verify_existing: bool = True,
    ) -> int:
        """Fingerprint trial evidence and reference it relative to the study root.

        ``verify_existing=False`` is the resume fast-path.  Trial artifacts are
        written/registered at their atomic commit boundary, so a normal resume
        only needs to discover files that were not registered yet (for example
        evidence left around by a crash between file creation and the DB commit).
        Re-hashing every already-registered multi-megabyte timeseries file on
        every resume can delay the scheduler for minutes without changing any
        scheduling decision.

        The default remains strict and re-hashes existing files.  The fast path
        still checks the durable relative path and size; new files and files whose
        size changed are hashed and upserted normally.
        """
        if not directory.is_dir():
            return 0
        study_root = self.path.parent.resolve()
        artifact_root = directory.resolve()
        try:
            artifact_root.relative_to(study_root)
        except ValueError as exc:
            raise ValueError("artifact directory must remain inside the study root") from exc
        scanned = 0
        changed = 0
        skipped_symlinks = 0
        with self.connection:
            trial = self.connection.execute(
                "SELECT study_id FROM trials WHERE id=?",
                (trial_id,),
            ).fetchone()
            if trial is None:
                raise KeyError(f"trial {trial_id} not found")
            study_id = str(trial["study_id"])
            for path in sorted(artifact_root.rglob("*")):
                if path.is_symlink():
                    skipped_symlinks += 1
                    continue
                if not path.is_file():
                    continue
                try:
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(artifact_root)
                    relative = resolved.relative_to(study_root)
                except (OSError, ValueError):
                    skipped_symlinks += 1
                    continue
                kind = _artifact_kind(path)
                scanned += 1
                existing = self.connection.execute(
                    """
                    SELECT kind, sha256, size_bytes, created_at
                    FROM artifacts
                    WHERE trial_id=? AND path=?
                    """,
                    (trial_id, relative.as_posix()),
                ).fetchone()
                stat = resolved.stat()
                size_bytes = int(stat.st_size)
                registered_at = None
                if existing is not None and existing["created_at"]:
                    try:
                        registered_at = datetime.fromisoformat(str(existing["created_at"]))
                        if registered_at.tzinfo is None:
                            registered_at = registered_at.replace(tzinfo=timezone.utc)
                    except (TypeError, ValueError):
                        registered_at = None
                file_mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
                unchanged_since_registration = (
                    registered_at is not None
                    and file_mtime <= registered_at + timedelta(seconds=1)
                )
                if (
                    not verify_existing
                    and existing is not None
                    and existing["kind"] == kind
                    and existing["sha256"]
                    and existing["size_bytes"] == size_bytes
                    and unchanged_since_registration
                ):
                    # Resume fast-path: this path was already committed to the
                    # artifact registry, its size is unchanged, and its mtime does
                    # not indicate a post-registration mutation.  Full checksum
                    # verification remains available through the default call.
                    continue
                fingerprint = chunked_file_fingerprint(resolved)
                if (
                    existing is not None
                    and existing["kind"] == kind
                    and existing["sha256"] == fingerprint["sha256"]
                    and existing["size_bytes"] == fingerprint["size_bytes"]
                ):
                    continue
                self.connection.execute(
                    """
                    INSERT INTO artifacts(
                        trial_id, kind, path, sha256, size_bytes, created_at
                    ) VALUES(?, ?, ?, ?, ?, ?)
                    ON CONFLICT(trial_id, path) DO UPDATE SET
                        kind=excluded.kind,
                        sha256=excluded.sha256,
                        size_bytes=excluded.size_bytes,
                        created_at=excluded.created_at
                    """,
                    (
                        trial_id,
                        kind,
                        relative.as_posix(),
                        fingerprint["sha256"],
                        fingerprint["size_bytes"],
                        utc_now(),
                    ),
                )
                changed += 1
            if changed or skipped_symlinks:
                self._event(
                    study_id,
                    trial_id,
                    "artifacts_registered",
                    {
                        "scanned": scanned,
                        "changed": changed,
                        "skipped_symlinks": skipped_symlinks,
                    },
                )
        return scanned

    def mark_running_interrupted(self, study_id: str) -> int:
        """Reopen crash-interrupted trials after owned-container recovery.

        Workload executions and schedules are reconciled separately at their atomic
        commit boundary.  No phase is special: once startup has removed every owned
        container, an unfinished trial can safely resume from its durable samples.
        """

        with self.connection:
            resumable_ids = [
                int(row["id"])
                for row in self.connection.execute(
                    """
                    SELECT id FROM trials
                    WHERE study_id=? AND status=?
                    """,
                    (study_id, TrialStatus.RUNNING.value),
                ).fetchall()
            ]
            if resumable_ids:
                self.connection.execute(
                    f"""
                    UPDATE trials
                    SET status=?, started_at=NULL, ended_at=NULL,
                        error_class=NULL, error_message=NULL
                    WHERE id IN ({",".join("?" for _ in resumable_ids)})
                    """,
                    (TrialStatus.PROPOSED.value, *resumable_ids),
                )
            for trial_id in resumable_ids:
                self._event(
                    study_id,
                    trial_id,
                    "trial_resume_scheduled",
                    {
                        "status": TrialStatus.PROPOSED.value,
                        "reason": "process ended before an atomic trial commit",
                    },
                )
            return len(resumable_ids)

    def list_trials(
        self,
        study_id: str,
        *,
        statuses: Iterable[TrialStatus] | None = None,
    ) -> list[dict[str, Any]]:
        parameters: list[Any] = [study_id]
        query = "SELECT * FROM trials WHERE study_id=?"
        if statuses:
            values = [status.value for status in statuses]
            query += " AND status IN (" + ",".join("?" for _ in values) + ")"
            parameters.extend(values)
        query += " ORDER BY id"
        return [
            _decode_row(dict(row)) for row in self.connection.execute(query, parameters).fetchall()
        ]

    def get_trial(self, trial_id: int) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM trials WHERE id=?",
            (int(trial_id),),
        ).fetchone()
        return _decode_row(dict(row)) if row else None

    def workload_metrics(self, trial_id: int) -> list[dict[str, Any]]:
        return [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM workload_metrics WHERE trial_id=? ORDER BY id", (trial_id,)
            ).fetchall()
        ]

    def reusable_workload_metrics(
        self,
        study_id: str,
        *,
        candidate_fingerprint: str,
        environment_fingerprint: str,
        benchmark_definition_fingerprint: str,
        required_runs: int,
    ) -> dict[str, dict[str, Any]]:
        rows = self.connection.execute(
            """
            SELECT wm.*, t.fidelity, t.ended_at
            FROM workload_metrics AS wm
            JOIN trials AS t ON t.id=wm.trial_id
            WHERE t.study_id=?
              AND t.candidate_fingerprint=?
              AND t.environment_fingerprint=?
              AND wm.benchmark_definition_fingerprint=?
              AND wm.measurement_runs>=?
              AND wm.correctness_passed=1
              AND t.status IN (?, ?, ?)
            ORDER BY t.fidelity DESC, t.id DESC, wm.id DESC
            """,
            (
                study_id,
                candidate_fingerprint,
                environment_fingerprint,
                benchmark_definition_fingerprint,
                required_runs,
                TrialStatus.COMPLETED.value,
                TrialStatus.PROMOTED.value,
                TrialStatus.PRUNED.value,
            ),
        ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            decoded = _decode_row(dict(row))
            result.setdefault(str(decoded["workload"]), decoded)
        return result

    def phase_trial_count(self, study_id: str, phase_id: str) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count FROM trials
            WHERE study_id=? AND phase_id=?
              AND status NOT IN (?, ?, ?, ?, ?, ?)
              AND NOT (status=? AND proposal_reason!=?)
            """,
            (
                study_id,
                phase_id,
                TrialStatus.PROPOSED.value,
                TrialStatus.STATICALLY_INVALID.value,
                TrialStatus.UNSUPPORTED.value,
                TrialStatus.INFEASIBLE.value,
                TrialStatus.POLICY_INELIGIBLE.value,
                TrialStatus.SUPERSEDED.value,
                TrialStatus.OOM.value,
                ProposalReason.OOM_RETRY.value,
            ),
        ).fetchone()
        return int(row["count"]) if row else 0

    def phase_has_trials(self, study_id: str, phase_id: str) -> bool:
        row = self.connection.execute(
            """
            SELECT 1 FROM trials
            WHERE study_id=? AND phase_id=? AND status!=?
            LIMIT 1
            """,
            (study_id, phase_id, TrialStatus.SUPERSEDED.value),
        ).fetchone()
        return row is not None

    def list_events(self, study_id: str) -> list[dict[str, Any]]:
        return [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM events WHERE study_id=? ORDER BY sequence",
                (study_id,),
            ).fetchall()
        ]

    def record_study_event(
        self,
        study_id: str,
        event: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist study-level audit evidence in the authoritative event log."""
        with self.connection:
            self._event(study_id, None, event, payload)

    def summary(self, study_id: str) -> dict[str, Any]:
        counts = {
            row["status"]: row["count"]
            for row in self.connection.execute(
                "SELECT status, COUNT(*) AS count FROM trials WHERE study_id=? GROUP BY status",
                (study_id,),
            )
        }
        best = self.connection.execute(
            """
            SELECT * FROM trials
            WHERE study_id=? AND score IS NOT NULL AND qualified=1
            ORDER BY score DESC LIMIT 1
            """,
            (study_id,),
        ).fetchone()
        fidelity = {
            str(row["fidelity"]): int(row["count"])
            for row in self.connection.execute(
                """
                SELECT fidelity, COUNT(*) AS count
                FROM trials WHERE study_id=? GROUP BY fidelity
                """,
                (study_id,),
            )
        }
        phase_counts = {
            str(row["phase_id"]): int(row["count"])
            for row in self.connection.execute(
                """
                SELECT phase_id, COUNT(*) AS count
                FROM trials WHERE study_id=? GROUP BY phase_id
                """,
                (study_id,),
            )
        }
        reuse = {
            str(row["kind"]): int(row["count"])
            for row in self.connection.execute(
                """
                SELECT kind, COUNT(*) AS count
                FROM reuse_events WHERE study_id=? GROUP BY kind
                """,
                (study_id,),
            )
        }
        execution_counts = {
            str(row["status"]): int(row["count"])
            for row in self.connection.execute(
                """
                SELECT status, COUNT(*) AS count
                FROM workload_executions
                WHERE study_id=?
                GROUP BY status
                """,
                (study_id,),
            )
        }
        execution_rows = self.connection.execute(
            """
            SELECT started_at, completed_at
            FROM workload_executions
            WHERE study_id=? AND status='completed'
            """,
            (study_id,),
        ).fetchall()
        benchmark_seconds = sum(
            max(
                0.0,
                float(
                    self.connection.execute(
                        "SELECT (julianday(?) - julianday(?)) * 86400",
                        (row["completed_at"], row["started_at"]),
                    ).fetchone()[0]
                    or 0.0
                ),
            )
            for row in execution_rows
        )
        sentinel_count = int(
            self.connection.execute(
                """
                SELECT COUNT(*)
                FROM workload_executions AS execution
                JOIN workload_definitions AS definition
                  ON definition.study_id=execution.study_id
                 AND definition.fingerprint=execution.workload_definition_fingerprint
                WHERE execution.study_id=? AND execution.status='completed'
                  AND definition.name='long-context-sentinel'
                """,
                (study_id,),
            ).fetchone()[0]
        )
        qualification_counts = {
            str(row["qualification_state"]): int(row["count"])
            for row in self.connection.execute(
                """
                SELECT qualification_state, COUNT(DISTINCT candidate_fingerprint) AS count
                FROM qualification_results
                WHERE study_id=? AND passed=1 AND historical=0
                GROUP BY qualification_state
                """,
                (study_id,),
            )
        }
        reuse_rows = [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM reuse_events WHERE study_id=?",
                (study_id,),
            )
        ]
        executions_reused = sum(
            int(row.get("detail", {}).get("executions_reused", 0))
            for row in reuse_rows
            if isinstance(row.get("detail"), dict)
        )
        new_executions_added = sum(
            int(row.get("detail", {}).get("new_executions_added", 0))
            for row in reuse_rows
            if isinstance(row.get("detail"), dict)
        )
        trial_resources = [
            _decode_row(dict(row)).get("resource", {})
            for row in self.connection.execute(
                "SELECT resource_json FROM trials WHERE study_id=?",
                (study_id,),
            )
        ]
        wait_seconds = sum(
            float(resource.get("environment_wait_seconds", 0.0))
            for resource in trial_resources
            if isinstance(resource, dict)
        )
        cooldown_seconds = sum(
            float(resource.get("cooldown_seconds", 0.0))
            for resource in trial_resources
            if isinstance(resource, dict)
        )
        pruned_before_long = int(
            self.connection.execute(
                """
                SELECT COUNT(*)
                FROM trials AS trial
                WHERE trial.study_id=? AND trial.status='pruned'
                  AND NOT EXISTS (
                    SELECT 1
                    FROM workload_executions AS execution
                    JOIN workload_definitions AS definition
                      ON definition.study_id=execution.study_id
                     AND definition.fingerprint=
                         execution.workload_definition_fingerprint
                    WHERE execution.trial_id=trial.id
                      AND execution.status='completed'
                      AND CAST(
                          json_extract(definition.definition_json, '$.prompt_tokens')
                          AS INTEGER
                      ) >= 32768
                  )
                """,
                (study_id,),
            ).fetchone()[0]
        )
        cache_rows = [
            _decode_row(dict(row)).get("cache_evidence")
            for row in self.connection.execute(
                """
                SELECT cache_evidence_json FROM workload_executions
                WHERE study_id=? AND cache_evidence_json IS NOT NULL
                """,
                (study_id,),
            )
        ]
        cache_evidence = [
            row
            for row in cache_rows
            if isinstance(row, dict)
            and bool(row.get("cache_reuse_expected") or row.get("prefix_cache_protocol_requested"))
        ]
        metric_availability = {
            name: int(
                self.connection.execute(
                    f"""
                    SELECT COUNT(*) FROM workload_executions
                    WHERE study_id=? AND status='completed' AND {name} IS NOT NULL
                    """,
                    (study_id,),
                ).fetchone()[0]
            )
            for name in (
                "ttfr_ms",
                "estimated_prompt_processing_ms",
                "e2e_ttft_ms",
                "total_request_latency_ms",
            )
        }
        sentinel_rows = [
            _decode_row(dict(row))
            for row in self.connection.execute(
                "SELECT * FROM sentinel_events WHERE study_id=? ORDER BY id",
                (study_id,),
            )
        ]
        current_study = self.get_study(study_id) or {}
        schedule_rows = self.schedule_entries(
            study_id,
            str(current_study.get("active_phase_id") or ""),
        )
        pending_schedule = [row for row in schedule_rows if row.get("status") == "pending"]
        latest_tokenizer = self.connection.execute(
            """
            SELECT * FROM tokenizer_resume_verifications
            WHERE study_id=? ORDER BY id DESC LIMIT 1
            """,
            (study_id,),
        ).fetchone()
        latest_stress = self.connection.execute(
            """
            SELECT * FROM stress_runs
            WHERE study_id=? ORDER BY id DESC LIMIT 1
            """,
            (study_id,),
        ).fetchone()
        stress_status: dict[str, Any] | None = None
        if latest_stress is not None:
            decoded_stress = _decode_row(dict(latest_stress))
            cycles = self.stress_cycle_results(int(latest_stress["id"]))
            near_full = [row for row in cycles if row.get("cycle_type") == "near-full"]
            required = (
                decoded_stress.get("summary", {})
                .get("configured_policy", {})
                .get("near_full_cycles")
                if isinstance(decoded_stress.get("summary"), dict)
                else None
            )
            successful = sum(
                1
                for row in near_full
                if row.get("request_succeeded")
                and row.get("correctness_passed")
                and row.get("near_full_qualification_passed")
                and row.get("contamination_status") == "clean"
            )
            stress_status = {
                "stress_run_id": int(latest_stress["id"]),
                "status": latest_stress["status"],
                "near_full_attempted": len(near_full),
                "near_full_successful": successful,
                "required_near_full_cycles": required,
                "independent_gate_passed": (
                    successful >= int(required) if isinstance(required, int) else None
                ),
            }
        return {
            "study": self.get_study(study_id),
            "counts": counts,
            "phases": self.list_phases(study_id),
            "phase_trial_counts": phase_counts,
            "fidelity_distribution": fidelity,
            "reuse": reuse,
            "benchmark_executions": execution_counts,
            "completed_benchmark_executions": execution_counts.get("completed", 0),
            "reused_executions": executions_reused,
            "new_executions_added_during_promotion": new_executions_added,
            "duplicate_executions_avoided": executions_reused,
            "long_context_sentinel_executions": sentinel_count,
            "qualification_states": qualification_counts,
            "near_full_qualified_candidates": qualification_counts.get("near-full-qualified", 0)
            + qualification_counts.get("confirmation-qualified", 0)
            + qualification_counts.get("stress-qualified", 0)
            + qualification_counts.get("production-qualified", 0),
            "stress_qualified_candidates": qualification_counts.get("stress-qualified", 0)
            + qualification_counts.get("production-qualified", 0),
            "time_spent_benchmarking_seconds": benchmark_seconds,
            "time_spent_waiting_for_gpus_seconds": wait_seconds,
            "time_spent_cooling_down_seconds": cooldown_seconds,
            "candidates_pruned_before_long_context": pruned_before_long,
            "cached_workloads": {
                "executions": len(cache_evidence),
                "protocol_completed": sum(
                    bool(row.get("prefix_cache_protocol_completed")) for row in cache_evidence
                ),
                "direct_telemetry_available": sum(
                    bool(row.get("direct_cache_telemetry_available")) for row in cache_evidence
                ),
                "reuse_inferred": sum(
                    bool(row.get("cache_reuse_inferred")) for row in cache_evidence
                ),
                "reuse_confirmed": sum(
                    bool(row.get("cache_reuse_confirmed")) for row in cache_evidence
                ),
                "evidence_policies": sorted(
                    {
                        str(row["cache_evidence_policy"])
                        for row in cache_evidence
                        if row.get("cache_evidence_policy")
                    }
                ),
            },
            "metric_availability": {
                "ttfr": metric_availability["ttfr_ms"],
                "estimated_prompt_processing": metric_availability[
                    "estimated_prompt_processing_ms"
                ],
                "e2e_ttft": metric_availability["e2e_ttft_ms"],
                "total_request_latency": metric_availability["total_request_latency_ms"],
            },
            "sentinels": {
                "scheduled": sum(bool(row.get("sentinel_scheduled")) for row in sentinel_rows),
                "scheduled_by_cadence": sum(
                    "cadence" in str(row.get("sentinel_reason", "")) for row in sentinel_rows
                ),
                "scheduled_by_new_incumbent": sum(
                    "new-incumbent" in str(row.get("sentinel_reason", "")) for row in sentinel_rows
                ),
                "scheduled_by_memory_boundary": sum(
                    "memory-feasibility-boundary" in str(row.get("sentinel_reason", ""))
                    for row in sentinel_rows
                ),
                "completed": sum(bool(row.get("sentinel_completed")) for row in sentinel_rows),
                "reused": sum(row.get("status") == "reused" for row in sentinel_rows),
                "failed": sum(row.get("status") == "failed" for row in sentinel_rows),
                "skipped": sum(row.get("status") == "skipped" for row in sentinel_rows),
                "deferred_budget": sum(
                    row.get("status") == "deferred-budget" for row in sentinel_rows
                ),
            },
            "randomization": {
                "current_block": (
                    int(pending_schedule[0]["randomization_block"]) if pending_schedule else None
                ),
                "next_scheduled_execution": (pending_schedule[0] if pending_schedule else None),
                "completed_schedule_positions": sum(
                    row.get("status") == "completed" for row in schedule_rows
                ),
                "pending_positions": len(pending_schedule),
            },
            "tokenizer_resume": (
                _decode_row(dict(latest_tokenizer)) if latest_tokenizer is not None else None
            ),
            "stress": stress_status,
            "best_qualified": _decode_row(dict(best)) if best else None,
        }

    def _transition(
        self,
        study_id: str,
        trial_id: int,
        status: TrialStatus,
        *,
        started_at: str | None = None,
        expected: tuple[TrialStatus, ...],
    ) -> None:
        expected_values = [item.value for item in expected]
        with self.connection:
            cursor = self.connection.execute(
                f"""
                UPDATE trials SET status=?, started_at=COALESCE(?, started_at)
                WHERE id=? AND study_id=?
                  AND status IN ({",".join("?" for _ in expected_values)})
                """,
                (status.value, started_at, trial_id, study_id, *expected_values),
            )
            if cursor.rowcount != 1:
                raise KeyError(
                    f"trial {trial_id} is not in the expected state for study {study_id}"
                )
            self._event(study_id, trial_id, "trial_status", {"status": status.value})

    def _event(
        self, study_id: str, trial_id: int | None, event: str, payload: dict[str, Any]
    ) -> None:
        created_at = utc_now()
        self.connection.execute(
            """
            INSERT INTO events(study_id, trial_id, created_at, event, payload_json)
            VALUES(?, ?, ?, ?, ?)
            """,
            (study_id, trial_id, created_at, event, canonical_json(payload)),
        )
        self._events_dirty = True

    def _rebuild_event_mirror(self) -> None:
        rows = self.connection.execute(
            """
            SELECT sequence, study_id, trial_id, created_at, event, payload_json
            FROM events ORDER BY sequence
            """
        ).fetchall()
        lines: list[str] = []
        for row in rows:
            try:
                payload = json.loads(str(row["payload_json"]))
            except json.JSONDecodeError:
                payload = {"_raw_payload_json": row["payload_json"]}
            lines.append(
                canonical_json(
                    {
                        "sequence": int(row["sequence"]),
                        "study_id": str(row["study_id"]),
                        "trial_id": (
                            int(row["trial_id"]) if row["trial_id"] is not None else None
                        ),
                        "created_at": str(row["created_at"]),
                        "event": str(row["event"]),
                        "payload": payload,
                    }
                )
            )
        atomic_write_text(
            self.path.parent / "events.jsonl",
            ("\n".join(lines) + "\n") if lines else "",
        )
        self._events_dirty = False


def _decode_row(row: dict[str, Any]) -> dict[str, Any]:
    for key in (
        "config_json",
        "parameters_json",
        "resource_json",
        "raw_json",
        "snapshot_json",
        "payload_json",
        "detail_json",
        "definition_json",
        "peak_vram_by_gpu_json",
        "vram_before_by_gpu_json",
        "vram_after_by_gpu_json",
        "temperature_by_gpu_json",
        "temperature_before_by_gpu_json",
        "temperature_after_by_gpu_json",
        "peak_temperature_by_gpu_json",
        "clocks_by_gpu_json",
        "clock_before_by_gpu_json",
        "clock_after_by_gpu_json",
        "minimum_clock_by_gpu_json",
        "average_clock_by_gpu_json",
        "gpu_utilization_summary_json",
        "cpu_utilization_summary_json",
        "power_summary_json",
        "cache_evidence_json",
        "source_metric_names_json",
        "raw_aggregate_json",
        "filtered_aggregate_json",
        "evidence_json",
        "summary_json",
        "configured_json",
        "consumed_json",
        "source_metadata_json",
        "plan_json",
        "reasons_json",
        "report_json",
    ):
        if key in row and isinstance(row[key], str):
            with suppress(json.JSONDecodeError):
                row[key.removesuffix("_json")] = json.loads(row[key])
    return row


def _json_or_none(value: Any) -> str | None:
    return canonical_json(value) if value is not None else None


def _artifact_kind(path: Path) -> str:
    name = path.name
    if name.endswith(".command.json") or name == "docker-command.json":
        return "command"
    if name.endswith(".process.json") or name == "docker-start.json":
        return "process"
    if name.endswith(".benchy.json"):
        return "benchy_json"
    if name.endswith(".jsonl"):
        return "timeseries"
    if name.endswith(".log"):
        return "log"
    if "telemetry" in name:
        return "telemetry"
    return "evidence"


def _aggregate_values(values: list[float], *, confidence: float) -> dict[str, Any]:
    data = [value for value in values if math.isfinite(value)]
    if not data:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "stdev": None,
            "mad": None,
            "confidence_interval": [None, None],
            "minimum": None,
            "maximum": None,
        }
    ordered = sorted(data)
    median = statistics.median(ordered)
    if len(ordered) == 1:
        low = high = ordered[0]
    else:
        alpha = (1 - confidence) / 2
        low_index = max(0, int(alpha * len(ordered)))
        high_index = min(len(ordered) - 1, int((1 - alpha) * len(ordered)) - 1)
        low, high = ordered[low_index], ordered[high_index]
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "median": median,
        "stdev": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "mad": statistics.median(abs(value - median) for value in ordered),
        "confidence_interval": [low, high],
        "minimum": min(ordered),
        "maximum": max(ordered),
    }
