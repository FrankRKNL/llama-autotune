from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

_PROMPT_TIMING = re.compile(r"prompt eval time = .*?/\s*(?P<tokens>\d+) tokens")
_EVAL_TIMING = re.compile(r"(?<!prompt )eval time = .*?/\s*(?P<tokens>\d+) tokens")
_TIMESTAMP = re.compile(r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\S+Z)\s")


@dataclass(frozen=True)
class ServerRequestUsage:
    timestamp: datetime | None
    prompt_tokens: int
    generation_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.generation_tokens


@dataclass(frozen=True)
class ForensicPhysicalUsage:
    prompt_tokens: int
    generation_tokens: int
    total_tokens: int
    request_count: int
    basis: str
    observed: bool
    evidence: dict[str, Any]


def parse_server_request_usage(text: str) -> tuple[ServerRequestUsage, ...]:
    """Parse llama.cpp request-level token work from durable print_timing blocks.

    Model-load warmup is intentionally absent: llama.cpp does not emit a request
    ``print_timing`` record for it.  These rows therefore represent inference
    requests issued by correctness probes, llama-benchy and content probes.
    """

    rows: list[ServerRequestUsage] = []
    pending_index: int | None = None
    for raw in str(text or "").splitlines():
        timestamp_match = _TIMESTAMP.match(raw)
        timestamp = _parse_timestamp(timestamp_match.group("timestamp")) if timestamp_match else None
        prompt_match = _PROMPT_TIMING.search(raw)
        if prompt_match:
            rows.append(
                ServerRequestUsage(
                    timestamp=timestamp,
                    prompt_tokens=int(prompt_match.group("tokens")),
                    generation_tokens=0,
                )
            )
            pending_index = len(rows) - 1
            continue
        if pending_index is None:
            continue
        eval_match = _EVAL_TIMING.search(raw)
        if eval_match:
            previous = rows[pending_index]
            rows[pending_index] = ServerRequestUsage(
                timestamp=previous.timestamp,
                prompt_tokens=previous.prompt_tokens,
                generation_tokens=int(eval_match.group("tokens")),
            )
            pending_index = None
    return tuple(rows)


def reconstruct_historical_trial_usage(
    *,
    trials_root: Path,
    database: Any,
    study_id: str,
    trial_id: int,
    fidelity: int,
) -> ForensicPhysicalUsage | None:
    """Reconstruct historical inference work without requiring live model assets.

    A forensics/export bundle may deliberately omit the immutable tokenizer and
    external template while retaining the authoritative server/process evidence.
    Reconciliation must not invent tokenization in that case.  This resolver uses
    only exact request timings from compatible exported trials and fails closed
    when no defensible reconstruction is possible.

    Precedence:
      1. A server log covering every exported llama-benchy process is observed.
      2. A stale/overwritten top-level log plus an exact process-shape donor uses
         the donor's verified original run and adds the observed later log work.
      3. Missing trial artifacts are conservatively modelled from per-workload
         process maxima and same-fidelity out-of-process overhead observed in the
         same export/environment. Interrupted atomic rows are charged as a full
         process; each additional trial start reserves another observed startup
         correctness request.
    """

    profiles = _build_export_profiles(trials_root)
    target_dir = trials_root / f"trial-{int(trial_id):06d}"
    target = profiles.get(int(trial_id))

    if target and target["server_total"] is not None and target["process_file_count"]:
        if target["covered_process_count"] == target["process_file_count"]:
            return _usage_from_total(
                target["server_prompt"],
                target["server_generation"],
                basis="observed-server-log-complete",
                observed=True,
                evidence={
                    "trial_id": int(trial_id),
                    "server_log": str(target_dir / "server.log"),
                    "process_file_count": target["process_file_count"],
                    "covered_process_count": target["covered_process_count"],
                    "request_count": target["server_request_count"],
                },
            )

        # POST40/POST41 could overwrite a trial's top-level server.log during a
        # database-only-looking rescore.  An exact process multiset on another
        # exported trial supplies the original protocol token work; the stale log
        # is retained as additional observed compute rather than discarded.
        shape = Counter(target["process_workloads"])
        donors = [
            profile
            for donor_id, profile in profiles.items()
            if donor_id != int(trial_id)
            and profile["process_file_count"]
            and profile["covered_process_count"] == profile["process_file_count"]
            and Counter(profile["process_workloads"]) == shape
        ]
        if donors:
            donor = max(donors, key=lambda item: int(item["server_total"] or 0))
            prompt = int(donor["server_prompt"]) + int(target["server_prompt"] or 0)
            generation = int(donor["server_generation"]) + int(
                target["server_generation"] or 0
            )
            return _usage_from_total(
                prompt,
                generation,
                basis="compatible-process-shape-plus-observed-later-log",
                observed=False,
                evidence={
                    "trial_id": int(trial_id),
                    "donor_trial_id": int(donor["trial_id"]),
                    "process_shape": dict(shape),
                    "donor_original_tokens": int(donor["server_total"]),
                    "additional_observed_log_tokens": int(target["server_total"] or 0),
                    "reason": "top-level log does not overlap exported benchmark process windows",
                },
            )

    # Exporters may omit low-value trial directories while preserving database
    # execution rows. Reconstruct their admission-equivalent work only from
    # process costs and overhead observed in the same bundle.
    execution_rows = database.connection.execute(
        """
        SELECT execution.status, definition.name
        FROM workload_executions AS execution
        JOIN workload_definitions AS definition
          ON definition.study_id=execution.study_id
         AND definition.fingerprint=execution.workload_definition_fingerprint
        WHERE execution.study_id=? AND execution.trial_id=?
          AND execution.status IN ('completed', 'interrupted')
        ORDER BY execution.execution_id
        """,
        (study_id, int(trial_id)),
    ).fetchall()
    if not execution_rows:
        # Truly reuse-only/database-only trials consumed no benchmark inference.
        return _usage_from_total(
            0,
            0,
            basis="no-owned-physical-executions",
            observed=False,
            evidence={"trial_id": int(trial_id), "owned_execution_rows": 0},
        )

    process_max: dict[str, int] = defaultdict(int)
    overhead_by_fidelity: dict[int, int] = defaultdict(int)
    correctness_primary = 0
    for profile in profiles.values():
        if profile["covered_process_count"] != profile["process_file_count"]:
            continue
        for name, values in profile["process_tokens_by_workload"].items():
            if values:
                process_max[name] = max(process_max[name], max(values))
        profile_fidelity = _trial_fidelity(database, study_id, int(profile["trial_id"]))
        if profile_fidelity is not None:
            overhead_by_fidelity[profile_fidelity] = max(
                overhead_by_fidelity[profile_fidelity], int(profile["outside_process_tokens"])
            )
        first = profile.get("outside_process_requests", [])
        if first:
            # Every normal trial starts with EndpointClient.correctness_sentinel.
            correctness_primary = max(correctness_primary, int(first[0]))

    workload_tokens = 0
    missing: list[str] = []
    status_counts: Counter[str] = Counter()
    workload_counts: Counter[str] = Counter()
    for execution in execution_rows:
        name = _normalize_workload_name(str(execution["name"]))
        status_counts[str(execution["status"])] += 1
        workload_counts[name] += 1
        cost = process_max.get(name)
        if not cost:
            missing.append(name)
        else:
            workload_tokens += int(cost)
    base_overhead = overhead_by_fidelity.get(int(fidelity))
    if missing or base_overhead is None:
        return None

    starts = _trial_start_count(database, study_id, int(trial_id))
    restart_overhead = max(0, starts - 1) * correctness_primary
    total = workload_tokens + int(base_overhead) + restart_overhead
    # This path intentionally stores total-only conservative modelling. Prompt vs
    # generation split is not claimed when the source trial log was not exported.
    return ForensicPhysicalUsage(
        prompt_tokens=0,
        generation_tokens=0,
        total_tokens=total,
        request_count=0,
        basis="compatible-export-protocol-model",
        observed=False,
        evidence={
            "trial_id": int(trial_id),
            "fidelity": int(fidelity),
            "workload_counts": dict(workload_counts),
            "execution_status_counts": dict(status_counts),
            "process_max_tokens": {name: process_max[name] for name in workload_counts},
            "same_fidelity_outside_process_tokens": int(base_overhead),
            "trial_start_count": starts,
            "extra_startup_correctness_tokens": restart_overhead,
            "interrupted_rows_charged_as_full_process": int(status_counts.get("interrupted", 0)),
        },
    )


def _build_export_profiles(trials_root: Path) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for trial_dir in sorted(trials_root.glob("trial-*")):
        if not trial_dir.is_dir():
            continue
        try:
            trial_id = int(trial_dir.name.removeprefix("trial-"))
        except ValueError:
            continue
        server_log = trial_dir / "server.log"
        if not server_log.is_file():
            continue
        requests = parse_server_request_usage(server_log.read_text(encoding="utf-8", errors="replace"))
        process_files = sorted((trial_dir / "benchmarks").glob("*.process.json"))
        process_tokens: dict[str, list[int]] = defaultdict(list)
        process_workloads: list[str] = []
        covered = 0
        covered_request_indexes: set[int] = set()
        for process_path in process_files:
            try:
                payload = json.loads(process_path.read_text(encoding="utf-8"))
                start = _parse_timestamp(str(payload["started_at"]))
                end = _parse_timestamp(str(payload["ended_at"]))
            except (OSError, KeyError, ValueError, json.JSONDecodeError):
                continue
            name = _workload_from_process_name(process_path.name)
            process_workloads.append(name)
            indexes = [
                index
                for index, request in enumerate(requests)
                if request.timestamp is not None and start <= request.timestamp <= end
            ]
            if indexes:
                covered += 1
                covered_request_indexes.update(indexes)
            process_tokens[name].append(sum(requests[index].total_tokens for index in indexes))
        outside = [
            request.total_tokens
            for index, request in enumerate(requests)
            if index not in covered_request_indexes
        ]
        result[trial_id] = {
            "trial_id": trial_id,
            "server_prompt": sum(item.prompt_tokens for item in requests),
            "server_generation": sum(item.generation_tokens for item in requests),
            "server_total": sum(item.total_tokens for item in requests),
            "server_request_count": len(requests),
            "process_file_count": len(process_files),
            "covered_process_count": covered,
            "process_workloads": process_workloads,
            "process_tokens_by_workload": dict(process_tokens),
            "outside_process_tokens": sum(outside),
            "outside_process_requests": outside,
        }
    return result


def _trial_fidelity(database: Any, study_id: str, trial_id: int) -> int | None:
    row = database.connection.execute(
        "SELECT fidelity FROM trials WHERE study_id=? AND id=?", (study_id, int(trial_id))
    ).fetchone()
    return int(row["fidelity"]) if row is not None else None


def _trial_start_count(database: Any, study_id: str, trial_id: int) -> int:
    row = database.connection.execute(
        """
        SELECT COUNT(*) AS count FROM events
        WHERE study_id=? AND trial_id=? AND event='trial_status'
          AND json_extract(payload_json, '$.status')='running'
        """,
        (study_id, int(trial_id)),
    ).fetchone()
    return max(1, int(row["count"] if row is not None else 1))


def _workload_from_process_name(name: str) -> str:
    stem = name.removesuffix(".process.json")
    if stem.startswith("long-context-sentinel"):
        return "long-context-sentinel"
    marker = stem.find(".r")
    return _normalize_workload_name(stem[:marker] if marker >= 0 else stem)


def _normalize_workload_name(name: str) -> str:
    return "long-context-sentinel" if name.startswith("long-context-sentinel") else name


def _parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _usage_from_total(
    prompt: int,
    generation: int,
    *,
    basis: str,
    observed: bool,
    evidence: dict[str, Any],
) -> ForensicPhysicalUsage:
    return ForensicPhysicalUsage(
        prompt_tokens=int(prompt),
        generation_tokens=int(generation),
        total_tokens=int(prompt) + int(generation),
        request_count=int(evidence.get("request_count", 0)),
        basis=basis,
        observed=observed,
        evidence=evidence,
    )
