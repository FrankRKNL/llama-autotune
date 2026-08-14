#!/usr/bin/env python3
"""Conservative audit for the known post9 crash sequence.

This tool never rewrites benchmark evidence. It verifies that trials 4-13 are
terminal failures/non-executed candidates and therefore cannot be exported as
valid performance results. Unexpected successful evidence causes installation
to stop for manual review.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

SUCCESS = {"completed", "promoted", "pruned"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    database = args.study_dir / "study.sqlite3"
    if not database.is_file():
        parser.error(f"study database not found: {database}")

    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT id, status, error_class, error_message, parameters_json,
                   score, qualified
            FROM trials WHERE id BETWEEN 4 AND 13 ORDER BY id
            """
        ).fetchall()
        running_samples = connection.execute(
            """
            SELECT COUNT(*) FROM workload_executions
            WHERE trial_id BETWEEN 4 AND 13 AND status='running'
            """
        ).fetchone()[0]
    finally:
        connection.close()

    trials = []
    unexpected = []
    for row in rows:
        parameters = json.loads(row["parameters_json"])
        item = {
            "id": int(row["id"]),
            "status": str(row["status"]),
            "error_class": row["error_class"],
            "error_message": row["error_message"],
            "split_mode": parameters.get("split_mode"),
            "llama_devices": parameters.get("llama_devices"),
            "score": row["score"],
            "qualified": bool(row["qualified"]),
        }
        trials.append(item)
        if item["status"] in SUCCESS or item["score"] is not None or item["qualified"]:
            unexpected.append(item["id"])

    report = {
        "schema": 1,
        "captured_at": datetime.now(UTC).isoformat(),
        "database": str(database),
        "audited_trial_range": [4, 13],
        "trials": trials,
        "running_workload_executions": int(running_samples),
        "unexpected_successful_trials": unexpected,
        "safe_to_resume": not unexpected and not running_samples,
        "mutation_performed": False,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not report["safe_to_resume"]:
        print(json.dumps(report, indent=2, sort_keys=True))
        print("AFGEBROKEN: trials 4-13 bevatten onverwachte actieve/geldige evidence.")
        return 1
    print(
        f"Trials 4-13 gecontroleerd: {len(trials)} rijen, "
        "geen geldige prestatie-evidence en geen actieve uitvoering."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
