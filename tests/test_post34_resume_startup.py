from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from llama_autotune.phases import PhaseName
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason


def _study_with_trial(tmp_path: Path) -> tuple[StudyDatabase, int, Path]:
    db = StudyDatabase(tmp_path / "study.sqlite3")
    db.create_study(
        study_id="study",
        name="study",
        config={},
        config_fingerprint="cfg",
    )
    candidate = Candidate(
        {"batch_size": 4096},
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )
    trial_id = db.propose_trial("study", candidate, "candidate")
    artifact_dir = tmp_path / "trials" / f"trial-{trial_id:06d}"
    artifact_dir.mkdir(parents=True)
    return db, trial_id, artifact_dir


def test_resume_artifact_fast_path_does_not_rehash_unchanged_registered_files(tmp_path: Path) -> None:
    db, trial_id, artifact_dir = _study_with_trial(tmp_path)
    try:
        evidence = artifact_dir / "throughput-timeseries.json"
        evidence.write_bytes(b"x" * (1024 * 1024))
        assert db.register_artifacts(trial_id, artifact_dir) == 1

        with patch(
            "llama_autotune.storage.database.chunked_file_fingerprint",
            side_effect=AssertionError("resume fast path unexpectedly rehashed existing evidence"),
        ):
            assert db.register_artifacts(
                trial_id,
                artifact_dir,
                verify_existing=False,
            ) == 1
    finally:
        db.close()


def test_resume_artifact_fast_path_hashes_new_or_size_changed_files(tmp_path: Path) -> None:
    db, trial_id, artifact_dir = _study_with_trial(tmp_path)
    try:
        evidence = artifact_dir / "server.log"
        evidence.write_text("old\n", encoding="utf-8")
        assert db.register_artifacts(trial_id, artifact_dir) == 1
        evidence.write_text("new evidence with a different size\n", encoding="utf-8")

        calls = 0
        from llama_autotune.storage import database as database_module

        real = database_module.chunked_file_fingerprint

        def counted(path: Path):
            nonlocal calls
            calls += 1
            return real(path)

        with patch(
            "llama_autotune.storage.database.chunked_file_fingerprint",
            side_effect=counted,
        ):
            assert db.register_artifacts(
                trial_id,
                artifact_dir,
                verify_existing=False,
            ) == 1
        assert calls == 1
        row = db.connection.execute(
            "SELECT size_bytes FROM artifacts WHERE trial_id=? AND path=?",
            (trial_id, "trials/trial-000001/server.log"),
        ).fetchone()
        assert row is not None
        assert int(row["size_bytes"]) == evidence.stat().st_size
    finally:
        db.close()



def test_resume_artifact_fast_path_rehashes_same_size_post_registration_mutation(tmp_path: Path) -> None:
    import os
    import time

    db, trial_id, artifact_dir = _study_with_trial(tmp_path)
    try:
        evidence = artifact_dir / "same-size.log"
        evidence.write_bytes(b"AAAA")
        assert db.register_artifacts(trial_id, artifact_dir) == 1
        original = db.connection.execute(
            "SELECT sha256 FROM artifacts WHERE trial_id=? AND path=?",
            (trial_id, "trials/trial-000001/same-size.log"),
        ).fetchone()["sha256"]

        evidence.write_bytes(b"BBBB")
        future = time.time() + 3
        os.utime(evidence, (future, future))

        assert db.register_artifacts(
            trial_id,
            artifact_dir,
            verify_existing=False,
        ) == 1
        updated = db.connection.execute(
            "SELECT sha256 FROM artifacts WHERE trial_id=? AND path=?",
            (trial_id, "trials/trial-000001/same-size.log"),
        ).fetchone()["sha256"]
        assert updated != original
    finally:
        db.close()

def test_study_resume_reconciliation_requests_artifact_fast_path(tmp_path: Path) -> None:
    runner = StudyRunner.__new__(StudyRunner)
    runner.study_id = "study"
    runner.paths = StudyPaths(tmp_path)

    class FakeDatabase:
        def __init__(self) -> None:
            self.calls: list[tuple[int, Path, bool]] = []

        def list_trials(self, study_id: str):
            assert study_id == "study"
            return [{"id": 1}, {"id": 2}]

        def register_artifacts(self, trial_id: int, directory: Path, *, verify_existing: bool = True):
            self.calls.append((trial_id, directory, verify_existing))
            return 0

    db = FakeDatabase()
    assert runner._reconcile_artifacts(db) == 0  # type: ignore[arg-type]
    assert [item[2] for item in db.calls] == [False, False]
