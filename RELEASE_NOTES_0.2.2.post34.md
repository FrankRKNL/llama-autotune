# llama-autotune 0.2.2.post34

POST34 addresses the live POST33 resume acceptance failure where the optimizer remained alive for minutes without creating a new SQLite trial row.

## Changes

- Resume-time artifact reconciliation no longer re-hashes every already-registered artifact before scheduler admission. Existing registered files with unchanged kind/size and no post-registration mtime change are trusted on the resume critical path; new, size-changed, or subsequently modified files are still hashed and registered. Normal `register_artifacts()` calls remain strict and verify checksums.
- `StudyRunner._run_with_dataset()` writes `resume-startup-progress.json` with per-stage durations and current state, including artifact reconciliation, optimizer reconciliation, recovery passes, queue compaction/prioritization, checkpointing, and `scheduler_ready`.
- Added tests that fail if the resume fast path hashes an unchanged registered artifact, verify that changed-size evidence is re-hashed, and verify that StudyRunner explicitly requests the fast path.

## Acceptance target

On the existing QUICK study with roughly 9.4583 normalized cost remaining, an unaffordable F1 queue head must not starve affordable F0 `branch_seed` work. A resumed run must reach `scheduler_ready`, create a new QUICK/F0 layer-or-row trial in SQLite, and then start or complete that trial.
