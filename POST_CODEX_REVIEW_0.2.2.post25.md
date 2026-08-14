# Post-Codex review: llama-autotune 0.2.2.post25

## Verdict

The post24 forensic repair addressed the two dominant failures in the captured
QUICK campaign: missing effective-baseline identity caused every persisted
balanced score to collapse to 1.0, and low-fidelity incumbent handling caused
long-context sentinels to consume a large fraction of wall-clock time.

The post24 tree was not yet release-ready when Codex stopped. A complete Linux
regression run exposed additional compatibility issues, and replaying the
captured study exposed one further scoring defect: canonical baseline metrics
from different fidelity levels were merged by workload name. That allowed an
F0 candidate to be normalized against a later F1 baseline aggregate even though
the optimizer otherwise treats those as distinct comparison lanes.

Post25 fixes that remaining correctness issue and the additional regressions
listed below.

## Additional fixes after the Codex limit

1. **Fidelity-scoped baseline evidence**
   - Baseline lookup now resolves the exact candidate fidelity.
   - Production scoring, sequential pruning, and score migration all pass an
     explicit comparison lane.
   - Ambiguous unscoped lookup fails closed.
   - The score protocol is bumped to
     `baseline-relative-composite-v3-fidelity-scoped`, so evidence already
     migrated by post24 is not silently trusted.

2. **Crash/resume compatibility**
   - Reconciliation can rebuild minimal runner state from persisted optimizer
     config/search-space plus the database path before fingerprinting and score
     migration.
   - The resume regression now persists realistic workload evidence instead of
     depending on a score-only row that cannot be scientifically re-derived.

3. **Explicit GPU subset preservation**
   - `HIP_VISIBLE_DEVICES=0,1` no longer overwrites an explicit single-device
     `llama_devices` candidate during canonical normalization.

4. **Schema-backup compatibility**
   - Schema migrations again produce the historical `backup-vN-*` filename
     convention so existing recovery tooling can discover them.

5. **Release hygiene**
   - Source/install/runtime version is post25.
   - Local Codex/pytest scratch paths are ignored and excluded from the release
     bundle.
   - Old post23 distribution artifacts are replaced before delivery.

## Captured-study replay

Migration was run only on copies of the supplied study database.

Post24-derived state before the post25 migration contained:

- F0 canonical baseline score: `1.0106941923`;
- F1 canonical baseline score: `1.0`;
- score protocol: `baseline-relative-composite-v2-strict`.

After post25 migration:

- F0 canonical baseline score: `1.0`;
- F1 canonical baseline score: `1.0`;
- score protocol: `baseline-relative-composite-v3-fidelity-scoped`;
- each score reference records its baseline fidelity and comparison signature;
- a new online SQLite backup is created before derived evidence changes.

A separate replay from the original captured database verified that
`workload_executions`, `workload_metrics`, `artifacts`, and
`environment_snapshots` were unchanged by migration. Historical benchmark data
remains the source of truth; only derived score/optimizer evidence is rebuilt.

The corrected F0 scores in the captured run range materially rather than being
flat. For example, the best single-run F0 value is roughly 1.0448 relative to
the F0 baseline. This is useful forensic evidence but **not a production
winner**: most alternatives have only low-fidelity, low-repetition evidence.

## Verification

- `python -m compileall -q src tests`: passes.
- 296 pytest tests are collected.
- 295 tests pass in this review environment.
- The remaining test requires the real `llama-benchy` executable. The sandbox
  does not contain `llama-benchy==0.4.0`, and offline installation is impossible
  because the build/test dependency is not cached.
- `ruff`, `mypy`, and the Hatch build backend are likewise not installed in the
  review sandbox, so those exact developer-tool invocations could not be run.

The captured optimizer RNG checkpoint was produced by Python 3.12. This review
environment uses Python 3.13; the application correctly refuses to restore that
RNG state across Python minor versions. Exact queue/RNG continuation should
therefore be rechecked under Python 3.12 on the target installation before the
real study is resumed. The database score migration itself does not require
rewriting that historical RNG state and was verified independently.

## Recommendation before the next real GPU campaign

Install post25 in a fresh isolated Python 3.12 environment with the locked
benchmark dependencies, run the complete suite including the real
`llama-benchy` capability test, then run a dry-run/status migration against a
copy of the study before starting a **fresh** optimization campaign. The old
QUICK run remains valuable as forensic/warm-start evidence, but its sparse F0
measurements are not sufficient to select the final llama.cpp configuration.
