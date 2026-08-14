# llama-autotune 0.2.2.post43

POST43 is a live-acceptance hardening release. It exists as a new version rather than silently replacing POST42 because the first real llm-lab copy-only acceptance exposed two compatibility/reporting defects after POST42 had already been packaged.

No raw benchmark evidence is rewritten and no DEEP campaign is launched by this release.

## Fixed from the real llm-lab acceptance

- **Authenticated config-fingerprint schema bridge.** Historical studies can retain an environment fingerprint produced with an older config serialization schema when, and only when, the database's stored config snapshot parses under the current schema to the same semantic configuration and every non-config environment identity remains compatible. The historical config fingerprint remains part of the cryptographic reconstruction. Real configuration changes still fail closed.
- **Existing-study doctor semantics.** Static phase planning remains visible as a conservative from-zero diagnostic, but is informational for an existing study. It no longer blocks doctor merely because an already-progressed study could not fund two full-fidelity candidates from zero under the original phase cap. Runtime incremental comparison feasibility and atomic reservations remain the blocking admission authority.
- **Durable phase extensions in planning output.** Existing-study static planning now reports configured, extension, and effective phase budgets.
- **More useful DEEP dry-run.** A dry-run now reports environment-fingerprint compatibility, remaining phase/global physical cost, candidate incremental physical cost, and the evidence-aware phase comparison-feasibility snapshot without starting a benchmark.

## Real acceptance evidence that motivated POST43

The first POST42 live acceptance on the actual Python 3.12 llm-lab passed installation, dependency pinning, tokenizer/template verification, full tests, copy-only reconciliation, budget-extension idempotence, and original-study byte immutability. It exposed:

1. an environment fingerprint mismatch caused solely by config serialization/schema drift; and
2. an existing-study doctor failure caused by treating conservative from-zero phase planning as a blocking live-resume check.

The live reconciliation also observed a more complete physical-compute total than the earlier exported forensics bundle: `661.8489583333333` normalized physical units. This supersedes the export-only estimate for live budgeting.

## Safety posture

- No compatibility wildcard or study-ID exception is used.
- The environment bridge is authenticated by the historical DB config fingerprint plus semantic reparse of the stored config snapshot.
- A real runtime/model/GPU/tokenizer/template/benchy/config change still raises `EnvironmentChanged`.
- Static planning warnings are not discarded; they are explicitly labelled informational for existing studies.
- Atomic comparison reservations and hard physical budget admission remain unchanged and authoritative.
