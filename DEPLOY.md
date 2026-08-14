# Deployment — 0.2.2.post45

POST42 is the evidence/accounting/scheduler hardening release for the existing fixed
2-GPU Qwen3.6 study. It is compatible with the preserved raw POST41 evidence through an
explicit schema-v9 reconciliation; it must not silently rewrite the original TOML or raw
benchmark rows.

Recommended deployment:

1. keep the existing study paused;
2. install POST42 beside the previous release in
   `/home/frank/llama-autotune-0.2.2.post45`;
3. verify `llama-autotune 0.2.2.post45`, `pip check`, and `llama-benchy 0.4.0`;
4. reconcile a copy of the real study and run `doctor`, `status`, and `validate`;
5. persist the audited DEEP and study budget extensions on that copy;
6. verify the minimum F3 comparison is atomically feasible and reserved;
7. only after the copy passes, reconcile the real study in place and apply the same
   idempotent budget-extension keys;
8. run `doctor` again on the real llm-lab, where the immutable tokenizer/template are
   available;
9. resume DEEP only if that final live doctor remains green.

The attached real-study acceptance found that the legacy 500-unit global cap was already
below reconstructed physical compute. For this study the recommended effective caps are:

- DEEP: **1600** normalized physical units (`+1360` extension over 240);
- GLOBAL: **2300** normalized physical units (`+1800` extension over 500).

These caps cover the current three F0 controls, row through F2, the protected tensor/layer
F3 pair, and a tensor/layer F4 continuation with conservative winner-sentinel reserves.
They are ceilings, not targets: convergence and eligibility rules can stop earlier.
