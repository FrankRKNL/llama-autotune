# POST42 real-study acceptance and DEEP handoff

This runbook deliberately does **not** start DEEP until all copy checks pass.

## Known real study

```bash
STUDY=/home/frank/llama-autotune-acceptance/studies/qwen36-rocmfpx-fixed2-post28-20260812T152202
POST42=/home/frank/llama-autotune-0.2.2.post42
CLI="$POST42/.venv/bin/llama-autotune"
COPY="${STUDY}-post42-acceptance"
```

The persisted optimizer RNG state was produced by Python 3.12. Verify the real POST42
runtime is also Python 3.12 before resume; do not bypass the deterministic-state guard:

```bash
"$POST42/.venv/bin/python" --version
```

## 1. Hash and copy-first reconciliation

```bash
find "$STUDY" -type f -print0 | sort -z | xargs -0 sha256sum > /tmp/post42-real-before.sha256
rm -rf "$COPY"
"$CLI" --json reconcile-study \
  --study-dir "$STUDY" \
  --output-copy "$COPY" \
  | tee /tmp/post42-reconcile-copy.json

"$CLI" --json reconcile-study \
  --study-dir "$COPY" \
  --apply-in-place \
  | tee /tmp/post42-reconcile-copy-2.json
```

The second report must say `idempotent_replay: true`. For this study the reference
acceptance values are physical compute `660.9939778645834`, cache classifications
`fallback=6` and `unconfirmed=6`, trial-16 score `1.6637622713151023`, and trial-17 score
`1.0`.

## 2. Apply auditable budget extensions to the copy

Do not edit `study.toml`.

```bash
"$CLI" --json extend-budget \
  --study-dir "$COPY" \
  --scope phase --phase deep \
  --amount 1360 \
  --key post42-real-deep-1600-v1 \
  --reason "POST42 real-study acceptance: effective DEEP physical-compute cap 1600"

"$CLI" --json extend-budget \
  --study-dir "$COPY" \
  --scope study \
  --amount 1800 \
  --key post42-real-global-2300-v1 \
  --reason "POST42 real-study acceptance: effective global physical-compute cap 2300"
```

These produce effective caps DEEP=1600 and GLOBAL=2300 while preserving the original
configuration fingerprint.

## 3. Live-token-contract validation on the copy

The real llm-lab contains the pinned tokenizer snapshot and external `qwen_fix.jinja`, so
its planner can resolve the exact physical request contract. Run:

```bash
"$CLI" --json doctor --study-dir "$COPY" | tee /tmp/post42-doctor-copy.json
"$CLI" --json status --study-dir "$COPY" | tee /tmp/post42-status-copy.json
"$CLI" --json validate --study-dir "$COPY" --top 20 | tee /tmp/post42-validate-copy.json
```

Do not continue if the live planner reports a minimum useful F3/F4 comparison above the
new effective caps, tokenizer/template incompatibility, environment drift, contamination,
or a pending qualification gate.

## 4. Apply the already-validated reconciliation to the real study

Only after the copy is green:

```bash
"$CLI" --json reconcile-study \
  --study-dir "$STUDY" \
  --apply-in-place \
  | tee /tmp/post42-reconcile-real.json

"$CLI" --json extend-budget \
  --study-dir "$STUDY" \
  --scope phase --phase deep \
  --amount 1360 \
  --key post42-real-deep-1600-v1 \
  --reason "POST42 real-study acceptance: effective DEEP physical-compute cap 1600"

"$CLI" --json extend-budget \
  --study-dir "$STUDY" \
  --scope study \
  --amount 1800 \
  --key post42-real-global-2300-v1 \
  --reason "POST42 real-study acceptance: effective global physical-compute cap 2300"

"$CLI" --json doctor --study-dir "$STUDY" | tee /tmp/post42-doctor-real.json
```

## 5. Verify source immutability from the copy-first stage

Before the explicit in-place reconciliation, the hash comparison must have been empty:

```bash
find "$STUDY" -type f -print0 | sort -z | xargs -0 sha256sum > /tmp/post42-real-after-copy-test.sha256
diff -u /tmp/post42-real-before.sha256 /tmp/post42-real-after-copy-test.sha256
```

The explicit real reconciliation in step 4 is the first intentional mutation.

## 6. Resume DEEP only after the final doctor is green

```bash
nohup "$CLI" resume --study-dir "$STUDY" \
  > /home/frank/post42-deep-resume-$(date +%Y%m%d-%H%M%S).log 2>&1 &
echo $!
```

The corrected DEEP frontier begins with the retained F0 controls and row F2 branch, then
protects the tensor F3 baseline plus layer F3 challenger as an atomic comparison. Cheap
work may use genuine slack but cannot consume the protected comparison reserve.

## Cache follow-up

The historical cached-prefix executions are not valid cache-hit evidence. They are
optional in this study and are excluded from the corrected F2 score. Do not claim cache
reuse performance from them. If cache reuse matters operationally, perform a separate,
targeted validation after the deployed llama.cpp build has verified Qwen3.6 recurrent
state/prompt-cache support; do not silently overwrite the existing repetition identities.
