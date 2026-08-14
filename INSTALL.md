# Installation — 0.2.2.post45

POST42 is installed side-by-side. The installer never starts or resumes a study and
refuses to proceed while a llama-autotune optimizer or managed benchmark container is
running.

```bash
cd /home/frank
unzip -q llama-autotune-0.2.2.post45-final.zip
cd /home/frank/llama-autotune-0.2.2.post45
sha256sum -c SHA256SUMS
chmod +x install.sh
./install.sh
```

The default isolated runtime is:

`/home/frank/llama-autotune-0.2.2.post45/.venv`

Validate it with:

```bash
CLI=/home/frank/llama-autotune-0.2.2.post45/.venv/bin/llama-autotune
"$CLI" --version
/home/frank/llama-autotune-0.2.2.post45/.venv/bin/python -m pip check
/home/frank/llama-autotune-0.2.2.post45/.venv/bin/llama-benchy --version
```

Expected versions are `llama-autotune 0.2.2.post45` and `llama-benchy 0.4.0`.

## Existing POST41 study

Do not resume DEEP immediately after installation. Follow
[`POST42_ACCEPTANCE_RUNBOOK.md`](POST42_ACCEPTANCE_RUNBOOK.md): reconcile a copy,
inspect the corrected physical-compute budget, add the audited budget extensions, and
only then reconcile/extend the real study.

POST42 preserves historical trial/workload rows. Corrected cache classification, physical
cost, sentinel qualification and promotion state are append-only derived evidence.
