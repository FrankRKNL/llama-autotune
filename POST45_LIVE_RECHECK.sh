#!/usr/bin/env bash
set -uo pipefail

TS="$(date +%Y%m%d-%H%M%S)"
ZIP="${ZIP:-/home/frank/llama-autotune-0.2.2.post45-final.zip}"
STUDY="${STUDY:-/home/frank/llama-autotune-acceptance/studies/qwen36-rocmfpx-fixed2-post28-20260812T152202}"
POST45="/home/frank/llama-autotune-0.2.2.post45"
OUT="/home/frank/post45-live-recheck-${TS}"
COPY="${STUDY}-post45-recheck-${TS}"
FAILED=0
FINALIZED=0

mkdir -p "$OUT"
exec > >(tee -a "$OUT/console.log") 2>&1

step() {
    local name="$1"; shift
    echo
    echo "================================================================"
    echo "STEP: $name"
    echo "================================================================"
    "$@" 2>&1 | tee "$OUT/${name}.log"
    local rc=${PIPESTATUS[0]}
    echo "$rc" > "$OUT/${name}.rc"
    if (( rc != 0 )); then FAILED=1; echo "[FAIL] $name rc=$rc"; else echo "[ OK ] $name"; fi
    return 0
}

finalize() {
    local rc=${1:-0}
    (( FINALIZED )) && return
    FINALIZED=1
    set +e
    {
        echo "timestamp=$TS"
        echo "zip=$ZIP"
        echo "study=$STUDY"
        echo "copy=$COPY"
        echo "failed_flag=$FAILED"
        echo "shell_rc=$rc"
        for f in "$OUT"/*.rc; do
            [[ -e "$f" ]] || continue
            echo "$(basename "$f" .rc)=$(cat "$f")"
        done | sort
    } > "$OUT/SUMMARY.txt"
    rm -rf "$COPY" 2>/dev/null || true
    tar -C "$(dirname "$OUT")" -czf "${OUT}.tar.gz" "$(basename "$OUT")"
    echo
    echo "UPLOAD DIT BESTAND NAAR CHATGPT:"
    echo "${OUT}.tar.gz"
    sha256sum "${OUT}.tar.gz"
}
trap 'rc=$?; finalize "$rc"' EXIT
fatal() { echo "FATAL: $*"; FAILED=1; exit 1; }

[[ -f "$ZIP" ]] || fatal "POST45 ZIP ontbreekt: $ZIP"
[[ -d "$STUDY" ]] || fatal "Study ontbreekt: $STUDY"
command -v python3.12 >/dev/null 2>&1 || fatal "python3.12 ontbreekt"

# Deliberately refuse a hot swap. The copy must be taken at a quiescent boundary.
pgrep -af '[l]lama-autotune.*(resume|optimize)' > "$OUT/preexisting-optimizer.txt" 2>&1 || true
[[ ! -s "$OUT/preexisting-optimizer.txt" ]] || fatal "Er draait nog een optimizer. Pauzeer POST44 eerst graceful; hot-swap is niet toegestaan."

docker ps --filter 'label=ai.llama-autotune.managed=true' --format '{{.ID}} {{.Names}} {{.Status}}' > "$OUT/preexisting-managed-containers.txt" 2>&1 || true
[[ ! -s "$OUT/preexisting-managed-containers.txt" ]] || fatal "Er draait nog een managed autotune-container"

sha256sum "$ZIP" | tee "$OUT/release-zip.sha256"
find "$STUDY" -type f -print0 | sort -z | xargs -0 sha256sum > "$OUT/real-study-before.sha256"

rm -rf "$POST45"
TMP="/tmp/post45-unpack-${TS}"
rm -rf "$TMP"; mkdir -p "$TMP"
python3.12 -m zipfile -e "$ZIP" "$TMP" || fatal "ZIP extract mislukt"
ROOT="$(find "$TMP" -mindepth 1 -maxdepth 1 -type d -name '*0.2.2.post45*' | head -n1)"
[[ -n "$ROOT" ]] || fatal "Onverwachte ZIP-layout"
mv "$ROOT" "$POST45"
rm -rf "$TMP"

if [[ -f "$POST45/SHA256SUMS" ]]; then
    step release_hashes bash -lc "cd '$POST45' && sha256sum -c SHA256SUMS"
fi

python3.12 -m venv "$POST45/.venv" || fatal "venv maken mislukt"
PY="$POST45/.venv/bin/python"
CLI="$POST45/.venv/bin/llama-autotune"
WHEEL="$POST45/dist/llama_autotune-0.2.2.post45-py3-none-any.whl"

step install "$PY" -m pip install \
    "$WHEEL" \
    'llama-benchy==0.4.0' \
    'huggingface-hub==1.24.0' \
    'tokenizers==0.22.2' \
    'transformers==5.14.1' \
    'jinja2==3.1.6' \
    'PyYAML>=6.0.2' \
    'optuna>=4.0'
step pip_check "$PY" -m pip check
step versions bash -lc "'$CLI' --version && '$POST45/.venv/bin/llama-benchy' --version && '$PY' --version"
step post45_selftest "$PY" "$POST45/POST45_SELFTEST.py"

# Quiescent byte copy only; all subsequent mutation/testing is confined to COPY.
cp -a "$STUDY" "$COPY" || fatal "Study-copy mislukt"

step doctor "$CLI" --json doctor --study-dir "$COPY"
step deep_dryrun "$CLI" --json optimize --study-dir "$COPY" --phase deep --dry-run

# Validate new defaults against the historical study.toml without writing it.
step config_defaults "$PY" - "$COPY/study.toml" <<'PY'
import json, sys, tomllib
from pathlib import Path
from llama_autotune.config.schema import StudyConfig
p=Path(sys.argv[1])
cfg=StudyConfig.from_mapping(tomllib.loads(p.read_text()), source_path=p)
assert cfg.optimizer.prioritize_near_full_finalists is True
assert cfg.cached_workloads.stop_after_explicit_fallback_repetitions == 2
assert cfg.validate() is None
print(json.dumps({
  "prioritize_near_full_finalists": cfg.optimizer.prioritize_near_full_finalists,
  "stop_after_explicit_fallback_repetitions": cfg.cached_workloads.stop_after_explicit_fallback_repetitions,
  "valid": True,
}, indent=2))
PY

# Basic machine-readable acceptance from doctor/dry-run pretty JSON.
step assertions "$PY" - "$OUT/doctor.log" "$OUT/deep_dryrun.log" <<'PY'
import json, sys
from pathlib import Path

def load(path):
    text=Path(path).read_text(errors='replace')
    a=text.find('{'); b=text.rfind('}')
    if a < 0 or b < a: raise SystemExit(f"no JSON in {path}")
    return json.loads(text[a:b+1])

doctor=load(sys.argv[1]); dry=load(sys.argv[2])
assert doctor.get('ok') is True, doctor
assert dry.get('dry_run') is True, dry
assert dry.get('phase') == 'deep', dry
compat=(dry.get('environment_fingerprint_validation') or {}).get('compatibility')
assert compat in {'exact','stored-config-schema-normalized','legacy-provenance-normalized','stored-config-schema-legacy-provenance-normalized'}, compat
print(json.dumps({'doctor_ok': True, 'dry_run': True, 'environment_compatibility': compat}, indent=2))
PY

find "$STUDY" -type f -print0 | sort -z | xargs -0 sha256sum > "$OUT/real-study-after.sha256"
diff -u "$OUT/real-study-before.sha256" "$OUT/real-study-after.sha256" > "$OUT/real-study-hash.diff" || FAILED=1
[[ ! -s "$OUT/real-study-hash.diff" ]] || echo "[FAIL] echte study veranderde tijdens recheck"

docker ps --filter 'label=ai.llama-autotune.managed=true' --format '{{.ID}} {{.Names}} {{.Status}}' > "$OUT/post-managed-containers.txt" 2>&1 || true
[[ ! -s "$OUT/post-managed-containers.txt" ]] || { echo "[FAIL] managed container achtergebleven"; FAILED=1; }

if (( FAILED )); then
    echo "POST45 LIVE RECHECK: FAILED"
    exit 1
fi

echo "POST45 LIVE RECHECK: PASSED"
