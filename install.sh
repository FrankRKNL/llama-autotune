#!/usr/bin/env bash
set -Eeuo pipefail

EXPECTED_VERSION="0.2.2.post45"
BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
INSTALL_ROOT="${1:-/home/frank/llama-autotune-0.2.2.post45}"
FINAL_VENV="$INSTALL_ROOT/.venv"
INSTALL_MARKER="$INSTALL_ROOT/.venv.installing"

if [[ "$INSTALL_ROOT" != /* ]]; then
    echo "AFGEBROKEN: de installatiemap moet een absoluut pad zijn." >&2
    exit 2
fi

if pgrep -af '[l]lama-autotune.*(optimize|resume)' >/dev/null; then
    echo "AFGEBROKEN: er draait al een optimizer:" >&2
    pgrep -af '[l]lama-autotune.*(optimize|resume)' >&2
    exit 1
fi

if docker ps -q --filter 'label=ai.llama-autotune.managed=true' 2>/dev/null | grep -q .; then
    echo "AFGEBROKEN: er draait een beheerde benchmarkcontainer:" >&2
    docker ps --filter 'label=ai.llama-autotune.managed=true' \
        --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}' >&2
    exit 1
fi

echo "=== DISTRIBUTIE CONTROLEREN ==="
(
    cd "$BUNDLE_DIR"
    sha256sum -c SHA256SUMS
)

WHEEL="$BUNDLE_DIR/dist/llama_autotune-${EXPECTED_VERSION}-py3-none-any.whl"
REQUIREMENTS_LOCK="$BUNDLE_DIR/requirements-bench.lock"
if [[ ! -f "$WHEEL" ]]; then
    echo "AFGEBROKEN: release-wheel ontbreekt: $WHEEL" >&2
    exit 1
fi
if [[ ! -f "$REQUIREMENTS_LOCK" ]]; then
    echo "AFGEBROKEN: dependency-lock ontbreekt: $REQUIREMENTS_LOCK" >&2
    exit 1
fi

echo
echo "=== GEISOLEERDE RUNTIME INSTALLEREN ==="
mkdir -p "$INSTALL_ROOT"
exec 9>"$INSTALL_ROOT/.install.lock"
if ! flock -n 9; then
    echo "AFGEBROKEN: in $INSTALL_ROOT draait al een installatie." >&2
    exit 1
fi

if [[ -L "$FINAL_VENV" || -L "$INSTALL_MARKER" ]]; then
    echo "AFGEBROKEN: een installatiepad is onverwacht een symbolische link." >&2
    exit 1
fi
if [[ -e "$FINAL_VENV" ]]; then
    if [[ -f "$INSTALL_MARKER" ]] && grep -Fxq "$EXPECTED_VERSION" "$INSTALL_MARKER"; then
        echo "Onvolledige installatie van $EXPECTED_VERSION opruimen en opnieuw proberen."
        rm -rf -- "$FINAL_VENV"
    else
        echo "AFGEBROKEN: runtime bestaat al: $FINAL_VENV" >&2
        echo "Kies een andere lege installatiemap." >&2
        exit 1
    fi
fi
rm -f -- "$INSTALL_MARKER"
printf '%s\n' "$EXPECTED_VERSION" >"$INSTALL_MARKER"

INSTALL_COMPLETE=0
cleanup_incomplete_install() {
    if [[ "$INSTALL_COMPLETE" -eq 0 ]]; then
        rm -rf -- "$FINAL_VENV"
        rm -f -- "$INSTALL_MARKER"
    fi
}
trap cleanup_incomplete_install EXIT

python3 -m venv "$FINAL_VENV"
"$FINAL_VENV/bin/python" -m pip install --require-hashes -r "$REQUIREMENTS_LOCK"
"$FINAL_VENV/bin/python" -m pip install --no-deps "$WHEEL"

ACTUAL_VERSION="$(
    "$FINAL_VENV/bin/python" -c \
        'import importlib.metadata; print(importlib.metadata.version("llama-autotune"))'
)"

if [[ "$ACTUAL_VERSION" != "$EXPECTED_VERSION" ]]; then
    echo "AFGEBROKEN: verwacht $EXPECTED_VERSION, geinstalleerd $ACTUAL_VERSION" >&2
    exit 1
fi

CLI="$FINAL_VENV/bin/llama-autotune"
"$CLI" --version
"$CLI" optimize --help | grep -q -- '--confirm-tokenizer-library-change'
"$CLI" resume --help | grep -q -- '--confirm-tokenizer-library-change'
"$CLI" search-status --help | grep -q -- '--study-dir'
"$CLI" parameter-status --help | grep -q -- '--config'
"$CLI" recovery-budget-plan --help | grep -q -- '--source-trial-id'
"$CLI" grant-recovery-budget --help | grep -q -- '--source-trial-id'
"$CLI" recovery-budget-status --help | grep -q -- '--study-dir'
"$CLI" reconcile-study --help | grep -q -- '--output-copy'
"$CLI" extend-budget --help | grep -q -- '--scope'

INSTALL_COMPLETE=1
rm -f -- "$INSTALL_MARKER"
trap - EXIT

echo
echo "Installatie voltooid: $INSTALL_ROOT"
echo "CLI: $CLI"
echo "Er is geen study gewijzigd of hervat."
