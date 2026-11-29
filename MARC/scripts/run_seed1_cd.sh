#!/usr/bin/env bash
set -euo pipefail

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MARC_DATA_ROOT:?Set MARC_DATA_ROOT to Fundus-doFE root containing Domain1..Domain4}"
MARC_GPU="${MARC_GPU:-0}"
MARC_RUN_TAG="${MARC_RUN_TAG:-seed1_cd_$(date +%Y%m%d_%H%M%S)}"
case "$MARC_RUN_TAG" in *[!A-Za-z0-9_.-]*) echo "Invalid MARC_RUN_TAG: use letters, digits, dot, underscore, dash" >&2; exit 2;; esac
for domain in Domain1 Domain2 Domain3 Domain4; do
  test -d "$MARC_DATA_ROOT/$domain" || { echo "Missing $MARC_DATA_ROOT/$domain" >&2; exit 2; }
done
MARC_RUN_OUTPUT="$PKG_ROOT/results/reproductions/$MARC_RUN_TAG/predictions"
MARC_SCORE_OUTPUT="$PKG_ROOT/results/reproductions/$MARC_RUN_TAG/scores"
MARCTTA_RUNTIME="$PKG_ROOT/.runtime_reproductions/$MARC_RUN_TAG"
if [[ -e "$MARC_RUN_OUTPUT" || -e "$MARC_SCORE_OUTPUT" ]]; then
  echo "Refusing to overwrite existing run: $MARC_RUN_TAG" >&2
  exit 2
fi
export MARC_DATA_ROOT MARC_GPU MARC_RUN_TAG MARC_RUN_OUTPUT MARC_SCORE_OUTPUT MARCTTA_RUNTIME
# The inference runner creates its own directory to claim the run.
mkdir -p "$(dirname "$MARC_RUN_OUTPUT")"
cd "$PKG_ROOT"
python scripts/run_memory_only_cd.py --data-root "$MARC_DATA_ROOT" --gpu "$MARC_GPU" --run
python scripts/score_memory_only_cd.py
printf 'RUN_OUTPUT=%s\nSCORE_OUTPUT=%s\n' "$MARC_RUN_OUTPUT" "$MARC_SCORE_OUTPUT"
