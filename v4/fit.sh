#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/../env.sh"
set -euo pipefail
cd "$(dirname "$0")"
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
export PY="${PY}"
export M3_THREADS="${FIT_THREADS:-3}" PYTHONDONTWRITEBYTECODE=1 NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS="$M3_THREADS" MKL_NUM_THREADS="$M3_THREADS" OMP_NUM_THREADS="$M3_THREADS"
export RESUME="${RESUME:-0}"
{
for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE SEEDWEIGHT YIELD; do
  if [[ "${1:-all}" != grin ]]; then echo soynam "$trait"; fi
  if [[ "${1:-all}" != soynam ]]; then echo grin "$trait"; fi
done
if [[ "${1:-all}" != soynam ]]; then echo grin OLEIC; fi
} | xargs -n 2 -P "${JOBS:-8}" bash -ec '
    dest="$WORK/v4/logs/m3_${1}_${2}.log"
    if [[ "$RESUME" == 1 && -s "$WORK/v4/artifacts/m3/$1/${2}.json" ]]; then exit 0; fi
    "$PY" -Bu m3_symbolic/m3_sym_gxe.py "$1" --trait "$2" >"$dest" 2>&1 || { tail -20 "$dest" >&2; exit 1; }
    tail -1 "$dest"
' fit_trait
