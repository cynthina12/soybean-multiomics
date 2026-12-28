#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/../env.sh"
set -eu -o pipefail
cd "$(dirname "$0")"
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
export PY="${PY}"
export PYTHONDONTWRITEBYTECODE=1 NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS="${SCAN_THREADS:-4}" OMP_NUM_THREADS="${SCAN_THREADS:-4}" MKL_NUM_THREADS="${SCAN_THREADS:-4}"
export RESUME="${RESUME:-0}"
for i in {0..4}; do
    for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE YIELD SEEDWEIGHT OLEIC; do
        echo grin "$trait" G "$i"
    done
    for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE YIELD SEEDWEIGHT; do
        for protocol in S2_Family S1_RIL; do echo soynam "$trait" "$protocol" "$i"; done
        if [[ $i == 0 ]]; then echo soynam "$trait" S3_UnseenYear 0; fi
    done
done | xargs -n 4 -P "${SCAN_JOBS:-11}" bash -ec '
    dest="$WORK/v4/logs/scan_${1}_${2}_${3}_${4}.log"
    if [[ "$RESUME" == "1" && -s "$WORK/v4/artifacts/scans/$1/$2/${3}_${4}.npz" ]]; then exit 0; fi
    "$PY" -Bu m3_symbolic/scan.py "$@" >"$dest" 2>&1 || { tail -20 "$dest" >&2; exit 255; }
    tail -1 "$dest"
' one_scan
