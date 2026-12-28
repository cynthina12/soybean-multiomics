set -euo pipefail
cd "$(dirname "$0")"
source ../../env.sh
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PAPER_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK/v5/allele_evidence/outputs"
if [[ "${1:-}" == "--extract" ]]; then
    for script in extract_calls.py lee_table.py extra_calls.py; do
        "$PY" -B "$script"
    done
fi
"$PY" -Bu directions.py >"$WORK/v5/allele_evidence/replay.log"
"$PY" -Bu stars.py | tee "$WORK/v5/allele_evidence/stars.log"
"$PY" -Bu context_check.py >"$WORK/v5/allele_evidence/context_check.log"
"$PY" -Bu lee_check.py | tee "$WORK/v5/allele_evidence/lee_check.log"
