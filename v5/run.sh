set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
CODE="$(cd .. && pwd)"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PAPER_THREADS=1
export PYTHONHASHSEED=0
mkdir -p "$WORK/v5/logs" "$WORK/v5/artifacts" "$WORK/v5/results"
case "${1:-verify}" in
  verify)
    if [[ -e "$WORK/v5/logs/sealed.sha256" ]]; then
      (cd "$WORK/v5" && sha256sum --quiet -c logs/sealed.sha256)
    fi
    "$PY" -B audit/synthetic.py
    echo "Verified available v5 outputs and ran synthetic checks."
    ;;
  replay)
    "$PY" -B audit/replay.py
    ;;
  reproduce)
    "$PY" -Bu audit/synthetic.py | tee "$WORK/v5/logs/synthetic.log"
    "$PY" -Bu m3_symbolic/inputs.py --cache | tee "$WORK/v5/logs/cache.log"
    INPUT_JOBS="${INPUT_JOBS:-6}" "$PY" -Bu m3_symbolic/inputs.py | tee "$WORK/v5/logs/inputs.log"
    JOBS="${JOBS:-24}" "$PY" -Bu m3_symbolic/fit.py | tee "$WORK/v5/logs/fit.log"
    PRED_JOBS="${PRED_JOBS:-14}" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PAPER_THREADS=2 "$PY" -Bu m3_symbolic/predict.py | tee "$WORK/v5/logs/predict.log"
    bash audit/seal.sh | tee "$WORK/v5/logs/seal.log"
    "$PY" -Bu audit/replay.py | tee "$WORK/v5/logs/replay.log"
    "$PY" -Bu analysis/stability.py | tee "$WORK/v5/logs/stability.log"
    "$PY" -Bu analysis/evaluate.py | tee "$WORK/v5/logs/evaluate.log"
    "$PY" -Bu analysis/interpret.py | tee "$WORK/v5/logs/interpret.log"
    ;;
  *) echo "Usage: bash run.sh [verify|replay|reproduce]" >&2; exit 2;;
esac
