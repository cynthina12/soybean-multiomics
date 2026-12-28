#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/../env.sh"
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 NUMEXPR_NUM_THREADS=1
export JOBS="${JOBS:-4}" FIT_THREADS="${FIT_THREADS:-3}"
export M1_EVAL_WORKERS="${M1_EVAL_WORKERS:-5}"
mkdir -p "$WORK/v3/logs" "$WORK/v3/audit" "$WORK/v3/results"
thread_limit() {
    export OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" OPENBLAS_NUM_THREADS="$1" PAPER_THREADS="$1"
}
logged() {
    local file=$1
    shift
    "$PY" -Bu "$@" 2>&1 | tee "$file"
}
report() {
    thread_limit 1
    logged "$WORK/v3/logs/candidates.log" m2_ranking/candidate_report.py
    for pop in soynam grin; do
        logged "$WORK/v3/logs/m3_${pop}_summary.log" m3_symbolic/m3_sym_gxe.py "$pop" --aggregate
    done
    logged "$WORK/v3/logs/term_report.log" m3_symbolic/term_report.py
}
verify() {
    thread_limit 2
    for part in graph anchor replay eval; do
        logged "$WORK/v3/logs/m1_${part}_check.log" audit/m1_check.py --part "$part"
    done
    thread_limit "${THREADS:-6}"
    logged "$WORK/v3/logs/gwas_check.log" audit/gwas_check.py all --gls
    thread_limit 1
    logged "$WORK/v3/audit/m2_check.log" audit/m2_check.py
    logged "$WORK/v3/logs/verify_predictions.log" audit/verify_predictions.py
    logged "$WORK/v3/logs/equation_check.log" audit/equation_check.py --published
    logged "$WORK/v3/logs/check_outputs.log" audit/check_outputs.py
}
fit_panel() {
    local pop=$1
    shift
    export M3_THREADS="$FIT_THREADS"
    thread_limit "$M3_THREADS"
    printf '%s\n' "$@" | xargs -P "$JOBS" -n 1 bash -ec '
        dest="$WORK/v3/logs/m3_${1}_${2}.log"
        "$PY" -Bu m3_symbolic/m3_sym_gxe.py "$1" --trait "$2" >"$dest" 2>&1 || {
            tail -n 20 "$dest" >&2
            exit 1
        }
        tail -n 1 "$dest"
    ' worker "$pop"
}
case "${1:-verify}" in
    verify) verify ;;
    report) report ;;
    all)
        thread_limit 1
        logged "$WORK/v3/logs/soynam_prep.log" data_prep/prep_soynam_data.py
        logged "$WORK/v3/logs/refs.log" data_prep/prep_curated_genes.py
        thread_limit "${THREADS:-6}"
        logged "$WORK/v3/logs/m1_anchor.log" m1_fusion/step1_cross_platform_anchor.py --reuse-anchors
        logged "$WORK/v3/logs/m1_fusion.log" m1_fusion/step2_multimodal_fusion.py --reuse-views
        thread_limit 1
        logged "$WORK/v3/logs/m1_evaluation.log" m1_fusion/step3_evaluate_fusion.py
        thread_limit "${THREADS:-6}"
        logged "$WORK/v3/logs/gwas_run.log" data_prep/prep_dual_gwas.py all --reuse-v2-grin
        thread_limit 1
        logged "$WORK/v3/audit/m2_run.log" m2_ranking/m2_ld_tcr.py all
        thread_limit "${THREADS:-6}"
        PYTHONPATH="${PYTHONPATH}" "$PY" -Bu -m v3.m3_symbolic.fold_data 2>&1 | tee "$WORK/v3/logs/kernel_cache.log"
        fit_panel soynam MATDATE FLOWERDATE HEIGHT SEEDWEIGHT OIL PROTEIN YIELD
        fit_panel grin OLEIC MATDATE FLOWERDATE HEIGHT OIL PROTEIN SEEDWEIGHT YIELD
        report
        verify
        ;;
    *) printf '%s\n' 'Usage: ./run.sh [verify|report|all]' >&2; exit 2 ;;
esac
