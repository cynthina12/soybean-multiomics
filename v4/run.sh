#!/usr/bin/env bash
source "$(cd "$(dirname "$0")" && pwd)/../env.sh"
set -euo pipefail
cd "$(dirname "$0")"
export PY="${PY}"
export PYTHONDONTWRITEBYTECODE=1 NUMEXPR_NUM_THREADS=1
export M1_EVAL_WORKERS="${M1_EVAL_WORKERS:-6}"
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
mkdir -p "$WORK/v4/logs" "$WORK/v4/results/comparison"
thread_limit() {
    export OPENBLAS_NUM_THREADS="$1" OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" PAPER_THREADS="$1"
}
thread_limit 1
logged() {
    local dest="$1"
    shift
    "$PY" -Bu "$@" 2>&1 | tee "$WORK/v4/logs/$dest.log"
}
prepare_cache() {
    thread_limit 6
    PYTHONPATH="${PYTHONPATH}" "$PY" -Bu -m v4.m3_symbolic.fold_data 2>&1 | tee "$WORK/v4/logs/kernel_cache.log"
    thread_limit 1
}
networks() {
    thread_limit 6
    logged m1 m1_fusion/step2_multimodal_fusion.py --reuse-views
    thread_limit 1
    logged m1_eval m1_fusion/step3_evaluate_fusion.py
    logged expression m1_fusion/expression.py
}
mining() {
    logged m2 m2_ranking/m2_ld_tcr.py all
    logged candidates m2_ranking/candidate_report.py
    logged regions analysis/regions.py
    logged compare_m2 analysis/compare_retrieval.py m2
    logged shortlists analysis/shortlists.py
}
panels() {
    for pop in grin soynam; do
        logged "m3_${pop}_summary" m3_symbolic/m3_sym_gxe.py "$pop" --aggregate
    done
    logged term_report m3_symbolic/term_report.py
    logged diag_rank analysis/mining.py
    logged diag_model analysis/equations.py
    logged compare_m3 analysis/compare_models.py
}
check_panels() {
    logged verify_predictions audit/verify_predictions.py
    logged equation_check audit/equation_check.py --published
    logged folds_check audit/verify_v4.py panels
    logged pool_checks audit/compare_pools.py
}
check_networks() {
    logged metric_tests audit/metric_tests.py
    logged network_check audit/verify_v4.py network
    logged compare_m1 analysis/compare_retrieval.py m1
    logged diag_net analysis/fusion.py
    logged common_queries audit/common_queries.py
}
verify_snapshot() {
    (cd "$WORK/v3" && sha256sum --quiet --check "$WORK/v4/logs/v3_snapshot.sha256")
    echo "Unchanged v3 inputs and results verified."
}
case "${1:-verify}" in
    all)
        ./inputs.sh
        prepare_cache
        networks
        mining
        ./scans.sh
        ./fit.sh
        panels
        check_panels
        check_networks
        logged seed_replays audit/seed_replays.py
        logged evidence analysis/evidence.py
        logged metrics analysis/visual_data.py
        verify_snapshot
        ;;
    verify)
        check_networks
        logged compare_m2 analysis/compare_retrieval.py m2
        logged shortlists analysis/shortlists.py
        logged regions analysis/regions.py
        check_panels
        logged metrics analysis/visual_data.py
        verify_snapshot
        ;;
    report)
        panels
        logged candidates m2_ranking/candidate_report.py
        logged regions analysis/regions.py
        logged compare_m2 analysis/compare_retrieval.py m2
        logged shortlists analysis/shortlists.py
        logged compare_m1 analysis/compare_retrieval.py m1
        logged evidence analysis/evidence.py
        logged metrics analysis/visual_data.py
        ;;
    stability) logged seed_replays audit/seed_replays.py; logged evidence analysis/evidence.py ;;
    rebuild) logged rebuild_graphs audit/rebuild_graphs.py ;;
    network-check) check_networks ;;
    panel-report) panels; check_panels ;;
    scans) prepare_cache; ./scans.sh ;;
    mining) mining ;;
    *) echo "Usage: ./run.sh [all|verify|report|rebuild|stability|network-check|panel-report|scans|mining]" >&2; exit 2 ;;
esac
