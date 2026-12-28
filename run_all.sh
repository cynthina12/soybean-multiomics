#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
export NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0

thread_limit() {
  export OPENBLAS_NUM_THREADS="$1" OMP_NUM_THREADS="$1" MKL_NUM_THREADS="$1" PAPER_THREADS="$1"
}

mkdir -p "$WORK/logs" "$WORK/artifacts" "$WORK/results"

run_anchor() {
  thread_limit "${THREADS:-6}"
  "$PY" -Bu m1_hcaf/step1_cross_platform_anchor.py | tee "$WORK/logs/m1_anchor.log"
}

run_prep() {
  thread_limit 1
  "$PY" -Bu data_prep/01_trials_weather.py | tee "$WORK/logs/01_trials_weather.log"
  "$PY" -Bu data_prep/02_phenotypes.py | tee "$WORK/logs/02_phenotypes.log"
  run_anchor
  thread_limit 1
  "$PY" -Bu data_prep/prep_soynam_data.py | tee "$WORK/logs/prep_soynam.log"
  "$PY" -Bu data_prep/prep_curated_genes.py | tee "$WORK/logs/prep_curated_genes.log"
}

# 无监督学习引导的数据整合方法（HCAF）
run_m1() {
  thread_limit "${THREADS:-6}"
  "$PY" -Bu m1_hcaf/step2_multimodal_fusion.py | tee "$WORK/logs/m1_fusion.log"
  thread_limit 1
  "$PY" -Bu m1_hcaf/step3_evaluate_fusion.py | tee "$WORK/logs/m1_eval.log"
  "$PY" -Bu m1_hcaf/expression.py | tee "$WORK/logs/m1_expression.log"
}

run_dataset() {
  thread_limit 1
  "$PY" -Bu data_prep/export_dataset.py | tee "$WORK/logs/export_dataset.log"
}

# 跨染色体多组学网络驱动的基因挖掘方法（LD-TCR / LD-TCR-Set）
run_gwas_m2() {
  thread_limit "${THREADS:-6}"
  "$PY" -Bu data_prep/prep_dual_gwas.py all | tee "$WORK/logs/dual_gwas.log"
  thread_limit 1
  "$PY" -Bu m2_ld_tcr/m2_ld_tcr.py all | tee "$WORK/logs/m2_ld_tcr.log"
  "$PY" -Bu m2_ld_tcr/candidate_report.py | tee "$WORK/logs/m2_candidates.log"
}

# 基于符号回归的多基因组合分析方法（SymG×E）
run_m3() {
  thread_limit "${THREADS:-6}"
  "$PY" -Bu -m m3_sym_gxe.fold_data | tee "$WORK/logs/m3_kernel_cache.log"
  thread_limit "${SCAN_THREADS:-4}"
  for i in {0..4}; do
    for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE YIELD SEEDWEIGHT OLEIC; do
      echo grin "$trait" G "$i"
    done
    for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE YIELD SEEDWEIGHT; do
      for protocol in S2_Family S1_RIL; do echo soynam "$trait" "$protocol" "$i"; done
      if [[ $i == 0 ]]; then echo soynam "$trait" S3_UnseenYear 0; fi
    done
  done | xargs -n 4 -P "${SCAN_JOBS:-8}" bash -ec '"$PY" -Bu m3_sym_gxe/scan.py "$@"' one_scan
  thread_limit "${FIT_THREADS:-3}"
  for trait in OIL PROTEIN MATDATE HEIGHT FLOWERDATE SEEDWEIGHT YIELD; do
    "$PY" -Bu m3_sym_gxe/baselines.py soynam --trait "$trait"
    "$PY" -Bu m3_sym_gxe/baselines.py grin --trait "$trait"
  done
  "$PY" -Bu m3_sym_gxe/baselines.py grin --trait OLEIC
  for pop in grin soynam; do
    "$PY" -Bu m3_sym_gxe/baselines.py "$pop" --aggregate
  done
  thread_limit 1
  "$PY" -Bu m3_sym_gxe/synthetic.py | tee "$WORK/logs/m3_synthetic.log"
  "$PY" -Bu m3_sym_gxe/inputs.py --cache | tee "$WORK/logs/m3_inputs_cache.log"
  INPUT_JOBS="${INPUT_JOBS:-6}" "$PY" -Bu m3_sym_gxe/inputs.py | tee "$WORK/logs/m3_inputs.log"
  JOBS="${JOBS:-16}" "$PY" -Bu m3_sym_gxe/fit.py | tee "$WORK/logs/m3_fit.log"
  PRED_JOBS="${PRED_JOBS:-8}" "$PY" -Bu m3_sym_gxe/predict.py | tee "$WORK/logs/m3_predict.log"
  "$PY" -Bu m3_sym_gxe/replay.py | tee "$WORK/logs/m3_replay.log"
  "$PY" -Bu m3_sym_gxe/stability.py | tee "$WORK/logs/m3_stability.log"
  "$PY" -Bu m3_sym_gxe/evaluate.py | tee "$WORK/logs/m3_evaluate.log"
  "$PY" -Bu m3_sym_gxe/interpret.py | tee "$WORK/logs/m3_interpret.log"
  bash m3_sym_gxe/allele_evidence/run.sh
}

run_sensitivity() {
  thread_limit 1
  (
    cd sensitivity/src
    "$PY" -Bu networks.py
    "$PY" -Bu ranking.py
    "$PY" -Bu pools.py
    "$PY" -Bu explicit.py
    "$PY" -Bu score.py
    "$PY" -Bu notes.py
  )
}

case "${1:-all}" in
  prep) run_prep ;;
  m1) run_m1 ;;
  dataset) run_dataset ;;
  m2) run_gwas_m2 ;;
  m3) run_m3 ;;
  sensitivity) run_sensitivity ;;
  all)
    run_prep
    run_m1
    run_dataset
    run_gwas_m2
    run_m3
    run_sensitivity
    ;;
  *) echo "Usage: bash run_all.sh [prep|m1|dataset|m2|m3|sensitivity|all]" >&2; exit 2 ;;
esac
