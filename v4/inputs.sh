set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
WORK="$("$PY" -c "from paths import WORK; print(WORK)")"
mkdir -p "$WORK/v4/logs" "$WORK/v4/results" "$WORK/v4/analysis" "$WORK/v4/artifacts/m1" "$WORK/v4/artifacts/m2" "$WORK/v4/artifacts/m3"
(cd "$WORK/v3" && find results artifacts -type f -print0 | sort -z | xargs -0 sha256sum) >"$WORK/v4/logs/v3_snapshot.sha256"
cp -ap "$WORK/v3/artifacts/soynam" "$WORK/v3/artifacts/gwas" "$WORK/v3/artifacts/curated_known_genes.csv" "$WORK/v4/artifacts/"
cp -ap "$WORK/v3/artifacts/m1/anchor" "$WORK/v3/artifacts/m1/raw_views" "$WORK/v3/artifacts/m1/gene_epi_137states.npz" "$WORK/v4/artifacts/m1/"
cp -ap "$WORK/v3/results/m1_anchor_summary.json" "$WORK/v3/results/dual_gwas_summary.json" "$WORK/v4/results/"
