import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES, EXP
from v4.common.graph import gene_table
from v4.m2_ranking.m2_ld_tcr import GRIN_TRAITS, NAM_TRAITS

DEST = RES / "comparison"

def sensitivity():

    rows = []
    for version in ["v3", "v4"]:
        for pop in ["GRIN", "SoyNAM"]:
            f = pd.read_csv(EXP / version / f"results/m2_known_genes_detail_{pop.lower()}.csv")
            for method, g in f.groupby("method"):
                for k in (10, 20, 50, 100):

                    selected = g[g.gw_rank <= k]
                    counts = selected.gene.value_counts()
                    rows.append(
                        dict(
                            version=version,
                            population=pop,
                            method=method,
                            budget=k,
                            pairs=len(selected),
                            distinct_genes=len(counts),
                            traits_hit=selected.trait.nunique(),
                            maximum_loss=int(counts.max()) if len(counts) else 0,
                            min_after_one_gene=len(selected) - int(counts.max()) if len(counts) else 0,
                            strongest_genes="|".join(sorted(counts[counts == counts.max()].index)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "reference_concentration.csv", index=False)
    print(df[(df.method == "LD_TCR") & (df.budget == 20)].to_string(index=False))
    ranking = pd.read_csv(DEST / "ranking_per_trait.csv")
    g = ranking.groupby(["target", "population", "method"])
    sums = g.agg(
        queries=("trait", "size"),
        references=("positives", "sum"),
        hits20=("expected_hits20", "sum"),
        traits_hit20=("hit20", "sum"),
        hits50=("expected_hits50", "sum"),
        traits_hit50=("hit50", "sum"),
    )
    sums.to_csv(DEST / "shortlist_hits.csv")
    for p in ("GRIN", "SoyNAM"):
        for m in ("LD_TCR", "LD_TCR_Set"):
            t = "gene" if m == "LD_TCR" else "set"
            a = sums.loc[t, p, "v4_" + m]
            print(t, p, a.hits20, a.traits_hit20, "out of", a.queries)

    for target in ["gene", "set"]:
        for pop in ["GRIN", "SoyNAM"]:

            def labels(ver):
                if target == "gene":
                    df = pd.read_csv(EXP / ver / f"results/m2_known_genes_detail_{pop.lower()}.csv")
                    return set(
                        df.loc[(df.method == "LD_TCR") & (df.gw_rank <= 20), ["trait", "gene"]].itertuples(
                            index=False, name=None
                        )
                    )
                df = pd.read_csv(EXP / ver / f"results/m2_set_scores_{pop}.csv.gz")
                pos = df.reference_positive
                assert (df.loc[pos].groupby("trait").size() >= 1).all()
                keep = df[pos].groupby("trait").size()
                ranked = df.groupby("trait").LD_TCR_Set.rank(ascending=False)
                return set(
                    df.loc[
                        pos & (ranked <= 20) & df.trait.isin(keep[keep >= 2].index), ["trait", "set_id"]
                    ].itertuples(index=False, name=None)
                )

            a, b = labels("v3"), labels("v4")
            if target == "gene":
                assert a == b
            print(pop, target, "shared", len(a & b), "lost", len(a - b), "new", len(b - a))

def local_queries():

    gt = gene_table()
    mid = ((gt.start + gt.end) // 2).to_numpy()
    chrom = gt.chrom.to_numpy()
    refs = pd.read_csv(ART / "curated_known_genes.csv")
    rows = []
    for pop, traits in [("GRIN", GRIN_TRAITS), ("SoyNAM", NAM_TRAITS)]:
        tag = pop.lower()
        for tr in traits:
            with np.load(ART / f"gwas/{tag}/gwas_{tr}.npz") as a:
                methods = {
                    "Window20kb": a["z_win"],
                    "HCAF_z": a["z_hcaf"],
                    "Nearest": a["maxz_near"],
                    "MeanAbsZ": a["meanz_hcaf"],
                }
            for ver in ("v3", "v4"):
                with np.load(EXP / ver / f"artifacts/m2/scores_{tag}_{tr}.npz") as a:
                    methods[ver + "_RWR"] = a["std_rwr"]
                    methods[ver + "_LD_TCR"] = a["ld_tcr"]
            direct = np.maximum(methods["Window20kb"], methods["HCAF_z"])
            methods["direct_local"] = np.sqrt(np.maximum(0.0, direct) * methods["v4_LD_TCR"])
            for r in refs[refs.traits.str.split(";").apply(lambda x: tr in x)].itertuples():
                i = r.gene_idx
                w = np.flatnonzero((chrom == chrom[i]) & (np.abs(mid - mid[i]) <= 500000))
                if methods["HCAF_z"][w].max() < 3.0:
                    continue
                for m, x in methods.items():
                    rank = rankdata(-x[w])[w == i].item()
                    rows.append(
                        dict(
                            population=pop,
                            trait=tr,
                            gene=r.gene,
                            symbol=r.symbol,
                            method=m,
                            rank=rank,
                            reciprocal=1 / rank,
                            top1=rank <= 1,
                            top3=rank <= 3,
                            top10=rank <= 10,
                        )
                    )
    f = pd.DataFrame(rows)
    f.to_csv(DEST / "local_pairs.csv", index=False)
    summary = f.groupby(["population", "method"]).agg(
        n=("gene", "size"),
        rr=("reciprocal", "mean"),
        first=("top1", "sum"),
        top3=("top3", "sum"),
        top10=("top10", "sum"),
        median=("rank", "median"),
    )
    summary.to_csv(DEST / "local_summary.csv")
    print(summary.round(5))
    for ver in ("v3", "v4"):
        df = pd.read_csv(EXP / ver / "results/m2_known_genes_summary.csv")
        for r in df[df.method == "LD_TCR"].itertuples():
            np.testing.assert_allclose(
                summary.loc[r.population, ver + "_LD_TCR"].values,
                [r.n_active_pairs, r.loc_mrr, r.loc_top1, r.loc_top3, r.loc_top10, r.loc_median_rank],
            )

if __name__ == "__main__":
    sensitivity()
    local_queries()
