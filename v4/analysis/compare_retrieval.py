import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import RES, ART, EXP, SEED
from v4.common.ranking import rank_scores
from v4.m2_ranking.m2_ld_tcr import GRIN_TRAITS, NAM_TRAITS, SET_METHODS
from v4.common.graph import gene_table

DEST = RES / "comparison"
DEST.mkdir(parents=True, exist_ok=True)
OLD = EXP / "v3"
HERE = EXP / "v4"
FIRST = HERE / "trials/round1"

def pathway():
    old = pd.read_csv(OLD / "results/m1_benchmark1_pathway_rows.csv")
    df = pd.read_csv(RES / "m1_benchmark1_pathway_rows.csv")
    assert len(df) == 18 * 152 * 3
    df["graph"] = df.graph.apply(lambda k: "v4_" + k if k.startswith("hcaf__") else k)
    old["graph"] = old.graph.apply(lambda k: "v3_" + k if k.startswith("hcaf__") else k)
    keys = ["graph", "pathway", "repeat"]
    ref = old.set_index(keys).sort_index()
    for c in ["held", "recall20", "recall50", "mrr", "auroc_matched"]:
        np.testing.assert_allclose(df.set_index(keys).loc[ref.index, c], ref[c], atol=1.0e-8)
    np.testing.assert_allclose(df.mrr, df.mean_reciprocal_gene_rank, atol=1.0e-12)
    np.testing.assert_allclose(df.recall50 * df.held, df.expected_hits50)
    avg = df.groupby(["graph", "pathway"]).mean(numeric_only=True).reset_index()
    avg.groupby("graph").mean(numeric_only=True).sort_values("ap", ascending=False).to_csv(
        DEST / "network.csv"
    )
    rng = np.random.default_rng(SEED)
    ix = rng.integers(152, size=(10000, 152))
    rows = []
    for metric in [
        "auroc_matched",
        "ap",
        "first_rr",
        "ndcg20",
        "ndcg50",
        "recall20",
        "recall50",
        "hit50",
        "mrr",
        "reachable",
    ]:
        wide = avg.pivot(index="pathway", columns="graph", values=metric)
        for ctx in ["all", "seed", "flower", "shoot"]:
            a = "v4_hcaf__" + ctx
            for b in ["v3_hcaf__" + ctx, "ppi_only__all", "equal__all", "snf__all"]:
                delta = (wide[a] - wide[b]).to_numpy()
                lo, hi = np.quantile(delta[ix].mean(1), [0.025, 0.975])
                rows.append(
                    dict(
                        model=a,
                        other=b,
                        metric=metric,
                        estimate=wide[a].mean(),
                        baseline=wide[b].mean(),
                        delta=delta.mean(),
                        lo=lo,
                        hi=hi,
                        wins=(delta > 0).sum(),
                        losses=(delta < 0).sum(),
                    )
                )
    pd.DataFrame(rows).to_csv(DEST / "network_paired.csv", index=False)
    bins = pd.cut(df.held, [0, 4, 9, 19, 100], labels=["2..4", "5..9", "10..19", "20+"])
    df.assign(size=bins).groupby(["graph", "size"], observed=True).agg(
        trials=("held", "size"),
        held=("held", "mean"),
        recall=("recall50", "mean"),
        ap=("ap", "mean"),
        ndcg=("ndcg50", "mean"),
        expected_hits=("expected_hits50", "mean"),
        hit=("hit50", "mean"),
        roc=("auroc_matched", "mean"),
    ).to_csv(DEST / "by_held_size.csv")
    for task, col in [
        ("2_seed_multiomics", ["mean_r", "mean_r_cond_centred", "metabolome_sig_cosine"]),
        ("3_libault_14tissue", ["mean_r"]),
        ("4_salt_crossomics", ["auroc", "top10pct_enrichment"]),
    ]:
        fn = f"m1_benchmark{task}.csv"
        new = pd.read_csv(RES / fn).set_index("graph")
        prior = pd.read_csv(OLD / "results" / fn)
        prior["graph"] = prior.graph.map(lambda k: "v3_" + k if k.startswith("hcaf__") else k)
        prior = prior.set_index("graph")
        np.testing.assert_allclose(new.loc[prior.index, col], prior[col], atol=2.0e-7)
    print("M1 all 4 tasks align with v3; paired comparisons saved")

def one_score(s, positive):
    a = rank_scores(s, positive)
    r = rankdata(-np.asarray(s))[positive]
    a["mrr_midrank"] = (1 / r).mean()
    a["legacy_recall20"] = (r <= 20).mean()
    a["recall20"] = a["expected_hits20"] / len(r)
    a["recall50"] = a["expected_hits50"] / len(r)
    a["auc"] = 1.0 - (r.sum() - len(r) * (len(r) + 1) / 2) / (len(r) * (len(s) - len(r)))
    return a

def short_list(scores, groups, gt):

    order = np.argsort(-scores, kind="stable")[:20]
    mid = ((gt.start + gt.end) // 2).to_numpy()
    c = gt.chrom.to_numpy()
    leads = []
    for g in order:
        if not any(c[i] == c[g] and abs(mid[i] - mid[g]) <= 500000 for i in leads):
            leads.append(g)
    return dict(
        n_physical_leads=len(leads),
        n_ld_leads=len(set(groups[order])),
        tied_at_20=(scores == scores[order[-1]]).sum(),
    )

def mining():
    refs = pd.read_csv(ART / "curated_known_genes.csv")
    gt = gene_table()
    out = []
    for pop, traits in [("GRIN", GRIN_TRAITS), ("SoyNAM", NAM_TRAITS)]:
        tag = pop.lower()
        sets = {}
        for name, root in [("v3", OLD), ("trial", FIRST), ("v4", HERE)]:
            sets[name] = pd.read_csv(root / f"results/m2_set_scores_{pop}.csv.gz").sort_values(
                ["trait", "set_id"]
            )
        for t in traits:
            g = refs[refs.traits.str.split(";").apply(lambda lst: t in lst)].gene_idx.to_numpy(int)
            with np.load(ART / f"gwas/{tag}/gwas_{t}.npz") as d:
                gene_scores = {
                    "Window20kb": d["z_win"],
                    "Nearest": d["maxz_near"],
                    "HCAF_z": d["z_hcaf"],
                    "MeanAbsZ": d["meanz_hcaf"],
                }
            for name, root in [("v3", OLD / "artifacts"), ("trial", FIRST), ("v4", ART)]:
                with np.load(root / f"m2/scores_{tag}_{t}.npz") as d:
                    gene_scores[name + "_LD_TCR"] = d["ld_tcr"]
                    gene_scores[name + "_RWR"] = d["std_rwr"]
                    if name == "v4":
                        groups = d["ld_group"]
            for name, s in gene_scores.items():
                out.append(
                    dict(
                        target="gene",
                        population=pop,
                        trait=t,
                        method=name,
                        positives=len(g),
                        **one_score(s, g),
                        **short_list(s, groups, gt),
                    )
                )
            sets_tr = {k: f[f.trait == t].set_index("set_id") for k, f in sets.items()}
            d = sets_tr["v4"]
            pos = np.flatnonzero(d.reference_positive)
            if len(pos) < 2:
                continue
            set_scores = {}
            for ver, frame in sets_tr.items():
                pd.testing.assert_frame_equal(
                    frame[["reference_positive", "n_tested", "background"]],
                    d[["reference_positive", "n_tested", "background"]],
                )
                for m in SET_METHODS:
                    if m in ["LD_TCR_Set", "Standard_RWR_Set"]:
                        set_scores[ver + "_" + m] = frame[m].to_numpy()
                    elif ver == "v4":
                        set_scores[m] = frame[m].to_numpy()
                    else:
                        np.testing.assert_allclose(frame[m], d[m], atol=1.0e-9)
            for name, s in set_scores.items():
                out.append(
                    dict(
                        target="set",
                        population=pop,
                        trait=t,
                        method=name,
                        positives=len(pos),
                        **one_score(s, pos),
                    )
                )
    df = pd.DataFrame(out)
    df.to_csv(DEST / "ranking_per_trait.csv", index=False)
    report = df.groupby(["target", "population", "method"]).mean(numeric_only=True)
    report["n_traits"] = df.groupby(["target", "population", "method"]).size()
    report.to_csv(DEST / "ranking.csv")
    for pop in ["GRIN", "SoyNAM"]:
        for ver, root in [("v3", OLD), ("trial", FIRST), ("v4", HERE)]:
            g = pd.read_csv(root / "results/candidates/recovery_by_budget.csv")
            h = g.query('population==@pop and per_trait_k==20 and method=="LD_TCR"').hits.item()
            row = report.loc["gene", pop, ver + "_LD_TCR"]
            np.testing.assert_allclose(h, row.expected_hits20 * row.n_traits)
            f = pd.read_csv(root / "results/m2_pathway_ranking_summary.csv")
            ref = f.query('population==@pop and method=="LD_TCR_Set"').iloc[0]
            row = report.loc["set", pop, ver + "_LD_TCR_Set"]
            np.testing.assert_allclose([row.legacy_recall20, row.auc], [ref.mean_recall20, ref.mean_auroc])
    print("M2 tie-aware ranks, labels, background masks, and previous summaries verified")

if __name__ == "__main__":
    if "m1" in sys.argv:
        pathway()
    if "m2" in sys.argv:
        mining()
