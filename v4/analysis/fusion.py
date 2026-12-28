import gzip
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import RES, ATLAS, DB_OMICS, FUSION
from v4.common.graph import gene_table, gene_index, load_graph

from paths import WORK
OUT = WORK / "v4/analysis"
OUT.mkdir(parents=True, exist_ok=True)

def pathways():
    rows = pd.read_csv(RES / "m1_benchmark1_pathway_rows.csv")
    metrics = ["recall20", "recall50", "mrr", "auroc_matched"]
    avg = rows.groupby(["graph", "pathway"])[metrics].mean().reset_index()
    ppi = load_graph("ppi_only")
    hc = load_graph("hcaf", "seed")

    def pairs(A):
        parts = []
        for i in np.flatnonzero(np.diff(A.indptr)):
            l, r = A.indptr[i : i + 2]
            js = A.indices[l:r][np.argsort(-A.data[l:r])[:10]]
            parts.append(int(i) * A.shape[0] + js.astype(np.int64))
        return np.concatenate(parts)

    prior_top = pairs(ppi)
    pd.DataFrame(
        [
            dict(
                ppi_edges=ppi.nnz // 2,
                retained_edges=ppi.multiply(hc > 0).nnz // 2,
                ppi_up_to_10=len(prior_top),
                in_both_top10=np.isin(prior_top, pairs(hc)).sum(),
            )
        ]
    ).to_csv(OUT / "ppi_retention.csv", index=False)
    gt = gene_table().copy()
    gt["covered"] = np.diff(ppi.indptr) > 0
    with sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True) as conn:
        pg = pd.read_sql("SELECT distinct pathway, gene FROM pathway_gene", conn)
    coverage = (
        pg.merge(gt[["id", "covered"]], left_on="gene", right_on="id").groupby("pathway").covered.mean()
    )
    avg["ppi_fraction"] = avg.pathway.map(coverage)
    assert not avg.ppi_fraction.isna().any()
    avg["ppi_fraction_ge_half"] = avg.ppi_fraction >= 0.5
    report = avg.groupby(["graph", "ppi_fraction_ge_half"])[metrics].mean()
    report["n_pathways"] = avg.groupby(["graph", "ppi_fraction_ge_half"]).size()
    report.to_csv(OUT / "pathway_coverage.csv")
    compared = []
    choices = [("hcaf__seed", "ppi_only__all"), ("hcaf__all", "ppi_only__all"), ("hcaf__all", "equal__all")]
    draws = np.random.default_rng(2026).integers(152, size=(10000, 152))
    for metric in metrics:
        pv = avg.pivot(index="pathway", columns="graph", values=metric)
        for graph, rival in choices:
            diff = pv[graph] - pv[rival]
            left, right = np.quantile(diff.values[draws].mean(axis=1), [0.025, 0.975])
            compared.append(
                dict(
                    metric=metric,
                    graph=graph,
                    other=rival,
                    delta=diff.mean(),
                    lo=left,
                    hi=right,
                    pathways=len(diff),
                    wins=(diff > 0).sum(),
                    losses=(diff < 0).sum(),
                    diff_vs_ppi_coverage=diff.corr(coverage.reindex(diff.index), method="spearman"),
                )
            )
    pd.DataFrame(compared).to_csv(OUT / "pathway_paired.csv", index=False)

def expression():

    ref = json.load(gzip.open(FUSION / "reference.json.gz"))["a2_to_a4"]
    idx = gene_index()
    f = ATLAS / "data/raw/glyma.Wm82.gnm2.ann1.expr.Wm82.Libault_Farmer_2010.values.tsv.gz"
    df = pd.read_csv(f, sep="\t")
    x = np.log2(1 + df.iloc[:, 1:].to_numpy(float))
    mask = x.max(axis=1) > 0.5
    x -= x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1)
    Z = np.zeros((len(idx), x.shape[1]))
    for j, g in enumerate(df.iloc[:, 0]):
        i = idx.get(ref.get(g.removeprefix("glyma.Wm82.gnm2.ann1.")))
        if i is not None and mask[j] and norm[j] > 1.0e-6:
            Z[i] = x[j] / norm[j]
    ok = np.linalg.norm(Z, axis=1) > 0
    official = pd.read_csv(RES / "m1_benchmark3_libault_14tissue.csv").set_index("graph")

    def pairs(graph):
        A = load_graph(*graph.split("__"))
        rows = []
        for i in np.flatnonzero(ok):
            l, r = A.indptr[i : i + 2]
            js = A.indices[l:r][np.argsort(-A.data[l:r])[:10]]
            rows.extend((i, j) for j in js[ok[js]])
        a, b = np.array(rows).T
        p = pd.DataFrame({"start": a, "to": b, "r": np.einsum("ij,ij->i", Z[a], Z[b])})
        np.testing.assert_allclose(p.r.mean(), official.loc[graph, "mean_r"], atol=1.0e-10)
        return p

    A = pairs("hcaf__flower")
    stats = []
    for other in ["bulk_only__all", "legacy_adaptive__all"]:
        B = pairs(other)
        shared = np.intersect1d(A.start.unique(), B.start.unique())
        a = A[A.start.isin(shared)]
        b = B[B.start.isin(shared)]
        joined = a.merge(
            b, on=["start", "to"], how="outer", suffixes=("_a", "_b"), indicator=True, validate="1:1"
        )
        stats.append(
            dict(
                a="hcaf__flower",
                b=other,
                common_origins=len(shared),
                a_mean_by_origin=a.groupby("start").r.mean().mean(),
                b_mean_by_origin=b.groupby("start").r.mean().mean(),
                shared_edges=(joined._merge == "both").sum(),
                shared_r=joined.loc[joined._merge == "both", "r_a"].mean(),
                only_a=(joined._merge == "left_only").sum(),
                only_a_r=joined.loc[joined._merge == "left_only", "r_a"].mean(),
                only_b=(joined._merge == "right_only").sum(),
                only_b_r=joined.loc[joined._merge == "right_only", "r_b"].mean(),
            )
        )
    pd.DataFrame(stats).to_csv(OUT / "expression_pairs.csv", index=False)

def salt():

    with gzip.open(ATLAS / "data/measurements/salt_crossomics_correlations.json.gz", "rt") as f:
        rec = json.load(f)
    pairs = [
        (r["source"], r["target"])
        for r in rec
        if r["molecular_level"] == "transcript" and abs(r["pearson_r"]) >= 0.9 and r["pvalue"] <= 0.01
    ]
    gt = gene_table()
    table = pd.DataFrame(pairs, columns=["g", "m"])
    inc = pd.crosstab(table.g, table.m).clip(upper=1)
    inc = inc[inc.index.isin(gt.id) & (inc.sum(axis=1) >= 3)]
    g = inc.values
    ov = g @ g.T
    union = g.sum(axis=1)[:, None] + g.sum(axis=1) - ov
    pos = np.triu((ov >= 5) & (10 * ov >= 3 * union), 1)
    neg = np.triu(ov == 0, 1)
    ids = pd.Index(gt.id).get_indexer(inc.index)
    official = pd.read_csv(RES / "m1_benchmark4_salt_crossomics.csv").set_index("graph")
    report = []
    for graph in ["hcaf__seed", "snf__all"]:
        T = 0.65 * load_graph(*graph.split("__"))
        assert (T != T.T).nnz == 0
        H = np.zeros((len(gt), len(ids)))
        H[ids, np.arange(len(ids))] = 1
        S = np.zeros_like(H)
        for _ in range(15):
            S += 0.35 * H
            H = T @ H
        K = S[ids] + H.T @ (S + H)
        K = (K + K.T) / 2
        p, n = K[pos], K[neg]
        scores = np.r_[p, n]
        auc = (rankdata(scores)[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
        np.testing.assert_allclose(auc, official.loc[graph, "auroc"], atol=1.0e-9)
        lower, upper = rankdata(-scores, method="min"), rankdata(-scores, method="max")
        prev_n = prev_tp = 0
        for q in range(10, 101, 10):
            k = (len(scores) * q + 99) // 100
            tp = np.clip((k + 1 - lower[: len(p)]) / (upper[: len(p)] - lower[: len(p)] + 1), 0, 1).sum()
            if q == 10:
                np.testing.assert_allclose(
                    tp / k / (len(p) / len(scores)), official.loc[graph, "top10pct_enrichment"], atol=1.0e-9
                )
            report.append(
                dict(
                    graph=graph,
                    percentile_end=q,
                    n=k - prev_n,
                    positives=tp - prev_tp,
                    precision=(tp - prev_tp) / (k - prev_n),
                    cum_precision=tp / k,
                )
            )
            prev_n, prev_tp = k, tp
    pd.DataFrame(report).to_csv(OUT / "salt_deciles.csv", index=False)

if __name__ == "__main__":
    for part in (pathways, expression, salt):
        part()
        print(part.__name__, "OK", flush=True)
