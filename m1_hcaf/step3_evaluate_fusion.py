# 无监督学习引导的数据整合方法（HCAF）
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ART, ATLAS, DB_OMICS, FUSION, OMICS_DIR, RES, SEED, dump_json, log
from common.ranking import measures
from common.graph import gene_index, gene_table, load_graph as load_current, rwr

WORKERS = max(1, int(os.environ.get("M1_EVAL_WORKERS", "1")))

GRAPHS = [
    ("bulk_only", "all"),
    ("sc_only", "all"),
    ("dap_only", "all"),
    ("epi_only", "all"),
    ("ppi_only", "all"),
    ("equal", "all"),
    ("mpac", "all"),
    ("snf", "all"),
    ("legacy_adaptive", "all"),
    ("hcaf_base", "all"),
    ("hcaf", "all"),
    ("hcaf", "seed"),
    ("hcaf", "flower"),
    ("hcaf", "shoot"),
]

def load_graph(name, ctx):
    return load_current(name, ctx)

def available_graphs(only_hcaf: bool = False):
    gs = [(g, c) for g, c in GRAPHS if (ART / "m1/graphs" / f"{g}__{c}.npz").exists()]
    if only_hcaf:
        gs = [(g, c) for g, c in gs if g.startswith("hcaf")]
    return gs

def _merge_csv(path: Path, new_df: pd.DataFrame, key_col: str = "graph") -> pd.DataFrame:
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key_col].isin(set(new_df[key_col]))]
        return pd.concat([old, new_df], ignore_index=True)
    return new_df

def pathway_coverage(rows, gt, pg):
    ppi = load_graph("ppi_only", "all")
    covered = pd.Series(np.diff(ppi.indptr) > 0, index=gt.id)
    genes = pg[["pathway", "gene"]].drop_duplicates()
    fraction = genes.gene.map(covered).groupby(genes.pathway).mean()
    metrics = ["recall20", "recall50", "mrr", "auroc_matched"]
    avg = rows.groupby(["graph", "pathway"], as_index=False)[metrics].mean()
    avg["ppi_fraction_ge_half"] = avg.pathway.map(fraction) >= 0.5
    strata = avg.groupby(["graph", "ppi_fraction_ge_half"])
    report = strata[metrics].mean()
    report["n_pathways"] = strata.size()
    return report

def eval_pathway_benchmark(only_hcaf: bool = False) -> pd.DataFrame:
    gt = gene_table()
    idx = {g: i for i, g in enumerate(gt["id"])}
    fam = {g: (h.split(".")[0] if h else g) for g, h in zip(gt["id"], gt["at_hit"].fillna(""))}
    con = sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True)
    pg = pd.read_sql("SELECT pathway, gene FROM pathway_gene", con)
    con.close()

    eligible = []
    for p, sub in pg.groupby("pathway"):
        genes = sorted({g for g in sub["gene"] if g in idx})
        if not 8 <= len(genes) <= 300:
            continue
        fams: dict[str, list[int]] = {}
        for g in genes:
            fams.setdefault(fam[g], []).append(idx[g])
        if len(fams) >= 4:
            eligible.append((p, genes, fams))
    log(f"[B1 Pathway] eligible pathways: {len(eligible)}")

    eq = load_graph("equal", "all")
    deg = np.diff(eq.indptr)
    bins = np.floor(np.log2(1 + deg)).astype(int)
    rng = np.random.default_rng(SEED)

    splits = []
    for _ in range(3):
        Y = np.zeros((len(gt), len(eligible)), dtype=np.float64)
        held, backs = [], []
        for j, (p, genes, fams) in enumerate(eligible):
            fs = list(fams)
            rng.shuffle(fs)
            test = []
            for f in fs:
                if len(test) >= max(2, int(0.2 * len(genes))):
                    break
                test += fams[f]
            full = {idx[g] for g in genes}
            train = sorted(full - set(test))
            Y[train, j] = 1.0 / len(train)
            bg = []
            for i in test:
                pool = np.flatnonzero((bins == bins[i]) & (deg > 0))
                pool = pool[~np.isin(pool, list(full))]
                if len(pool):
                    bg.extend(rng.choice(pool, min(20, len(pool)), replace=False).tolist())
            held.append(np.array(test, dtype=np.int32))
            backs.append(np.unique(bg).astype(np.int32))
        splits.append((Y, held, backs))

    harmonic = np.r_[0.0, np.cumsum(1.0 / np.arange(1, len(gt) + 1))]

    def evaluate_one(graph):
        name, ctx = graph
        rows = []
        A = load_graph(name, ctx)
        for rep, (Y, held, backs) in enumerate(splits):
            F = rwr(A, Y, restart=0.35, iters=45)
            for j, (p, genes, fams) in enumerate(eligible):
                s = F[:, j].copy()
                s[Y[:, j] > 0] = -np.inf
                t = held[j]
                ordered = np.sort(-s)
                left = np.searchsorted(ordered, -s[t], side="left")
                right = np.searchsorted(ordered, -s[t], side="right")
                ties = right - left
                neg = backs[j]
                if len(neg):
                    rr = rankdata(np.r_[s[t], s[neg]])
                    auc = float((rr[: len(t)].sum() - len(t) * (len(t) + 1) / 2) / (len(t) * len(neg)))
                else:
                    auc = np.nan
                rows.append(
                    dict(
                        graph=f"{name}__{ctx}",
                        pathway=p,
                        repeat=rep,
                        held=len(t),
                        train_n=int((Y[:, j] > 0).sum()),
                        reachable=float((s[t] > 0).mean()),
                        **measures(left, right, len(gt)),
                        recall20=float(np.mean(np.clip((20 - left) / ties, 0, 1))),
                        recall50=float(np.mean(np.clip((50 - left) / ties, 0, 1))),
                        mrr=float(np.mean((harmonic[right] - harmonic[left]) / ties)),
                        auroc_matched=auc,
                    )
                )
        log(f"  [B1 Pathway] done {name}__{ctx}")

        return rows

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for batch in pool.map(evaluate_one, available_graphs(only_hcaf)) for r in batch]
    df = pd.DataFrame(rows)
    if only_hcaf:
        df = _merge_csv(RES / "m1_benchmark1_pathway_rows.csv", df, "graph")
    df.to_csv(RES / "m1_benchmark1_pathway_rows.csv", index=False)
    pathway_coverage(df, gt, pg).to_csv(RES / "m1_pathway_coverage.csv")
    summ = []
    for g, sub in df.groupby("graph"):
        per = sub.groupby("pathway")[
            [
                "recall20",
                "recall50",
                "mrr",
                "auroc_matched",
                "ap",
                "ndcg20",
                "ndcg50",
                "hit20",
                "hit50",
                "first_rr",
                "expected_hits20",
                "expected_hits50",
                "reachable",
            ]
        ].mean()
        boots = np.array([per.values[rng.integers(len(per), size=len(per))].mean(0) for _ in range(500)])
        row = dict(graph=g, pathways=len(per))
        for i, k in enumerate(per.columns):
            row[k] = float(per[k].mean())
            row[k + "_ci_lo"], row[k + "_ci_hi"] = [
                float(x) for x in np.quantile(boots[:, i], [0.025, 0.975])
            ]
        summ.append(row)
    out = pd.DataFrame(summ).sort_values("ap", ascending=False)
    out.to_csv(RES / "m1_benchmark1_pathway.csv", index=False)
    return out

def eval_seed_multiomics(
    only_hcaf: bool = False, expression_only: bool = False, compare=None
) -> pd.DataFrame:
    ref = json.load(gzip.open(FUSION / "reference.json.gz"))["a2_to_a4"]
    fp = np.load(OMICS_DIR / "seed_fpkm.npy").astype(np.float64)
    a2 = (OMICS_DIR / "seed_genes_a2.txt").read_text().split()
    meta = json.load(open(OMICS_DIR / "expr_meta.json"))
    samples = meta["seed_samples"]
    groups = np.array([s.rsplit("-", 1)[0] for s in samples])
    idx = gene_index()
    n = len(idx)

    X = np.log2(1.0 + fp)
    Xc = X.copy()
    for grp in np.unique(groups):
        Xc[:, groups == grp] -= Xc[:, groups == grp].mean(axis=1, keepdims=True)

    def normalize_expr(M):
        out = np.zeros((n, M.shape[1]), dtype=np.float64)
        has = np.zeros(n, dtype=bool)
        Mc = M - M.mean(axis=1, keepdims=True)
        nr = np.linalg.norm(Mc, axis=1)
        for r, g in enumerate(a2):
            a4 = ref.get(g)
            if a4 in idx and nr[r] > 1e-6 and X[r].mean() > 0.5:
                out[idx[a4]] = Mc[r] / nr[r]
                has[idx[a4]] = True
        return out, has

    Zr, has = normalize_expr(X)
    Zc, _ = normalize_expr(Xc)

    pp = np.load(FUSION / "paired_profiles.npz", allow_pickle=True)
    px = pp["x"].astype(np.float64)
    py = pp["y"].astype(np.float64)
    pgenes = [str(g) for g in pp["genes"]]

    px -= px.mean(axis=0, keepdims=True)
    px_sd = np.linalg.norm(px, axis=0, keepdims=True)
    px = np.divide(px, px_sd, out=np.zeros_like(px), where=px_sd > 1e-8)
    py -= py.mean(axis=0, keepdims=True)
    py_sd = np.linalg.norm(py, axis=0, keepdims=True)
    py = np.divide(py, py_sd, out=np.zeros_like(py), where=py_sd > 1e-8)

    G_met = px.T @ py

    Z_met = np.zeros((n, py.shape[1]), dtype=np.float32)
    has_met = np.zeros(n, dtype=bool)
    gm_nrm = np.linalg.norm(G_met, axis=1)
    for r, g in enumerate(pgenes):
        gi = idx.get(g)
        if gi is not None and gm_nrm[r] > 1e-6:
            Z_met[gi] = (G_met[r] / gm_nrm[r]).astype(np.float32)
            has_met[gi] = True

    rng = np.random.default_rng(SEED)
    rows = []
    models = (
        [("expression", ctx) for ctx in ("all", "seed", "flower", "shoot")]
        if expression_only
        else available_graphs(only_hcaf)
    )
    if compare is not None:
        models = list(compare)
    for name, ctx in models:
        A = load_graph(name, ctx).tocsr()
        pairs = []
        for i in np.flatnonzero(has):
            s, e = A.indptr[i], A.indptr[i + 1]
            if e <= s:
                continue
            c = A.indices[s:e]
            d = A.data[s:e]
            top = c[np.argsort(-d)[:10]]
            top = top[has[top]]
            pairs.extend((i, int(j)) for j in top)
        if not pairs:
            continue
        P = np.array(pairs, dtype=np.int32)
        rr = np.einsum("ij,ij->i", Zr[P[:, 0]], Zr[P[:, 1]])
        rc = np.einsum("ij,ij->i", Zc[P[:, 0]], Zc[P[:, 1]])
        R = np.column_stack([P[:, 0], rng.choice(np.flatnonzero(has), len(P))])
        br = np.einsum("ij,ij->i", Zr[R[:, 0]], Zr[R[:, 1]])
        bc = np.einsum("ij,ij->i", Zc[R[:, 0]], Zc[R[:, 1]])

        m_ok = has_met[P[:, 0]] & has_met[P[:, 1]]
        if m_ok.any():
            Pm = P[m_ok]
            rm = np.einsum("ij,ij->i", Z_met[Pm[:, 0]], Z_met[Pm[:, 1]])
            Rm = np.column_stack([Pm[:, 0], rng.choice(np.flatnonzero(has_met), len(Pm))])
            bm = np.einsum("ij,ij->i", Z_met[Rm[:, 0]], Z_met[Rm[:, 1]])
            met_cos, met_cos_rand = float(rm.mean()), float(bm.mean())
        else:
            met_cos, met_cos_rand = np.nan, np.nan

        if compare is not None:
            frame = pd.DataFrame(dict(query=P[:, 0], mean_r=rr))
            frame["mean_r_cond_centred"] = rc
            frame["metabolome_sig_cosine"] = np.nan
            frame.loc[m_ok, "metabolome_sig_cosine"] = rm
            compare[name, ctx] = frame.groupby("query").mean()
        rows.append(
            dict(
                graph=f"{name}__{ctx}",
                pairs=len(P),
                genes=int(len(np.unique(P[:, 0]))),
                mean_r=float(rr.mean()),
                mean_r_random=float(br.mean()),
                mean_r_cond_centred=float(rc.mean()),
                mean_r_cond_centred_random=float(bc.mean()),
                frac_r_gt_0_5=float((rr > 0.5).mean()),
                metabolome_sig_pairs=int(m_ok.sum()),
                metabolome_sig_cosine=met_cos,
                metabolome_sig_cosine_random=met_cos_rand,
            )
        )
        log(
            f"  [B2 Seed Multi-Omics] {name}__{ctx}: r={rr.mean():.4f}, r_cc={rc.mean():.4f}, met_cos={met_cos:.4f}"
        )

    df = pd.DataFrame(rows)
    if compare is not None:
        return pd.DataFrame(rows)
    if expression_only:
        frame = pd.DataFrame(rows)
        (RES / "comparison").mkdir(parents=True, exist_ok=True)
        frame.to_csv(RES / "comparison/expression_seed.csv", index=False)
        return frame
    if only_hcaf:
        df = _merge_csv(RES / "m1_benchmark2_seed_multiomics.csv", df, "graph")
    df = df.sort_values("mean_r_cond_centred", ascending=False)
    df.to_csv(RES / "m1_benchmark2_seed_multiomics.csv", index=False)
    return df

def eval_libault_14tissue(
    only_hcaf: bool = False, expression_only: bool = False, compare=None
) -> pd.DataFrame:
    ref = json.load(gzip.open(FUSION / "reference.json.gz"))["a2_to_a4"]
    idx = gene_index()
    n = len(idx)

    df = pd.read_csv(
        ATLAS / "data/raw/glyma.Wm82.gnm2.ann1.expr.Wm82.Libault_Farmer_2010.values.tsv.gz",
        sep="\t",
    )
    genes_a2 = df.iloc[:, 0].str.replace("glyma.Wm82.gnm2.ann1.", "", regex=False).tolist()
    X = np.log2(1.0 + df.iloc[:, 1:].values.astype(np.float64))
    Xc = X - X.mean(axis=1, keepdims=True)
    nr = np.linalg.norm(Xc, axis=1)

    Z = np.zeros((n, X.shape[1]), dtype=np.float64)
    has = np.zeros(n, dtype=bool)
    for r, g in enumerate(genes_a2):
        a4 = ref.get(g)
        if a4 in idx and nr[r] > 1e-6 and X[r].max() > 0.5:
            Z[idx[a4]] = Xc[r] / nr[r]
            has[idx[a4]] = True
    log(f"[B3 Libault 2010 a2->a4] mapped expressed genes: {int(has.sum())}")

    rng = np.random.default_rng(SEED + 3)
    rows = []
    models = (
        [("expression", ctx) for ctx in ("all", "seed", "flower", "shoot")]
        if expression_only
        else available_graphs(only_hcaf)
    )
    if compare is not None:
        models = list(compare)
    for name, ctx in models:
        A = load_graph(name, ctx).tocsr()
        pairs = []
        for i in np.flatnonzero(has):
            s, e = A.indptr[i], A.indptr[i + 1]
            if e <= s:
                continue
            c = A.indices[s:e]
            d = A.data[s:e]
            top = c[np.argsort(-d)[:10]]
            top = top[has[top]]
            pairs.extend((i, int(j)) for j in top)
        if not pairs:
            continue
        P = np.array(pairs, dtype=np.int32)
        rr = np.einsum("ij,ij->i", Z[P[:, 0]], Z[P[:, 1]])
        R = np.column_stack([P[:, 0], rng.choice(np.flatnonzero(has), len(P))])
        br = np.einsum("ij,ij->i", Z[R[:, 0]], Z[R[:, 1]])
        if compare is not None:
            frame = pd.DataFrame(dict(query=P[:, 0], mean_r=rr))
            compare[name, ctx] = frame.groupby("query").mean()
        rows.append(
            dict(
                graph=f"{name}__{ctx}",
                pairs=len(P),
                genes=int(len(np.unique(P[:, 0]))),
                mean_r=float(rr.mean()),
                mean_r_random=float(br.mean()),
                delta_r_over_random=float(rr.mean() - br.mean()),
                frac_r_gt_0_5=float((rr > 0.5).mean()),
            )
        )
        log(f"  [B3 Libault 14-sample] {name}__{ctx}: r={rr.mean():.4f} (rand={br.mean():.4f})")

    out = pd.DataFrame(rows)
    if compare is not None:
        return pd.DataFrame(rows)
    if expression_only:
        frame = pd.DataFrame(rows)
        (RES / "comparison").mkdir(parents=True, exist_ok=True)
        frame.to_csv(RES / "comparison/expression_atlas.csv", index=False)
        return frame
    if only_hcaf:
        out = _merge_csv(RES / "m1_benchmark3_libault_14tissue.csv", out, "graph")
    out = out.sort_values("mean_r", ascending=False)
    out.to_csv(RES / "m1_benchmark3_libault_14tissue.csv", index=False)
    return out

def eval_salt_crossomics(only_hcaf: bool = False) -> pd.DataFrame:
    idx = gene_index()
    with gzip.open(ATLAS / "data/measurements/salt_crossomics_correlations.json.gz", "rt") as f:
        salt = json.load(f)

    gene_mets: dict[int, set[str]] = defaultdict(set)
    for rec in salt:
        if rec["molecular_level"] != "transcript":
            continue
        g = rec.get("source", "")
        gi = idx.get(g)
        if gi is None:
            continue
        if abs(float(rec.get("pearson_r", 0.0))) >= 0.90 and float(rec.get("pvalue", 1.0)) <= 0.01:
            gene_mets[gi].add(rec["target"])

    genes = sorted([g for g, ms in gene_mets.items() if len(ms) >= 3])
    n_met = len(set().union(*(gene_mets[g] for g in genes)))
    g_arr = np.array(genes, dtype=np.int32)
    m = len(genes)
    pos_pairs, neg_pairs = [], []
    for a in range(m):
        ma = gene_mets[genes[a]]
        for b in range(a + 1, m):
            mb = gene_mets[genes[b]]
            ov = len(ma & mb)
            jac = ov / len(ma | mb)
            if jac >= 0.30 and ov >= 5:
                pos_pairs.append((genes[a], genes[b]))
            elif ov == 0:
                neg_pairs.append((genes[a], genes[b]))
    rng = np.random.default_rng(SEED + 4)
    if len(neg_pairs) > 5 * len(pos_pairs):
        sel = rng.choice(len(neg_pairs), 5 * len(pos_pairs), replace=False)
        neg_pairs = [neg_pairs[i] for i in sel]
    log(f"[B4 Salt Cross-Omics] active genes={m}, pos_pairs={len(pos_pairs)}, neg_pairs={len(neg_pairs)}")

    Y = np.zeros((len(idx), m), dtype=np.float64)
    Y[g_arr, np.arange(m)] = 1.0
    g_to_col = {g: c for c, g in enumerate(genes)}

    def evaluate_one(graph):
        name, ctx = graph
        rows = []
        A = load_graph(name, ctx)
        F = rwr(A, Y, restart=0.35, iters=30)

        pos_s = np.array([0.5 * (F[u, g_to_col[v]] + F[v, g_to_col[u]]) for u, v in pos_pairs])
        neg_s = np.array([0.5 * (F[u, g_to_col[v]] + F[v, g_to_col[u]]) for u, v in neg_pairs])
        rr = rankdata(np.r_[pos_s, neg_s])
        auc = float((rr[: len(pos_s)].sum() - len(pos_s) * (len(pos_s) + 1) / 2) / (len(pos_s) * len(neg_s)))

        scores = np.r_[pos_s, neg_s]
        k = int(np.ceil(0.10 * len(scores)))
        thr = np.partition(scores, -k)[-k]
        frac = (k - np.count_nonzero(scores > thr)) / np.count_nonzero(scores == thr)
        top_count_pos = np.count_nonzero(pos_s > thr) + frac * np.count_nonzero(pos_s == thr)
        enrich = float((top_count_pos / k) / (len(pos_s) / len(scores)))
        tpr = top_count_pos / len(pos_s)
        fpr = (k - top_count_pos) / len(neg_s)
        rows.append(
            dict(
                graph=f"{name}__{ctx}",
                salt_genes=m,
                salt_metabolites=n_met,
                pos_pairs=len(pos_pairs),
                neg_pairs=len(neg_pairs),
                top10pct_k=k,
                top10pct_tpr_fpr_ratio=float(tpr / fpr) if fpr > 0 else None,
                auroc=auc,
                top10pct_enrichment=enrich,
                mean_pos_score=float(pos_s.mean()),
                mean_neg_score=float(neg_s.mean()),
            )
        )
        log(f"  [B4 Salt Cross-Omics] {name}__{ctx}: AUROC={auc:.4f}, enrich@10%={enrich:.2f}x")

        return rows

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for batch in pool.map(evaluate_one, available_graphs(only_hcaf)) for r in batch]
    out = pd.DataFrame(rows)
    if only_hcaf:
        out = _merge_csv(RES / "m1_benchmark4_salt_crossomics.csv", out, "graph")
    out = out.sort_values("auroc", ascending=False)
    out.to_csv(RES / "m1_benchmark4_salt_crossomics.csv", index=False)
    return out

def main():
    only_hcaf = "--only-hcaf" in sys.argv
    b1 = eval_pathway_benchmark(only_hcaf)
    b2 = eval_seed_multiomics(only_hcaf)
    b3 = eval_libault_14tissue(only_hcaf)
    b4 = eval_salt_crossomics(only_hcaf)

    dump_json(
        RES / "m1_eval_summary.json",
        dict(
            benchmark1_pathway=b1.to_dict("records"),
            benchmark2_seed_multiomics=b2.to_dict("records"),
            benchmark3_libault_14tissue=b3.to_dict("records"),
            benchmark4_salt_crossomics=b4.to_dict("records"),
        ),
    )
    print("\n=== B1: Family-Grouped Pathway Reconstruction ===")
    print(b1[["graph", "recall20", "recall50", "mrr", "auroc_matched"]].to_string(index=False))
    print("\n=== B2: Independent Seed Paired Multi-Omics ===")
    print(
        b2[
            ["graph", "genes", "mean_r", "mean_r_cond_centred", "frac_r_gt_0_5", "metabolome_sig_cosine"]
        ].to_string(index=False)
    )
    print("\n=== B3: Libault 2010 14-Sample Atlas (a2->a4) ===")
    print(b3[["graph", "genes", "mean_r", "delta_r_over_random", "frac_r_gt_0_5"]].to_string(index=False))
    print("\n=== B4: Salt-Stress Transcript-Metabolite Associations (PMC11678865) ===")
    print(b4[["graph", "auroc", "top10pct_enrichment"]].to_string(index=False))

if __name__ == "__main__":
    main()
