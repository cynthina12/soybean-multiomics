from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v3"
sys.path.insert(0, str(CODE_ROOT))
from v3.common.config import ART, RES, GENO
from v3.common.graph import gene_table
from v3.m3_symbolic import fold_data

def check_lists():
    out = RES / "candidates"
    df = pd.read_csv(out / "priority_genes.csv")
    ref = pd.read_csv(out / "reference_evidence.csv")
    group = ["population", "trait"]
    keys = ["trait", "gene"]
    assert len(df) == 300 and not df.duplicated(group + ["gene"]).any()
    assert len(ref) == 140 and not ref.duplicated(group + ["gene"]).any()
    left = df[df.population == "GRIN"][keys]
    right = df[df.population == "SoyNAM"][keys]
    common = left.merge(right, on=keys)
    shared = pd.read_csv(out / "shared_priority_genes.csv")
    assert set(map(tuple, shared[keys].values)) == set(map(tuple, common.values))
    ids = gene_table().id.to_numpy()
    budgets = pd.read_csv(out / "recovery_by_trait.csv")
    for pop in df.population.unique():
        tag = pop.lower()
        detail = pd.read_csv(RES / f"m2_known_genes_detail_{tag}.csv")
        refs = ref[ref.population == pop].set_index(keys)
        for name, sub in detail.groupby("method"):
            expect = sub.set_index(keys).gw_rank
            col = "rank" if name == "LD_TCR" else "rank_" + name
            np.testing.assert_array_equal(refs[col].loc[expect.index], expect)
        for trait, sub in df[df.population == pop].groupby("trait"):
            with (
                np.load(ART / f"m2/scores_{tag}_{trait}.npz") as ss,
                np.load(ART / f"gwas/{tag}/gwas_{trait}.npz") as gw,
            ):
                scores = dict(
                    LD_TCR=ss["ld_tcr"],
                    Standard_RWR=ss["std_rwr"],
                    GWAS_HCAF_z=gw["z_hcaf"],
                    GWAS_Nearest=gw["maxz_near"],
                    GWAS_Window20kb=gw["z_win"],
                    WeightedMeanAbsZ=gw["meanz_hcaf"],
                )
                top = np.argsort(-scores["LD_TCR"])[:20]
                np.testing.assert_array_equal(ids[top], sub.sort_values("rank").gene)
                np.testing.assert_allclose(scores["LD_TCR"][top], sub.sort_values("rank").ld_tcr)
                target = np.isin(ids, refs.loc[trait].index)
                for name, s in scores.items():
                    rows = budgets[
                        (budgets.population == pop) & (budgets.trait == trait) & (budgets.method == name)
                    ]
                    assert len(rows) == 10 and rows.reference_pairs.eq(target.sum()).all()
                    ordered = np.sort(s)[::-1]
                    for r in rows.itertuples():
                        edge = ordered[r.per_trait_k - 1]
                        share = (r.per_trait_k - np.sum(s > edge)) / np.sum(s == edge)
                        expected = np.sum(s[target] > edge) + share * np.sum(s[target] == edge)
                        assert abs(expected - r.hits) < 1e-8
    totals = budgets.groupby(["population", "method", "per_trait_k"])[["hits", "reference_pairs"]].sum()
    reported = pd.read_csv(out / "recovery_by_budget.csv").set_index(totals.index.names)
    np.testing.assert_allclose(totals, reported.loc[totals.index, totals.columns])
    print(
        f"Rankings, {len(df)} candidates, {len(shared)} shared pairs, {len(budgets)} per-trait and {len(totals)} total budget counts verified."
    )

def check_preprocessing():
    mat = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")[:, :250].copy()
    df = pd.read_csv(ART / "soynam/soynam_cv_splits.csv").sort_values("ril_idx")
    tr = df[df.fold_s2_fam != 1]
    q = pd.read_csv(ART / "soynam/soynam_env_pheno.csv.gz").dropna(subset=["MATDATE"])
    q = q[q.ril_idx.isin(tr.ril_idx)].copy()
    q["yc"] = q.MATDATE - q.groupby("Env").MATDATE.transform("mean")
    ids = tr.ril_idx.to_numpy()
    y = q.groupby("ril_idx").yc.mean().loc[ids].to_numpy()
    family = tr.fam_no.to_numpy()
    cov = pd.get_dummies(family, dtype=float).to_numpy()
    mean, keep = fold_data.train_stats(mat, ids, 0.85)
    z = fold_data.adjusted_scores(mat, ids, y, cov, mean, keep)
    x = mat[ids].astype(float)
    x[x < 0] = np.nan
    np.testing.assert_allclose(np.nanmean(x, axis=0), mean)
    x = np.where(np.isnan(x), mean, x)[:, keep]
    xc = x - pd.DataFrame(x).groupby(family).transform("mean").values
    yc = y - pd.Series(y).groupby(family).transform("mean").values
    r = xc.T @ yc / (np.linalg.norm(xc, axis=0) * np.linalg.norm(yc))
    t = r * np.sqrt((len(y) - len(set(family)) - 1) / (1 - r * r))
    err = np.max(abs(t - z[keep]))
    assert err < 1e-4
    mat[~np.isin(np.arange(len(mat)), ids)] = 2
    m2, k2 = fold_data.train_stats(mat, ids, 0.85)
    np.testing.assert_array_equal(mean, m2)
    np.testing.assert_array_equal(keep, k2)
    np.testing.assert_array_equal(z, fold_data.adjusted_scores(mat, ids, y, cov, m2, k2))
    raw = np.load(GENO / "dosage.npy", mmap_mode="r").T
    gen = np.random.default_rng(2026).choice(len(raw), 160, replace=False)
    subset = raw[gen]
    mean, keep = fold_data.train_stats(subset, np.arange(128), 0.9)
    kin = fold_data.vanraden(subset, mean, keep, gen)
    v = subset[:, keep].astype(float)
    v = np.where(v < 0, 0, v - mean[keep])
    scale = np.sum(mean[keep] * (1.0 - mean[keep] / 2))
    expected = v @ v.T / scale + np.eye(len(v)) * 1.0e-4
    np.testing.assert_allclose(kin, expected, rtol=2.0e-5, atol=2.0e-5)
    print(
        f"SoyNAM partial t max error {err:.3g}, held-out perturbation invariant. GRIN kernel max error {np.max(abs(kin - expected)):.3g}."
    )

def check_equations():
    details = pd.read_csv(RES / "m3_equation_terms.csv")
    overview = pd.read_csv(RES / "m3_equation_overview.csv")
    assert len(overview) == 15 and len(details) == overview.n_genetic_terms.sum()
    for r in overview.itertuples():
        eq = json.loads((RES / f"m3_{r.population}_equations.json").read_text())[r.trait]
        rows = details[(details.population == r.population) & (details.trait == r.trait)]
        assert list(rows.expression) == [t["expr"] for t in eq["terms"]]
        np.testing.assert_allclose(rows.coefficient, [t["coef"] for t in eq["terms"]], atol=1.0e-12)
        for k in ["main", "gxg", "gxe"]:
            assert (rows.kind == k).sum() == getattr(r, "n_" + k)
    for f in list(RES.rglob("*.json")) + list((ART / "m3").rglob("*.json")):
        json.dumps(json.loads(f.read_text()), allow_nan=False)
    print(f"{len(details)} terms in {len(overview)} equations, all published JSON finite.")

def check_example():
    gid = "Glyma.05G244100"
    index = int(gene_table().loc[lambda df: df.id == gid, "idx"].item())
    graph = sparse.load_npz(ART / "m1/graphs/hcaf__seed.npz").tocsr()
    n_neighbors = graph.getrow(index).count_nonzero()
    ev = pd.read_csv(RES / "candidates/reference_evidence.csv")
    hit = ev.loc[(ev.population == "GRIN") & (ev.trait == "OIL") & (ev.gene == gid)].iloc[0]
    terms = pd.read_csv(RES / "m3_equation_terms.csv")
    row = terms.loc[
        (terms.population == "grin") & (terms.trait == "OIL") & (terms.kind == "main") & (terms.gene_i == gid)
    ].iloc[0]
    coef, orientations = [], set()
    for f in sorted((ART / "m3/grin/OIL_folds").glob("G_*.json")):
        equation = json.loads(f.read_text())
        for t in equation["terms"]:
            if t["kind"] == "main" and t["gene_i"]["gene"] == gid:
                coef.append(t["coef"])
                markers = equation["dosages"][t["i"]]["markers"]
                orientations.add(tuple(sorted((m["column"], m["flip"]) for m in markers)))
    assert len(coef) == row.G_folds_selected
    print(
        f"GRIN oil {gid} seed graph neighbors {n_neighbors}, association and LD-TCR ranks {hit.rank_GWAS_HCAF_z:g}, {hit['rank']:g}."
    )
    print(
        f"Main effect in {len(coef)} folds, {len(orientations)} distinct marker/flip sets, coefficients {coef}"
    )

if __name__ == "__main__":
    check_lists()
    check_preprocessing()
    check_equations()
    check_example()
    print("PASS")
