import ast
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import hypergeom, norm, rankdata

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v3"
sys.path.insert(0, str(CODE_ROOT))
from v3.m2_ranking import m2_ld_tcr as m

assert __debug__, "Run without -O"

def read(name):
    return pd.read_csv(m.RES / ("m2_" + name))

def check(have, want):
    np.testing.assert_allclose(have, want, atol=2e-10, rtol=2e-10, equal_nan=True)

def slots(x, k):
    lo, hi = (rankdata(-x, method=t) for t in ("min", "max"))
    return (x > 0) * np.clip((k - lo + 1) / (hi - lo + 1), 0, 1)

def overlap(a, b):
    if min(a.sum(), b.sum()) == 0:
        return np.nan, np.nan
    inter = np.sum(a * b)
    return inter, inter / np.sum(a + b - a * b)

gt = m.gene_table()
refs = pd.read_csv(m.ART / "curated_known_genes.csv")
assert refs.gene.is_unique
assert gt.iloc[refs.gene_idx][["id", "chrom", "start", "end"]].to_numpy().tolist() == (
    refs[["gene", "chrom", "start", "end"]].to_numpy().tolist())
refs = refs.assign(trait=refs.traits.str.split(";")).explode("trait")
assert not refs.duplicated(["gene", "trait"]).any()
mid = ((gt.start + gt.end) // 2).to_numpy()
chrom = gt.chrom.to_numpy()
raw = m.load_gene_sets(gt)
aliases = read("set_aliases.csv")
assert set(aliases.set_id) == set(raw) and aliases.set_id.is_unique
for r in aliases.itertuples():
    assert np.array_equal(raw[r.set_id], raw[r.representative])
sets = {k: raw[k] for k in aliases.representative.unique()}
assert len(sets) == len({tuple(v) for v in raw.values()})
print(f"{len(gt)} genes, {refs.gene.nunique()} mapped reference IDs, {len(raw)} sets -> {len(sets)} memberships")

gsumm = read("known_genes_summary.csv").set_index(["population", "method"])
ssumm = read("pathway_ranking_summary.csv").set_index(["population", "method"])
scores, mask, pathways = {}, {}, {}
n_genes = n_sets = n_eval = 0
for pop, traits in [("GRIN", m.GRIN_TRAITS), ("SoyNAM", m.NAM_TRAITS)]:
    tag = pop.lower()
    details = read(f"known_genes_detail_{tag}.csv")
    metrics = read(f"pathway_ranking_{pop}_per_trait.csv")
    sets_df = read(f"set_scores_{pop}.csv.gz")
    modules = json.loads((m.OUT / f"compact_modules_{tag}.json").read_text())
    assert not details.duplicated(["gene", "trait", "method"]).any()
    assert not metrics.duplicated(["trait", "method"]).any()
    for tr in traits:
        key = pop, tr
        with np.load(m.ART / f"gwas/{tag}/gwas_{tr}.npz") as g, np.load(m.OUT / f"scores_{tag}_{tr}.npz") as a:
            valid = mask[key] = g["tested_hcaf"]
            p = g["p_hcaf"]
            z = g["z_hcaf"]
            assert np.array_equal(a["tested_hcaf"], valid) and np.array_equal(a["z_hcaf"], z)
            scores[key] = dict(GWAS_HCAF_z=z, GWAS_Nearest=g["maxz_near"], GWAS_Window20kb=g["z_win"],
                               WeightedMeanAbsZ=g["meanz_hcaf"], Standard_RWR=a["std_rwr"], LD_TCR=a["ld_tcr"])
        for u, v in combinations(modules[tr], 2):
            if u["chrom"] == v["chrom"]:
                limit = 1500000 if u["role"] == v["role"] == "lead_locus" else 500000
                assert abs(u["pos"] - v["pos"]) >= limit
        known = dict(zip(refs.loc[refs.trait == tr, "gene"], refs.loc[refs.trait == tr, "gene_idx"]))
        sub = details[details.trait == tr]
        assert len(sub) == len(known) * len(scores[key])
        for r in sub.itertuples():
            i = known[r.gene]
            x = scores[key][r.method]
            local = (chrom == chrom[i]) & (abs(mid - mid[i]) <= 500000)
            peak = z[local].max()
            gw = (x > x[i]).sum() + 0.5 * (1 + (x == x[i]).sum())
            loc = pd.Series(x).loc[local].rank(ascending=False).at[i]
            check([r.gw_rank, r.loc_rank, r.loc_pct, r.loc_n_genes, r.peak_z_500kb, r.active_pair, r.gene_score],
                  [gw, loc, loc / local.sum(), local.sum(), peak, peak >= 3, x[i]])
            n_genes += 1

        ids = set(known.values())
        tested = {k: v[valid[v]] for k, v in sets.items() if valid[v].sum() >= 4}
        df = pathways[key] = sets_df[sets_df.trait == tr].set_index("set_id").sort_index()
        assert df.index.is_unique and set(df.index) == set(tested)
        assert (df.background == valid.sum()).all()
        check(df.n_tested, [len(tested[k]) for k in df.index])
        check(df.reference_positive, [bool(ids.intersection(sets[k])) for k in df.index])
        check(df.tested_reference_member, [bool(ids.intersection(tested[k])) for k in df.index])
        for name, cutoff in [("ORA_strict_1e5", 1e-5), ("ORA_mod_1e3", 1e-3), ("ORA_loose_1e2", 1e-2)]:
            sig = p < cutoff
            hits = np.array([sig[tested[k]].sum() for k in df.index])
            check(df[name], -np.log10(hypergeom.sf(hits - 1, valid.sum(), sig[valid].sum(), df.n_tested)))
        n_sets += len(df)
        sub = metrics[metrics.trait == tr]
        assert set(sub.method) == (set(m.SET_METHODS) if df.reference_positive.sum() >= 2 else set())
        for r in sub.itertuples():
            x = df[r.method]
            pos, neg = x[df.reference_positive].to_numpy()[:, None], x[~df.reference_positive].to_numpy()
            auc = (pos > neg).mean() + 0.5 * (pos == neg).mean()
            ranks = x.rank(ascending=False)[df.reference_positive]
            check([r.n_gold_sets, r.n_eligible_sets, r.auroc, r.mrr, r.recall20, r.recall50, r.median_rank],
                  [len(pos), len(df), auc, (1 / ranks).mean(), (ranks <= 20).mean(), (ranks <= 50).mean(), ranks.median()])
            n_eval += 1

    for name, sub in details.groupby("method"):
        act = sub[sub.active_pair].loc_rank
        r = gsumm.loc[(pop, name)]
        check([r.n_pairs_total, r.n_active_pairs, r.loc_top1, r.loc_top10, r.loc_mrr, r.gw_mrr, r.gw_top100],
              [len(sub), len(act), (act <= 1).sum(), (act <= 10).sum(), (1 / act).mean(),
               (1 / sub.gw_rank).mean(), (sub.gw_rank <= 100).sum()])
    for name, sub in metrics.groupby("method"):
        r = ssumm.loc[(pop, name)]
        check([r.traits_eval, r.mean_auroc, r.mean_mrr, r.median_rank, r.mean_recall20, r.mean_recall50],
              [len(sub), sub.auroc.mean(), sub.mrr.mean(), sub.median_rank.median(), sub.recall20.mean(), sub.recall50.mean()])
    print(pop, "tested range", sets_df.background.min(), sets_df.background.max(), "eligible sets", len(df),
          "reference positives", sets_df.reference_positive.sum(), "with assayed reference", sets_df.tested_reference_member.sum())

print(f"Recomputed {n_genes} known rankings, {3 * n_sets} ORA scores and {n_eval} set ranking rows")
genes = read("cross_pop_gene_per_trait.csv")
paths = read("cross_pop_pathway_per_trait.csv")
for table, methods in [(genes, m.GENE_METHODS), (paths, m.SET_METHODS)]:
    assert set(zip(table.trait, table.method)) == {(t, s) for t in m.SHARED_TRAITS for s in methods}
    for r in table.itertuples():
        g, n = ("GRIN", r.trait), ("SoyNAM", r.trait)
        if table is genes:
            keep = mask[g] & mask[n]
            x, y = [scores[k][r.method][keep] for k in (g, n)]
            a, b = slots(x, 200), slots(y, 200)
            inter, _ = overlap(a, b)
            expected = a.sum() * b.sum() / keep.sum()
            rho = np.corrcoef(rankdata(x), rankdata(y))[0, 1]
            check([r.common_tested_genes, r.top200_overlap, r.expected_uniform_overlap, r.enrichment_over_null, r.spearman_rho],
                  [keep.sum(), inter, expected, inter / expected, rho])
        else:
            ids = pathways[g].index.intersection(pathways[n].index)
            a, b = [slots(pathways[k].loc[ids, r.method].to_numpy(), 30) for k in (g, n)]
            check([r.common_eligible_sets, r.top30_overlap, r.top30_jaccard], [len(ids), *overlap(a, b)])
        check([r.top_grin, r.top_soynam], [a.sum(), b.sum()])
print(f"Recomputed {len(genes)} gene and {len(paths)} set overlap rows")

p = np.array([1e-6, .4, .5, .7, .8, .8, 1., .4, .6, .002, .5, .9])
z = np.maximum(norm.isf(p), 0)
case = m.rank_gene_sets_all_methods(
    z, p, z, z, z, sparse.eye(12, format="csr"),
    {"hit": [0, 2, 3, 4, 11], "miss": [1, 3, 4, 7, 9], "short": [0, 1, 2, 9, 10]},
    tested_hcaf=np.arange(12) < 9,
)
assert all(set(v) == {"hit", "miss"} for v in case.values())
check(case["ORA_strict_1e5"]["hit"], -np.log10(4 / 9))
check(case["ORA_strict_1e5"]["miss"], 0.0)

check(m.top_weights(np.array([0, 3, 2, 2, 2]), 2), [0, 1, 1/3, 1/3, 1/3])
assert np.isnan(m.top_overlap(np.zeros(4), np.ones(4))).all()
print("PASS")
