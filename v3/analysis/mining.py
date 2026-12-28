import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.m2_ranking import m2_ld_tcr as m

from paths import WORK
OUT = WORK / "v3/analysis"
OUT.mkdir(parents=True, exist_ok=True)

def references():
    parts = []
    summary = pd.read_csv(m.RES / "m2_known_genes_summary.csv")
    for pop in ["GRIN", "SoyNAM"]:
        d = pd.read_csv(m.RES / f"m2_known_genes_detail_{pop.lower()}.csv")
        labels = ["population", "trait", "gene", "symbol", "active_pair"]
        x = d.pivot(index=labels, columns="method", values=["gw_rank", "loc_rank"])
        u = x.gw_rank[["LD_TCR", "GWAS_Window20kb", "Standard_RWR", "GWAS_HCAF_z"]].copy()
        u["share_of_ld_tcr_mrr"] = (1 / u.LD_TCR) / (1 / u.LD_TCR).sum()
        u["local_ld_tcr"] = x.loc_rank.LD_TCR
        u["local_window"] = x.loc_rank.GWAS_Window20kb
        u = u.reset_index()
        u["local_mrr_gap_contribution"] = np.where(
            u.active_pair, (1 / u.local_ld_tcr - 1 / u.local_window) / u.active_pair.sum(), 0.0
        )
        ref = summary[summary.population == pop].set_index("method")
        np.testing.assert_allclose(
            u.local_mrr_gap_contribution.sum(),
            ref.loc["LD_TCR", "loc_mrr"] - ref.loc["GWAS_Window20kb", "loc_mrr"],
        )
        np.testing.assert_allclose((1 / u.LD_TCR).mean(), ref.loc["LD_TCR", "gw_mrr"])
        parts.append(u.sort_values("LD_TCR"))
    pd.concat(parts, ignore_index=True).to_csv(OUT / "gene_contributions.csv", index=False)

def functional_sets():
    gt = m.gene_table()
    sets, _ = m.unique_gene_sets(m.load_gene_sets(gt))
    outputs = []
    for pop in ["GRIN", "SoyNAM"]:
        a = pd.read_csv(m.RES / f"m2_set_scores_{pop}.csv.gz")
        check = pd.read_csv(m.RES / f"m2_pathway_ranking_{pop}_per_trait.csv")
        for tr, d in a.groupby("trait"):
            if d.reference_positive.sum() < 2:
                continue
            d = d.copy()
            ids = [f"ORA_{x}" for x in ("loose_1e2", "mod_1e3", "strict_1e5")]
            for name in ["LD_TCR_Set"] + ids:
                d[name + "_rank"] = rankdata(-d[name])
                recall = (d.loc[d.reference_positive, name + "_rank"] <= 20).mean()
                np.testing.assert_allclose(
                    recall, check[(check.trait == tr) & (check.method == name)].recall20.item()
                )
            with np.load(m.ART / "m2" / f"scores_{pop.lower()}_{tr}.npz") as s:
                measured = s["tested_hcaf"]
                trank = rankdata(-s["ld_tcr"][measured])
            with np.load(m.ART / "gwas" / pop.lower() / f"gwas_{tr}.npz") as g:
                marker_p = g["p_hcaf"]
            rank = np.full(len(gt), np.nan)
            rank[measured] = trank

            vals = np.maximum(-np.log10((trank - 0.5) / len(trank)) - 1.30, 0)
            tail = np.zeros(len(gt))
            tail[measured] = vals
            for r in d.itertuples():
                idx = sets[r.set_id]
                idx = idx[measured[idx]]
                assert len(idx) == r.n_tested
                use = tail[idx]
                k = len(idx)
                tail_z = ((use - vals.mean()) / vals.std()).sum() / np.sqrt(
                    k * (len(vals) - k) / (len(vals) - 1)
                )
                outputs.append(
                    dict(
                        population=pop,
                        trait=tr,
                        set_id=r.set_id,
                        measured_size=k,
                        reference=r.reference_positive,
                        ref_measured=r.tested_reference_member,
                        ld_rank=r.LD_TCR_Set_rank,
                        ora_1e2_rank=r.ORA_loose_1e2_rank,
                        ora_1e3_rank=r.ORA_mod_1e3_rank,
                        best_gene_rank=rank[idx].min(),
                        top_tail_members=int((use > 0).sum()),
                        top1_tail_fraction=use.max() / use.sum() if use.sum() > 0 else np.nan,
                        tail_component=tail_z,
                        trans_and_cohesion=r.LD_TCR_Set - tail_z,
                        genes_p_lt_1e3=(marker_p[idx] < 0.001).sum(),
                        genes_p_lt_1e2=(marker_p[idx] < 0.01).sum(),
                    )
                )
    output = pd.DataFrame(outputs)
    assert (output.trans_and_cohesion >= -1.0e-7).all()
    subset = output[
        output.reference | (output.ld_rank <= 20) | (output.ora_1e3_rank <= 20) | (output.ora_1e2_rank <= 20)
    ]
    subset.sort_values(["population", "trait", "ld_rank"]).to_csv(OUT / "set_diagnostics.csv", index=False)
    groups = []
    for pop, d in output.groupby("population"):
        for label, x in [
            ("all", d),
            ("reference", d[d.reference]),
            ("ld_top20", d[d.ld_rank <= 20]),
            ("ora1e3_top20", d[d.ora_1e3_rank <= 20]),
            ("ora1e2_top20", d[d.ora_1e2_rank <= 20]),
        ]:
            groups.append(
                dict(
                    population=pop,
                    group=label,
                    n=len(x),
                    n_reference=x.reference.sum(),
                    median_size=x.measured_size.median(),
                    median_tail_share_of_strongest=x.top1_tail_fraction.median(),
                    with_one_tail_gene=(x.top_tail_members == 1).sum(),
                    n_lt_20=(x.measured_size < 20).sum(),
                    arithmetic_mean_tail=x.tail_component.mean(),
                    mean_trans_and_cohesion=x.trans_and_cohesion.mean(),
                )
            )
    pd.DataFrame(groups).to_csv(OUT / "set_groups.csv", index=False)

def concentration():
    gt = m.gene_table()
    pos = ((gt.start + gt.end) // 2).to_numpy()
    chrom = gt.chrom.to_numpy()
    results = []
    overlap = pd.read_csv(m.RES / "m2_cross_pop_gene_per_trait.csv")
    for tr in m.SHARED_TRAITS:
        with (
            np.load(m.ART / f"m2/scores_grin_{tr}.npz") as g,
            np.load(m.ART / f"m2/scores_soynam_{tr}.npz") as n,
        ):
            common = g["tested_hcaf"] & n["tested_hcaf"]
            for key, method in [("ld_tcr", "LD_TCR"), ("std_rwr", "Standard_RWR"), ("z_hcaf", "GWAS_HCAF_z")]:
                weights = [m.top_weights(s[key][common], 200) for s in [g, n]]
                match = (weights[0] * weights[1]).sum()
                np.testing.assert_allclose(
                    match, overlap[(overlap.trait == tr) & (overlap.method == method)].top200_overlap.item()
                )
                for pop, weight in zip(["GRIN", "SoyNAM"], weights, strict=True):
                    ids = np.flatnonzero(common)[weight > 0]
                    w = weight[weight > 0]
                    best = 0.0
                    for c in np.unique(chrom[ids]):
                        sub = np.flatnonzero(chrom[ids] == c)
                        ix = sub[np.argsort(pos[ids[sub]])]
                        p = pos[ids[ix]]
                        cs = np.r_[0, np.cumsum(w[ix])]
                        score = cs[np.searchsorted(p, p + 1_000_000, side="right")] - cs[:-1]
                        if score.max() > best:
                            best = score.max()
                            loc, start = c, p[score.argmax()]
                    results.append(
                        dict(
                            population=pop,
                            trait=tr,
                            method=method,
                            intersection=match,
                            densest_1Mb_chrom=loc,
                            window_start=start,
                            top200_slots_in_window=best,
                        )
                    )
    pd.DataFrame(results).to_csv(OUT / "top200_concentration.csv", index=False)
    a = pd.read_csv(m.RES / "candidates/priority_genes.csv")
    a.groupby(["population", "trait"]).agg(
        n=("gene", "size"),
        from_neighbor=("signal_source", lambda x: (x == "neighbor").sum()),
        n_support_genes=("support_gene", "nunique"),
        largest_shared_source=("support_gene", lambda x: x.value_counts().max()),
    ).to_csv(OUT / "source_concentration.csv")

def stages():
    gt = m.gene_table()
    ids = gt.set_index("id")
    mid = ((ids.start + ids.end) // 2).to_dict()
    chrom = ids.chrom.to_dict()
    data = []
    check = []
    for pop in ["GRIN", "SoyNAM"]:
        mods = json.loads((m.OUT / f"compact_modules_{pop.lower()}.json").read_text())
        full = json.loads((m.RES / f"m3_{pop.lower()}_equations.json").read_text())
        scores = pd.read_csv(m.RES / f"m2_known_genes_detail_{pop.lower()}.csv")
        for tr, eq in full.items():
            slots = mods[tr]
            leads = [s["gene"] for s in slots if s["role"] == "lead_locus"]
            partners = [s["gene"] for s in slots if s["role"] == "network_bridge"]
            pool = [t["gene"] for t in eq["dosages"]]
            used = {t[k]["gene"] for t in eq["terms"] for k in ("gene_i", "gene_j") if k in t}
            assert used.issubset(pool)
            check.append(
                dict(
                    population=pop,
                    trait=tr,
                    leads=len(leads),
                    partners=len(partners),
                    full_equation_candidates=len(pool),
                    used=len(used),
                )
            )
            for r in scores[(scores.trait == tr) & (scores.method == "LD_TCR")].itertuples():
                item = dict(
                    population=pop,
                    trait=tr,
                    gene=r.gene,
                    symbol=r.symbol,
                    ld_rank=r.gw_rank,
                    top20=r.gw_rank <= 20,
                    in_leads=r.gene in leads,
                    in_partners=r.gene in partners,
                    in_full_pool=r.gene in pool,
                    in_full_formula=r.gene in used,
                )
                for name, lst in [("lead", leads), ("pool", pool), ("equation", used)]:
                    distances = [(abs(mid[i] - mid[r.gene]), i) for i in lst if chrom[i] == r.chrom]
                    gap, nearest = min(distances, default=(np.nan, ""))
                    item[name + "_distance_bp"] = gap
                    item["nearest_" + name] = nearest
                data.append(item)
    pd.DataFrame(check).to_csv(OUT / "module_counts.csv", index=False)
    pd.DataFrame(data).sort_values(["population", "ld_rank"]).to_csv(OUT / "stage_matches.csv", index=False)

if __name__ == "__main__":
    stages()
    concentration()
    references()
    functional_sets()
    print("Gene and set rankings verified")
