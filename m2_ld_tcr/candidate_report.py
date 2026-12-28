# 跨染色体多组学网络驱动的基因挖掘方法（LD-TCR / LD-TCR-Set）
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2_ld_tcr import m2_ld_tcr as m

BUDGETS = (1, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
OUT = m.RES / "candidates"

def components(g, pos, chrom, ids, z, prior, trans, local, score):
    d = np.abs(pos - pos[g])
    region = np.flatnonzero((chrom == chrom[g]) & (d <= 500000))
    peaks = region[z[region] >= 3.0]
    s = float(z[g])
    src = int(g) if s > 0 else None
    if len(peaks):
        q = z[peaks] * np.exp(-d[peaks] / 220000.0) * 0.85
        if q.max() > s:
            src, s = int(peaks[q.argmax()]), float(q.max())
    h = trans[g]
    b = prior[g]
    support = 0.55 * trans[region] + 0.45 * prior[region]
    advantage = np.clip((0.55 * h + 0.45 * b + 0.12) / (support.mean() + 0.12), 0.35, 2.8)
    np.testing.assert_allclose(advantage, local[g], rtol=1.0e-9)
    total = s * (0.25 + 0.75 * advantage) * (1 + 0.65 * h + 0.55 * b) + 0.85 * h * b * min(s + 0.5, 3)
    np.testing.assert_allclose(total, score[g], rtol=1.0e-9)
    return dict(
        signal_source="network_only" if src is None else "direct" if src == g else "neighbor",
        support_gene=ids[src] if src is not None else "",
        support_distance_bp=int(d[src]) if src is not None else None,
        support_z=z[src] if src is not None else None,
        effective_z=s,
        trans_support=h,
        functional_prior=b,
        local_advantage=advantage,
        local_genes=len(region),
        local_peak_z=z[region].max(),
    )

def run():
    gt = m.gene_table()
    pos = ((gt.start + gt.end) // 2).to_numpy()
    chrom, ids = gt.chrom.to_numpy(), gt.id.to_numpy()
    prior = m.load_multimodal_priors(gt)
    refs = pd.read_csv(m.ART / "curated_known_genes.csv")
    ref_by_trait = refs.assign(trait=refs.traits.str.split(";")).explode("trait")
    ref_symbols = refs.set_index("gene_idx").symbol.to_dict()
    results, evidence = [], []
    for pop, traits in (("GRIN", m.GRIN_TRAITS), ("SoyNAM", m.NAM_TRAITS)):
        tag = pop.lower()
        for tr in traits:
            ctx = m.TRAIT_CTX[tr]
            with (
                np.load(m.OUT / f"scores_{tag}_{tr}.npz") as panel,
                np.load(m.ART / f"gwas/{tag}/gwas_{tr}.npz") as gw,
            ):
                score = panel["ld_tcr"]
                base = panel["base_score"]
                group, penalty = panel["ld_group"], panel["ld_penalty"]
                np.testing.assert_allclose(panel["pre_ld"] / penalty, score, rtol=1.0e-10)
                z = panel["z_hcaf"]
                trans, local = panel["t_trans"], panel["local_rel"]
                tested, p = gw["tested_hcaf"], gw["p_hcaf"]
                scores = dict(
                    LD_TCR=score,
                    GWAS_HCAF_z=z,
                    Standard_RWR=panel["std_rwr"],
                    GWAS_Window20kb=gw["z_win"],
                    GWAS_Nearest=gw["maxz_near"],
                    WeightedMeanAbsZ=gw["meanz_hcaf"],
                )

            lead = np.flatnonzero(rankdata(-score, method="min") <= 20)
            matched = ref_by_trait.loc[ref_by_trait.trait == tr, "gene_idx"].to_numpy(int)
            ranks = {}
            for name, arr in scores.items():
                a = rankdata(-arr, method="min")
                b = rankdata(-arr, method="max")
                ranks[name] = 0.5 * (a + b)
                for k in BUDGETS:
                    weight = np.clip((k + 1 - a[matched]) / (b[matched] - a[matched] + 1), 0.0, 1.0)
                    assert (arr > 0).sum() >= k
                    results.append(
                        dict(
                            population=pop,
                            trait=tr,
                            method=name,
                            per_trait_k=k,
                            hits=weight.sum(),
                            reference_pairs=len(matched),
                        )
                    )
            for g in np.union1d(lead, matched):
                e = components(g, pos, chrom, ids, z, prior[ctx], trans, local, base)
                evidence.append(
                    dict(
                        population=pop,
                        trait=tr,
                        context=ctx,
                        rank=ranks["LD_TCR"][g],
                        gene=ids[g],
                        chrom=chrom[g],
                        start=gt.start.iat[g],
                        end=gt.end.iat[g],
                        symbol=ref_symbols.get(g, ""),
                        trait_reference=g in matched,
                        top20=g in lead,
                        ld_tcr=score[g],
                        ld_group=group[g],
                        ld_penalty=penalty[g],
                        base_score=base[g],
                        gene_z=z[g],
                        directly_tested=tested[g],
                        gene_p=p[g] if tested[g] else None,
                        **{f"rank_{name}": rs[g] for name, rs in ranks.items() if name != "LD_TCR"},
                        **e,
                    )
                )
    OUT.mkdir(parents=True, exist_ok=True)
    details = pd.DataFrame(results)
    details.to_csv(OUT / "recovery_by_trait.csv", index=False)
    curve = details.groupby(["population", "method", "per_trait_k"], as_index=False).agg(
        traits=("trait", "size"), hits=("hits", "sum"), reference_pairs=("reference_pairs", "sum")
    )
    curve["recall"] = curve.hits / curve.reference_pairs
    curve.to_csv(OUT / "recovery_by_budget.csv", index=False)
    ev = pd.DataFrame(evidence).sort_values(["population", "trait", "rank", "gene"])
    ev["support_distance_bp"] = ev.support_distance_bp.astype("Int64")
    keep = ev.loc[ev.top20].drop(columns="top20")
    keep.to_csv(OUT / "priority_genes.csv", index=False)
    ev.loc[ev.trait_reference].to_csv(OUT / "reference_evidence.csv", index=False)
    keys = ["trait", "gene", "symbol", "trait_reference", "chrom", "start", "end"]
    cols = keys + ["rank", "rank_GWAS_HCAF_z", "signal_source", "support_gene", "directly_tested"]
    shared = keep.loc[keep.population == "GRIN", cols].merge(
        keep.loc[keep.population == "SoyNAM", cols], on=keys, suffixes=("_GRIN", "_SoyNAM"), validate="1:1"
    )
    shared.to_csv(OUT / "shared_priority_genes.csv", index=False)
    print(curve.pivot(index=["population", "method"], columns="per_trait_k", values="hits").to_string())
    print(f"{len(keep)} candidates, {len(shared)} shared, {ev.trait_reference.sum()} reference pairs")

if __name__ == "__main__":
    run()
