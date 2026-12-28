from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES
from v4.common.graph import gene_table
from v4.m3_symbolic.term_report import key
from v4.m2_ranking.m2_ld_tcr import TRAIT_CTX, unique_gene_sets, load_gene_sets

def stable():
    data = pd.read_csv(RES / "comparison/term_coding.csv").fillna({"weather": ""})
    v = data[data.version == "v4"].set_index(["population", "trait", "kind", "genes", "weather", "protocol"])
    rows = []
    for pop in ("grin", "soynam"):
        eqs = json.loads((RES / f"m3_{pop}_equations.json").read_text())
        for trait, eq in eqs.items():
            gene_indices = {d["gene"]: d["gene_idx"] for d in eq["dosages"]}
            with np.load(ART / f"m2/scores_{pop}_{trait}.npz") as a:
                rank = rankdata(-a["ld_tcr"])
            for term in eq["terms"]:
                kind, genes, env = key(term)
                info = dict(
                    population=pop,
                    trait=trait,
                    context=TRAIT_CTX[trait],
                    kind=kind,
                    genes="|".join(genes),
                    weather=env,
                    coefficient=term["coef"],
                    expression=term["expr"],
                    ld_tcr_ranks="|".join(str(rank[gene_indices[g]]) for g in genes),
                )
                checks = []
                for prot in ["G"] if pop == "grin" else ["S1_RIL", "S2_Family"]:
                    record = v.loc[pop, trait, kind, info["genes"], env, prot]
                    k = int(record.same_term_markers_flips_and_sign)
                    info[prot + "_term"] = int(record.same_term)
                    info[prot + "_coding"] = k
                    checks.append(k)
                info["min_folds"] = min(checks)
                rows.append(info)
    f = pd.DataFrame(rows)
    assert len(f) == len(pd.read_csv(RES / "m3_equation_terms.csv"))
    f = f.sort_values(["population", "trait", "min_folds"], ascending=[True, True, False])
    f.to_csv(RES / "comparison/full_evidence.csv", index=False)
    keep = f[f.min_folds >= 3]
    keep.to_csv(RES / "candidates/reproduced_terms.csv", index=False)
    print("All terms", len(f), "supported in >=3 folds of each five-fold protocol", len(keep))
    print(keep.groupby(["population", "kind"]).size())

def set_candidates():

    gt = gene_table()
    sets, _ = unique_gene_sets(load_gene_sets(gt))
    refs = pd.read_csv(ART / "curated_known_genes.csv")
    rows = []
    for pop in ["GRIN", "SoyNAM"]:
        df = pd.read_csv(RES / f"m2_set_scores_{pop}.csv.gz")
        for trait, d in df.groupby("trait"):
            refs_tr = refs[refs.traits.str.split(";").apply(lambda x: trait in x)]
            by_idx = dict(zip(refs_tr.gene_idx, refs_tr.symbol))
            with np.load(ART / f"m2/scores_{pop.lower()}_{trait}.npz") as g:
                measured = g["tested_hcaf"]
                s = g["ld_tcr"]
                groups = g["ld_group"]
            d = d.copy()
            d["rank"] = d.LD_TCR_Set.rank(ascending=False)
            for r in d.nsmallest(20, "rank", keep="all").itertuples():
                ids = sets[r.set_id]
                idx = ids[measured[ids]]
                best = idx[np.argsort(-s[idx], kind="stable")[:3]]
                symbols = [by_idx[i] for i in ids if i in by_idx]
                assert bool(symbols) == r.reference_positive and len(idx) == r.n_tested
                rows.append(
                    dict(
                        population=pop,
                        trait=trait,
                        rank=r.rank,
                        set_id=r.set_id,
                        score=r.LD_TCR_Set,
                        measured_size=len(idx),
                        ld_groups=len(set(groups[idx])),
                        top_measured_genes="|".join(gt.id.to_numpy()[best]),
                        reference_members="|".join(symbols),
                        assayed_reference=r.tested_reference_member,
                        in_benchmark=d.reference_positive.sum() >= 2,
                    )
                )
    ans = pd.DataFrame(rows)
    ans.to_csv(RES / "candidates/priority_sets.csv", index=False)
    found = ans[ans.in_benchmark & (ans.reference_members != "")]
    print("Sets exported", len(ans), "tested hits", len(found))
    print(found.groupby(["population", "trait"]).reference_members.agg(list))

if __name__ == "__main__":
    stable()
    set_candidates()
