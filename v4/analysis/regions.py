from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES, EXP
from v4.common.graph import gene_table
from v4.m2_ranking.m2_ld_tcr import GRIN_TRAITS, NAM_TRAITS

DEST = RES / "comparison"
DEST.mkdir(parents=True, exist_ok=True)

def by_group(scores, group, n=20):
    order = np.argsort(-scores, kind="stable")
    first = np.unique(group[order], return_index=True)[1]
    return order[np.sort(first)[:n]]

def physical(scores, mid, chrom):
    ans = []
    for i in np.argsort(-scores, kind="stable"):
        if any(chrom[i] == chrom[j] and abs(mid[i] - mid[j]) <= 500000 for j in ans):
            continue
        ans.append(i)
        if len(ans) == 20:
            break
    return np.array(ans)

def run():
    gt = gene_table()
    chrom = gt.chrom.to_numpy()
    genes = gt.id.to_numpy()
    mid = ((gt.start + gt.end) // 2).to_numpy()
    refs = pd.read_csv(ART / "curated_known_genes.csv")
    rows = []
    detail = []
    alt = []
    for pop, traits in [("GRIN", GRIN_TRAITS), ("SoyNAM", NAM_TRAITS)]:
        tag = pop.lower()
        mods = {
            ver: json.loads((EXP / ver / f"artifacts/m2/compact_modules_{tag}.json").read_text())
            for ver in ["v3", "v4"]
        }
        for trait in traits:
            ref = refs[refs.traits.str.split(";").apply(lambda lst: trait in lst)].gene_idx.to_numpy(int)
            with np.load(ART / f"gwas/{tag}/gwas_{trait}.npz") as g:
                methods = dict(
                    Window=g["z_win"], HCAF_z=g["z_hcaf"], Nearest=g["maxz_near"], MeanAbsZ=g["meanz_hcaf"]
                )
            for ver in ["v3", "v4"]:
                with np.load(EXP / ver / f"artifacts/m2/scores_{tag}_{trait}.npz") as a:
                    methods[ver + "_LD_TCR"] = a["ld_tcr"]
                    methods[ver + "_RWR"] = a["std_rwr"]
                    if ver == "v4":
                        group = a["ld_group"]
                        source = a["source"]
                        tested = a["tested_hcaf"]
                        z = a["z_hcaf"]

            def metrics(name, selection, ix):
                assert len(ix) == 20 and len(set(ix)) == 20
                dist = np.where(
                    chrom[ref, None] == chrom[None, ix], abs(mid[ref, None] - mid[None, ix]), np.inf
                )
                nearest = dist.min(1)
                base = dict(population=pop, trait=trait, method=name, selection=selection)
                rows.append(
                    dict(
                        **base,
                        reference_pairs=len(ref),
                        exact=np.isin(ref, ix).sum(),
                        within_100kb=(nearest <= 100000).sum(),
                        within_500kb=(nearest <= 500000).sum(),
                        ld_groups=len(set(group[ix])),
                        tested=tested[ix].sum(),
                        direct=(source[ix] == ix).sum(),
                    )
                )

            for name, score in methods.items():
                metrics(name, "top20", np.argsort(-score, kind="stable")[:20])
                metrics(name, "common_ld_leads", by_group(score, group))
                metrics(name, "common_distance_leads", physical(score, mid, chrom))
            for ver in ["v3", "v4"]:
                leads = np.array([r["gene_idx"] for r in mods[ver][trait] if r["role"] == "lead_locus"])
                metrics(ver + "_LD_TCR", "published_leads", leads)
                if ver == "v4":
                    score = methods["v4_LD_TCR"]
                    np.testing.assert_array_equal(leads, by_group(score, group))
                    for k, i in enumerate(leads):
                        team = np.flatnonzero(group == group[i])
                        team = team[np.argsort(-score[team], kind="stable")]
                        for j, h in enumerate(team[:3]):
                            item = dict(
                                population=pop,
                                trait=trait,
                                locus_rank=k + 1,
                                within_rank=j + 1,
                                gene=genes[h],
                                chrom=chrom[h],
                                midpoint=mid[h],
                                score=score[h],
                                direct_z=z[h],
                                directly_assayed=tested[h],
                                support_gene=genes[source[h]],
                                ld_group=group[h],
                                reference_match=h in ref,
                            )
                            alt.append(item)
            for i in ref:
                detail.append(
                    dict(
                        population=pop,
                        trait=trait,
                        gene=genes[i],
                        in_leads=i in leads,
                        ld_represented=group[i] in group[leads],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(DEST / "regional_per_trait.csv", index=False)
    df.groupby(["population", "selection", "method"]).sum(numeric_only=True).to_csv(DEST / "regional.csv")
    pd.DataFrame(detail).to_csv(DEST / "lead_matches.csv", index=False)
    pd.DataFrame(alt).to_csv(RES / "candidates/locus_shortlist.csv", index=False)
    print(
        df[df.selection == "published_leads"]
        .groupby(["population", "method"])
        .sum(numeric_only=True)
        .to_string()
    )

if __name__ == "__main__":
    run()
