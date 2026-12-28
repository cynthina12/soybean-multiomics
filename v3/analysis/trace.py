import gc
import json
from pathlib import Path
import sys
import tempfile
import pandas as pd
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.common.config import ART, RES
from v3.m3_symbolic import fold_data, m3_sym_gxe as m
from v3.common.graph import gene_table

from paths import WORK
OUT = WORK / "v3/analysis"
OUT.mkdir(parents=True, exist_ok=True)

def trace(pop, trait, gt, priors, graphs, targets):
    nam = pop == "soynam"
    ctx = m.TRAIT_CTX[trait]
    raw, ix, ids, y, env, fam, _, _ = m.cohort(pop, trait)
    u, first, inv = np.unique(ix, return_index=True, return_inverse=True)
    means, keep = fold_data.train_stats(raw, u, 0.85 if nam else 0.90)
    if nam:
        cov = pd.get_dummies(fam[first], dtype=float).to_numpy()
        yc = y - pd.Series(y).groupby(env).transform("mean").to_numpy()
        yu = np.bincount(inv, weights=yc) / np.bincount(inv)
    else:
        K = fold_data.vanraden(raw, means, keep, ids)
        cov = fold_data.train_pcs(K, u)
        del K
        yu = y
    z = fold_data.adjusted_scores(raw, u, yu, cov, means, keep)
    w = sparse.load_npz(
        ART / "m1/anchor" / ("soynam29k_anchor_all.npz" if nam else "grin50k_anchor_all.npz")
    ).tocsc()
    w.data[~(keep & (abs(z) > 0))[w.indices]] = 0
    w.eliminate_zeros()
    sel, score = m.fold_safe_ld_tcr_select(z, w, graphs[ctx], priors[ctx], gt)
    eq = json.loads((RES / f"m3_{pop}_equations.json").read_text())[trait]
    assert [int(t["gene_idx"]) for t in eq["dosages"]] == sel, (pop, trait)
    ixes = gt.set_index("id").idx
    mid = ((gt.start + gt.end) // 2).values
    chrom = gt.chrom.values
    genes = gt.id.values
    results = []
    for row in targets.itertuples():
        i = ixes[row.gene]
        a, b = w.indptr[i : i + 2]
        weight = w.data[a:b]
        stat = np.abs(z[w.indices[a:b]])
        local = (
            0.55 * np.sqrt(np.dot(weight, stat**2) / max(weight.sum(), 1.0e-9))
            + 0.45 * (stat * np.sqrt(weight)).max()
            if b > a
            else 0.0
        )
        rank = np.count_nonzero(score > score[i]) + np.count_nonzero(score[:i] == score[i]) + 1
        earlier = [g for g in sel if score[g] > score[i] or (score[g] == score[i] and g < i)]
        blockers = [g for g in earlier if chrom[g] == chrom[i] and abs(mid[g] - mid[i]) < 1_500_000]
        if i in sel:
            status = "selected"
        elif len(earlier) == len(sel):
            status = "below_last_selected_score"
        elif local < 1.2:
            status = "below_eligibility"
        else:
            assert blockers
            status = "distance_pruning"
        results.append(
            dict(
                population=row.population,
                trait=trait,
                gene=row.gene,
                symbol=row.symbol,
                m2_rank=row.ld_rank,
                n_markers=b - a,
                eligibility_stat=local,
                m3_raw_rank=rank,
                m3_score=score[i],
                last_selected_rank=np.count_nonzero(score > score[sel[-1]]) + 1,
                decision=status,
                blocking_gene=genes[blockers[0]] if blockers else "",
                gap_bp=abs(mid[blockers[0]] - mid[i]) if blockers else None,
            )
        )
    print(pop, trait, [(r["symbol"], r["m3_raw_rank"], r["decision"]) for r in results], flush=True)
    return results

def run():
    gt = gene_table()
    priors, graphs, hops = m.load_priors_and_graphs(gt)
    del hops
    refs = pd.read_csv(OUT / "stage_matches.csv")
    out = []
    with tempfile.TemporaryDirectory(prefix="v3_trace_") as temp:
        fold_data.CACHE = Path(temp)
        for pop in ["soynam", "grin"]:
            if pop == "grin":
                fold_data.prepare_grin_cache()
            subset = refs[(refs.population.str.lower() == pop) & refs.top20]
            for trait, targets in subset.groupby("trait"):
                out.extend(trace(pop, trait, gt, priors, graphs, targets))
                gc.collect()
            pd.DataFrame(out).to_csv(OUT / "pool_trace.csv", index=False)
    assert len(out) == 9
    print("All 25-member candidate lists for relevant traits match the saved equations")

if __name__ == "__main__":
    run()
