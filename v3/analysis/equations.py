from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.common.config import ART, RES
from v3.common.graph import gene_table

from paths import WORK
OUT = WORK / "v3/analysis"
OUT.mkdir(parents=True, exist_ok=True)

def precision():
    data = []
    for pop in ("grin", "soynam"):
        official = pd.read_csv(RES / f"m3_{pop}_benchmark.csv")
        by_fold = pd.read_csv(RES / f"m3_{pop}_fold_metrics.csv")
        for prot, part in official.groupby("protocol"):
            r = part.pivot(index="trait", columns="model", values="fold_mean_r_within_env")
            folds = by_fold[by_fold.protocol == prot].pivot(
                index=["trait", "fold"], columns="model", values="r_within_env"
            )
            means = folds.groupby(level=0).mean()
            np.testing.assert_allclose(r, means)
            for ours in ["SymGxE", "Poly+SymGxE"]:
                for method in sorted(set(r.columns) - {ours}):
                    d = r[ours] - r[method]
                    f = folds[ours] - folds[method]
                    data.append(
                        dict(
                            population=pop,
                            protocol=prot,
                            model=ours,
                            other=method,
                            mean_delta=d.mean(),
                            median_delta=d.median(),
                            traits_won=(d > 0).sum(),
                            total_traits=len(d),
                            fold_cells_won=(f > 0).sum(),
                            fold_cells=len(f),
                            best_trait=d.idxmax(),
                            best_delta=d.max(),
                            weakest_trait=d.idxmin(),
                            weakest_delta=d.min(),
                        )
                    )
    pd.DataFrame(data).to_csv(OUT / "paired_ranking.csv", index=False)

def environment():
    overall = []
    details = []
    df = pd.read_csv(RES / "m3_soynam_benchmark.csv")
    for tr, part in df.groupby("trait"):
        with np.load(ART / "m3/soynam" / f"{tr}.npz") as ref:
            y = ref["y"]
            env = ref["env"]
            for prot, panel in part.groupby("protocol"):
                test = ref["fold_" + prot] >= 0
                _, gid, count = np.unique(env[test], return_counts=True, return_inverse=True)
                t = y[test]
                sst = np.sum((t - t.mean()) ** 2)
                for row in panel.itertuples():
                    pred = ref[f"pred_{prot}__{row.model}"][test]
                    err = pred - t
                    group_mean = np.bincount(gid, weights=err) / count
                    ss = err @ err
                    within = np.sum((err - group_mean[gid]) ** 2)
                    between = (count * group_mean**2).sum()
                    np.testing.assert_allclose(ss, within + between)
                    np.testing.assert_allclose(1 - ss / sst, row.r2)
                    overall.append(
                        dict(
                            trait=tr,
                            protocol=prot,
                            model=row.model,
                            r=row.fold_mean_r_within_env,
                            r2=row.r2,
                            n_obs=len(t),
                            envs=len(count),
                            env_mean_mse_fraction=between / ss,
                            env_mean_sse_over_sst=between / sst,
                            within_env_sse_over_sst=within / sst,
                        )
                    )
                    if prot == "S3_UnseenYear":
                        for e in np.unique(env[test]):
                            ix = env[test] == e
                            details.append(
                                dict(
                                    trait=tr,
                                    model=row.model,
                                    environment=e,
                                    n=ix.sum(),
                                    observed=t[ix].mean(),
                                    predicted=pred[ix].mean(),
                                    bias=err[ix].mean(),
                                    env_mean_sse_fraction=ix.sum() * err[ix].mean() ** 2 / ss,
                                    env_sse_fraction=np.sum(err[ix] ** 2) / ss,
                                )
                            )
    pd.DataFrame(overall).to_csv(OUT / "error_decomposition.csv", index=False)
    pd.DataFrame(details).to_csv(OUT / "year_errors.csv", index=False)

def signature(t):
    ids = [t["gene_i"]["gene"]]
    if t["kind"] == "gxg":
        ids.append(t["gene_j"]["gene"])
    return (t["kind"], tuple(sorted(ids)), t.get("env", ""))

def overlap(a, b, coords, radius):
    same = np.array(
        [[coords[i][0] == coords[j][0] and abs(coords[i][1] - coords[j][1]) <= radius for j in b] for i in a]
    )
    ri, ci = linear_sum_assignment(-same.astype(int))
    n = same[ri, ci].sum()
    return n / (len(a) + len(b) - n)

def terms():
    table = gene_table()
    coords = {g.id: (g.chrom, (g.start + g.end) // 2) for g in table.itertuples()}
    rows = []
    continuity = []
    for pop in ["grin", "soynam"]:
        baseline = pd.read_csv(RES / f"m3_{pop}_stability.csv")
        e = json.loads((RES / f"m3_{pop}_equations.json").read_text())
        for tr, eq in e.items():
            for prot in ["G"] if pop == "grin" else ["S1_RIL", "S2_Family"]:
                folds = [
                    json.loads((ART / "m3" / pop / f"{tr}_folds/{prot}_{k}.json").read_text())
                    for k in range(5)
                ]
                truth = {signature(t) for t in eq["terms"]}
                events = [{signature(t) for t in f["terms"]} for f in folds]
                used = [sorted({i for _, gs, _ in group for i in gs}) for group in events]
                pool = [[t["gene"] for t in fold["dosages"]] for fold in folds]
                for kind, gs, env in sorted(truth):
                    selected = sum((kind, gs, env) in event for event in events)
                    possible = sum(set(gs).issubset(p) for p in pool)
                    assert selected <= possible
                    rows.append(
                        dict(
                            population=pop,
                            trait=tr,
                            protocol=prot,
                            kind=kind,
                            genes="|".join(gs),
                            weather=env,
                            in_pool=possible,
                            in_model=selected,
                            absent_from_pool=5 - possible,
                            not_selected_given_pool=possible - selected,
                        )
                    )
                for name, lst in [("pool", pool), ("used", used)]:
                    pairs = list(combinations(lst, 2))
                    j = np.mean([len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in pairs])
                    if name == "used":
                        check = baseline[
                            (baseline.trait == tr) & (baseline.protocol == prot)
                        ].sym_gene_jaccard.item()
                        np.testing.assert_allclose(check, j)
                    j_loc = np.mean([overlap(x, y, coords, 500000) for x, y in pairs])
                    continuity.append(
                        dict(
                            population=pop,
                            trait=tr,
                            protocol=prot,
                            phase=name,
                            exact_gene_jaccard=j,
                            one_to_one_500kb=j_loc,
                        )
                    )
    pd.DataFrame(continuity).to_csv(OUT / "selection_overlap.csv", index=False)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "selection_breakdown.csv", index=False)
    agg = d.groupby(["population", "protocol", "kind"]).agg(
        n=("in_model", "size"),
        in_all_folds=("in_model", lambda v: (v == 5).sum()),
        in_at_least_three=("in_model", lambda v: (v >= 3).sum()),
        never_in_folds=("in_model", lambda v: (v == 0).sum()),
        total_selected=("in_model", "sum"),
        total_candidate=("in_pool", "sum"),
        absent_from_pool=("absent_from_pool", "sum"),
        not_selected_given_pool=("not_selected_given_pool", "sum"),
    )
    agg.to_csv(OUT / "selection_summary.csv")

def hybrid():
    rows = []
    for pop in ["grin", "soynam"]:
        df = pd.read_csv(RES / f"m3_{pop}_benchmark.csv")
        for (tr, proto), by_trait in df.groupby(["trait", "protocol"]):
            with np.load(ART / f"m3/{pop}/{tr}.npz") as a:
                y, e, f = a["y"], a["env"], a["fold_" + proto]
                g, h = [a[f"pred_{proto}__{key}"] for key in ["GBLUP", "Poly+SymGxE"]]
                folds = []
                for i in np.unique(f[f >= 0]):
                    parts = []
                    for site in np.unique(e[f == i]):
                        j = (f == i) & (e == site)
                        if j.sum() < 15 or np.std(y[j]) < 1.0e-9:
                            continue
                        r = np.corrcoef([y[j], g[j], h[j]])
                        parts.append([r[1, 2], r[0, 2] - r[0, 1] * r[1, 2], r[0, 1] * (1 - r[1, 2])])
                    folds.append(np.mean(parts, axis=0))
                c, orth, discount = np.mean(folds, axis=0)
                scores = by_trait.set_index("model").fold_mean_r_within_env
                np.testing.assert_allclose(
                    orth - discount, scores["Poly+SymGxE"] - scores["GBLUP"], atol=1.0e-10
                )
                rows.append(
                    dict(
                        population=pop,
                        trait=tr,
                        protocol=proto,
                        corr_G_H=c,
                        orthogonal_contribution=orth,
                        reduced_G_projection=discount,
                        net_delta=orth - discount,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "hybrid_changes.csv", index=False)

if __name__ == "__main__":
    hybrid()
    precision()
    environment()
    terms()
    print("Fold ranks, SSE totals and gene stability verified")
