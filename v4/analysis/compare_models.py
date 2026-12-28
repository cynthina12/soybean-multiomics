import json
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import EXP, RES
from v4.m3_symbolic.term_report import key

DEST = RES / "comparison"
DEST.mkdir(parents=True, exist_ok=True)
panels = {"grin": {"G": 5}, "soynam": {"S1_RIL": 5, "S2_Family": 5, "S3_UnseenYear": 1}}

def validation():
    rows = []
    for ver in ["v3", "v4"]:
        for pop in panels:
            df = pd.read_csv(EXP / f"{ver}/results/m3_{pop}_benchmark.csv")
            df["version"] = ver
            df["population"] = pop
            rows.append(df)
    df = pd.concat(rows)
    keys = ["version", "population", "protocol", "model"]
    df.to_csv(DEST / "validation_per_trait.csv", index=False)
    df.groupby(keys).agg(
        n_traits=("trait", "size"),
        within_r=("fold_mean_r_within_env", "mean"),
        mean_r2=("r2", "mean"),
        n_terms=("mean_n_terms", "mean"),
    ).to_csv(DEST / "validation.csv")
    scores = df.pivot(
        index=["population", "protocol", "trait"],
        columns=["version", "model"],
        values="fold_mean_r_within_env",
    )
    result = []
    for (pop, prot), g in scores.groupby(level=[0, 1]):
        for model in ["SymGxE", "Poly+SymGxE"]:
            chosen = g["v4", model]
            for (version, m), s in g.items():
                if s.isna().all() or (version == "v4" and m == model):
                    continue
                delta = chosen - s
                result.append(
                    dict(
                        population=pop,
                        protocol=prot,
                        model=model,
                        against_version=version,
                        against=m,
                        wins=int((delta > 0).sum()),
                        n=len(delta),
                        delta_r=delta.mean(),
                        median_delta=delta.median(),
                        best_trait=delta.idxmax()[2],
                        max_delta=delta.max(),
                        worst_trait=delta.idxmin()[2],
                        min_delta=delta.min(),
                    )
                )
    pd.DataFrame(result).to_csv(DEST / "validation_deltas.csv", index=False)
    error = []
    for ver in ["v3", "v4"]:
        tmp = pd.read_csv(EXP / f"{ver}/analysis/error_decomposition.csv")
        tmp["version"] = ver
        error.append(tmp)
    pd.concat(error).groupby(["version", "protocol", "model"]).mean(numeric_only=True).to_csv(
        DEST / "error.csv"
    )

def recurrence():
    out = []
    overlap = []
    for ver in ["v3", "v4"]:
        src = EXP / ver
        for pop, prots in panels.items():
            eqs = json.loads((src / f"results/m3_{pop}_equations.json").read_text())
            for t, full in eqs.items():
                for prot, n in prots.items():
                    if n == 1:
                        continue
                    folds = [
                        json.loads((src / f"artifacts/m3/{pop}/{t}_folds/{prot}_{i}.json").read_text())
                        for i in range(n)
                    ]
                    for kind in ["main", "gxg", "gxe"]:
                        sets = [{key(item) for item in eq["terms"] if item["kind"] == kind} for eq in folds]
                        counts = [len(a) for a in sets]
                        union = set.union(*sets)
                        n_shared = sum(sum(k in s for s in sets) >= 3 for k in union)

                        pair_inter = sum(len(a & b) for a, b in combinations(sets, 2))
                        pair_union = sum(len(a | b) for a, b in combinations(sets, 2))
                        out.append(
                            dict(
                                version=ver,
                                population=pop,
                                trait=t,
                                protocol=prot,
                                kind=kind,
                                mean_n=np.mean(counts),
                                union=len(union),
                                shared3=n_shared,
                                pair_inter=pair_inter,
                                pair_union=pair_union,
                            )
                        )
            ol = pd.read_csv(src / "analysis/selection_overlap.csv")
            ol = ol[ol.population == pop].copy()
            ol["version"] = ver
            overlap.append(ol)
    f = pd.DataFrame(out)
    f.to_csv(DEST / "term_pairs_per_trait.csv", index=False)
    g = f.groupby(["version", "population", "protocol", "kind"]).sum(numeric_only=True)
    g["pooled_jaccard"] = g.pair_inter / g.pair_union
    g.to_csv(DEST / "term_pairs.csv")
    pd.concat(overlap).groupby(["version", "population", "protocol", "phase"]).mean(numeric_only=True).to_csv(
        DEST / "overlap.csv"
    )
    parts = []
    for ver in ["v3", "v4"]:
        cur = pd.read_csv(EXP / f"{ver}/analysis/selection_summary.csv")
        cur["version"] = ver
        parts.append(cur)
    pd.concat(parts).to_csv(DEST / "recurrence.csv", index=False)

def link():
    keys = ["population", "trait", "gene", "symbol"]
    old = pd.read_csv(EXP / "v3/analysis/stage_matches.csv").set_index(keys)
    new = pd.read_csv(EXP / "v4/analysis/stage_matches.csv").set_index(keys)
    joined = old.add_suffix("_v3").join(new.add_suffix("_v4"), validate="1:1")
    assert len(joined) == 140
    joined.to_csv(DEST / "gene_flow.csv")
    panel = joined.loc[joined.top20_v3 | joined.top20_v4].reset_index()
    rows = []
    for ref in panel.itertuples():
        pop = ref.population.lower()
        for ver in ["v3", "v4"]:
            for prot, n in {**panels[pop], "full": 1}.items():
                out = []
                for i in range(n):
                    root = EXP / ver / f"artifacts/m3/{pop}"
                    if prot == "full":
                        eq = json.loads((root / f"{ref.trait}.json").read_text())["eq"]
                    else:
                        eq = json.loads((root / f"{ref.trait}_folds/{prot}_{i}.json").read_text())
                    used = {t[c]["gene"] for t in eq["terms"] for c in ("gene_i", "gene_j") if c in t}
                    rank = next((k for k, a in enumerate(eq["dosages"]) if a["gene"] == ref.gene), None)
                    out.append([int(rank is not None), int(ref.gene in used)])
                rows.append(
                    dict(
                        population=pop,
                        trait=ref.trait,
                        symbol=ref.symbol,
                        version=ver,
                        protocol=prot,
                        n=n,
                        in_pool=sum(x[0] for x in out),
                        in_equation=sum(x[1] for x in out),
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(DEST / "top20_flow.csv", index=False)
    print(d.groupby(["version", "protocol"])[["n", "in_pool", "in_equation"]].sum().to_string())

if __name__ == "__main__":
    validation()
    recurrence()
    link()
