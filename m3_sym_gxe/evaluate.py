# 基于符号回归的多基因组合分析方法（SymG×E）
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common.config import ART, RES, EXP
from m3_sym_gxe.baselines import eval_env_predictions
from m3_sym_gxe.calibration import env_centre
from m3_sym_gxe.stability import read, kind, high, ld, OUT

A = ART / "m3_sym"
P = A / "predictions"
V = A / "inputs"
NAMES = {"SymGxE": "explicit", "Poly+SymGxE": "combined"}

def added_value(doc, p, y, env):
    a = env_centre(y, env)
    z = env_centre(p["explicit"], env)
    removed = env_centre(p["dropped"], env)
    sst = a @ a
    assert sst > 0 and removed.shape == (len(a), len(doc["terms"]))
    sse = (a - z) @ (a - z)
    delta = ((a[:, None] - removed) ** 2).sum(0) - sse
    return [
        dict(
            model=doc["key"],
            population=doc["pop"],
            trait=doc["trait"],
            protocol=doc["protocol"],
            fold=doc["fold"],
            n=len(y),
            term_index=j,
            kind=kind(t),
            formula=t["formula"],
            coefficient=t["coef"],
            variables="|".join(t["variables"]),
            arity=t["arity"],
            is_triple=high(t),
            separate_ld=ld(doc, t),
            sst=sst,
            sse_all=sse,
            sse_removed=sse + delta[j],
            delta_r2_within=delta[j] / sst,
        )
        for j, t in enumerate(doc["terms"])
    ]

def compare_models(final):
    score = "fold_mean_r_within_env"
    keys = ["population", "protocol", "trait", "model"]
    controls = [pd.read_csv(RES / f"m3_{pop}_benchmark.csv") for pop in ("grin", "soynam")]
    frame = pd.concat([*controls, final], ignore_index=True)[keys + [score]].copy()
    frame["population"] = frame.population.str.lower()
    frame["model"] = frame.model.replace({
        "Unconstrained_Lasso_GxG": "InteractionLasso",
        "Unconstrained_Lasso_GxE": "InteractionLasso",
    })
    frame["mean_r"] = frame.groupby(["protocol", "model"])[score].transform("mean")
    wide = frame.pivot(index=["protocol", "trait"], columns="model", values=score)
    frame.to_csv(OUT / "model_comparison.csv", index=False)
    differences = pd.DataFrame({
        "SymGxE_minus_" + name: wide.SymGxE - wide[name]
        for name in ("InteractionLasso", "RuleFit_Compact")
    })
    differences.loc[["G", "S3_UnseenYear"]].to_csv(OUT / "model_differences.csv")

def run():
    keys = json.loads((V / "index.json").read_text())
    scores = []
    tests = []
    folds = []
    term_effects = []
    for key in [k for k in keys if "__full__" in k]:
        pop, tr = key.split("__")[:2]
        nam = pop == "soynam"
        with np.load(ART / f"m3/{pop}/{tr}.npz") as src:
            y = src["y"]
            ids = src["id"]
            env = src["env"]
            if not nam:
                idx = pd.read_csv(EXP / f"artifacts/pheno_mean_{tr}.csv.gz", usecols=["gidx"]).gidx.to_numpy(
                    int
                )
                np.testing.assert_array_equal(idx, ids)
            for prot in ["S1_RIL", "S2_Family", "S3_UnseenYear"] if nam else ["G"]:
                group = src["fold_" + prot]
                mask = group >= 0
                prefix = dict(population=pop, trait=tr, protocol=prot)
                results = {m: np.full_like(y, np.nan) for m in NAMES}
                stats = {tag: [] for tag in results}
                for fold in np.unique(group[mask]):
                    k = f"{pop}__{tr}__{prot}__{fold}"
                    doc = read(k)
                    ix = np.flatnonzero(group == fold)
                    te = env[ix] if nam else None
                    with (
                        np.load(P / (k + ".npz")) as p,
                        np.load(V / (k + ".test.npz")) as x,
                        np.load(V / (k + ".npz")) as train,
                    ):
                        np.testing.assert_array_equal(ix, p["idx"])
                        np.testing.assert_array_equal(ix, x["idx"])
                        np.testing.assert_array_equal(x["env"], env[ix])
                        np.testing.assert_array_equal(x["id"], ids[ix] if nam else ix)
                        tridx = np.flatnonzero(group != fold)
                        np.testing.assert_array_equal(train["idx"], tridx)
                        np.testing.assert_array_equal(train["y"], y[tridx])
                        for m, field in NAMES.items():
                            results[m][ix] = p[field]
                        term_effects.extend(added_value(doc, p, y[ix], env[ix]))
                        tests.append(
                            dict(
                                **prefix,
                                fold=fold,
                                n_test=len(ix),
                                n_train=len(tridx),
                                n_terms=len(doc["terms"]),
                                alpha=float(p["alpha"]),
                            )
                        )
                    for tag, pred in results.items():
                        met = eval_env_predictions(y[ix], pred[ix], te)
                        stats[tag].append(met["r_within_env"])
                        folds.append(dict(**prefix, fold=fold, model=tag, **met))
                for tag, pred in results.items():
                    assert np.isfinite(pred[mask]).all()
                    pooled = eval_env_predictions(y[mask], pred[mask], env[mask] if nam else None)
                    scores.append(
                        dict(
                            **prefix,
                            model=tag,
                            **pooled,
                            fold_mean_r_within_env=np.mean(stats[tag]),
                            n_test=int(mask.sum()),
                        )
                    )
    assert len(tests) == 117 and len(scores) == 58
    df = pd.DataFrame(scores)
    df.to_csv(OUT / "benchmark.csv", index=False)
    compare_models(df)
    pd.DataFrame(folds).to_csv(OUT / "fold_scores.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "holdouts.csv", index=False)
    avg = df.groupby(["population", "protocol", "model"], as_index=False).agg(
        n_traits=("trait", "size"), r=("fold_mean_r_within_env", "mean"), r2=("r2", "mean")
    )
    avg.to_csv(OUT / "protocol_summary.csv", index=False)
    print(avg.to_string(index=False))
    effects = pd.DataFrame(term_effects)
    effects.to_csv(OUT / "drop_one.csv", index=False)
    matches = pd.read_csv(OUT / "fold_matches.csv")
    hit = matches[(matches.rep == 0) & matches.signed]
    link = hit.merge(effects, on=["model", "term_index", "protocol", "fold"], validate="1:1")
    assert len(link) == len(hit)
    link.to_csv(OUT / "signed_holdouts.csv", index=False)
    matched = []
    for flag, subset in [("signed", link), ("coded", link[link.coded]), ("eligible", link[link.eligible])]:
        for (name, pr), g in subset.groupby(["term_id", "protocol"]):
            matched.append(
                dict(
                    term_id=name,
                    protocol=pr,
                    criterion=flag,
                    n_selected=len(g),
                    n_positive=sum(g.delta_r2_within > 0),
                    median_delta_r2=g.delta_r2_within.median(),
                    pooled_delta_r2=(g.sse_removed - g.sse_all).sum() / g.sst.sum(),
                )
            )
    pd.DataFrame(matched).to_csv(OUT / "matched_effects.csv", index=False)
    effects["positive"] = effects.delta_r2_within > 0
    eff = effects.groupby(["population", "protocol", "kind"], as_index=False).agg(
        instances=("formula", "size"),
        n_improved=("positive", "sum"),
        median_delta_r2=("delta_r2_within", "median"),
        mean_delta_r2=("delta_r2_within", "mean"),
    )
    eff.to_csv(OUT / "term_effect_summary.csv", index=False)
    print(eff.to_string(index=False))

if __name__ == "__main__":
    run()
