from pathlib import Path
import sys, json
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
sys.path.insert(0, str(CODE_ROOT))
from v4.common.config import ART, RES, EXP
from v4.m3_symbolic.m3_sym_gxe import eval_env_predictions
from v4.m3_symbolic.calibration import env_centre
from v5.analysis.stability import read, kind, high, ld, OUT

A = ROOT / "artifacts"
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
                results = {("v4", m): src[f"pred_{prot}__{m}"] for m in NAMES}
                results.update({("v5", m): np.full_like(y, np.nan) for m in NAMES})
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
                            results[("v5", m)][ix] = p[field]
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
                        folds.append(dict(**prefix, fold=fold, version=tag[0], model=tag[1], **met))
                for tag, pred in results.items():
                    assert np.isfinite(pred[mask]).all()
                    pooled = eval_env_predictions(y[mask], pred[mask], env[mask] if nam else None)
                    scores.append(
                        dict(
                            **prefix,
                            version=tag[0],
                            model=tag[1],
                            **pooled,
                            fold_mean_r_within_env=np.mean(stats[tag]),
                            n_test=int(mask.sum()),
                        )
                    )
    assert len(tests) == 117 and len(scores) == 116
    df = pd.DataFrame(scores)
    reference = pd.concat([pd.read_csv(RES / f"m3_{pop}_benchmark.csv") for pop in ["grin", "soynam"]])
    reference["population"] = reference["population"].str.lower()
    check = df[df.version == "v4"].merge(
        reference, on=["population", "trait", "protocol", "model"], validate="1:1", suffixes=["", "_v4"]
    )
    assert len(check) == 58
    for col in ["r2", "rmse", "r_overall", "r_within_env", "fold_mean_r_within_env"]:
        np.testing.assert_allclose(check[col], check[col + "_v4"], atol=1.0e-9)
    group = ["population", "protocol", "model", "version"]
    avg = df.groupby(group, as_index=False).agg(
        n_traits=("trait", "size"), r=("fold_mean_r_within_env", "mean"), r2=("r2", "mean")
    )
    mac = avg.pivot(
        index=["population", "protocol", "model", "n_traits"], columns="version", values=["r", "r2"]
    )
    mac.columns = ["_".join(c) for c in mac.columns]
    mac = mac.reset_index()
    mac["delta_r"] = mac.r_v5 - mac.r_v4
    mac["delta_r2"] = mac.r2_v5 - mac.r2_v4
    mac.to_csv(OUT / "v4_v5.csv", index=False)
    df.to_csv(OUT / "benchmark.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "fold_scores.csv", index=False)
    pd.DataFrame(tests).to_csv(OUT / "holdouts.csv", index=False)
    print("Matched rows, identities, training labels and v4 metrics verified.", len(tests), "test folds")
    print(mac.to_string(index=False))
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
    assert (ROOT / "logs/sealed.sha256").exists()
    run()
