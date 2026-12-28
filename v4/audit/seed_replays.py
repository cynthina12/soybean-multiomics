import sys
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES, EXP, SEED
from v4.common.graph import load_graph
from v4.m3_symbolic.m3_sym_gxe import (
    GRIN_TRAITS,
    NAM_TRAITS,
    TRAIT_CTX,
    cohort,
    eval_env_predictions,
    SymGxEModel,
    WEATHER_COLS,
    WEATHER_SHORT,
)
from v4.m3_symbolic.term_report import key

DEST = RES / "comparison"

def trial(args):
    pop, trait = args
    nam = pop == "soynam"
    raw, ix, _, y, env, family, E, splits = cohort(pop, trait)
    ctx = TRAIT_CTX[trait]
    graph = load_graph("hcaf", ctx)
    weight = np.asarray(graph.sum(axis=1)).ravel()
    hop = (sparse.diags(np.divide(1.0, weight, out=np.zeros_like(weight), where=weight > 0)) @ graph).tocsr()
    names = [WEATHER_SHORT[c] for c in WEATHER_COLS] if nam else None
    ref = ART / f"m3/{pop}/{trait}"
    rows = []
    with np.load(ref.with_suffix(".npz")) as bundle:
        for prot, labels in {**splits, "full": np.zeros(len(ix), int)}.items():
            full = prot == "full"
            for k in np.unique(labels[labels >= 0]):
                k = int(k)
                if full:
                    train = test = np.arange(len(ix))
                    eq = json.loads(ref.with_suffix(".json").read_text())["eq"]
                    ref_pred = bundle["full_explicit_fit"]
                else:
                    train = np.flatnonzero(labels != k)
                    test = np.flatnonzero(labels == k)
                    eq = json.loads((ref.parent / f"{trait}_folds/{prot}_{k}.json").read_text())
                    ref_pred = bundle[f"pred_{prot}__SymGxE"][test]
                G = np.zeros((len(raw), len(eq["dosages"])))
                genes = []
                for j, d in enumerate(eq["dosages"]):
                    genes.append(d["gene_idx"])
                    cols = [m["column"] for m in d["markers"]]
                    weights = np.array([m["weight"] for m in d["markers"]])
                    means = np.array([m["impute"] for m in d["markers"]])
                    flip = np.array([m["flip"] for m in d["markers"]])
                    a = raw[:, cols].astype(float)
                    a = np.where(a < 0, means, a)
                    G[:, j] = np.where(flip, 2.0 - a, a) @ weights
                Gt = G[ix[train]]
                Et = E[train] if nam else None
                seen = []
                for repeat, offset in enumerate([0, 101, 202, 303]):
                    seed = SEED + k + offset
                    sym = SymGxEModel(
                        max_main=12,
                        max_gxg=4 if nam else 5,
                        max_gxe=6 if nam else 0,
                        n_boot=24 if full else 16,
                        stab_thresh=0.55,
                        seed=seed,
                    )
                    sym.fit(
                        Gt,
                        Et,
                        y[train],
                        genes,
                        graph,
                        hop,
                        group_ids=ix[train] if nam else None,
                        env_names=names,
                        family_ids=family[train] if nam else None,
                        environment_ids=env[train] if nam else None,
                    )
                    pred = sym.predict(G[ix[test]], E[test] if nam else None)
                    terms = {(a["kind"], a["i"], a["j"], a.get("env_name", "")) for a in sym.terms_}
                    if not repeat:
                        assert terms == {
                            (a["kind"], a["i"], a.get("j", -1), a.get("env", "")) for a in eq["terms"]
                        }
                        np.testing.assert_allclose(pred, ref_pred, rtol=1.0e-9, atol=1.0e-8)
                    seen.append(terms)
                    rows.append(
                        dict(
                            population=pop,
                            trait=trait,
                            protocol=prot,
                            fold=k,
                            repeat=repeat,
                            seed=seed,
                            n_terms=len(terms),
                            jaccard=len(terms & seen[0]) / len(terms | seen[0]),
                            max_abs_change=float(np.max(np.abs(pred - ref_pred))),
                            within_r=np.nan
                            if full
                            else eval_env_predictions(y[test], pred, env[test] if nam else None)[
                                "r_within_env"
                            ],
                        )
                    )
                avg = np.mean([len(a & b) / len(a | b) for a, b in combinations(seen, 2)])
                for row in rows[-4:]:
                    row["pairwise_term_jaccard"] = avg
    print(pop, trait, len(rows), "selection fits OK", flush=True)
    return rows

def coding():
    records = []
    for ver in ["v3", "v4"]:
        src = EXP / ver
        for pop, prots in [("grin", ["G"]), ("soynam", ["S1_RIL", "S2_Family"])]:
            base = json.loads((src / f"results/m3_{pop}_equations.json").read_text())
            for trait, eq in base.items():

                def readout(item):
                    allele = {
                        g["gene"]: tuple(sorted((x["column"], x["flip"]) for x in g["markers"]))
                        for g in item["dosages"]
                    }
                    return {
                        key(t): (np.sign(t["coef"]), tuple(allele[g] for g in key(t)[1]))
                        for t in item["terms"]
                    }

                for prot in prots:
                    folds = [
                        readout(
                            json.loads(
                                (src / f"artifacts/m3/{pop}/{trait}_folds/{prot}_{f}.json").read_text()
                            )
                        )
                        for f in range(5)
                    ]
                    for k, code in readout(eq).items():
                        records.append(
                            dict(
                                version=ver,
                                population=pop,
                                trait=trait,
                                protocol=prot,
                                kind=k[0],
                                genes="|".join(k[1]),
                                weather=k[2],
                                same_term=sum(k in a for a in folds),
                                same_term_markers_flips_and_sign=sum(a.get(k) == code for a in folds),
                            )
                        )
    df = pd.DataFrame(records)
    df.to_csv(DEST / "term_coding.csv", index=False)
    print(
        df.groupby(["version", "protocol", "kind"])
        .agg(
            n=("genes", "size"),
            same3=("same_term", lambda x: (x >= 3).sum()),
            coding3=("same_term_markers_flips_and_sign", lambda x: (x >= 3).sum()),
        )
        .to_string()
    )

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(os.getenv("SEED_JOBS", "6"))) as pool:
        tasks = [(p, t) for p, traits in [("soynam", NAM_TRAITS), ("grin", GRIN_TRAITS)] for t in traits]
        parts = list(pool.map(trial, tasks))
    df = pd.DataFrame(sum(parts, []))
    assert len(df) == 4 * 132
    df.to_csv(DEST / "seed_replays.csv", index=False)
    summary = df.groupby(["protocol", "repeat"]).agg(
        fits=("seed", "size"),
        mean_n=("n_terms", "mean"),
        jaccard=("pairwise_term_jaccard", "mean"),
        within_r=("within_r", "mean"),
    )
    print(summary.round(6).to_string())
    summary.to_csv(DEST / "seed_summary.csv")
    coding()
