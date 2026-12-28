from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import sys
CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import GENO, WORK
ROOT = WORK / "v4"
ART = ROOT / "artifacts"
RES = ROOT / "results"
TRAITS = ("MATDATE", "FLOWERDATE", "HEIGHT", "SEEDWEIGHT", "OIL", "PROTEIN", "YIELD")
S1, S2, S3 = "S1_RIL", "S2_Family", "S3_UnseenYear"
BASE_MODELS = {"GBLUP", "LightGBM", "RuleFit_Compact", "SymGxE", "Poly+SymGxE"}
METRICS = ["r_within_env", "r_overall", "r2", "rmse", "n_eval_env", "n_constant_env"]
WEATHER = ["daylen_solstice", "gdd10_mjjas", "prcp_mjjas", "hotdays32", "tmax_jul", "srad_mean"]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def soynam_source():
    src = ART / "soynam"
    ph = pd.read_csv(src / "soynam_env_pheno.csv.gz")
    spl = pd.read_csv(src / "soynam_cv_splits.csv")
    names = np.asarray((src / "ril_ids.txt").read_text().splitlines())
    require(not ph.duplicated(["Env", "ril_idx"]).any(), "SoyNAM duplicate line × environment")
    require(not spl.ril_idx.duplicated().any(), "SoyNAM duplicate RIL in split table")
    require(set(ph.ril_idx) == set(spl.ril_idx), "SoyNAM phenotype/split RIL sets differ")
    require(
        (ph.ril_idx >= 0).all() and np.array_equal(names[ph.ril_idx], ph.ril_id),
        "SoyNAM line IDs disagree with genotype row names",
    )
    require(not ph.ril_id.eq("IA3023").any(), "SoyNAM shared parent included as a RIL")
    require(spl.fam_no.nunique() == 39 and (spl.fam_no > 0).all(), "Unexpected SoyNAM families")
    require(spl.groupby("fam_no").fold_s2_fam.nunique().eq(1).all(), "S2 split a family")
    require(
        ph.groupby("Env").Year.nunique().eq(1).all() and set(ph.Year) == {2011, 2012, 2013},
        "SoyNAM environment/year mismatch",
    )
    weather = pd.read_csv(src / "env_weather.csv")[["Env", "Year", *WEATHER]]
    joined = ph.merge(spl, on=["ril_idx", "ril_id", "fam_no"], validate="many_to_one")
    require(len(joined) == len(ph), "SoyNAM family/line mismatch between phenotypes and splits")
    joined = joined.merge(weather, on=["Env", "Year"], validate="many_to_one")
    require(
        len(joined) == len(ph) and np.isfinite(joined[WEATHER]).all().all(), "SoyNAM weather lookup mismatch"
    )
    return joined.rename(
        columns={"ril_idx": "id", "Env": "env", "fam_no": "family", "fold_s1_ril": S1, "fold_s2_fam": S2}
    ).assign(**{S3: np.where(joined.Year == 2013, 0, -1)})

def grin_source(trait):
    ph = pd.read_csv(WORK / "artifacts" / f"pheno_mean_{trait}.csv.gz")
    names = np.asarray((GENO / "samples.txt").read_text().splitlines())
    require(
        ph.gidx.is_unique
        and ph.acc.is_unique
        and (ph.gidx >= 0).all()
        and np.array_equal(names[ph.gidx], ph.acc),
        f"GRIN {trait} accession/genotype mismatch",
    )
    mg = ph.mg.fillna("OTHER").astype(str)
    strata = mg.where(mg.map(mg.value_counts()) >= 5, "OTHER")
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    fold = np.full(len(ph), -1)
    for f, (_, test) in enumerate(splits.split(ph, strata)):
        fold[test] = f
    return pd.DataFrame(dict(id=ph.gidx, env="GRIN", family=-1, y=ph.y, G=fold))

def penalty_from_training(train):
    trials = train.groupby("env")
    x = trials[WEATHER].first().to_numpy()
    y = trials.y.mean().to_numpy()
    n = trials.size().to_numpy()
    if len(x) < 3:
        return 1.0
    penalties = [0.01, 0.1, 1.0, 10.0, 100.0]
    errors = np.zeros(len(penalties))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        mu = np.average(x[keep], weights=n[keep], axis=0)
        sd = np.sqrt(np.average((x[keep] - mu) ** 2, weights=n[keep], axis=0))
        z = (x - mu) / np.where(sd > 1e-8, sd, np.inf)
        design = np.column_stack([np.ones(len(x)), z])
        weights = np.sqrt(n[keep] / n[keep].sum())
        b = np.r_[weights * y[keep], np.zeros(z.shape[1])]
        for j, penalty in enumerate(penalties):
            augmented = np.vstack(
                [weights[:, None] * design[keep], np.sqrt(penalty) * np.eye(design.shape[1])[1:]]
            )
            beta = np.linalg.lstsq(augmented, b, rcond=None)[0]
            errors[j] += (design[i] @ beta - y[i]) ** 2
    return penalties[np.argmin(errors)]

def training_counts(ref, nam, trait):
    for p in ([S1, S2, S3] if nam else ["G"]) + ["full"]:
        for f in range(1 if p in (S3, "full") else 5):
            train = ref if p == "full" else ref[ref[p] != f]
            yield dict(
                trait=trait,
                protocol=p,
                fold=f,
                n_train=len(train),
                n_train_genotypes=train.id.nunique(),
                n_train_envs=train.env.nunique(),
                n_test=len(ref) - len(train),
                weather_ridge=penalty_from_training(train) if nam else 0.0,
            )

def assert_labels(data, reference, protocols, name):
    ids, env = data["id"], data["env"].astype(str)
    ref = reference.set_index(["id", "env"])
    require(ref.index.is_unique, "Duplicate phenotype key")
    keys = pd.MultiIndex.from_arrays([ids, env], names=["id", "env"])
    require(
        keys.is_unique and len(ref) == len(keys) and keys.isin(ref.index).all(),
        f"{name} unexpected, missing or duplicate observation keys",
    )
    ref = ref.reindex(keys)
    y = data["y"].astype(np.float64)
    require(
        np.isfinite(y).all() and y.shape == ids.shape and np.allclose(y, ref.y, rtol=2e-7, atol=1e-7),
        f"{name} target mismatch",
    )
    require(np.array_equal(data["family"], ref.family), f"{name} family mismatch")
    for p in protocols:
        fold = data[f"fold_{p}"]
        require(
            np.array_equal(fold, ref[p]) and set(fold) == ({-1, 0} if p == S3 else set(range(5))),
            f"{name} {p} wrong folds",
        )
        if p != S3:
            key = data["family"] if p == S2 else ids
            require(
                pd.Series(fold).groupby(key).nunique().eq(1).all(),
                f"{name} {p} a held-out unit appears in multiple folds",
            )
    return y, env

def stats(y, pred, env):

    def pearson(a, b):
        a = a - a.mean()
        b = b - b.mean()
        den = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / den) if den else 0.0

    r = pearson(y, pred) if pred.std() > 1e-9 else 0.0
    if np.all(env == "GRIN"):
        n_eval, n_constant = 1, int(pred.std() <= 1e-9)
        within = r
    else:
        masks = [env == e for e in np.unique(env)]
        eligible = [m for m in masks if m.sum() >= 15 and y[m].std() > 1e-9]
        n_eval = len(eligible)
        require(n_eval > 0, "No evaluable SoyNAM environment")
        ranked = [m for m in eligible if pred[m].std() > 1e-9]
        n_constant = n_eval - len(ranked)
        within = sum(pearson(y[m], pred[m]) for m in ranked) / n_eval
    mse = np.mean(np.square(y - pred))
    return dict(
        r_within_env=within,
        r_overall=r,
        r2=1.0 - mse / y.var(),
        rmse=np.sqrt(mse),
        n_eval_env=n_eval,
        n_constant_env=n_constant,
    )

def recompute(npz, ref, pop, trait):
    is_nam = pop == "soynam"
    protocols = [S1, S2, S3] if is_nam else ["G"]
    models = BASE_MODELS | (
        {"GBLUP_Env", "ReactionNorm_GxE", "Unconstrained_Lasso_GxE"}
        if is_nam
        else {"Unconstrained_Lasso_GxG"}
    )
    labels = {f"pred_{p}__{model}" for p in protocols for model in models}
    require(
        {k for k in npz.files if k.startswith("pred_")} == labels,
        f"{pop}/{trait} model or protocol set differs from the experiment",
    )
    y, env = assert_labels(npz, ref, protocols, f"{pop}/{trait}")
    summary, details = [], []
    for p in protocols:
        fold = npz[f"fold_{p}"]
        test = fold >= 0
        for model in sorted(models):
            key = dict(trait=trait, protocol=p, model=model)
            pred = npz[f"pred_{p}__{model}"].astype(np.float64)
            require(
                pred.shape == y.shape and np.isfinite(pred[test]).all() and np.isnan(pred[~test]).all(),
                f"{pop} {key} invalid test/train prediction mask",
            )
            rows = [
                dict(**key, fold=f, **stats(y[fold == f], pred[fold == f], env[fold == f]))
                for f in np.unique(fold[test])
            ]
            details.extend(rows)
            summary.append(
                dict(
                    **key,
                    **stats(y[test], pred[test], env[test]),
                    fold_mean_r_within_env=np.mean([row["r_within_env"] for row in rows]),
                )
            )
    return summary, details

def compare_csv(path, actual, keys, columns):
    reported = pd.read_csv(path).set_index(keys).sort_index()
    recalculated = actual.set_index(keys).sort_index()
    require(reported.index.is_unique and recalculated.index.is_unique, f"Duplicate metric key in {path}")
    require(reported.index.equals(recalculated.index), f"{path.name} extra or missing entries")
    x, y = reported[columns].to_numpy(float), recalculated[columns].to_numpy(float)
    ok = np.isclose(x, y, rtol=2e-6, atol=2e-6, equal_nan=True)
    for j, column in enumerate(columns):
        if column in {"n_eval_env", "n_constant_env"}:
            ok[:, j] = x[:, j] == y[:, j]
    if not ok.all():
        i, j = np.argwhere(~ok)[0]
        raise ValueError(f"{path.name} {reported.index[i]} {columns[j]} CSV={x[i, j]}, OOF={y[i, j]}")
    print(f"  {path.name}: {len(actual)} rows, max abs diff {np.nanmax(np.abs(x - y)):.3g}")
    return reported.reset_index()

def verify(pop):
    is_nam = pop == "soynam"
    src = soynam_source() if is_nam else None
    totals, detail, training = [], [], []
    for trait in TRAITS if is_nam else TRAITS + ("OLEIC",):
        ref = src.dropna(subset=[trait]).rename(columns={trait: "y"}) if is_nam else grin_source(trait)
        with np.load(ART / f"m3/{pop}/{trait}.npz", allow_pickle=False) as data:
            pooled, rows = recompute(data, ref, pop, trait)
        totals.extend(pooled)
        detail.extend(rows)
        training.extend(training_counts(ref, is_nam, trait))
    print(f"{pop}: observation IDs, phenotypes, families and folds match")
    pooled, rows = pd.DataFrame(totals), pd.DataFrame(detail)
    keys = ["trait", "protocol", "model"]
    pre = f"m3_{pop}_"
    compare_csv(
        RES / f"{pre}checks.csv",
        pd.DataFrame(training),
        ["trait", "protocol", "fold"],
        ["n_train", "n_train_genotypes", "n_train_envs", "n_test", "weather_ridge"],
    )
    fold_csv = compare_csv(RES / f"{pre}fold_metrics.csv", rows, keys + ["fold"], METRICS)
    terms = fold_csv.groupby(keys, as_index=False).n_terms.mean().rename(columns={"n_terms": "mean_n_terms"})
    pooled = pooled.merge(terms, on=keys, validate="one_to_one")
    compare_csv(
        RES / f"{pre}benchmark.csv", pooled, keys, METRICS + ["fold_mean_r_within_env", "mean_n_terms"]
    )
    grp = ["protocol", "model"] if is_nam else ["model"]
    macro = (
        pooled.groupby(grp, as_index=False)
        .mean(numeric_only=True)
        .rename(
            columns={
                "r_overall": "mean_r_overall" if is_nam else "mean_r",
                "r_within_env": "mean_r_within_env",
                "r2": "mean_r2",
            }
        )
    )
    cols = ["mean_r_within_env", "mean_r_overall"] if is_nam else ["mean_r"]
    macro = macro.rename(columns={"fold_mean_r_within_env": "mean_fold_r_within_env"})
    compare_csv(
        RES / f"{pre}summary.csv", macro, grp, cols + ["mean_r2", "mean_n_terms", "mean_fold_r_within_env"]
    )
    if is_nam:
        print("S2 macro scores from saved test predictions")
        print(
            macro[macro.protocol == S2][["model", "mean_r_within_env", "mean_fold_r_within_env"]]
            .sort_values("mean_fold_r_within_env", ascending=False)
            .to_string(index=False)
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", choices=("soynam", "grin", "all"), default="all")
    selected = parser.parse_args().population
    for pop in ["soynam", "grin"] if selected == "all" else [selected]:
        verify(pop)
    print("Prediction checks passed.")
