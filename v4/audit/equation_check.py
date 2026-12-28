from __future__ import annotations

import argparse
import json
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from v4.common.config import ART, EXP, GENO, RES
from v4.common.graph import gene_table
from v4.m3_symbolic.equations import export_equation, replay_equation
from v4.m3_symbolic.fold_data import impute_cols, train_stats
from v4.m3_symbolic.m3_sym_gxe import (
    WEATHER_COLS,
    WEATHER_SHORT,
    KnownGeneAnnotator,
    SymGxEModel,
    build_aligned_gene_dosage,
)

def read_number(token):
    raise ValueError(f"Invalid JSON constant {token}")

def by_expression(eq, raw_x, raw_e, rows=None):
    if rows is None:
        rows = np.arange(len(raw_x))
    values = {}
    for item in eq["dosages"]:
        centered = np.full(len(rows), -item["mean"])
        for m in item["markers"]:
            x = raw_x[rows, m["column"]].astype(float)
            x[(x == -1) | np.isnan(x)] = m["impute"]
            centered += m["weight"] * (2 - x if m["flip"] else x)
        values[f"gc[{item['gene']}]"] = centered
    for k, item in enumerate(eq["environment"]):
        values[f"ez[{item['name']}]"] = (raw_e[:, k] - item["mean"]) / item["std"]
    if eq.get("trial_offsets"):
        lookup = {tuple(entry["weather"]): entry["offset"] for entry in eq["trial_offsets"]}
        values["offset[trial]"] = np.array([lookup.get(tuple(e), 0.0) for e in raw_e])
    tokens = re.split(r" ([+-]) ", eq["equation"])
    out = np.full(len(rows), float(tokens[0]))
    for sign, term in zip(tokens[1::2], tokens[2::2], strict=True):
        coeff, *factors = term.split("*")
        v = float(sign + coeff)
        for name in factors:
            v = v * values[name]
        out += v
    return out

def compare(eq, raw_x, raw_e, expected):
    eq = json.loads(json.dumps(eq, allow_nan=False), parse_constant=read_number)
    replay = replay_equation(eq, raw_x, raw_e)
    printed = by_expression(eq, raw_x, raw_e)
    for pred in (replay, printed):
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred, expected, atol=1e-10, rtol=1e-13)
    return float(max(abs(replay - expected))), float(max(abs(printed - expected)))

@cache
def gene_reference():
    table = gene_table()
    coords = {g.idx: (g.id, g.chrom, (g.start + g.end) // 2) for g in table.itertuples()}
    curated = pd.read_csv(ART / "curated_known_genes.csv")
    known = {g.symbol: coords[g.gene_idx] for g in curated.itertuples()}
    return coords, known

def check_annotations(eq):
    coords, known = gene_reference()
    exact, nearby = set(), set()
    for term in eq["terms"]:
        for key in ("i", "j") if term["kind"] == "gxg" else ("i",):
            m = eq["dosages"][term[key]]
            g = term[f"gene_{key}"]
            gid, chrom, mid = coords[m["gene_idx"]]
            assert gid == m["gene"] == g["gene"] and chrom == g["chrom"]
            if not g["near_known"]:
                assert not g["exact"] and g["dist_kb"] is None
                continue
            symbol = g["near_known"]
            target, chrom2, mid2 = known[symbol]
            distance = abs(mid - mid2)
            assert chrom == chrom2 and distance <= 350_000
            assert round(distance / 1000, 1) == g["dist_kb"]
            assert g["exact"] == (gid == target)
            if g["exact"]:
                assert g["label"] == symbol
                exact.add(symbol)
            else:
                assert g["label"] == symbol + "*"
                nearby.add(f"{symbol}* ({gid}, {g['dist_kb']} kb)")
    assert sorted(exact) == eq["exact_gene_hits"]
    assert sorted(nearby) == eq["nearby_gene_annotations"]
    assert sorted(exact | nearby) == eq["known_gene_hits"]

def check_weather_penalty(eq, env, y):
    if env is None:
        assert eq["weather_penalty"] == 0
        return
    x, group = np.unique(env, axis=0, return_inverse=True)
    group = group.ravel()
    n = np.bincount(group)
    averages = np.bincount(group, weights=y) / n
    grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    error = np.zeros(len(grid))
    for test in range(len(x)):
        use = np.arange(len(x)) != test
        training = env[group != test]
        scale = training.std(axis=0)
        active = scale > 1e-8
        z = (x[:, active] - training[:, active].mean(axis=0)) / scale[active]
        design = np.column_stack([np.ones(len(x)), z])
        p = z.shape[1]
        penalty = np.column_stack([np.zeros(p), np.eye(p)])
        response = np.r_[np.sqrt(n[use]) * averages[use], np.zeros(p)]
        for j, rho in enumerate(grid):
            design_aug = np.vstack(
                [np.sqrt(n[use, None]) * design[use], np.sqrt(rho * len(training)) * penalty]
            )
            coeff = np.linalg.lstsq(design_aug, response, rcond=None)[0]
            error[j] += (averages[test] - design[test] @ coeff) ** 2
    assert eq["weather_penalty"] == grid[np.argmin(error)]

def fitted_score(eq, raw, rows, env, y):
    people, inv = np.unique(rows, return_inverse=True)
    inv = inv.ravel()
    gc = []
    for spec in eq["dosages"]:
        g = np.zeros(len(people))
        for m in spec["markers"]:
            v = raw[people, m["column"]].astype(float)
            known = v >= 0
            mu = v[known].mean()
            np.testing.assert_allclose(mu, m["impute"], rtol=0, atol=1e-12)
            v[~known] = mu
            g += (2.0 - v if m["flip"] else v) * m["weight"]
        center = g[inv].mean()
        np.testing.assert_allclose(center, spec["mean"], rtol=0, atol=1e-10)
        gc.append(g[inv] - center)
    design = [np.ones(len(rows))]
    beta = [eq["intercept"]]
    for i, item in enumerate(eq["environment"]):
        e = env[:, i].astype(float)
        mu, sd = e.mean(), max(e.std(), 1e-8)
        np.testing.assert_allclose([mu, sd], [item["mean"], item["std"]], atol=1e-8, rtol=1e-10)
        design.append((e - item["mean"]) / item["std"])
        beta.append(item["coef"])
    for t in eq["terms"]:
        col = gc[t["i"]]
        if t["kind"] == "gxg":
            col = col * gc[t["j"]]
        if t["kind"] == "gxe":
            col = col * design[1 + t["e"]]
        design.append(col)
        beta.append(t["coef"])
    D = np.column_stack(design)
    resid = D @ beta - y
    weath = slice(1, 1 + len(eq["environment"]))
    score = D.T @ resid / len(y)
    score[weath] += eq["weather_penalty"] * np.asarray(beta[weath])
    if eq.get("trial_offsets"):

        assert len(eq["dosages"]) == 25
        e, inv = np.unique(env, axis=0, return_inverse=True)
        inv = inv.ravel()
        shifts = -np.bincount(inv, weights=resid) / np.bincount(inv)
        fwl = D.T @ (resid + shifts[inv]) / len(y)
        score = np.r_[score[: weath.stop], fwl]
        ref = {tuple(r["weather"]): r for r in eq["trial_offsets"]}
        assert {tuple(r["weather"]) for r in ref.values() if r["observed_in_training"]} == set(map(tuple, e))
        wx = np.array([t["mean"] for t in eq["environment"]])
        sd = np.array([t["std"] for t in eq["environment"]])
        coef = np.array(beta[weath])
        trial_means = eq["intercept"] + (e - wx) / sd @ coef + shifts
        for key, item in ref.items():
            matches = np.flatnonzero(np.all(e == key, axis=1))
            if len(matches):
                truth = shifts[matches.item()]
            else:
                site = np.array([ref[tuple(x)]["site"] == item["site"] for x in e])
                adj = (np.array(key) - wx) / sd @ coef
                intercept = eq["intercept"]
                climate = np.clip(intercept + adj, trial_means.min(), trial_means.max())
                a = len(e) / (len(e) + 2 * len(coef))
                target = (2 * (intercept + a * (climate - intercept)) + trial_means[site].sum()) / (
                    2 + site.sum()
                )
                truth = target - intercept - adj
            np.testing.assert_allclose(item["offset"], truth, atol=1.0e-7)
    np.testing.assert_allclose(score, 0, atol=1e-7)
    return float(max(abs(score)))

def miniature():

    rng = np.random.default_rng(2)
    g = rng.binomial(2, 0.7, (120, 1)).astype(float)
    e = rng.integers(5, 15, (120, 1)).astype(float)
    gc, ez = g - g.mean(), (e - e.mean()) / e.std()
    y = (10 + 2 * gc + 0.01 * ez + 3 * gc * ez).ravel()
    a = sparse.eye(1, format="csr")
    names = ["HotDays32"]
    model = SymGxEModel().fit(g, e, y, [0], a, a, env_names=names)
    eq = export_equation(model, KnownGeneAnnotator(gene_table()), "OIL", names, [0], a, [1.0], g.mean(0))
    assert len(eq["environment"]) == 1 and eq["n_gxe"] == 1
    exact = model.predict(g, e)
    print(
        "120-row regression, first prediction",
        exact[0],
        "replay and formula errors",
        compare(eq, g, e, exact),
    )

def raw_genotypes(pop):
    if pop == "grin":
        return np.load(GENO / "dosage.npy", mmap_mode="r").T
    return np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")

def real_markers(pop):

    gt = gene_table()
    lookup = dict(zip(gt.id, gt.idx, strict=True))
    genes = [int(lookup[name]) for name in ("Glyma.10G218100", "Glyma.15G049200", "Glyma.18G280050")]
    name = "grin50k" if pop == "grin" else "soynam29k"
    anchor = sparse.load_npz(ART / f"m1/anchor/{name}_anchor_all.npz").tocsc()
    columns = np.unique(anchor[:, genes].indices)
    anchor = anchor[columns, :].tocsc()
    x_all = raw_genotypes(pop)
    rows = np.random.default_rng(194).choice(len(x_all), size=768, replace=False)
    raw = x_all[np.ix_(rows, columns)]

    raw[0, :] = -1
    raw[-1, :] = -1
    raw[-2, :] = -1
    split = 512
    mu, keep = train_stats(raw, np.arange(split), 0.9)
    reference = np.nanmean(np.where(raw[:split] == -1, np.nan, raw[:split]), axis=0)
    np.testing.assert_array_equal(mu, reference)
    np.testing.assert_array_equal(
        impute_cols(raw, mu, np.arange(raw.shape[1])), np.where(raw == -1, reference, raw)
    )
    anchor = anchor.multiply(keep[:, None]).tocsc()
    anchor.eliminate_zeros()
    z = np.linspace(-3.4, 2.9, len(columns))
    g = build_aligned_gene_dosage(raw, genes, anchor, z, mu)
    assert np.all((g >= -1e-12) & (g <= 2 + 1e-12))
    u, v, w = (g - g[:split].mean(0)).T
    y = 20 + 0.65 * u - 0.86 * v + 1.14 * w + 0.44 * u * v
    e, train_e, test_e, names = None, None, None, None
    if pop == "soynam":
        weather = pd.read_csv(ART / "soynam/env_weather.csv")["hotdays32"].to_numpy()
        e = weather[np.arange(len(rows)) % len(weather), None]
        train_e, test_e, names = e[:split], e[split:], ["HotDays32"]
        y += (0.003 + 0.2 * w) * ((e[:, 0] - train_e.mean()) / train_e.std())
    a = sparse.eye(len(gt), format="csr")
    model = SymGxEModel().fit(g[:split], train_e, y[:split], genes, a, a, env_names=names)
    eq = export_equation(model, KnownGeneAnnotator(gt), "OIL", names, genes, anchor, z, mu)
    assert eq["n_gxg"] > 0 and eq["exact_gene_hits"] and eq["nearby_gene_annotations"]
    assert all(len(m["markers"]) <= 3 for m in eq["dosages"])
    expected = model.predict(g[split:], test_e)
    replay_raw = raw[split:].astype(float)
    replay_raw[-2] = np.nan
    err = fitted_score(eq, raw, np.arange(split), train_e, y[:split])
    print(
        pop,
        "held-out rows",
        len(expected),
        "replay and formula errors",
        compare(eq, replay_raw, test_e, expected),
        "max score",
        err,
    )

def check_one(eq, raw, labels, rows, env, y, expected):
    assert eq["n_genetic_terms"] == eq["n_main"] + eq["n_gxg"] + eq["n_gxe"] == len(eq["terms"])
    check_annotations(eq)
    train, test = labels
    e_train = env[train] if env is not None else None
    e_test = env[test] if env is not None else None
    check_weather_penalty(eq, e_train, y[train])
    score = fitted_score(eq, raw, rows[train], e_train, y[train])

    direct = by_expression(eq, raw, e_test, rows[test])
    assert np.isfinite(direct).all()
    np.testing.assert_allclose(direct, expected, atol=1e-9, rtol=1e-12)

    probe = np.linspace(0, len(test) - 1, min(64, len(test)), dtype=int)
    x = raw[rows[test[probe]]]
    e = e_test[probe] if e_test is not None else None
    pred = replay_equation(eq, x, e)
    np.testing.assert_allclose(pred, expected[probe], atol=1e-9, rtol=1e-12)
    return len(test), score, float(max(abs(direct - expected))), float(max(abs(pred - expected[probe])))

def check_published(population, only_trait):
    weather = pd.read_csv(ART / "soynam/env_weather.csv")
    labels = {WEATHER_SHORT[c]: c for c in WEATHER_COLS}
    for pop, expected in (("soynam", 7), ("grin", 8)):
        if population != "all" and pop != population:
            continue
        output = ART / "m3" / pop
        if only_trait:
            path = output / f"{only_trait}.json"
            data = {only_trait: json.loads(path.read_text(), parse_constant=read_number)["eq"]}
        else:
            data = json.loads((RES / f"m3_{pop}_equations.json").read_text(), parse_constant=read_number)
            assert len(data) == expected
        x = raw_genotypes(pop)
        if pop == "soynam":
            ph = pd.read_csv(ART / "soynam/soynam_env_pheno.csv.gz")
            with_weather = ph.merge(weather[["Env", *WEATHER_COLS]], on="Env", how="left", validate="m:1")
        total = []
        for trait, eq in data.items():
            assert eq["trait"] == trait and eq["fit_scope"] == "full" and eq["population"] == pop
            if not only_trait:
                path = output / f"{trait}.json"
                assert eq == json.loads(path.read_text(), parse_constant=read_number)["eq"]
            npz = np.load(output / f"{trait}.npz")
            cols = [labels.get(k["name"], k["name"]) for k in eq["environment"]]
            assert eq["weather_columns"] == cols
            if pop == "soynam":
                sub = with_weather.dropna(subset=[trait] + cols)
                rows = sub.ril_idx.to_numpy(dtype=int)
                env = sub[cols].to_numpy(dtype=float)
                y = sub[trait].to_numpy(dtype=float)
                np.testing.assert_array_equal(sub.Env.to_numpy(), npz["env"])
                protocols = {"S1_RIL": 5, "S2_Family": 5, "S3_UnseenYear": 1}
            else:
                sub = pd.read_csv(EXP / f"artifacts/pheno_mean_{trait}.csv.gz")
                rows = sub.gidx.to_numpy(dtype=int)
                env = None
                y = sub.y.to_numpy(dtype=float)
                protocols = {"G": 5}
            np.testing.assert_array_equal(rows, npz["id"])
            np.testing.assert_array_equal(y, npz["y"])
            all_rows = np.arange(len(y))
            checks = [check_one(eq, x, (all_rows, all_rows), rows, env, y, npz["full_explicit_fit"])]
            for prot, n_folds in protocols.items():
                fold = npz[f"fold_{prot}"]
                np.testing.assert_array_equal(np.unique(fold[fold >= 0]), np.arange(n_folds))
                pred = npz[f"pred_{prot}__SymGxE"]
                for fi in range(n_folds):
                    path = output / f"{trait}_folds/{prot}_{fi}.json"
                    model = json.loads(path.read_text(), parse_constant=read_number)
                    assert model["trait"] == trait and model["fit_scope"] == f"{prot}/fold-{fi}"
                    assert model["population"] == pop and model["weather_columns"] == cols
                    train, test = np.flatnonzero(fold != fi), np.flatnonzero(fold == fi)
                    checks.append(check_one(model, x, (train, test), rows, env, y, pred[test]))
            npz.close()
            total.extend(checks)
            print(
                pop,
                trait,
                "equations",
                len(checks),
                "OOF rows",
                sum(r[0] for r in checks[1:]),
                "max score",
                max(r[1] for r in checks),
                "max formula error",
                max(r[2] for r in checks),
            )
        print(
            pop,
            "equations",
            len(total),
            "full fit + OOF rows",
            sum(r[0] for r in total),
            "max score",
            max(r[1] for r in total),
            "max formula error",
            max(r[2] for r in total),
            "max replay error",
            max(r[3] for r in total),
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published", action="store_true", help="Also check saved full and training-fold equations"
    )
    parser.add_argument("--population", choices=["all", "grin", "soynam"], default="all")
    parser.add_argument("--trait", help="Check one completed trait before aggregate tables are ready")
    args = parser.parse_args()
    miniature()
    real_markers("soynam")
    real_markers("grin")
    if args.published:
        check_published(args.population, args.trait)
