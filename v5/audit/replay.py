from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
A = ROOT / "artifacts"
D = A / "inputs"
P = A / "predictions"

def decode(t, x):
    if isinstance(t, str):
        return 1.0 if t == "1" else x[t]
    op, l, r = t
    a, b = decode(l, x), decode(r, x)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    assert op == "/"

    return np.where(np.abs(b) < 0.5, 4.0 * a * b, a / np.where(np.abs(b) < 0.5, 1.0, b))

def tree_info(t):
    if isinstance(t, str):
        return set() if t == "1" else {t}, 0, t
    op, a, b = t
    l, i, left = tree_info(a)
    r, j, right = tree_info(b)
    assert op in {"+", "-", "*", "/"}
    return l | r, i + j + 1, f"({left} {op} {right})"

def design(doc, X):
    z = (X - doc["center"]) / doc["scale"]
    inp = dict(zip(doc["names"], z.T))
    cols = []
    for t in doc["terms"]:
        vs, count, formula = tree_info(t["tree"])
        assert 1 <= len(vs) <= 3 and count <= 5 and formula == t["formula"]
        assert count == t["n_ops"] and len(vs) == t["arity"] and sorted(vs) == t["variables"]
        assert set(t["genes"]) == vs.intersection(doc["names"][:25]) and t["genes"]
        cols.append(decode(t["tree"], inp))
    return np.column_stack(cols) if cols else np.empty((len(X), 0))

def center(x, env):
    out = x.copy()
    for e in np.unique(env):
        sel = env == e
        out[sel] -= x[sel].mean(axis=0)
    return out

def replay(doc, X):
    v = design(doc, X) @ np.array([t["coef"] for t in doc["terms"]])
    if doc["weather_columns"]:
        weather = (X[:, 25:] - doc["center"][25:]) / doc["scale"][25:]
        off = {tuple(t["weather"]): t["offset"] for t in doc["offsets"]}
        v = v + weather @ np.array(doc["weather_beta"]) + np.array([off[tuple(x)] for x in X[:, 25:]])
    return doc["intercept"] + v

def run():
    lines = []
    for path in sorted((A / "models").glob("*.json")):
        doc = json.loads(path.read_text())
        key = doc["key"]
        rep = doc["rep"]
        with np.load(D / (key + ".npz")) as a:
            X, y, env = a["X"], a["y"], a["env"]
            if rep:
                group = a["fam"] if doc["pop"] == "soynam" else a["id"]
                unique = np.unique(group)
                mask = np.isin(
                    group,
                    np.random.default_rng(doc["seed"]).choice(unique, int(0.8 * len(unique)), replace=False),
                )
                X, y, env = X[mask], y[mask], env[mask]
        assert len(X) == doc["fit_rows"]
        np.testing.assert_allclose(X.mean(0), doc["center"], atol=1.0e-9)
        sd = X.std(0)
        np.testing.assert_allclose(np.where(sd < 1.0e-8, 1.0, sd), doc["scale"], atol=1.0e-9)
        C = center(design(doc, X), env)
        obs = center(y, env)
        v = np.linalg.lstsq(C, obs, rcond=1.0e-9)[0]
        yfit = C @ v
        supplied = C @ np.array([t["coef"] for t in doc["terms"]])
        dx = np.max(abs(yfit - supplied))
        np.testing.assert_allclose(yfit, supplied, atol=1.0e-7, rtol=1.0e-8)
        dt = drop = None
        if doc["protocol"] != "full":
            with np.load(D / (key + ".test.npz")) as x, np.load(P / (key + ".npz")) as p:
                Xte = x["X"]
                rebuilt = replay(doc, Xte)
                dt = np.max(abs(rebuilt - p["explicit"]))
                np.testing.assert_allclose(rebuilt, p["explicit"], atol=1.0e-8, rtol=1.0e-10)

                E = design(doc, Xte)
                saved = p["dropped"]
                drop = 0.0
                if C.shape[1] and np.linalg.cond(C) < 1.0e4:
                    inv = np.linalg.inv(C.T @ C)
                    mat = v[:, None] - inv * (v / np.diag(inv))[None, :]
                    diff = E @ mat - saved
                    drop = float(np.max(abs(diff)))
                    np.testing.assert_allclose(E @ mat, saved, atol=1e-6, rtol=1e-7)
                else:
                    for j in range(C.shape[1]):
                        keep = np.arange(C.shape[1]) != j
                        alt = E[:, keep] @ np.linalg.lstsq(C[:, keep], obs, rcond=1e-9)[0]
                        np.testing.assert_allclose(alt, saved[:, j], atol=1.0e-6, rtol=1.0e-7)
                        drop = max(drop, float(np.max(abs(alt - saved[:, j]))))
        lines.append(
            dict(
                key=key,
                rep=rep,
                fit_rows=len(X),
                terms=C.shape[1],
                train_discrepancy=dx,
                explicit_max_error=dt,
                drop_max_error=drop,
            )
        )
    df = pd.DataFrame(lines)
    assert len(df) == 282 and df.explicit_max_error.notna().sum() == 117
    df.to_csv(ROOT / "results/replay.csv", index=False)
    print("Verified 282 tree fits, 117 held-out equations and all single-term deletions.")
    print(df[["train_discrepancy", "explicit_max_error", "drop_max_error"]].max())

if __name__ == "__main__":
    assert (ROOT / "logs/sealed.sha256").exists()
    run()
