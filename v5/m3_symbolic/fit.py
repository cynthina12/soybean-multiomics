from pathlib import Path
from types import SimpleNamespace
import os, sys, time, json
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
sys.path.insert(0, str(CODE_ROOT))
from v5.m3_symbolic import trees as T
from v4.m3_symbolic.calibration import env_centre, offsets, resolve_offsets
from v4.m3_symbolic.m3_sym_gxe import weather_ridge

DATA = ROOT / "artifacts/inputs"
OUT = ROOT / "artifacts/models"
OUT.mkdir(exist_ok=True, parents=True)

def standardize(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1.0e-8] = 1.0
    return (X - mu) / sd, mu, sd

def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)

def rows_by_group(groups, seed):
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    return [np.isin(groups, a) for a in np.array_split(ids, 3)]

def centre_by(y, env):
    return env_centre(y, env)

def path(M, y, env, groups, n_unique, penalty, seed):

    parts = []
    for va in rows_by_group(groups, seed):

        def gram(mask):
            m = centre_by(M[mask], env[mask])
            b = centre_by(y[mask], env[mask])
            return m.T @ m, m.T @ b, b @ b

        parts.append((*gram(~va)[:2], *gram(va)))
    n_eff = np.sqrt(len(y) * n_unique)
    selected = []
    mov = []
    for block, cap in [(np.arange(25), 12), (np.arange(25, M.shape[1]), 8)]:
        for step in range(cap):
            if not len(block):
                break
            reduction = np.zeros(M.shape[1])
            sse = 0.0
            valid = np.ones(M.shape[1], bool)
            for a, b, c, d, yy in parts:
                I = selected
                sub = np.ix_(I, I)
                if I:
                    inv = np.linalg.pinv(a[sub], rcond=1.0e-8, hermitian=True)
                    ratios = inv @ a[I]
                    beta = inv @ b[I]
                    residual_ss = yy - 2 * beta @ d[I] + beta @ c[sub] @ beta
                    u = a.diagonal() - np.sum(a[I] * ratios, axis=0)
                    v = b - beta @ a[I]
                    valid &= u > 1.0e-6 * np.maximum(a.diagonal(), 1.0e-10)
                    slope = v / np.maximum(u, 1.0e-12)
                    err = d - beta @ c[I]
                    cross = err - err[I] @ ratios
                    newmag = (
                        c.diagonal()
                        - 2 * np.sum(c[I] * ratios, axis=0)
                        + np.sum(ratios * (c[sub] @ ratios), axis=0)
                    )
                else:
                    residual_ss = yy
                    valid &= a.diagonal() > 1.0e-8
                    slope = b / np.maximum(a.diagonal(), 1.0e-12)
                    cross = d
                    newmag = c.diagonal()
                sse += residual_ss
                reduction += 2 * slope * cross - slope * slope * newmag
            score = n_eff * reduction / max(1.0e-12, sse) - np.log(n_eff) * penalty
            score[~valid] = -np.inf
            score[selected] = -np.inf
            j = int(block[np.argmax(score[block])])
            if score[j] <= 0:
                break
            selected.append(j)
            mov.append(float(score[j]))
    return selected, mov

def column_matrix(X, labels, atoms):
    inputs = {k: X[:, i] for i, k in enumerate(labels)}
    return np.column_stack([T.evaluate(t, inputs) for t in atoms]) if atoms else np.empty((len(X), 0))

def fit_arrays(X, y, env, fam, ids, pcs, W, labels, seed):
    z, mu, sd = standardize(X)
    candidates, trace = T.search(z, y, env, fam, pcs, labels, W, seed)
    genes = dict(zip(labels[:25], range(25)))
    terms = labels[:25] + candidates
    M = column_matrix(z, labels, terms)
    assert np.isfinite(M).all()
    pen = np.array([(1.0 + 0.30 * T.ops(t)) / (1.0 + 0.15 * T.support(t, genes, W)) for t in terms])
    group = fam if z.shape[1] > 25 else ids
    selected, mov = path(M, y, env, group, len(np.unique(ids)), pen, seed + 17)
    C = M[:, selected]
    F = centre_by(C, env)
    yc = centre_by(y, env)
    coef = np.linalg.lstsq(F, yc, rcond=1.0e-9)[0]
    q = T.basis(z, y, env, pcs, fam)
    record = []
    for k, j in enumerate(selected):
        t = terms[j]
        code = T.diagnostics(t, z, labels, q)
        apply = [a for a in sorted(T.names(t)) if a in genes]
        assert apply and len(T.names(t)) <= 3 and T.ops(t) <= T.MAX_OPS
        record.append(
            dict(
                tree=t,
                formula=T.show(t),
                variables=sorted(T.names(t)),
                genes=apply,
                arity=len(T.names(t)),
                n_ops=T.ops(t),
                coef=float(coef[k]),
                score=mov[k],
                hcaf=T.support(t, genes, W),
                **code,
            )
        )
    return dict(
        center=mu.tolist(),
        scale=sd.tolist(),
        terms=record,
        trace=trace,
        candidate_count=len(candidates),
        seed=seed,
    ), C

def base(doc, X, y, C):
    adjusted = y - C @ np.array([t["coef"] for t in doc["terms"]])
    if X.shape[1] == 25:
        return dict(intercept=float(adjusted.mean()), weather_beta=[], weather_penalty=0.0, offsets=[])
    E = X[:, 25:]
    fit = SimpleNamespace(
        e_means_=np.array(doc["center"][25:]),
        e_stds_=np.array(doc["scale"][25:]),
        weather_penalty_=weather_ridge(E, y),
    )
    lookup = offsets(fit, E, adjusted, doc["weather_columns"])
    return dict(
        intercept=float(fit.intercept_),
        weather_beta=fit.env_betas_.tolist(),
        weather_penalty=float(fit.weather_penalty_),
        offsets=lookup,
    )

def predict(doc, X):
    z = (X - np.array(doc["center"])) / np.array(doc["scale"])
    C = column_matrix(z, doc["names"], [T.freeze(t["tree"]) for t in doc["terms"]])
    intercept = np.full(len(X), doc["intercept"])
    if doc["weather_columns"]:
        intercept += z[:, 25:] @ np.array(doc["weather_beta"]) + resolve_offsets(X[:, 25:], doc["offsets"])
    return intercept + C @ np.array([t["coef"] for t in doc["terms"]]), intercept, C

def solve(item):
    key, rep = item
    start = time.time()
    meta = json.loads((DATA / (key + ".json")).read_text())
    with np.load(DATA / (key + ".npz")) as f:
        X, y, ids, fam, env, pcs, W = (f[x] for x in ["X", "y", "id", "fam", "env", "pcs", "support"])
    seed = T.SEED + rep * 1009
    if rep:
        assert meta["protocol"] == "full"
        groups = fam if meta["pop"] == "soynam" else ids
        rng = np.random.default_rng(seed)
        u = np.unique(groups)
        mask = np.isin(groups, rng.choice(u, int(0.8 * len(u)), replace=False))
        X, y, ids, fam, env, pcs = [x[mask] for x in (X, y, ids, fam, env, pcs)]
    doc, C = fit_arrays(X, y, env, fam, ids, pcs, W, meta["names"], seed)
    doc.update(meta)
    doc.update(
        rep=rep,
        fit_rows=len(y),
        format="v5.arithmetic-tree",
        division="a*b/max(b*b,0.25)",
        units="Train-standardized inputs. Genetic dosage is a signed weighted marker score.",
        formula="baseline " + " ".join(f"{t['coef']:+.12g} * {t['formula']}" for t in doc["terms"]),
    )
    doc.update(base(doc, X, y, C))
    doc["fit_rows"] = len(y)
    pred, _, replay = predict(doc, X)
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(C, replay, atol=1.0e-10)
    dest = OUT / (key + f"__{rep}.json")
    save(dest, doc)
    T.clear()
    return f"{key} run {rep} completed {time.time() - start:.1f}s"

def tasks():
    keys = json.loads((DATA / "index.json").read_text())
    primary = [(k, 0) for k in keys]
    repeats = [(k, r) for r in range(1, 11) for k in keys if "__full__" in k]
    assert len(primary) == 132 and len(repeats) == 150
    return primary + repeats

if __name__ == "__main__":
    jobs = tasks()
    if "--resume" in sys.argv:
        jobs = [(k, r) for k, r in jobs if not (OUT / (k + f"__{r}.json")).exists()]
    with ProcessPoolExecutor(max_workers=int(os.getenv("JOBS", "18"))) as pool:
        futures = [pool.submit(solve, q) for q in jobs]
        for j, f in enumerate(as_completed(futures), 1):
            print(time.strftime("%T"), j, "/", len(jobs), f.result(), flush=True)
