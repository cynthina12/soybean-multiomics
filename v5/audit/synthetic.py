import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v5.m3_symbolic import fit, trees as T

def test():
    rng = np.random.default_rng(537)
    n = 3000
    labels = [f"G{k}" for k in range(25)]
    X = rng.normal(size=(n, len(labels)))
    z, mu, sd = fit.standardize(X)
    a, b, c = z[:, :3].T
    fam = np.full(n, -1)
    env = np.zeros(n, dtype=int)
    ids = np.arange(n)
    pcs = np.empty((n, 0))
    W = np.zeros((25, 25))
    q = T.basis(z, a, env, pcs, fam)
    split = T.make("*", T.make("+", "G0", "G1"), "G2")
    prod = T.make("*", T.make("*", "G0", "G1"), "G2")
    ratio = T.make("/", "G0", T.make("+", "1", T.make("*", "G1", "G1")))
    den = T.make("/", "G0", T.make("-", "G1", "G2"))
    diag = T.diagnostics(split, z, labels, q)
    assert diag["mixed"] < 1.0e-8 and diag["remaining"] < 1.0e-6, diag
    np.testing.assert_allclose(T.divide(2.0, np.array([0.0, -0.25, 0.5, 2.0])), [0.0, -2.0, 4.0, 1.0])
    print("Additive decomposition and protected division passed.")
    for t, y in [
        (prod, 4 * a * b * c + 0.5 * a),
        (ratio, 4 * a / (1 + b * b)),
        (den, 4 * T.divide(a, b - c) + 1.7 * b - 1.3 * c),
    ]:
        y = y + 0.1 * rng.normal(size=n)
        doc, C = fit.fit_arrays(X, y, env, fam, ids, pcs, W, labels, T.SEED)
        terms = doc["terms"]
        assert all(x["arity"] <= 3 and x["n_ops"] <= 5 for x in terms)
        hit = next((k for k in terms if k["tree"] == t), None)
        print(
            "Target",
            T.show(t),
            "recovered",
            bool(hit),
            "terms",
            [(k["formula"], round(k["coef"], 3)) for k in terms],
        )
        assert hit and abs(hit["coef"] - 4) < 0.1
        if hit["arity"] == 3:
            assert hit["mixed"] > 1.0e-8 and hit["remaining"] >= 0.05
        T.clear()

if __name__ == "__main__":
    test()
