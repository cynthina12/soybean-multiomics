import numpy as np
from scipy import linalg, optimize

def reml_delta(y_r, X_r, lam):
    n, q = X_r.shape

    def nll(logd):
        d = np.exp(logd)
        w = 1.0 / (lam + d)
        XtW = X_r.T * w
        A = XtW @ X_r
        try:
            c = linalg.cho_factor(A)
        except linalg.LinAlgError:
            return 1e300
        b = linalg.cho_solve(c, XtW @ y_r)
        r = y_r - X_r @ b
        rss = float((r * r * w).sum())
        logdetA = 2 * np.log(np.diag(c[0])).sum()
        return 0.5 * ((n - q) * np.log(rss / (n - q)) + np.log(lam + d).sum() + logdetA)

    grid = np.linspace(-8, 8, 33)
    vals = [nll(g) for g in grid]
    j = int(np.argmin(vals))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    res = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    d = float(np.exp(res.x))
    w = 1.0 / (lam + d)
    XtW = X_r.T * w
    b = linalg.solve(XtW @ X_r, XtW @ y_r, assume_a="pos")
    r = y_r - X_r @ b
    sg2 = float((r * r * w).sum() / (n - q))
    return dict(delta=d, h2=1.0 / (1.0 + d), sg2=sg2, se2=sg2 * d, beta=b, nll=float(res.fun))
