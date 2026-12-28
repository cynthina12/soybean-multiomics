from pathlib import Path
import sys
import hashlib
import time
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cfg import soy_stats
from v4.common.config import ART, SEED, log
from v4.m3_symbolic.gene_stats import gene_stats, genotype_qc, local_r2, nam_maps, t_to_z
from v4.m3_symbolic.fold_data import cached_grin, train_pcs, train_stats
from v4.m3_symbolic.m3_sym_gxe import cohort, TRAIT_CTX

def fingerprint(indices, y):
    h = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes())
    h.update(np.asarray(y, dtype="<f8").tobytes())
    return h.hexdigest()

def mixed_scan(Z, y, cov, K, is_nam):

    n = len(y)
    sub = np.arange(n) if is_nam else np.random.default_rng(SEED).choice(n, min(3072, n), replace=False)
    eig, U = linalg.eigh(
        K[np.ix_(sub, sub)].astype(float, order="F"), driver="evd", overwrite_a=True, check_finite=False
    )
    vc = soy_stats().reml_delta(U.T @ y[sub], U.T @ cov[sub], np.maximum(eig, 0.0))
    del U
    delta = float(vc["delta"])
    M = K.astype("d", order="F")
    M.flat[:: n + 1] += delta
    L = linalg.cholesky(M, lower=True, overwrite_a=True, check_finite=False)
    xy = linalg.solve_triangular(L, np.column_stack((cov, y)), lower=True, check_finite=False)
    q = linalg.orth(xy[:, :-1])
    yr = xy[:, -1] - q @ (q.T @ xy[:, -1])
    syy = yr @ yr
    df = n - q.shape[1] - 1

    def partial(x):
        total = np.einsum("ij,ij->j", x, x, dtype="d")
        x -= q @ (q.T @ x)
        xx = np.einsum("ij,ij->j", x, x, dtype="d")
        prod = x.T @ yr
        ok = xx > np.maximum(1e-8, 1e-12 * total)
        t = np.zeros(len(xx))
        t[ok] = prod[ok] * np.sqrt(df / np.maximum(syy * xx[ok] - prod[ok] ** 2, 1e-16))
        return t, ok

    probe = np.unique(np.linspace(0, len(Z) - 1, 32).astype(int))
    ref, ref_keep = partial(
        linalg.solve_triangular(L, Z[probe].T.astype("d"), lower=True, check_finite=False)
    )

    Lf = L.astype("f", order="F")
    del L, M
    t = np.empty(len(Z))
    valid = np.empty(len(Z), bool)
    for j in range(0, len(Z), 3072):
        sl = slice(j, j + 3072)
        b = np.array(Z[sl].T, dtype="f", order="F", copy=True)
        x = linalg.solve_triangular(Lf, b, lower=True, overwrite_b=True, check_finite=False)
        t[sl], valid[sl] = partial(x.astype("d"))
    np.testing.assert_array_equal(valid[probe], ref_keep)
    np.testing.assert_allclose(t[probe], ref, atol=3.0e-4, rtol=1.0e-4)
    z = t_to_z(t, df)
    gc = np.median(z[valid] ** 2) / stats.chi2.ppf(0.5, 1)
    if gc > 1.05:
        z /= np.sqrt(gc)
    return z, valid, delta, gc, np.max(abs(t[probe] - ref))

def run(pop, trait, protocol, fold):
    start = time.time()
    nam = pop == "soynam"
    raw, ix, ids, y, env, fam, E, splits = cohort(pop, trait)
    train = np.flatnonzero(splits[protocol] != fold)
    u, first, inv = np.unique(ix[train], return_index=True, return_inverse=True)
    ym = y[train]
    Z, cols = genotype_qc(raw.T, u, 0.85 if nam else 0.9)
    if nam:
        yc = ym - pd.Series(ym).groupby(env[train]).transform("mean").to_numpy()
        yu = np.bincount(inv, weights=yc) / np.bincount(inv)
        cov = pd.get_dummies(fam[train][first], dtype=float).to_numpy()
        K = Z.T @ Z
        K /= np.mean(np.diag(K))
    else:
        yu = ym
        means, keep = train_stats(raw, u, 0.9)
        np.testing.assert_array_equal(np.flatnonzero(keep), cols)
        K = cached_grin(raw, means, keep, ids)
        cov = np.column_stack((np.ones(len(u)), train_pcs(K, u)[:, -5:]))
        K = K[np.ix_(u, u)]
    log("Cholesky GLS", pop, trait, protocol, fold, len(u), len(cols), round(time.time() - start, 2))
    z, valid, delta, gc, err = mixed_scan(Z, yu, cov, K, nam)
    del K
    tested = cols[valid]
    if not np.all(valid):
        Z = Z[valid]
    z = z[valid]
    anchor = ART / "m1/anchor"
    wpath = "soynam29k_anchor_all.npz" if nam else "grin50k_anchor_" + TRAIT_CTX[trait] + ".npz"
    w = sparse.load_npz(anchor / wpath)[tested].tocsc().astype("d")
    window = nam_maps()[0] if nam else sparse.load_npz(anchor / "grin50k_anchor_window.npz")
    win = window[tested].tocsc().astype("d")
    r2 = local_r2(Z, (w, win))
    gene = gene_stats(z, w, r2, "hcaf")
    win_gene = gene_stats(z, win, r2, "win")
    path = ART / f"scans/{pop}/{trait}/{protocol}_{fold}.npz"
    path.parent.mkdir(exist_ok=True, parents=True)
    marker_z = np.zeros(raw.shape[1])
    marker_z[tested] = z
    mask = np.zeros(raw.shape[1], bool)
    mask[tested] = True
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        z_snp=marker_z,
        tested_snp=mask,
        z_hcaf=gene["z_hcaf"],
        tested_hcaf=gene["tested_hcaf"],
        z_win=win_gene["z_win"],
        sample_idx=u,
        delta=delta,
        lambda_gc=gc,
        hash_train=fingerprint(train, ym),
        probe_max_error=err,
        n_remle=len(u) if nam else min(3072, len(u)),
    )
    tmp.replace(path)
    log("DONE", path.name, delta, gc, err, round(time.time() - start, 2))

if __name__ == "__main__":
    run(*sys.argv[1:4], int(sys.argv[4]))
