from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.common.config import ART, GENO, RES, EXP
from v3.data_prep.prep_dual_gwas import TRAIT_CTX, NAM_TRAITS, GRIN_TRAITS, gene_stats, t_to_z

NAM = ART / "soynam"
ANCH = ART / "m1/anchor"

def subset(dosage, snps, ix):
    g = dosage[snps][:, ix].astype(float)
    g[g < 0] = np.nan
    return g

def check_ld(panel, d, W, ix):
    ok = d["tested_snp"]
    np.testing.assert_array_equal(d["tested_hcaf"], W[ok].getnnz(axis=0) > 0)
    Wok = W[ok].astype(float)
    np.testing.assert_allclose(Wok.sum(axis=0).A1, d["m1_hcaf"], atol=1e-10)
    np.testing.assert_allclose(Wok.T @ (d['z_snp'][ok]**2), d["Q_hcaf"], atol=1e-10)
    good = d["tested_hcaf"]
    np.testing.assert_allclose((Wok.T @ np.abs(d['z_snp'][ok]))[good] / d['m1_hcaf'][good],
                               d["meanz_hcaf"][good], atol=1e-10)
    affected = good & (W[~ok].getnnz(axis=0) > 0)
    rng = np.random.default_rng(7001)
    check = np.unique(np.r_[rng.choice(np.flatnonzero(good), 10, replace=False),
                            rng.choice(np.flatnonzero(affected), 10, replace=False),
                            np.argsort(-d["z_hcaf"])[:5],
                            np.argsort(-d["z_hcaf"] * affected)[:5]])
    err = []
    for g in check:
        sl = slice(W.indptr[g], W.indptr[g+1])
        used = ok[W.indices[sl]]
        ss = W.indices[sl][used]
        ww = W.data[sl][used].astype(float)
        x = subset(panel, ss, ix)
        x = np.nan_to_num(x - np.nanmean(x, axis=1, keepdims=True))
        corr = np.atleast_2d(np.corrcoef(x))
        m2 = float(ww @ (corr * corr) @ ww)
        np.testing.assert_allclose(m2, d["m2_hcaf"][g], rtol=2e-5)
        m1 = ww.sum()
        q = ww @ (d["z_snp"][ss]**2)
        p = stats.chi2.sf(q*m1/m2, m1**2 / m2)
        z = max(stats.norm.isf(p), 0.)
        err.append(abs(z - d['z_hcaf'][g]))
        np.testing.assert_allclose(z, d["z_hcaf"][g], atol=1e-4)
    return len(check), float(max(err))

def gls_spot(panel, ix, y, cov, d, delta, K):
    rng = np.random.default_rng(405)
    sel = np.r_[np.argsort(-np.abs(d["z_snp_raw"]))[:4],
                rng.choice(np.flatnonzero(d["tested_snp"]), 12, replace=False)]
    X = subset(panel, sel, ix)
    X = np.nan_to_num((X - np.nanmean(X, axis=1, keepdims=True)) /
                      np.nanstd(X, axis=1, ddof=1, keepdims=True)).T
    K[np.diag_indices_from(K)] += delta
    L = linalg.cholesky(K, lower=True, check_finite=False, overwrite_a=True)
    C = linalg.solve_triangular(L, np.column_stack([y, cov, X]), lower=True)
    valid = C[:, 1:1 + cov.shape[1]]
    estimates = []
    for j in range(len(sel)):
        design = np.column_stack([valid, C[:, 1 + cov.shape[1] + j]])
        b = np.linalg.lstsq(design, C[:, 0], rcond=None)[0]
        r = C[:, 0] - design @ b
        nu = len(y) - design.shape[1]
        se2 = np.linalg.inv(design.T @ design)[-1, -1] * (r @ r) / nu
        t = b[-1] / np.sqrt(se2)
        estimates.append([b[-1], np.sign(t)*stats.norm.isf(stats.t.sf(abs(t), nu))])
    db = float(np.max(np.abs(d['beta_snp'][sel] - np.asarray(estimates)[:, 0])))
    dz = float(np.max(np.abs(d['z_snp_raw'][sel] - np.asarray(estimates)[:, 1])))
    print("  GLS direct, n_snp", len(sel), "max_dbeta", db, "max_dz", dz, flush=True)

    assert dz < 0.01
    return db, dz

def check_grm(panel, nam, ids):
    rng = np.random.default_rng(4507)
    if nam:
        order = pd.read_csv(NAM / 'soynam_cv_splits.csv').sort_values("ril_idx").ril_idx.to_numpy()
        eig = np.load(NAM / f"grm_eig_{len(order)}.npz")
        np.testing.assert_array_equal(order, eig['ril_idx'])
        K = np.load(NAM / f"grm_{len(order)}.npy", mmap_mode="r")
        pcs = eig["U"][:, -5:].astype(float)
        lam = eig["lam"][-5:]
        eig.close()
    else:
        order = np.arange(len(ids))
        K = np.load(GENO / 'grm.npy', mmap_mode='r')
        pcs = np.load(GENO / "pcs.npy")[:, :5].astype(float)
        lam = np.load(GENO / 'eigenvalues.npy')[:5]
    n = len(order)
    chosen = rng.choice(n, 32, replace=False)
    num = np.zeros((len(chosen), len(chosen)))
    denom = 0.
    qc = []
    for s in range(0, panel.shape[0], 512):
        x = panel[s:s+512]
        if nam:
            x = x[:, order]
        missing = x < 0
        nc = n - missing.sum(axis=1)
        sx = x.sum(axis=1) + missing.sum(axis=1)
        ss = np.square(x).sum(axis=1) - missing.sum(axis=1)
        mu = sx / np.maximum(nc, 1)
        p = mu / 2
        var = (ss - mu*sx) / np.maximum(nc-1, 1)
        ok = (np.minimum(p, 1.-p) >= .01) & (nc >= n*(.85 if nam else .9)) & (var > 1e-12)
        qc.extend(ok)
        selected = x[:, chosen][ok]
        centered = np.where(selected < 0, 0, selected - mu[ok, None])
        if nam:
            centered /= np.sqrt(var[ok, None])
            denom += (nc[ok] - 1).sum() / n
        else:
            denom += (2*p[ok]*(1-p[ok])).sum()
        num += centered.T @ centered
    if nam:
        np.testing.assert_array_equal(qc, np.load(ART / 'gwas/soynam/gwas_OIL.npz')["tested_snp"])
    err = np.max(np.abs(num / denom - K[np.ix_(chosen, chosen)]))
    eigerr = np.max(np.abs(K[chosen] @ pcs - pcs[chosen] * lam))
    print("kinship", "SoyNAM" if nam else "GRIN", "markers", np.sum(qc),
          "32 x 32 block max_abs", err, "5 eigenpairs max_abs", eigerr, flush=True)
    assert err < 1e-5 and eigerr < 1e-4

def check_archive(pop, do_gls):
    summary = json.loads((RES / "dual_gwas_summary.json").read_text())[pop]
    nam = pop == "soynam"
    ids = np.asarray((NAM / "ril_ids.txt" if nam else GENO / "samples.txt").read_text().splitlines())
    panel = np.load(NAM / "geno_29k_lifted.npy" if nam else GENO / "dosage.npy", mmap_mode="r")
    if nam:
        panel = panel.T
    check_grm(panel, nam, ids)
    total = 0
    maxerr = 0.
    for tr in NAM_TRAITS if nam else GRIN_TRAITS:
        meta = summary[tr]
        if nam:
            df = pd.read_csv(NAM / f"soynam_mean_{tr}.csv.gz").sort_values("ril_idx")
            ix, obs, y = df.ril_idx.to_numpy(), df.ril_id.to_numpy(), df.y_adj.to_numpy()
            cov = pd.get_dummies(df.fam_no, dtype=float).values
            assert len(ix) == 5171 and cov.shape[1] == 39 and "IA3023" not in obs
            wh = "soynam29k_anchor_all"
        else:
            df = pd.read_csv(EXP / f"artifacts/pheno_mean_{tr}.csv.gz").sort_values("gidx")
            ix, obs, y = df.gidx.to_numpy(), df.acc.to_numpy(), df.y.to_numpy()
            cov = np.column_stack([np.ones(len(ix)), np.load(GENO / "pcs.npy")[ix,:5]])
            wh = "grin50k_anchor_" + TRAIT_CTX[tr]
        d = dict(np.load(ART / f"gwas/{pop}/gwas_{tr}.npz"))
        np.testing.assert_array_equal(ids[ix], obs)
        np.testing.assert_array_equal(ix, d['sample_idx'])
        assert np.all(np.diff(ix)>0)
        assert all(np.isfinite(t).all() for t in d.values())
        assert np.all((d["p_hcaf"] > 0) & (d["p_hcaf"] <= 1))
        assert not np.any(d["z_snp"][~d["tested_snp"]])
        assert d["tested_snp"].sum() == meta["n_tested_snps"]
        assert len(ix) == meta["n_samples"]
        np.testing.assert_allclose(np.median(d["z_snp_raw"][d["tested_snp"]]**2) / stats.chi2.ppf(.5, 1),
                                   meta["lambda_gc"], rtol=2e-6)
        W = sparse.load_npz(ANCH / (wh + ".npz"))
        n, err = check_ld(panel, d, W, ix)
        total += n
        maxerr = max(err, maxerr)
        if meta["source"] == "v2_snp_only":
            p = EXP / f"v2/artifacts/gwas/grin/gwas_{tr}.npz"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == meta["archive_sha256"]
            for key in ["z_snp", "beta_snp", "z_snp_raw"]:
                np.testing.assert_array_equal(d[key], np.load(p)[key])
        print(pop, tr, "samples", len(ix), "SNPs", meta["n_tested_snps"], "checked LD genes", n,
              "max_dz", err, flush=True)
        if do_gls and (nam or tr == "PROTEIN"):
            if nam:
                K = np.array(np.load(NAM / f"grm_{len(ix)}.npy"), dtype=float, order="F")
                with np.load(NAM / f"grm_eig_{len(ix)}.npz") as eig:
                    np.testing.assert_array_equal(eig["ril_idx"], ix)
            else:
                full = np.load(GENO / "grm.npy", mmap_mode="r")
                kbar = np.mean(full.diagonal(), dtype=float)
                K = np.empty((len(ix), len(ix)), dtype=float, order="F")
                for j in range(0,len(ix),256):
                    K[:, j:j + 256] = full[ix[j:j+256]][:, ix].T.astype(float) / kbar
            gls_spot(panel, ix, y, cov, d, 1/meta["h2"] - 1., K)
            del K
    print(pop, "total checked LD gene-trait pairs", total, "max_dz", maxerr)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("population", choices=("all","grin","soynam"), nargs="?", default="all")
    ap.add_argument("--gls", action="store_true")
    args = ap.parse_args()
    extreme = t_to_z(np.array([10., 100., 1000.]), 5000)
    assert np.isfinite(extreme).all() and (np.diff(extreme)>0).all()
    p = gene_stats(np.array([1., 100., 1000.]), sparse.eye(3, format="csc"), sparse.eye(3,format="csr"), "t")
    assert np.isfinite(p["z_t"]).all() and (np.diff(p["z_t"])>0).all()
    for pop in ["grin", "soynam"]:
        if args.population in ("all",pop):
            check_archive(pop, args.gls)
    print("GWAS checks passed")
