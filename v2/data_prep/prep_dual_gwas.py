from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.cfg import soy_stats  # noqa: E402
from common import geno as grin_geno  # noqa: E402
from v2.common.config import ART, EXP, GENO, RES, dump_json, log  # noqa: E402

_stats = soy_stats()

OUT_GRIN = ART / "gwas/grin"
OUT_NAM = ART / "gwas/soynam"
OUT_GRIN.mkdir(parents=True, exist_ok=True)
OUT_NAM.mkdir(parents=True, exist_ok=True)

GRIN_TRAITS = ["OIL", "PROTEIN", "OLEIC", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
NAM_TRAITS = ["OIL", "PROTEIN", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
TRAIT_CTX = {
    "OIL": "seed", "PROTEIN": "seed", "OLEIC": "seed", "SEEDWEIGHT": "seed",
    "HEIGHT": "shoot", "YIELD": "shoot", "FLOWERDATE": "flower", "MATDATE": "flower",
}

def satterthwaite_gene_stats(z_snp: np.ndarray, W: sparse.csc_matrix, m1: np.ndarray, m2: np.ndarray):
    n_gene = W.shape[1]
    z2 = np.nan_to_num(z_snp ** 2, nan=0.0)
    Q = np.asarray(W.T @ z2).ravel().astype(np.float64)
    abs_z = np.nan_to_num(np.abs(z_snp), nan=0.0)
    max_z = np.zeros(n_gene, dtype=np.float64)
    mean_z = np.zeros(n_gene, dtype=np.float64)
    indptr, indices, data = W.indptr, W.indices, W.data
    for g in range(n_gene):
        s, e = indptr[g], indptr[g + 1]
        if e > s:
            zs = abs_z[indices[s:e]]
            max_z[g] = float(zs.max())
            mean_z[g] = float(np.average(zs, weights=data[s:e]))

    p_val = np.ones(n_gene, dtype=np.float64)
    z_gene = np.zeros(n_gene, dtype=np.float64)
    ok = (m1 > 0) & (m2 > 0) & (Q > 0)
    a = m2[ok] / m1[ok]
    df = (m1[ok] ** 2) / m2[ok]
    log_sf = stats.chi2.logsf(Q[ok] / a, df)
    p_val[ok] = np.exp(np.maximum(log_sf, -700.0))
    z_ok = np.empty_like(log_sf)
    moderate = log_sf > -30.0
    z_ok[moderate] = stats.norm.isf(np.exp(log_sf[moderate]))
    ext = ~moderate
    if ext.any():
        L = -log_sf[ext]
        z_ok[ext] = np.sqrt(np.maximum(2.0 * L - np.log(4.0 * np.pi * L), 1.0))
    z_gene[ok] = np.maximum(z_ok, 0.0)
    return Q, p_val, z_gene, max_z, mean_z

def run_emmax_scan(Z: np.ndarray, kept: np.ndarray, n_snp_total: int, y: np.ndarray, X: np.ndarray, lam: np.ndarray, U: np.ndarray, chunk: int = 4096):
    lam = np.maximum(lam, 0.0)
    vc = _stats.reml_delta(U.T @ y, U.T @ X, lam)
    delta = float(vc["delta"])
    h2 = float(vc["h2"])
    n, m = Z.shape
    w = 1.0 / np.sqrt(lam + delta)
    yw = (U.T @ y) * w
    Xw = (U.T @ X) * w[:, None]
    Q, _ = np.linalg.qr(Xw, mode="reduced")
    yr = yw - Q @ (Q.T @ yw)
    dof = n - Q.shape[1] - 1
    syy = float(yr @ yr)

    Ut = np.ascontiguousarray(U.T.astype(np.float32))
    wf = w.astype(np.float32)[:, None]

    beta_k = np.zeros(m, dtype=np.float64)
    t_k = np.zeros(m, dtype=np.float64)
    for s in range(0, m, chunk):
        Zb = ((Ut @ Z[:, s:s + chunk]) * wf).astype(np.float64)
        Zb -= Q @ (Q.T @ Zb)
        sxx = np.einsum("ij,ij->j", Zb, Zb)
        sxy = Zb.T @ yr
        ok = sxx > 1e-8
        b = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=ok)
        rss = np.maximum(syy - b * sxy, 1e-300)
        se = np.sqrt(rss / dof / np.where(ok, sxx, 1.0))
        beta_k[s:s + chunk] = b
        t_k[s:s + chunk] = np.where(ok, b / se, 0.0)

    log_p2 = stats.t.logsf(np.abs(t_k), dof)
    z_abs = np.empty_like(t_k)
    mod = log_p2 > -30.0
    z_abs[mod] = stats.norm.isf(np.exp(log_p2[mod]))
    ext = ~mod
    if ext.any():
        L = -log_p2[ext]
        z_abs[ext] = np.sqrt(np.maximum(2.0 * L - np.log(4.0 * np.pi * L), 1.0))
    z_k = np.sign(t_k) * z_abs

    lam_gc = float(np.median(z_k ** 2) / 0.4549364231) if len(z_k) else 1.0

    z_k_gc = z_k / np.sqrt(max(lam_gc, 1.0)) if lam_gc > 1.05 else z_k

    z_full = np.zeros(n_snp_total, dtype=np.float64)
    z_raw_full = np.zeros(n_snp_total, dtype=np.float64)
    beta_full = np.zeros(n_snp_total, dtype=np.float64)
    z_full[kept] = z_k_gc
    z_raw_full[kept] = z_k
    beta_full[kept] = beta_k
    return z_full, z_raw_full, beta_full, lam_gc, h2, delta

def run_soynam_emmax():
    log("=== [SoyNAM] Building exact VanRaden GRM + eigendecomposition (5,172 RILs) ===")
    G_nam = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")
    W_nam = sparse.load_npz(ART / "m1/anchor/soynam29k_anchor_all.npz")
    mm = np.load(ART / "m1/anchor/soynam29k_moments_all.npz")
    m1, m2 = mm["m1"], mm["m2"]

    ref_df = pd.read_csv(ART / "soynam/soynam_mean_YIELD.csv.gz").sort_values("ril_idx").reset_index(drop=True)
    base_rils = ref_df["ril_idx"].values.astype(int)
    ril_pos = {int(r): i for i, r in enumerate(base_rils)}

    X_raw = np.asarray(G_nam[base_rils], dtype=np.float32)
    miss = X_raw < 0
    nc = (~miss).sum(axis=0)
    X_raw[miss] = 0.0
    mu = X_raw.sum(axis=0) / np.maximum(nc, 1)
    af = mu / 2.0
    maf = np.minimum(af, 1.0 - af)
    X_raw -= mu[None, :]
    X_raw[miss] = 0.0
    sd = np.sqrt((X_raw * X_raw).sum(axis=0) / np.maximum(nc - 1, 1))
    kept = np.flatnonzero((nc / len(base_rils) >= 0.85) & (maf >= 0.01) & (sd > 1e-6))
    Z_all = (X_raw[:, kept] / sd[kept][None, :]).astype(np.float32)
    del X_raw

    K = (Z_all @ Z_all.T).astype(np.float64) / Z_all.shape[1]
    K /= np.mean(np.diag(K))
    lam_all, U_all = linalg.eigh(K, check_finite=False, driver="evd")
    np.save(ART / "soynam/grm_5172.npy", K.astype(np.float32))
    np.savez(ART / "soynam/grm_eig_5172.npz", lam=lam_all, U=U_all.astype(np.float32), ril_idx=base_rils)
    log(f"SoyNAM GRM eigendecomposed: {K.shape}, kept SNPs={len(kept)}")

    summ = {}
    for tr in NAM_TRAITS:
        df = pd.read_csv(ART / f"soynam/soynam_mean_{tr}.csv.gz")
        df = df[df["ril_idx"].isin(ril_pos)].sort_values("ril_idx").reset_index(drop=True)
        if len(df) == len(base_rils) and np.array_equal(df["ril_idx"].values, base_rils):
            Z_tr, lam, U = Z_all, lam_all, U_all
        else:
            sub = np.array([ril_pos[int(r)] for r in df["ril_idx"].values], dtype=int)
            K_sub = K[np.ix_(sub, sub)]
            lam, U = linalg.eigh(K_sub, check_finite=False, driver="evd")
            Z_tr = Z_all[sub]
        y = df["y_adj"].values.astype(np.float64)

        X_cov = pd.get_dummies(df["fam_no"], drop_first=False, dtype=np.float64).values

        z_gc, z_raw, beta, lam_gc, h2, delta = run_emmax_scan(Z_tr, kept, G_nam.shape[1], y, X_cov, lam, U)
        Q_g, p_g, z_g, maxz_g, meanz_g = satterthwaite_gene_stats(z_gc, W_nam, m1, m2)
        np.savez_compressed(
            OUT_NAM / f"gwas_{tr}.npz",
            z_snp=z_gc.astype(np.float32),
            z_snp_raw=z_raw.astype(np.float32),
            beta_snp=beta.astype(np.float32),
            Q_hcaf=Q_g.astype(np.float32),
            p_hcaf=p_g.astype(np.float64),
            z_hcaf=z_g.astype(np.float32),
            maxz_hcaf=maxz_g.astype(np.float32),
            meanz_hcaf=meanz_g.astype(np.float32),
        )
        summ[tr] = dict(n_samples=int(len(y)), h2=h2, lambda_gc=lam_gc, max_snp_z=float(np.max(np.abs(z_gc))),
                        n_genes_z_gt_4=int((z_g > 4.0).sum()))
        log(f"  [SoyNAM-EMMAX {tr:10s}] n={len(y):5d}, h2={h2:.3f}, lamGC={lam_gc:.2f}, max|z|={np.max(np.abs(z_gc)):.2f}, genes(z>4)={int((z_g>4).sum())}")
    return summ

def run_grin_emmax():
    log("=== [GRIN] Running exact REML-EMMAX 8-trait GWAS (exact VanRaden GRM) ===")
    pcs = np.load(GENO / "pcs.npy")[:, :5]
    W_win = sparse.load_npz(ART / "m1/anchor/grin50k_anchor_window.npz")
    mom_win = np.load(ART / "m1/anchor/grin50k_moments_window.npz")
    W_near = sparse.load_npz(ART / "m1/anchor/grin50k_anchor_nearest.npz")
    n_snp_total = grin_geno.dosage().shape[0]

    eig_cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    summ = {}
    for tr in GRIN_TRAITS:
        ctx = TRAIT_CTX[tr]
        W_ctx = sparse.load_npz(ART / f"m1/anchor/grin50k_anchor_{ctx}.npz")
        mom_ctx = np.load(ART / f"m1/anchor/grin50k_moments_{ctx}.npz")

        df = pd.read_csv(EXP / f"artifacts/pheno_mean_{tr}.csv.gz").dropna(subset=["y", "gidx"]).sort_values("gidx").reset_index(drop=True)
        sidx = df["gidx"].values.astype(int)
        y = df["y"].values.astype(np.float64)
        key = tuple(sidx.tolist())
        if key in eig_cache:
            lam, U, Z, kept = eig_cache[key]
            log(f"  [GRIN {tr}] reusing cached GRM eigendecomposition ({len(sidx)} accessions)")
        else:
            log(f"  [GRIN {tr}] eigendecomposing GRM ({len(sidx)} accessions)...")
            K = grin_geno.grm_sub(sidx)
            lam, U = linalg.eigh(K, check_finite=False, driver="evd")
            Z, kept, _ = grin_geno.std_geno(sidx, maf_min=0.01, call_min=0.90)

            if len(eig_cache) >= 2:
                eig_cache.clear()
            eig_cache[key] = (lam, U, Z, kept)

        X_cov = np.column_stack([np.ones(len(y)), pcs[sidx]])
        z_gc, z_raw, beta, lam_gc, h2, delta = run_emmax_scan(Z, kept, n_snp_total, y, X_cov, lam, U)
        Q_hcaf, p_hcaf, z_hcaf, maxz_hcaf, meanz_hcaf = satterthwaite_gene_stats(z_gc, W_ctx, mom_ctx["m1"], mom_ctx["m2"])
        Q_win, p_win, z_win, maxz_win, meanz_win = satterthwaite_gene_stats(z_gc, W_win, mom_win["m1"], mom_win["m2"])
        _, _, _, maxz_near, _ = satterthwaite_gene_stats(z_gc, W_near, np.ones(W_near.shape[1]), np.ones(W_near.shape[1]))

        np.savez_compressed(
            OUT_GRIN / f"gwas_{tr}.npz",
            z_snp=z_gc.astype(np.float32),
            z_snp_raw=z_raw.astype(np.float32),
            beta_snp=beta.astype(np.float32),
            Q_hcaf=Q_hcaf.astype(np.float32),
            p_hcaf=p_hcaf.astype(np.float64),
            z_hcaf=z_hcaf.astype(np.float32),
            maxz_hcaf=maxz_hcaf.astype(np.float32),
            meanz_hcaf=meanz_hcaf.astype(np.float32),
            z_win=z_win.astype(np.float32),
            p_win=p_win.astype(np.float64),
            maxz_win=maxz_win.astype(np.float32),
            meanz_win=meanz_win.astype(np.float32),
            maxz_near=maxz_near.astype(np.float32),
        )
        summ[tr] = dict(n_samples=int(len(y)), h2=h2, lambda_gc=lam_gc, max_snp_z=float(np.max(np.abs(z_gc))),
                        n_genes_z_gt_4=int((z_hcaf > 4.0).sum()))
        log(f"  [GRIN-EMMAX {tr:10s}] n={len(y):5d}, h2={h2:.3f}, lamGC={lam_gc:.2f}, max|z|={np.max(np.abs(z_gc)):.2f}, genes(z>4)={int((z_hcaf>4).sum())}")
    return summ

def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    if only in ("all", "soynam"):
        res["soynam"] = run_soynam_emmax()
    if only in ("all", "grin"):
        res["grin"] = run_grin_emmax()
    out_p = RES / "dual_gwas_summary.json"
    if out_p.exists() and only != "all":
        import json
        old = json.loads(out_p.read_text())
        old.update(res)
        res = old
    dump_json(out_p, res)
    log(f"Dual-population EMMAX ({only}) completed successfully.")

if __name__ == "__main__":
    main()
