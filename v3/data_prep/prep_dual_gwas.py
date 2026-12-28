from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, sparse, special, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import geno as grin_geno
from common.cfg import soy_stats
from v3.common.config import ART, EXP, RES, dump_json, log
from v3.common.graph import gene_table

_stats = soy_stats()
ANCH = ART / "m1/anchor"
NAM = ART / "soynam"
TRAIT_CTX = {
    "OIL": "seed", "PROTEIN": "seed", "OLEIC": "seed", "SEEDWEIGHT": "seed",
    "HEIGHT": "shoot", "YIELD": "shoot", "FLOWERDATE": "flower", "MATDATE": "flower",
}
GRIN_TRAITS = list(TRAIT_CTX)
NAM_TRAITS = [t for t in TRAIT_CTX if t != "OLEIC"]

def genotype_qc(dosage, idx, min_call):
    m = dosage.shape[0]
    n = len(idx)
    Z = np.empty((m, n), dtype=np.float32)
    keep = np.zeros(m, bool)
    j = 0
    for s in range(0, m, 512):

        x = np.take(dosage[s:s + 512], idx, axis=1).astype(np.float32)
        miss = x < 0
        nc = n - miss.sum(axis=1)
        x[miss] = 0
        mu = x.sum(axis=1) / np.maximum(nc, 1)
        x -= mu[:, None]
        x[miss] = 0
        sd = np.sqrt((x * x).sum(axis=1) / np.maximum(nc - 1, 1))
        af = mu / 2
        ok = (nc / n >= min_call) & (np.minimum(af, 1 - af) >= .01) & (sd > 1e-6)
        k = ok.sum()
        Z[j:j + k] = x[ok] / sd[ok, None]
        keep[s:s + len(x)] = ok
        j += k
    if not j:
        raise ValueError("No SNPs passed QC")
    return Z[:j], np.flatnonzero(keep)

def local_r2(Z, maps):

    pair = sum((w @ w.T for w in maps))
    tri = sparse.triu(pair, k=1, format="csr")
    i, j = tri.nonzero()
    norms = np.sqrt(np.einsum("ij,ij->i", Z, Z, dtype=np.float64))
    if np.any(norms <= 0):
        raise ValueError("Monomorphic test variant")
    vals = np.empty(len(i), dtype=np.float64)
    for s in range(0, len(Z), 96):
        e = min(s + 96, len(Z))
        sl = slice(tri.indptr[s], tri.indptr[e])
        if sl.start == sl.stop:
            continue
        r, c = i[sl], j[sl]
        low, high = c.min(), c.max() + 1
        if high - low > 768:
            cols, ci = np.unique(c, return_inverse=True)
            dot = Z[s:e] @ Z[cols].T
        else:
            ci = c - low
            dot = Z[s:e] @ Z[low:high].T
        vals[sl] = dot[r - s, ci] / (norms[r] * norms[c])
    sq = sparse.csr_matrix((np.minimum(vals**2, 1.), (i, j)), shape=pair.shape)
    sq = sq + sq.T
    sq.setdiag(1.)
    return sq

def t_to_z(t, dof):
    logp = stats.t.logsf(np.abs(t), dof)
    huge = np.isneginf(logp)
    if huge.any():

        a = dof / 2.
        logx = -np.logaddexp(0., 2 * np.log(np.abs(t[huge])) - np.log(dof))
        logp[huge] = (a * logx - np.log(2*a) - special.betaln(a, .5)
                      + np.log(special.hyp2f1(a, .5, a + 1., np.exp(logx))))
    z = -np.sign(t) * special.ndtri_exp(logp)
    if not np.isfinite(z).all():
        raise ArithmeticError("Invalid EMMAX z statistic")
    return z

def gene_stats(z, W, r2, name):
    m1 = np.asarray(W.sum(axis=0)).ravel()
    m2 = np.asarray(W.multiply(r2 @ W).sum(axis=0)).ravel()
    Q = np.asarray(W.T @ (z**2)).ravel()
    ok = m1 > 0
    if np.any(m2[ok] <= 0) or np.any(m2[ok] > m1[ok]**2 * (1 + 1e-7)):
        raise ArithmeticError("Invalid gene LD moments")
    df = m1[ok]**2 / m2[ok]
    x = Q[ok] * m1[ok] / m2[ok]
    logp = np.zeros(len(m1))
    logp[ok] = stats.chi2.logsf(x, df)
    if np.isneginf(logp).any():

        extreme = np.isneginf(logp[ok])
        a, t = df[extreme] / 2, x[extreme] / 2
        logp[np.flatnonzero(ok)[extreme]] = -t + a*np.log(t) + np.log(special.hyperu(1., a+1., t)) - special.gammaln(a)
    if not np.isfinite(logp).all():
        raise ArithmeticError("Invalid log survival probability")
    zv = np.maximum(-special.ndtri_exp(logp), 0.)
    az = np.abs(z)
    meanz = np.divide(W.T @ az, m1, out=np.zeros_like(m1), where=ok)
    maxz = np.zeros_like(m1)
    np.maximum.at(maxz, np.repeat(np.arange(len(m1)), np.diff(W.indptr)), az[W.indices])
    return {f"{key}_{name}": value for key, value in dict(
        tested=ok, m1=m1, m2=m2, Q=Q, p=np.exp(np.maximum(logp, -744.)), logp=logp,
        z=zv, meanz=meanz, maxz=maxz,
    ).items()}

def scan(Z, kept, total, y, X, lam, U):
    lam = np.maximum(lam, 0.)
    yr, xr = U.T @ y, U.T @ X
    vc = _stats.reml_delta(yr, xr, lam)
    w = 1 / np.sqrt(lam + vc["delta"])
    Q, R = np.linalg.qr(xr * w[:, None], mode="reduced")
    if np.linalg.matrix_rank(R) != X.shape[1]:
        raise ValueError("Rank deficient covariate matrix")
    yr *= w
    yr -= Q @ (Q.T @ yr)
    syy = yr @ yr
    dof = len(y) - X.shape[1] - 1
    beta = np.zeros(total)
    t = np.zeros(total)
    tested = np.zeros(total, bool)
    for s in range(0, len(Z), 2048):
        idx = kept[s:s+2048]
        block = (U.T @ Z[s:s+2048].T) * w[:, None]
        ss0 = np.einsum("ij,ij->j", block, block)
        block -= Q @ (Q.T @ block)
        sxx = np.einsum("ij,ij->j", block, block)
        sxy = block.T @ yr
        ok = sxx > np.maximum(1e-8, 1e-12 * ss0)
        tested[idx] = ok
        b = np.divide(sxy, sxx, out=np.zeros_like(sxy), where=ok)
        rss = np.maximum(syy - b*sxy, 1e-300)
        beta[idx] = b
        t[idx[ok]] = b[ok] * np.sqrt(sxx[ok] * dof / rss[ok])
    raw = np.zeros(total)
    raw[tested] = t_to_z(t[tested], dof)
    lamgc = float(np.median(raw[tested]**2) / stats.chi2.ppf(.5, 1))
    z = raw / np.sqrt(lamgc) if lamgc > 1.05 else raw
    return dict(tested_snp=tested, z_snp=z, z_snp_raw=raw, beta_snp=beta), dict(
        h2=float(vc["h2"]), lambda_gc=lamgc, delta=float(vc["delta"]), source="refit")

def verified_grin_snapshot(tr, kept, n, m):
    old = EXP / "v2"
    path = old / f"artifacts/gwas/grin/gwas_{tr}.npz"
    summary = json.loads((old / "results/dual_gwas_summary.json").read_text())["grin"][tr]
    with np.load(path) as archive:
        data = {k: archive[k].astype(np.float64) for k in ("z_snp", "z_snp_raw", "beta_snp")}
    tested = np.zeros(m, bool)
    tested[kept] = True
    raw = data["z_snp_raw"]
    if summary["n_samples"] != n or not all(a.shape == (m,) and np.isfinite(a).all() for a in data.values()):
        raise ValueError(f"Invalid v2 GRIN scan: {tr}")

    if not np.array_equal((raw != 0) | (data["beta_snp"] != 0), tested):
        raise ValueError(f"SNP QC disagrees with archived GRIN scan: {tr}")
    lg = float(np.median(raw[tested]**2) / stats.chi2.ppf(.5, 1))
    if not (np.isclose(lg, summary["lambda_gc"], rtol=1e-6)
            and np.isclose(np.abs(raw).max(), summary["max_snp_z"], rtol=1e-6)
            and np.array_equal(raw, data["z_snp"])):
        raise ValueError(f"GRIN summary does not match raw SNP z: {tr}")
    data["tested_snp"] = tested
    return data, dict(h2=summary["h2"], lambda_gc=lg, source="v2_snp_only",
                      archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def nam_maps():
    snps = pd.read_csv(NAM / "snps_29k_lifted.tsv.gz", sep="\t")
    ref = pd.read_csv(ANCH / "soynam29k_lifted_a4.tsv.gz", sep="\t")
    if not snps.equals(ref.loc[ref.pos_a4 > 0].reset_index(drop=True)):
        raise ValueError("SoyNAM marker order mismatch")
    gt = gene_table()
    if not np.array_equal(gt.idx, np.arange(len(gt))):
        raise ValueError("Unexpected gene universe order")
    chrom = snps.chrom_a2.to_numpy()
    pos = snps.pos_a4.to_numpy()
    nearest = np.full(len(pos), -1, dtype=int)
    best = np.full(len(pos), np.inf)
    ix, jx = [], []
    for c, group in gt.groupby("chrom"):
        rows = np.flatnonzero(chrom == c)
        if not len(rows):
            continue
        rows = rows[np.argsort(pos[rows])]
        p = pos[rows]
        starts, ends = group.start.to_numpy(), group.end.to_numpy()
        low = np.searchsorted(p, starts-100_000)
        high = np.searchsorted(p, ends+100_000, side="right")
        for g, a, b, lo, hi in zip(group.idx, starts, ends, low, high):
            if lo == hi:
                continue
            d = np.maximum(0, np.maximum(a - p[lo:hi], p[lo:hi] - b))
            r = rows[lo:hi]
            upd = d < best[r]
            best[r[upd]] = d[upd]
            nearest[r[upd]] = g
            core = r[d <= 20_000]
            ix.extend(core)
            jx.extend([g] * len(core))
    use = np.flatnonzero(nearest >= 0)
    shape = (len(pos), len(gt))
    return (sparse.csc_matrix((np.ones(len(ix)), (ix, jx)), shape=shape),
            sparse.csc_matrix((np.ones(len(use)), (use, nearest[use])), shape=shape))

def run(pop, reuse=False):
    is_nam = pop == "soynam"
    dest = ART / "gwas" / pop
    dest.mkdir(parents=True, exist_ok=True)
    if is_nam:
        Wwin, Wnear = nam_maps()
        ids = np.asarray((NAM / "ril_ids.txt").read_text().splitlines())
        dosage = np.load(NAM / "geno_29k_lifted.npy", mmap_mode="r").T
        anchor = "soynam29k"
    else:
        Wwin, Wnear = [sparse.load_npz(ANCH / f"grin50k_anchor_{t}.npz") for t in ("window", "nearest")]
        ids = np.asarray(grin_geno.samples())
        dosage = grin_geno.dosage()
        anchor = "grin50k"
    if len(ids) != dosage.shape[1] or Wwin.shape[0] != dosage.shape[0]:
        raise ValueError("Genotype/marker dimension mismatch")
    prev, Z, U = None, None, None
    result = {}
    for tr in NAM_TRAITS if is_nam else GRIN_TRAITS:
        if is_nam:
            df = pd.read_csv(NAM / f"soynam_mean_{tr}.csv.gz").sort_values("ril_idx")
            idx = df.ril_idx.to_numpy(int)
            obs = df.ril_id.to_numpy()
            y = df.y_adj.to_numpy(float)
            X = pd.get_dummies(df.fam_no, dtype=np.float64).values
        else:
            df = pd.read_csv(EXP / f"artifacts/pheno_mean_{tr}.csv.gz").dropna(subset=["y", "gidx"]).sort_values("gidx")
            idx = df.gidx.to_numpy(int)
            obs = df.acc.to_numpy()
            y = df.y.to_numpy(float)
            X = np.column_stack([np.ones(len(y)), grin_geno.pcs()[idx, :5]])
        if not (len(np.unique(idx)) == len(idx) and np.array_equal(ids[idx], obs) and np.isfinite(y).all()):
            raise ValueError(f"Sample alignment failed: {pop} {tr}")
        log(f"{pop} {tr} n={len(idx)} fixed effects={X.shape[1]}")
        if not np.array_equal(idx, prev):
            Z, U = None, None
            Z, kept = genotype_qc(dosage, idx, .85 if is_nam else .90)
            if is_nam or not reuse:
                if is_nam:
                    K = (Z.T @ Z).astype(np.float64)
                    K /= np.mean(np.diag(K))
                    np.save(NAM / f"grm_{len(idx)}.npy", K.astype(np.float32))
                else:
                    K = grin_geno.grm_sub(idx)
                lam, U = linalg.eigh(K, check_finite=False, driver="evd", overwrite_a=True)
                del K
                if is_nam:
                    np.savez(NAM / f"grm_eig_{len(idx)}.npz", lam=lam, U=U.astype(np.float32), ril_idx=idx)
            prev = idx
        if reuse and not is_nam:
            out, meta = verified_grin_snapshot(tr, kept, len(idx), len(dosage))
        else:
            out, meta = scan(Z, kept, len(dosage), y, X, lam, U)
        tested = out["tested_snp"]
        rows = np.flatnonzero(tested)
        a = "all" if is_nam else TRAIT_CTX[tr]
        Wh = sparse.load_npz(ANCH / f"{anchor}_anchor_{a}.npz")
        mixed = (np.asarray(Wh[~tested].sum(axis=0)).ravel() > 0) & (np.asarray(Wh[tested].sum(axis=0)).ravel() > 0)
        hw, win, near = [w[rows].tocsc().astype(np.float64) for w in (Wh, Wwin, Wnear)]
        z = out["z_snp"][rows]
        r2 = local_r2(Z if np.array_equal(rows, kept) else Z[tested[kept]], (hw, win))
        out.update(gene_stats(z, hw, r2, "hcaf"))
        out.update(gene_stats(z, win, r2, "win"))
        mx = np.zeros(near.shape[1])
        np.maximum.at(mx, np.repeat(np.arange(len(mx)), np.diff(near.indptr)), np.abs(z[near.indices]))
        out.update(maxz_near=mx, tested_near=np.diff(near.indptr) > 0, sample_idx=idx)
        meta.update(n_samples=len(idx), n_qc_snps=len(kept), n_tested_snps=len(rows),
                    max_snp_z=float(np.max(np.abs(z))), n_genes_z_gt_4=int((out["z_hcaf"]>4.).sum()),
                    n_tested_hcaf=int(out["tested_hcaf"].sum()), mixed_qc_genes=int(mixed.sum()),
                    n_tested_win=int(out["tested_win"].sum()), n_tested_near=int(out["tested_near"].sum()))
        result[tr] = meta
        target = dest / f"gwas_{tr}.npz"
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **out)
        temp.replace(target)
        log(f"  {meta}")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("population", choices=("all", "grin", "soynam"), default="all", nargs="?")
    ap.add_argument("--reuse-v2-grin", action="store_true", help="Reuse verified SNP-level GRIN statistics only")
    args = ap.parse_args()
    path = RES / "dual_gwas_summary.json"
    res = {}
    for pop in ("grin", "soynam"):
        if args.population in ("all", pop):
            res[pop] = run(pop, reuse=args.reuse_v2_grin)
        elif path.exists():
            other = json.loads(path.read_text()).get(pop, {})
            if other and all("n_tested_snps" in d for d in other.values()):
                res[pop] = other
    dump_json(path, res)
    log(f"Completed v3 EMMAX / gene tests: {args.population}")

if __name__ == "__main__":
    main()
