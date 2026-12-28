import numpy as np
import pandas as pd
from scipy import sparse, special, stats
from v4.common.config import ART
from v4.common.graph import gene_table

ANCH = ART / "m1/anchor"
NAM = ART / "soynam"

def genotype_qc(dosage, idx, min_call):
    m = dosage.shape[0]
    n = len(idx)
    Z = np.empty((m, n), dtype=np.float32)
    keep = np.zeros(m, bool)
    j = 0
    for s in range(0, m, 512):

        x = np.take(dosage[s : s + 512], idx, axis=1).astype(np.float32)
        miss = x < 0
        nc = n - miss.sum(axis=1)
        x[miss] = 0
        mu = x.sum(axis=1) / np.maximum(nc, 1)
        x -= mu[:, None]
        x[miss] = 0
        sd = np.sqrt((x * x).sum(axis=1) / np.maximum(nc - 1, 1))
        af = mu / 2
        ok = (nc / n >= min_call) & (np.minimum(af, 1 - af) >= 0.01) & (sd > 1e-6)
        k = ok.sum()
        Z[j : j + k] = x[ok] / sd[ok, None]
        keep[s : s + len(x)] = ok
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
    sq = sparse.csr_matrix((np.minimum(vals**2, 1.0), (i, j)), shape=pair.shape)
    sq = sq + sq.T
    sq.setdiag(1.0)
    return sq

def t_to_z(t, dof):
    logp = stats.t.logsf(np.abs(t), dof)
    huge = np.isneginf(logp)
    if huge.any():

        a = dof / 2.0
        logx = -np.logaddexp(0.0, 2 * np.log(np.abs(t[huge])) - np.log(dof))
        logp[huge] = (
            a * logx
            - np.log(2 * a)
            - special.betaln(a, 0.5)
            + np.log(special.hyp2f1(a, 0.5, a + 1.0, np.exp(logx)))
        )
    z = -np.sign(t) * special.ndtri_exp(logp)
    if not np.isfinite(z).all():
        raise ArithmeticError("Invalid EMMAX z statistic")
    return z

def gene_stats(z, W, r2, name):
    m1 = np.asarray(W.sum(axis=0)).ravel()
    m2 = np.asarray(W.multiply(r2 @ W).sum(axis=0)).ravel()
    Q = np.asarray(W.T @ (z**2)).ravel()
    ok = m1 > 0
    if np.any(m2[ok] <= 0) or np.any(m2[ok] > m1[ok] ** 2 * (1 + 1e-7)):
        raise ArithmeticError("Invalid gene LD moments")
    df = m1[ok] ** 2 / m2[ok]
    x = Q[ok] * m1[ok] / m2[ok]
    logp = np.zeros(len(m1))
    logp[ok] = stats.chi2.logsf(x, df)
    if np.isneginf(logp).any():

        extreme = np.isneginf(logp[ok])
        a, t = df[extreme] / 2, x[extreme] / 2
        logp[np.flatnonzero(ok)[extreme]] = (
            -t + a * np.log(t) + np.log(special.hyperu(1.0, a + 1.0, t)) - special.gammaln(a)
        )
    if not np.isfinite(logp).all():
        raise ArithmeticError("Invalid log survival probability")
    zv = np.maximum(-special.ndtri_exp(logp), 0.0)
    az = np.abs(z)
    meanz = np.divide(W.T @ az, m1, out=np.zeros_like(m1), where=ok)
    maxz = np.zeros_like(m1)
    np.maximum.at(maxz, np.repeat(np.arange(len(m1)), np.diff(W.indptr)), az[W.indices])
    return {
        f"{key}_{name}": value
        for key, value in dict(
            tested=ok,
            m1=m1,
            m2=m2,
            Q=Q,
            p=np.exp(np.maximum(logp, -744.0)),
            logp=logp,
            z=zv,
            meanz=meanz,
            maxz=maxz,
        ).items()
    }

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
        low = np.searchsorted(p, starts - 100_000)
        high = np.searchsorted(p, ends + 100_000, side="right")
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
    return (
        sparse.csc_matrix((np.ones(len(ix)), (ix, jx)), shape=shape),
        sparse.csc_matrix((np.ones(len(use)), (use, nearest[use])), shape=shape),
    )
