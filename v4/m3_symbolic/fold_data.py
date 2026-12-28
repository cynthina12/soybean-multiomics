from __future__ import annotations
import hashlib
import numpy as np
from scipy import linalg, sparse
from v4.common.config import ART, GENO, SEED, log

CACHE = ART / "m3" / "cache"

def train_stats(raw, train, call):
    n = len(train)
    means = np.zeros(raw.shape[1], dtype=np.float64)
    keep = np.zeros(raw.shape[1], dtype=bool)
    for j in range(0, raw.shape[1], 2048):
        s = slice(j, j + 2048)
        x = raw[train, s]
        obs = x >= 0
        cnt = obs.sum(axis=0)
        sums = x.sum(axis=0, where=obs, dtype=np.int64)
        ss = (x * x).sum(axis=0, where=obs, dtype=np.int64)
        means[s] = m = sums / np.maximum(cnt, 1)
        keep[s] = (cnt >= call * n) & (m >= 0.02) & (m <= 1.98) & (ss * cnt > sums * sums)
    return means, keep

def prepare_grin_cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    raw = np.load(GENO / "dosage.npy", mmap_mode="r").T
    _, mask = train_stats(raw, np.arange(len(raw)), 0.90)
    log("Precomputing raw integer GRIN products", mask.sum())
    r = raw[:, mask].astype(np.float32, order="F")
    r -= 1
    r[r < -1] = 0
    prod = r @ r.T
    (CACHE / "base_mask.npy").unlink(missing_ok=True)
    np.save(CACHE / "grin_gram.npy", prod)
    np.save(CACHE / "base_mask.npy", mask)
    log("Cached", prod.shape)

def _grin_kernel(raw, means, keep, source_idx):

    ref = np.load(CACHE / "base_mask.npy")
    gram = np.load(CACHE / "grin_gram.npy", mmap_mode="r")
    k = gram[np.ix_(source_idx, source_idx)]
    for cols, sign in [(keep & ~ref, 1), (~keep & ref, -1)]:
        if cols.any():
            d = raw[:, cols].astype("f")
            d -= 1
            d[d < -1] = 0
            k += sign * (d @ d.T)
    del gram
    idx = np.flatnonzero(keep)
    s = means[idx] - 1.0

    off = np.zeros(len(raw))
    ix = np.flatnonzero((raw < 0).any(axis=1))
    updates = np.zeros((len(ix), len(raw)), dtype="f")
    for j in range(0, len(idx), 3072):
        c = idx[j : j + 3072]
        sc = s[j : j + 3072]
        r = raw[:, c].astype("f")
        r -= 1.0
        missing = r[ix] < -1.0
        r[r < -1.0] = 0.0
        if missing.any():
            delta = sparse.csr_matrix(missing * sc.astype("f"))
            updates += delta @ np.ascontiguousarray(r.T)
            updates[:, ix] += 0.5 * (delta @ delta.T).toarray()
            off[ix] += delta @ sc
        off += r.T.astype("d").T @ sc
    if len(ix):
        k[ix] += updates
        k[:, ix] += updates.T
    off -= (s @ s) / 2.0
    for j in range(0, len(raw), 512):
        k[j : j + 512] = k[j : j + 512].astype("d") - off[j : j + 512, None] - off[None, :]
    return k

def vanraden(raw, means, keep, source_idx=None):
    if not np.any(keep):
        raise ValueError("No usable markers")
    scale = (means[keep] * (1 - means[keep] / 2)).sum()
    products = (CACHE / "base_mask.npy", CACHE / "grin_gram.npy")
    if source_idx is not None and all(
        a.exists() and a.stat().st_mtime_ns >= (GENO / "dosage.npy").stat().st_mtime_ns for a in products
    ):
        k = _grin_kernel(raw, means, keep, source_idx)
    else:
        r = raw[:, keep].astype("f")
        miss = r < 0
        r -= means[keep].astype("f")
        r[miss] = 0
        k = r @ r.T
    k /= scale

    probe = np.unique(
        np.r_[
            np.arange(min(4, len(raw))),
            np.linspace(0, len(raw) - 1, 16, dtype=int),
            np.argsort((raw < 0).sum(axis=1))[-4:],
        ]
    )
    v = raw[probe][:, keep].astype("d")
    v = np.where(v < 0, 0.0, v - means[keep])
    np.testing.assert_allclose(k[np.ix_(probe, probe)], v @ v.T / scale, atol=1.5e-5, rtol=1.0e-5)
    k.flat[:: len(k) + 1] += 1.0e-4
    return k

def train_pcs(K, train):

    kr = K[np.ix_(train, train)]
    rng = np.random.default_rng(SEED)
    q = rng.standard_normal((len(kr), 20), dtype=np.float32)
    for _ in range(3):
        q, _ = linalg.qr(kr @ q, mode="economic")
    _, v = linalg.eigh(q.T @ (kr @ q))
    return (q @ v[:, -10:]).astype("d")

def adjusted_scores(raw, train, y, cov, means, keep):
    q = linalg.orth(np.column_stack((np.ones(len(y)), cov)))
    yr = y - q @ (q.T @ y)
    ss = yr @ yr
    out = np.zeros(raw.shape[1])
    df = len(y) - q.shape[1] - 1
    assert ss > 0 and df > 0 and len(train) == len(y)
    q = q.astype("f")
    for j in range(0, raw.shape[1], 1536):
        c = np.arange(j, min(j + 1536, raw.shape[1]))
        c = c[keep[c]]
        x = raw[np.ix_(train, c)].astype("f")
        missing = x < 0
        x -= means[c].astype("f")
        x[missing] = 0
        x -= q @ (q.T @ x)
        sx = np.einsum("ij,ij->j", x, x, dtype="d")
        xy = (x.T @ yr.astype("f")).astype("d")
        r2 = np.minimum(xy**2 / (ss * np.maximum(sx, 1e-12)), 1.0 - 1.0e-9)
        out[c] = np.where(sx > 1.0e-6, np.sign(xy) * np.sqrt(df * r2 / (1 - r2)), 0.0)
    return out

def impute_cols(raw, means, cols):
    x = raw[:, cols]
    return np.where(x < 0, means[cols][None, :], x)

def soynam_kernel(raw, train, means, keep):
    import fcntl

    h = hashlib.sha256()
    for a in (train, means, keep):
        h.update(a.tobytes())
    h.update(str((ART / "soynam" / "geno_29k_lifted.npy").stat().st_mtime_ns).encode())
    prefix = CACHE / ("nam_" + h.hexdigest()[:20])
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(str(prefix) + ".lock", "a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not prefix.with_suffix(".ok").exists():
            k = vanraden(raw, means, keep)
            np.save(str(prefix) + "_K.npy", k)
            if len(train) <= 4500:
                w, v = linalg.eigh(k[np.ix_(train, train)].astype("d"), driver="evd")
                np.save(str(prefix) + "_w.npy", np.maximum(0.0, w))
                np.save(str(prefix) + "_v.npy", v)
            prefix.with_suffix(".ok").touch()

    def read(kind):
        return np.load(str(prefix) + "_" + kind + ".npy", mmap_mode="r")

    return read("K"), (read("w"), read("v")) if len(train) <= 4500 else None

def prepare_soynam_cache():
    import pandas as pd

    raw = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")
    df = pd.read_csv(ART / "soynam/soynam_cv_splits.csv").sort_values("ril_idx")
    for key in ("fold_s1_ril", "fold_s2_fam", "all"):
        for i in range(1 if key == "all" else 5):
            t = df if key == "all" else df[df[key] != i]
            train = t.ril_idx.to_numpy(dtype=int)
            means, keep = train_stats(raw, train, 0.85)
            soynam_kernel(raw, train, means, keep)
            log(key, i, len(train), keep.sum())

if __name__ == "__main__":
    prepare_grin_cache()
    prepare_soynam_cache()

def cached_grin(raw, means, keep, ids):
    import fcntl

    h = hashlib.sha256()
    for a in (means, keep, ids):
        h.update(a.tobytes())
    h.update(str((GENO / "dosage.npy").stat().st_mtime_ns).encode())
    prefix = CACHE / ("K_grin_" + h.hexdigest()[:24])
    CACHE.mkdir(exist_ok=True, parents=True)
    f = prefix.with_suffix(".npy")
    with open(prefix.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not f.exists():
            K = vanraden(raw, means, keep, ids)
            tmp = prefix.with_suffix(".part.npy")
            np.save(tmp, K)
            tmp.replace(f)
    return np.load(f, mmap_mode="r")
