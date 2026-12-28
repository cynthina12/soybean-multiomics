from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import GENO

CHUNK = 4096

@lru_cache(maxsize=1)
def dosage():
    return np.load(GENO / "dosage.npy", mmap_mode="r")

@lru_cache(maxsize=1)
def grm():
    return np.load(GENO / "grm.npy", mmap_mode="r")

@lru_cache(maxsize=1)
def pcs():
    return np.load(GENO / "pcs.npy")

@lru_cache(maxsize=1)
def samples():
    return (GENO / "samples.txt").read_text().split()

@lru_cache(maxsize=1)
def snps() -> pd.DataFrame:
    return pd.read_csv(GENO / "snps.tsv", sep="\t")

def std_geno(cols, rows=None, maf_min=0.01, call_min=0.9):
    G = dosage()
    cols = np.asarray(cols)
    rows = np.arange(G.shape[0]) if rows is None else np.asarray(rows)
    n = len(cols)
    blocks, kept, freq = [], [], []
    for s in range(0, len(rows), CHUNK):
        r = rows[s:s + CHUNK]
        block = G[r[0]:r[-1] + 1] if np.all(np.diff(r) == 1) else G[r]
        g = np.asarray(block)[:, cols].astype(np.float32)
        miss = g < 0
        nc = (~miss).sum(1)
        g[miss] = 0
        mu = g.sum(1) / np.maximum(nc, 1)
        p = mu / 2
        ok = (nc / n >= call_min) & (np.minimum(p, 1 - p) >= maf_min)
        g -= mu[:, None]
        g[miss] = 0
        sd = np.sqrt((g * g).sum(1) / np.maximum(nc - 1, 1))
        ok &= sd > 1e-6
        g = g[ok] / sd[ok, None]
        blocks.append(g.T.copy())
        kept.append(r[ok])
        freq.append(p[ok])
    Z = np.concatenate(blocks, axis=1) if blocks else np.zeros((n, 0), np.float32)
    return Z, np.concatenate(kept), np.concatenate(freq)

def std_pair(cols_tr, cols_te, rows=None, maf_min=0.01, call_min=0.9):
    G = dosage()
    cols_tr = np.asarray(cols_tr); cols_te = np.asarray(cols_te)
    rows = np.arange(G.shape[0]) if rows is None else np.sort(np.asarray(rows))
    allc = np.r_[cols_tr, cols_te]
    ntr = len(cols_tr)
    btr, bte, kept = [], [], []
    for s in range(0, len(rows), CHUNK):
        r = rows[s:s + CHUNK]
        blk = np.asarray(G[r[0]:r[-1] + 1]) if np.all(np.diff(r) == 1) else np.asarray(G[r])
        g = blk[:, allc].astype(np.float32)
        miss = g < 0
        gt, mt = g[:, :ntr], miss[:, :ntr]
        nc = (~mt).sum(1)
        mu = np.where(mt, 0, gt).sum(1) / np.maximum(nc, 1)
        p = mu / 2
        ok = (nc / max(ntr, 1) >= call_min) & (np.minimum(p, 1 - p) >= maf_min)
        g -= mu[:, None]
        g[miss] = 0
        sd = np.sqrt((g[:, :ntr] ** 2).sum(1) / np.maximum(nc - 1, 1))
        ok &= sd > 1e-6
        g = g[ok] / sd[ok, None]
        btr.append(g[:, :ntr].T.copy()); bte.append(g[:, ntr:].T.copy()); kept.append(r[ok])
    return np.concatenate(btr, 1), np.concatenate(bte, 1), np.concatenate(kept)

def grm_sub(idx_a, idx_b=None):
    K = grm()
    a = np.asarray(idx_a)
    b = a if idx_b is None else np.asarray(idx_b)
    order_a = np.argsort(a)
    sub = np.asarray(K[a[order_a]])[:, b].astype(np.float64)
    out = np.empty_like(sub)
    out[order_a] = sub
    return out / 1.9988426730999918
