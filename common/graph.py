from __future__ import annotations

import sqlite3
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse

from .cfg import ART, DB_OMICS

@lru_cache(maxsize=1)
def gene_table() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True)
    df = pd.read_sql("SELECT idx, id, chrom, start, end, strand, at_hit, description FROM gene ORDER BY idx", con)
    con.close()
    return df

@lru_cache(maxsize=1)
def gene_ids():
    return gene_table().id.tolist()

@lru_cache(maxsize=1)
def gene_index():
    return {g: i for i, g in enumerate(gene_ids())}

def symmetrize(A):
    A = sparse.csr_matrix(A, dtype=np.float64)
    A = A.maximum(A.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A

def sym_norm(A):
    A = sparse.csr_matrix(A, dtype=np.float64)
    d = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    D = sparse.diags(inv)
    return (D @ A @ D).tocsr()

def rwr(An, Y, restart=0.35, iters=40):
    Y = np.asarray(Y, dtype=np.float64)
    F = Y.copy()
    for _ in range(iters):
        F = (1 - restart) * (An @ F) + restart * Y
    return F

def save_graph(path, A):
    sparse.save_npz(path, sparse.csr_matrix(A, dtype=np.float32))

@lru_cache(maxsize=32)
def load_graph(name, context):
    return sparse.load_npz(ART / "m1/graphs" / f"{name}__{context}.npz").astype(np.float64).tocsr()

@lru_cache(maxsize=1)
def dap_directed():
    from .cfg import FUSION
    D = sparse.load_npz(FUSION / "dap.npz").tocsr()
    D.data[:] = 1
    return D

@lru_cache(maxsize=1)
def tf_mask():
    return np.asarray(dap_directed().sum(1)).ravel() > 0
