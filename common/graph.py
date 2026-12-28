from __future__ import annotations

import sqlite3
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .config import ART, DB_OMICS

@lru_cache(maxsize=1)
def gene_table() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True)
    df = pd.read_sql(
        "SELECT idx, id, chrom, start, end, strand, at_hit, description FROM gene ORDER BY idx",
        con,
    )
    con.close()
    return df

@lru_cache(maxsize=1)
def gene_ids() -> list[str]:
    return gene_table()["id"].tolist()

@lru_cache(maxsize=1)
def gene_index() -> dict[str, int]:
    return {g: i for i, g in enumerate(gene_ids())}

def symmetrize(A: sparse.spmatrix) -> sparse.csr_matrix:
    A = sparse.csr_matrix(A, dtype=np.float64)
    A = A.maximum(A.T).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A

def sym_norm(A: sparse.spmatrix) -> sparse.csr_matrix:
    A = sparse.csr_matrix(A, dtype=np.float64)
    d = np.asarray(A.sum(1)).ravel()
    inv = np.divide(1.0, np.sqrt(d), out=np.zeros_like(d), where=d > 0)
    D = sparse.diags(inv)
    return (D @ A @ D).tocsr()

def row_topk(A: sparse.spmatrix, k: int) -> sparse.csr_matrix:
    A = sparse.csr_matrix(A, dtype=np.float64)
    n = A.shape[0]
    indptr = A.indptr
    indices = A.indices
    data = A.data
    rows, cols, vals = [], [], []
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if e <= s:
            continue
        d = data[s:e]
        c = indices[s:e]
        if len(d) > k:
            top = np.argpartition(-d, k)[:k]
            c = c[top]
            d = d[top]
        rows.append(np.full(len(c), i, dtype=np.int32))
        cols.append(c.astype(np.int32))
        vals.append(d)
    if not rows:
        return sparse.csr_matrix(A.shape, dtype=np.float64)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=A.shape,
        dtype=np.float64,
    )

def rwr(An: sparse.spmatrix, Y: np.ndarray, restart: float = 0.35, iters: int = 45) -> np.ndarray:
    Y = np.asarray(Y, dtype=np.float64)
    F = Y.copy()
    for _ in range(iters):
        F = (1.0 - restart) * (An @ F) + restart * Y
    return F

def save_graph(path: Path | str, A: sparse.spmatrix):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, sparse.csr_matrix(A, dtype=np.float32))

def load_graph(name: str, context: str = "all") -> sparse.csr_matrix:
    return sparse.load_npz(ART / "m1/graphs" / f"{name}__{context}.npz").astype(np.float64).tocsr()
