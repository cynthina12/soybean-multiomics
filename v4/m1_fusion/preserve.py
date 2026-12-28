import numpy as np
from scipy import sparse
from v4.common.graph import sym_norm
from v4.common.config import VIEWS

def evidence(views, pi, precision):

    best = max(precision.values())
    out = sparse.csr_matrix(views[VIEWS[0]].shape)
    priors = {}
    for k, name in enumerate(VIEWS):
        a = views[name].tocsr()
        covered = np.diff(a.indptr) > 0
        if not covered.any():
            continue

        w = (precision[name] / best) ** (len(VIEWS) - 1) / covered.mean() ** 0.75
        priors[name] = float(w)
        relative = np.clip(pi[:, k] / max(pi[covered, k].mean(), 1e-8), 0.5, 2.0)
        d = sparse.diags(relative**0.25)
        out = out + w * (d @ sym_norm(a) @ d)
    return out.tocsr(), priors

def protect(a, extra, strength=1.0):

    mix = (a + strength * extra).tocsr()
    mix = mix.maximum(mix.T).tocsr()
    mix.eliminate_zeros()
    mix.sort_indices()
    pair = sparse.triu(mix, k=1, format="coo")
    budget = a.nnz // 2
    if pair.nnz > budget:
        peak = mix.max(axis=1).toarray().ravel()
        lock = (pair.data >= peak[pair.row]) | (pair.data >= peak[pair.col])
        unlocked = np.flatnonzero(~lock)
        n_drop = pair.nnz - budget
        assert n_drop <= len(unlocked)
        drop = unlocked[np.argpartition(pair.data[unlocked], n_drop - 1)[:n_drop]]
        pair.data[drop] = 0.0
        pair.eliminate_zeros()
    kept = (pair + pair.T).tocsr()
    assert kept.nnz == a.nnz
    assert np.array_equal(kept.getnnz(1) > 0, a.getnnz(1) > 0)
    return sym_norm(kept)
