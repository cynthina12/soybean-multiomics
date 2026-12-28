# 跨染色体多组学网络驱动的基因挖掘方法（LD-TCR / LD-TCR-Set）
from functools import lru_cache
import numpy as np
from scipy import sparse
from common.config import ART, GENO

@lru_cache(maxsize=4)
def anchor(pop, context):
    stem = "soynam29k_anchor_all" if pop == "soynam" else f"grin50k_anchor_{context}"
    return sparse.load_npz(ART / f"m1/anchor/{stem}.npz").tocsc().astype(float)

def marker_representatives(w, z, kept):

    col = np.repeat(np.arange(w.shape[1]), np.diff(w.indptr))
    weight = w.data * z[w.indices] ** 2
    weight[~kept[w.indices]] = -1.0
    mx = np.full(w.shape[1], -1.0)
    np.maximum.at(mx, col, weight)
    use = (weight == mx[col]) & (weight >= 0)
    marker = np.full(w.shape[1], -1, dtype=int)
    np.maximum.at(marker, col[use], w.indices[use])
    return marker

def genotypes(pop, sample, cols):
    if pop == "grin":
        a = np.load(GENO / "dosage.npy", mmap_mode="r")[cols][:, sample]
    else:
        a = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r").T[cols][:, sample]
    code = a.astype("f")
    missing = code < 0
    code[missing] = 0.0
    code -= (code.sum(1) / np.maximum(1, (~missing).sum(1)))[:, None]
    code[missing] = 0.0
    return np.ascontiguousarray(code / np.maximum(1e-6, np.linalg.norm(code, axis=1))[:, None])

def locus_groups(pop, sample, gt, z, direct, source, score):

    src = direct[source]
    n = len(direct)
    key = np.where(src >= 0, src, np.arange(n) + len(z))
    ix = np.unique(np.r_[source[np.argsort(-score, kind="stable")[:2000]], np.flatnonzero(z >= 2.0)])
    ix = ix[direct[ix] >= 0]
    cols, unique_at = np.unique(direct[ix], return_index=True)
    genes = ix[unique_at]
    groups = np.arange(n + max(key) + 1, dtype=int)
    chrom = gt.chrom.to_numpy()[genes]
    pos = ((gt.start.to_numpy() + gt.end.to_numpy()) // 2)[genes]
    for c in np.unique(chrom):
        loc = np.flatnonzero(chrom == c)
        loc = loc[np.argsort(pos[loc])]
        p = pos[loc]
        mat = genotypes(pop, sample, cols[loc])
        assigned = np.zeros(len(loc), bool)
        for j in np.argsort(-z[genes[loc]], kind="stable"):
            if assigned[j]:
                continue
            left, right = np.searchsorted(p, [p[j] - 1500000, p[j] + 1500001])
            cand = np.flatnonzero(~assigned[left:right]) + left
            if len(cand) > 1:
                r = np.einsum("ij,j->i", mat[cand], mat[j])
                cand = cand[r * r >= 0.50]
            assigned[cand] = True
            groups[cols[loc[cand]]] = cols[loc[j]]
    return groups[key]

def prioritize(pop, sample, gt, w, zs, kept, z, zw, base, source, prior, trans):
    marker = marker_representatives(w, zs, kept)
    assert np.array_equal(marker >= 0, np.diff(w[kept].tocsc().indptr) > 0)

    direct = np.maximum(z, zw)
    evidence = base + 0.20 * z + 0.45 * np.maximum(zw - z, 0.0)
    evidence = np.maximum(evidence, 1.65 * direct)
    group = locus_groups(pop, sample, gt, z, marker, source, evidence)
    order = np.argsort(-evidence, kind="stable")
    perm = order[np.argsort(group[order], kind="stable")]
    _, counts = np.unique(group, return_counts=True)
    within = np.empty(len(z), int)
    within[perm] = np.arange(len(z)) - np.repeat(np.cumsum(counts) - counts, counts)

    duplication = np.log2(1 + np.maximum(within - 1, 0))
    penalty = 1.0 + 0.15 * (source != np.arange(len(z))) * np.maximum(1.0 - direct / 3.0, 0.0) * duplication
    score = evidence / penalty
    return dict(
        ld_tcr=score,
        base_score=base,
        pre_ld=evidence,
        source=source,
        ld_group=group,
        within=within,
        marker=marker,
        ld_penalty=penalty,
    )

def gene_pool(score, marker, groups, w, zs, kept, budget=25):

    order = np.argsort(-score, kind="stable")
    first = []
    alt = []
    used = set()
    signatures = set()
    w = w.copy()
    w.data[~kept[w.indices]] = 0.0
    w.eliminate_zeros()
    counts = {}
    for i in order:
        if marker[i] < 0:
            continue
        k = int(groups[i])
        if counts.get(k, 0) >= 2:
            continue
        a, b = w.indptr[i : i + 2]
        idx = w.indices[a:b]
        weights = w.data[a:b] * np.maximum(np.abs(zs[idx]), 0.25)
        top = np.argsort(-weights)[:3]
        sig = tuple(sorted(zip(idx[top], np.round(weights[top] / weights[top].sum(), 9))))
        if sig in signatures:
            continue
        signatures.add(sig)
        counts[k] = counts.get(k, 0) + 1
        (alt if k in used else first).append(int(i))
        used.add(k)
        if len(first) >= budget:
            break
    assert len(first) == budget
    pool = sorted(first + alt[:5], key=lambda i: -score[i])[:budget]
    assert len(set(groups[pool])) >= budget - 5
    return pool
