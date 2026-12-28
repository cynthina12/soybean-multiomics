from functools import lru_cache
import numpy as np

@lru_cache(128)
def curves(n):
    ix = np.arange(1, n + 1, dtype=float)
    return np.r_[0.0, np.cumsum(1 / ix)], np.r_[0.0, np.cumsum(1 / np.log2(ix + 1))]

def measures(left, right, n):
    if len(left) == 0:
        raise ValueError("empty query")
    harm, discount = curves(n)
    start, first, count = np.unique(left, return_index=True, return_counts=True)
    end = right[first]
    width = end - start
    assert (width >= count).all() and (end <= n).all()
    h = np.cumsum(count) - count
    frac = count / width
    slope = (count - 1) / np.maximum(width - 1, 1)

    ap = (frac * ((h + 1 - (start + 1) * slope) * (harm[end] - harm[start]) + slope * width)).sum() / len(
        left
    )
    ans = dict(
        ap=float(ap), mean_reciprocal_gene_rank=float((frac * (harm[end] - harm[start])).sum() / len(left))
    )
    if count[0] == 1:
        first_rr = (harm[end[0]] - harm[start[0]]) / width[0]
    else:
        j = np.arange(width[0] - count[0] + 1)
        prob = frac[0] * np.cumprod(np.r_[1.0, (width[0] - count[0] - j[:-1]) / (width[0] - 1 - j[:-1])])
        first_rr = (prob / (start[0] + 1 + j)).sum()
    ans["first_rr"] = float(first_rr)
    for k in (20, 50):
        gain = discount[np.minimum(k, end)] - discount[np.minimum(k, start)]
        ans[f"ndcg{k}"] = float((frac * gain).sum() / discount[min(k, len(left))])
        ans[f"expected_hits{k}"] = float((frac * np.maximum(0, np.minimum(k, end) - start)).sum())
        take = min(width[0], max(0, k - start[0]))
        ans[f"hit{k}"] = (
            1.0 - float(np.prod(1.0 - count[0] / (width[0] - np.arange(take))))
            if take <= width[0] - count[0]
            else 1.0
        )
    return ans

def rank_scores(scores, relevant):
    scores = np.asarray(scores)
    ordered = np.sort(-scores)
    return measures(
        np.searchsorted(ordered, -scores[relevant], side="left"),
        np.searchsorted(ordered, -scores[relevant], side="right"),
        len(scores),
    )
