from itertools import permutations, product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.ranking import rank_scores

def brute(s, rel):
    groups = [list(permutations(np.flatnonzero(s == x))) for x in np.unique(s)[::-1]]
    values = []
    for choice in product(*groups):
        order = np.concatenate(choice)
        ranks = np.flatnonzero(rel[order]) + 1
        out = dict(
            ap=(np.arange(1, len(ranks) + 1) / ranks).mean(),
            mean_reciprocal_gene_rank=(1 / ranks).mean(),
            first_rr=1.0 / ranks[0],
        )
        for k in [20, 50]:
            hit = ranks[ranks <= k]
            ideal = 1 / np.log2(np.arange(2, 2 + min(len(ranks), k)))
            out[f"ndcg{k}"] = (1 / np.log2(hit + 1)).sum() / ideal.sum()
            out[f"expected_hits{k}"] = len(hit)
            out[f"hit{k}"] = float(len(hit) > 0)
        values.append(out)
    return {k: np.mean([d[k] for d in values]) for k in values[0]}

def run():
    for offset in [0, 18, 48]:
        for kind in [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 1, 1], [0, 0, 1, 0, 0], [1, 1, 1, 1, 1]]:
            for score in [[1, 1, 1, 1, 1], [2, 2, 1, 1, 1], [3, 2, 1, 0, 0]]:
                s = np.r_[np.arange(offset) + 4, score]
                gold = np.r_[np.zeros(offset), kind].astype(bool)
                ans = rank_scores(s, gold)
                check = brute(s, gold)
                for k, x in ans.items():
                    np.testing.assert_allclose(x, check[k], rtol=0, atol=1.0e-12)
    print("45 exhaustive tie cases, all 9 metrics agree at 1e-12")
    for k in [1, 5, 58]:
        ans = rank_scores(np.zeros(52872), np.arange(k))
        np.testing.assert_allclose(ans["expected_hits50"], k * 50 / 52872, atol=1.0e-12)
    print("Full catalog random ties agree with analytic expectations")

if __name__ == "__main__":
    run()
