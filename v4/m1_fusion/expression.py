from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, FUSION, CONTEXTS, log
from v4.common.graph import load_graph, save_graph, gene_ids
from v4.m1_fusion.step2_multimodal_fusion import load_bulk_context_expr
from v4.m1_fusion.step3_evaluate_fusion import eval_seed_multiomics, eval_libault_14tissue

def single_cell():
    with np.load(FUSION / "cell_profiles.npz", allow_pickle=True) as data:
        assert np.array_equal(data["genes"], gene_ids())
        x = np.log1p(np.nan_to_num(data["values"].astype("d")))
    active = ((x > 0.2).sum(axis=1) >= 2) & (x.std(axis=1) > 0.15)
    x -= x.mean(axis=1, keepdims=True)
    x[~active] = 0
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-10)

def expression_weights(protected, consensus, profiles):

    pairs = sparse.triu(protected, k=1, format="coo")
    r, c = pairs.row, pairs.col
    support = np.asarray(consensus[r, c]).ravel()
    score = (pairs.data + support) * 0.5
    for start in range(0, len(score), 20000):
        sl = slice(start, start + 20000)
        sim = sum(np.einsum("ij,ij->i", x[r[sl]], x[c[sl]]) for x in profiles)
        score[sl] *= np.exp(sim)
    upper = sparse.csr_matrix((score, (r, c)), shape=protected.shape)
    out = upper + upper.T
    assert out.nnz == protected.nnz and out.data.min() > 0
    assert out.multiply(protected).nnz == protected.nnz and (out != out.T).nnz == 0
    return out

def main():
    sc = single_cell()
    global_expr = load_bulk_context_expr("all", len(sc))[0]
    for ctx in CONTEXTS:
        local = global_expr if ctx == "all" else load_bulk_context_expr(ctx, len(sc))[0]
        a = load_graph("hcaf", ctx)
        weights = expression_weights(a, load_graph("consensus", ctx), [global_expr, local, sc])
        save_graph(ART / f"m1/graphs/expression__{ctx}.npz", weights)
        log(ctx, "same undirected edge set", a.nnz // 2)
    eval_seed_multiomics(expression_only=True)
    eval_libault_14tissue(expression_only=True)

if __name__ == "__main__":
    main()
