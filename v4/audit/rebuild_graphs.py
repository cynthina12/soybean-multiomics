from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, CONTEXTS, FUSION, VIEWS, log
from v4.common.graph import gene_ids, load_graph
from v4.m1_fusion import step2_multimodal_fusion as fusion
from v4.m1_fusion.preserve import protect, evidence

def main():
    which = ART / "m1"
    n = len(gene_ids())
    views = {v: sparse.load_npz(which / f"raw_views/{v}.npz").astype("f").astype("d").tocsr() for v in VIEWS}
    probs = fusion.calibrate_view_probabilities(views)
    pi, info = fusion.compute_lovo_reliability(probs)
    np.testing.assert_array_equal(pi.astype("f"), np.load(which / "pi_hcaf.npy"))
    base = fusion.fuse_hcaf_noisy_or(probs, pi, info["lovo_edge_support"], prune_k=65)
    extra, _ = evidence(views, pi, info["lovo_edge_support"])
    with np.load(FUSION / "cell_profiles.npz", allow_pickle=True) as cp:
        sc = np.log1p(np.nan_to_num(cp["values"].astype(float)))
        sc_names = [str(k) for k in cp["states"]]
    with np.load(which / "gene_epi_137states.npz", allow_pickle=True) as data:
        atac = data["atac"]
        atac_names = [str(k) for k in data["states"]]
    all_expr = fusion.load_bulk_context_expr("all", n)
    for ctx in CONTEXTS:
        profile, has, mean = all_expr if ctx == "all" else fusion.load_bulk_context_expr(ctx, n)
        g, mm = fusion.multimodal_context_activity(ctx, mean, all_expr[2], sc, sc_names, atac, atac_names)
        np.testing.assert_array_equal(g.astype("f"), np.load(which / f"g_activity_{ctx}.npy"))
        graph = fusion.apply_context_gating(base, g, profile, has, mm, ctx)
        for name, a in [("consensus", graph), ("hcaf", protect(graph, extra))]:
            other = load_graph(name, ctx)
            assert (a.astype("f") != other).nnz == 0, (name, ctx)
            log(ctx, name, a.nnz // 2, "edges, identical archived weights")

if __name__ == "__main__":
    main()
