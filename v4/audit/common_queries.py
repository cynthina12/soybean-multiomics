import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import RES, CONTEXTS
from v4.common.graph import load_graph
from v4.m1_fusion.step3_evaluate_fusion import eval_seed_multiomics, eval_libault_14tissue

def main():
    for ctx in CONTEXTS:
        a = load_graph("hcaf", ctx)
        scores = load_graph("expression", ctx)
        assert (scores != scores.T).nnz == 0
        assert a.nnz == scores.nnz == scores.multiply(a).nnz
        assert scores.data.min() > 0 and np.isfinite(scores.data).all()
    rows = []
    for tag, benchmark, func, ctx in [
        ("seed", "2_seed_multiomics", eval_seed_multiomics, "seed"),
        ("atlas", "3_libault_14tissue", eval_libault_14tissue, "all"),
    ]:
        ref = pd.concat(
            [
                pd.read_csv(RES / f"m1_benchmark{benchmark}.csv"),
                pd.read_csv(RES / f"comparison/expression_{tag}.csv"),
            ]
        ).set_index("graph")
        queries = {
            k: None
            for k in [
                ("expression", ctx),
                ("hcaf", ctx),
                ("v3_hcaf", ctx),
                ("bulk_only", "all"),
                ("legacy_adaptive", "all"),
            ]
        }
        check = func(compare=queries).set_index("graph")
        for k, q in queries.items():
            col = list(q.columns) + ["pairs", "genes"]
            model = "__".join(k)
            np.testing.assert_allclose(check.loc[model, col], ref.loc[model, col], atol=1.0e-7)
        for metric in queries["expression", ctx].columns:
            matched = pd.concat({"__".join(k): t[metric] for k, t in queries.items()}, axis=1).dropna()
            for graph, y in matched.items():
                delta = matched["expression__" + ctx] - y
                rows.append(
                    dict(
                        task=tag,
                        metric=metric,
                        graph=graph,
                        n_genes=len(y),
                        mean=y.mean(),
                        expression_query_delta=delta.mean(),
                        wins=(delta > 0).sum(),
                        losses=(delta < 0).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "comparison/expression_matched.csv", index=False)
    print(df.round(6).to_string(index=False))

if __name__ == "__main__":
    main()
