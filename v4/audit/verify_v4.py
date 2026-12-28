import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES, EXP, CONTEXTS
from v4.common.graph import load_graph
from v4.m2_ranking.loci import anchor
from v4.m3_symbolic.shortlist import combined_pool
from v4.m2_ranking.m2_ld_tcr import GRIN_TRAITS, NAM_TRAITS, TRAIT_CTX
from v4.m3_symbolic.scan import fingerprint

def network():
    for context in CONTEXTS:
        g = load_graph("hcaf", context)
        a = load_graph("consensus", context)
        ref = sparse.load_npz(EXP / f"v3/artifacts/m1/graphs/hcaf__{context}.npz")
        assert (a != ref).nnz == 0, context
        assert (g != g.T).nnz == 0 and np.all(np.isfinite(g.data)) and g.data.min() > 0
        assert not np.any(g.diagonal())
        assert g.nnz == ref.nnz
        np.testing.assert_array_equal(g.getnnz(1) > 0, ref.getnnz(1) > 0)
        print("degree budget", context, g.nnz // 2, "active", np.count_nonzero(g.getnnz(1)))
    assert all(
        (ART / "m1/graphs" / f"{v}__all.npz").exists()
        for v in ["bulk_only", "ppi_only", "snf", "legacy_adaptive", "equal"]
    )
    print("Network invariants OK")

def panels():
    scores = []
    baseline = []
    for p, traits in [("grin", GRIN_TRAITS), ("soynam", NAM_TRAITS)]:
        summary = pd.read_csv(RES / f"m3_{p}_checks.csv")
        equations = json.loads((RES / f"m3_{p}_equations.json").read_text())
        for trait in traits:
            eq = equations[trait]
            stem = ART / f"m3/{p}/{trait}"
            w = anchor(p, TRAIT_CTX[trait])
            with (
                np.load(ART / f"m2/scores_{p}_{trait}.npz") as gene,
                np.load(ART / f"gwas/{p}/gwas_{trait}.npz") as gw,
            ):
                expected, sources = combined_pool(gene, eq["direct_order"], w, gw["z_snp"], gw["tested_snp"])
                assert sources == eq["candidate_sources"]
                assert expected == [k["gene_idx"] for k in eq["dosages"]]
                assert eq["ranking_source"] == f"gwas/{p}/gwas_{trait}.npz"
                assert len(set(eq["ld_groups"])) >= 20
                np.testing.assert_allclose(gene["ld_tcr"], gene["pre_ld"] / gene["ld_penalty"])
            with (
                np.load(stem.with_suffix(".npz")) as saved,
                np.load(EXP / f"v3/artifacts/m3/{p}/{trait}.npz") as old,
            ):
                for key in ["y", "env", "id", "family"] + [k for k in old.files if k.startswith("fold_")]:
                    np.testing.assert_array_equal(saved[key], old[key])
                for key in old.files:
                    if not key.startswith("pred_"):
                        continue
                    prot, method = key[5:].split("__", 1)
                    if method in ["SymGxE", "Poly+SymGxE", "RuleFit_Compact"]:
                        continue
                    a = saved[key]
                    b = old[key]
                    assert np.array_equal(np.isfinite(a), np.isfinite(b))
                    baseline.append(
                        dict(
                            population=p,
                            trait=trait,
                            protocol=prot,
                            method=method,
                            max_abs_change=np.nanmax(np.abs(a - b)),
                            r=np.corrcoef(a[np.isfinite(a)], b[np.isfinite(b)])[0, 1],
                        )
                    )
                for record in summary[(summary.trait == trait) & (summary.protocol != "full")].itertuples():
                    prot = record.protocol
                    f = record.fold
                    fn = f"{prot}_{f}"
                    mask = saved[f"fold_{prot}"] == f
                    train = np.flatnonzero(~mask)
                    inner = saved["conditional_cv_" + fn]
                    numer, denom = inner.sum(axis=0)
                    alpha = float(np.clip(numer / max(denom, 1.0e-12), 0.0, 1.0))
                    np.testing.assert_allclose(alpha, record.increment_weight)
                    start = saved["background_" + prot][mask]
                    end = saved["unshrunk_" + prot][mask]
                    np.testing.assert_allclose(
                        start + alpha * (end - start), saved[f"pred_{prot}__Poly+SymGxE"][mask]
                    )
                    fit = json.loads((ART / f"m3/{p}/{trait}_folds/{fn}.json").read_text())
                    assert len(fit["dosages"]) == 25 and len(set(fit["ld_groups"])) >= 20
                    assert fit["ranking_source"] == f"scans/{p}/{trait}/{fn}.npz"
                    with np.load(ART / fit["ranking_source"]) as g:
                        assert str(g["hash_train"]) == fingerprint(train, saved["y"][train])
                        u = np.unique(saved["id"][train]) if p == "soynam" else train
                        np.testing.assert_array_equal(g["sample_idx"], u)
                        assert np.isfinite(g["z_snp"]).all() and np.isfinite(g["z_hcaf"]).all()
                        assert g["probe_max_error"] < 0.0003
                        assert g["delta"] > 0
                        for dose in fit["dosages"]:
                            assert g["tested_hcaf"][dose["gene_idx"]]
                            for marker in dose["markers"]:
                                j = marker["column"]
                                assert g["tested_snp"][j] and marker["flip"] == (g["z_snp"][j] < 0)
                        scores.append(
                            dict(
                                population=p,
                                trait=trait,
                                protocol=prot,
                                fold=f,
                                train_n=len(u),
                                n_tested=g["tested_snp"].sum(),
                                max_probe_error=float(g["probe_max_error"]),
                                delta=float(g["delta"]),
                                n_remle=int(g["n_remle"]),
                                alpha=alpha,
                                n_groups=len(set(fit["ld_groups"])),
                            )
                        )
            print(p, trait, "candidate and equation provenance OK")
    x = pd.DataFrame(scores)
    assert len(x) == 117
    x.to_csv(RES / "comparison/scan_checks.csv", index=False)
    pd.DataFrame(baseline).to_csv(RES / "comparison/baselines.csv", index=False)
    print(
        "Verified",
        len(x),
        "fold-specific scans and 15 full sample lists. Max t error",
        x.max_probe_error.max(),
    )

if __name__ == "__main__":
    if "network" in sys.argv:
        network()
    if "panels" in sys.argv:
        panels()
