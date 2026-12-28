from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.common.config import (
    ART, ATLAS, CONTEXTS, CONTEXT_ATAC, CONTEXT_SCRNA_PREFIX, DB_OMICS,
    FUSION, GENO, GMHAPMAP, RES, SEED, SOYNAM, dump_json, log,
)
from v3.common.graph import gene_table

M1 = ART / "m1"
ANCHOR = M1 / "anchor"
DATA = ATLAS / "data"
from paths import WORK
AUDIT = WORK / "v3/audit"
AUDIT.mkdir(parents=True, exist_ok=True)

def invalid_constant(value):
    raise ValueError(f"Invalid JSON number {value}")

def read_result(name):
    return json.loads((RES / name).read_text(), parse_constant=invalid_constant)

def check_graphs(gt):
    n = len(gt)
    idx = {g: i for i, g in enumerate(gt.id)}
    with gzip.open(FUSION / "reference.json.gz") as f:
        ref = json.load(f)
    assert list(gt.id) == sorted(ref["genes"])
    raw = sparse.load_npz(M1 / "dap_directed_tf_target.npz").tocoo()
    assert np.all(raw.data == 1)
    directed_keys = set(raw.row.astype(np.int64) * n + raw.col)
    observed = 0
    with gzip.open(DATA / "regulation/evidence_components.tsv.gz", "rt") as f:
        columns = next(f).split()
        score_col = columns.index("SoyDAP")
        for line in f:
            fields = line.split("\t")
            if float(fields[score_col]) <= 0 or fields[0] not in idx or fields[1] not in idx:
                continue
            directed_keys.remove(idx[fields[0]] * n + idx[fields[1]])
            observed += 1
    assert not directed_keys
    old = sparse.load_npz(FUSION / "dap.npz")
    old_tf = old.getnnz(axis=1) > 0
    tf = raw.getnnz(axis=1) > 0
    fusion = read_result("m1_fusion_summary.json")
    assert fusion["soydap_edge_count"] == observed
    assert fusion["soydap_tf_count"] == tf.sum()
    dap = dict(links=observed, tf=tf.sum(), self_links=np.sum(raw.row == raw.col),
               old_symmetric_nonempty_rows=old_tf.sum(), target_only_rows=np.sum(old_tf & ~tf))
    log("SoyDAP direct comparison", dap)

    ppi = sparse.triu(sparse.load_npz(M1 / "raw_views/ppi.npz"), k=1).tocoo()
    flags = dict.fromkeys(ppi.row.astype(np.int64) * n + ppi.col, 0)
    mapping = pd.read_csv(DATA / "protein/mapping.tsv.gz", sep="\t", usecols=["string_id", "normalized_id"])
    protein = {sid: idx.get(g, idx.get(ref["a2_to_a4"].get(g))) for sid, g in
               zip(mapping.string_id, mapping.normalized_id)}
    with gzip.open(DATA / "protein/raw/3847.protein.physical.links.full.v12.5.txt.gz", "rt") as f:
        header = next(f).split()
        exp, transfer = header.index("experiments"), header.index("experiments_transferred")
        for line in f:
            fields = line.split()
            if fields[exp] == fields[transfer] == "0":
                continue
            u, v = protein.get(fields[0]), protein.get(fields[1])
            if u is None or v is None or u >= v:
                continue
            key = u * n + v
            if key in flags:
                flags[key] |= int(int(fields[exp]) > 0) + 2 * int(int(fields[transfer]) > 0)
    counts = Counter(flags.values())
    ppi_sources = dict(retained=ppi.nnz, direct_only=counts[1], transferred_only=counts[2],
                       both=counts[3], unresolved=counts[0])
    log("STRING physical experimental channels", ppi_sources)
    assert counts[0] == 0

    with np.load(FUSION / "cell_profiles.npz", allow_pickle=True) as cp:
        assert np.array_equal(cp["genes"], gt.id)
        scrna = list(map(str, cp["states"]))
    with np.load(M1 / "gene_epi_137states.npz", allow_pickle=True) as epi:
        atac = list(map(str, epi["states"]))
        assert epi["atac"].shape == (n, len(atac))
    raw_states = []
    for path in sorted((DATA / "epigenomics/raw").glob("GSE270392_Gm_atlas_*_ACR_4cpm_cellstates_counts.txt.gz")):
        tissue = path.name.split("Gm_atlas_")[1].split("_ACR_")[0]
        with gzip.open(path, "rt") as f:
            states = next(f).rstrip("\n").split("\t")
            assert len(states) + 1 == len(next(f).rstrip("\n").split("\t"))
            raw_states.extend(f"{tissue}|{s}" for s in states)
    assert raw_states == atac
    states = {}
    for c in CONTEXTS:
        states[c] = dict(
            sc_atac=sum(s.startswith(tuple(t + "|" for t in CONTEXT_ATAC[c])) for s in atac),
            sc_rna=sum(s.startswith(CONTEXT_SCRNA_PREFIX[c]) for s in scrna),
        )
        assert min(states[c].values()) > 0
    assert fusion["sc_rna_states"] == len(scrna)
    assert fusion["sc_atac_states"] == len(atac)

    graphs = {}
    for path in sorted((M1 / "graphs").glob("*.npz")):
        A = sparse.load_npz(path)
        assert A.shape == (n, n) and np.all(np.isfinite(A.data)) and A.data.min() >= 0
        assert not A.diagonal().any() and np.max(np.abs((A-A.T).data), initial=0.) < 1e-6
        graphs[path.stem] = dict(edges=A.nnz // 2, active_genes=np.count_nonzero(A.getnnz(1)))
    assert len(graphs) == 14
    for c in CONTEXTS:
        assert graphs["hcaf__" + c] == fusion["contexts"][c]
        activity = np.load(M1 / f"g_activity_{c}.npy")
        assert activity.shape == (n,) and np.all((0 <= activity) & (activity <= 1))
        features = np.load(M1 / f"Z_{c}.npy")
        assert features.shape[0] == n and np.isfinite(features).all()
    pi = np.load(M1 / "pi_hcaf.npy")
    assert np.all(pi >= 0)
    np.testing.assert_allclose(pi.sum(1), np.any(pi > 0, axis=1), atol=2e-7)
    log("Graph coverage and source dimensions", states)
    return dict(soydap=dap, ppi=ppi_sources, states=states, graphs=graphs)

def features(dose, weights):
    n = dose.shape[1]
    G = np.zeros((weights.shape[1], n))
    raw = np.zeros((n, n))
    for i in range(0, len(dose), 4000):
        X = dose[i:i + 4000].astype(float)
        observed = X >= 0
        X[~observed] = 0
        X -= X.sum(1, keepdims=True) / np.maximum(1, observed.sum(1, keepdims=True))
        X[~observed] = 0
        sd = np.sqrt(np.sum(X * X, axis=1, keepdims=True) / n)
        X /= np.where(sd > 1e-6, sd, 1.)
        G += weights[i:i + len(X)].T @ X
        raw += X.T @ X
    G -= G.mean(1, keepdims=True)
    sd = G.std(1, keepdims=True)
    G /= np.where(sd > 1e-6, sd, 1.)
    G[sd.ravel() <= 1e-6] = 0.
    return raw, G, sd.ravel() > 1e-6

def check_soynam(expected):
    files = {"6k": ("*4312*", 4), "29k": ("*29k*01*", 9), "423k": ("*423k*01*", 7)}
    names, paths = {}, {}
    for panel, (pattern, n) in files.items():
        paths[panel] = next(SOYNAM.glob(pattern))
        with gzip.open(paths[panel], "rt") as f:
            names[panel] = [s.replace("-", "N") if s.startswith("DS") else s
                            for s in next(f).strip().split("\t")[n:]]
    shared = sorted(set.intersection(*(set(v) for v in names.values())))
    assert all(s.startswith("DS") for s in shared)
    assert len(shared) == expected["common_rils_total"]
    sample = np.random.default_rng(SEED).choice(shared, expected["evaluated_rils"], replace=False)
    kernels = {}
    iu = np.triu_indices(len(sample), 1)
    for panel, (_, n) in files.items():
        cols = np.array([names[panel].index(x) for x in sample])
        positions = pd.read_csv(ANCHOR / f"soynam{panel}_lifted_a4.tsv.gz", sep="\t")
        stride = 4 if panel == "423k" else 1
        mask = np.zeros(len(positions), dtype=bool)
        mask[np.flatnonzero(positions.pos_a4.to_numpy() > 0)[::stride]] = True
        dose = np.empty((np.sum(mask), len(cols)), dtype=np.int8)
        if panel == "423k":
            assert len(dose) == expected["wgs_snps_sampled_for_kernel"]
        j = 0
        with gzip.open(paths[panel], "rb") as f:
            next(f)
            for i, line in enumerate(f):
                if not mask[i]:
                    continue
                raw = line.split(b"\t", maxsplit=n)[-1]
                if panel == "6k":
                    assert raw[:2] == b"B\t"
                    codes = np.frombuffer(raw, dtype="S1")[::2][cols]
                    dose[j] = np.select([codes == b"A", codes == b"H", codes == b"B"],
                                        [2, 1, 0], default=-1)
                else:
                    assert raw[:4] == b"0/0\t"
                    alleles = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)[cols, ::2]
                    good = np.all((alleles == 48) | (alleles == 49), axis=1)
                    dose[j] = np.where(good, alleles.sum(1, dtype=int) - 96, -1)
                j += 1
        assert j == len(dose)
        weights = sparse.load_npz(ANCHOR / f"soynam{panel}_anchor_all.npz").tocsr()[::stride]
        _, G, _ = features(dose, weights)
        kernels[panel] = (G.T @ G)[iu]
    results = {}
    for a, b in [("6k", "29k"), ("6k", "423k"), ("29k", "423k")]:
        key = f"gene_kernel_r_{a}_vs_{b}"
        results[key] = np.corrcoef(kernels[a], kernels[b])[0, 1]
        np.testing.assert_allclose(results[key], expected[key], atol=1e-8, rtol=0)
    log("SoyNAM independently decoded correlations", results)
    return results

def check_kernels(expected):

    match = pd.read_csv(RES / "m1_pi_matching.csv")
    select = match.loc[match.selected].sort_values("grin_pi")
    best = match.sort_values(["grin_pi", "depth", "gm_id"], ascending=[True, False, True])
    assert list(best.drop_duplicates("grin_pi").gm_id) == list(select.gm_id)
    assert select.grin_pi.is_unique and select.gm_id.is_unique
    n = len(select)
    assert n == expected["shared_accessions"]
    assert len(match) == expected["matched_wgs_columns"]
    W = sparse.load_npz(ANCHOR / "gmhapmap_nonsyn_anchor_all.npz")
    meta = pd.read_csv(ANCHOR / "gmhapmap_nonsyn_lifted_a4.tsv.gz", sep="\t")
    use = meta.pos_a4.to_numpy() > 0
    gm = np.empty((W.shape[0], n), dtype=np.int8)
    pos, ids = meta.pos_a2.to_numpy(), meta.snp_id.to_numpy()
    with gzip.open(GMHAPMAP / "NonSynSNPs.vcf.gz", "rb") as f:
        for line in f:
            if line.startswith(b"#CHROM"):
                names = line.decode().strip().split("\t")[9:]
                cols = np.array([names.index(x) for x in select.gm_id])
                break
        j = 0
        for i, line in enumerate(f):
            fields = line.split(b"\t", maxsplit=9)
            assert int(fields[1]) == pos[i] and fields[2].decode() == ids[i]
            if not use[i]:
                continue
            raw = np.frombuffer(fields[-1], dtype=np.uint8).reshape(len(names), 4)[cols, :3]
            missing = np.any((raw[:, ::2] < 48) | (raw[:, ::2] > 49), axis=1)
            gm[j] = np.where(missing, -1, raw[:, 0].astype(int) + raw[:, 2].astype(int) - 96)
            j += 1
    assert j == len(gm)
    names = (GENO / "samples.txt").read_text().splitlines()
    grin = np.load(GENO / "dosage.npy", mmap_mode="r")[:, [names.index(x) for x in select.grin_pi]]

    raw_gm, G_gm, gm_ok = features(gm, W.tocsr())
    raw_grin, G_grin, grin_ok = features(grin, sparse.load_npz(ANCHOR / "grin50k_anchor_all.npz").tocsr())
    joint = gm_ok & grin_ok
    assert np.sum(joint) == expected["shared_variable_genes"]
    iu = np.triu_indices(n, k=1)
    kernels = {
        "raw_snp": (raw_gm, raw_grin),
        "unified_gene": (G_gm.T @ G_gm, G_grin.T @ G_grin),
        "shared_gene": (G_gm[joint].T @ G_gm[joint], G_grin[joint].T @ G_grin[joint]),
    }
    res = dict(unique_pi=n, pairs=len(iu[0]), shared_variable_genes=joint.sum())
    for key, (A, B) in kernels.items():
        r = np.corrcoef(A[iu], B[iu])[0, 1]
        rho = spearmanr(A[iu], B[iu]).statistic
        np.testing.assert_allclose(r, expected[key + "_kernel_pearson"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(rho, expected[key + "_kernel_spearman"], atol=1e-7, rtol=0)
        res[key] = dict(pearson=r, spearman=rho)
    log("Independently decoded GRM correlations", res)
    return res

def check_anchors(gt):
    report = read_result("m1_anchor_summary.json")

    S = pd.read_csv(ANCHOR / "soynam29k_lifted_a4.tsv.gz", sep="\t")
    G = pd.read_csv(GENO / "snps.tsv", sep="\t")
    common = S.merge(G, left_on="ssid", right_on="id", validate="1:1")
    same = common.chrom == common.chrom_a2
    valid = same & (common.pos_a4 > 0)
    err = np.abs(common.loc[valid, "pos_a4"] - common.loc[valid, "pos"])
    b = report["blind_liftover_validation"]
    assert len(common) == b["shared_ssid_total"]
    assert same.sum() == b["same_chrom_total"]
    assert valid.mean() == b["lifted_rate"]
    assert err.median() == b["median_abs_error_bp"]
    assert (err <= 5000).sum() / len(common) == b["within_5kb_rate_all_shared"]
    coords = dict(total=len(common), same_chrom=same.sum(), success=valid.sum(),
                  mismatches_lifted=np.sum(~same & (common.pos_a4 > 0)),
                  within_5kb=np.sum(err <= 5000), median_abs_bp=err.median())
    log("Shared markers", coords)

    coverage = pd.read_csv(RES / "m1_cross_platform_coverage.csv").set_index("platform")
    panels = {"grin50k": "GRIN_50K_HCAF", "soynam6k": "SoyNAM_6K",
              "soynam29k": "SoyNAM_29K", "soynam423k": "SoyNAM_423K_WGS",
              "gmhapmap_nonsyn": "GmHapMap_NonSyn_WGS"}
    union = set()
    counts = {}
    for prefix, name in panels.items():
        W = sparse.load_npz(ANCHOR / f"{prefix}_anchor_all.npz").tocoo()
        assert W.shape == (coverage.loc[name, "lifted_variants"], len(gt))
        assert np.all(W.data > 0)
        genes = np.unique(W.col)
        assert len(genes) == coverage.loc[name, "genes_covered"]
        union.update(gt.id.iloc[genes])
        counts[prefix] = dict(lifted=W.shape[0], linked_variants=len(np.unique(W.row)), genes=len(genes))
    assert len(union) == report["genes_covered_without_haplotypes"]
    with gzip.open(FUSION / "reference.json.gz") as f:
        mapping = json.load(f)["a2_to_a4"]
    h = pd.read_csv(GMHAPMAP / "haplotypes_by_gene.tsv.gz", sep="\t", header=None, usecols=[0], comment="#")[0]
    mapped = h[h.str.startswith("Glyma.")].map(mapping)
    mapped = mapped[mapped.isin(gt.id)]
    assert len(mapped) == coverage.loc["GmHapMap_GeneHaplotypes", "lifted_variants"]
    union.update(mapped)
    assert len(union) == coverage.loc["Unified_MultiPlatform_Union", "genes_covered"]
    log("Panel coverage", counts)
    log("Total covered genes", len(union), "mapped haplotype rows", len(mapped))
    return dict(coordinates=coords, coverage=counts, total_genes=len(union), mapped_haplotypes=len(mapped),
                soynam=check_soynam(report["soynam_density_concordance"]),
                kernels=check_kernels(report["gmhapmap_vs_grin_concordance"]))

def replay_pathway(gt, A):

    idx = {g: i for i, g in enumerate(gt.id)}
    with sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True) as con:
        pg = pd.read_sql("SELECT pathway, gene FROM pathway_gene", con)
    for pathway, group in pg.groupby("pathway"):
        genes = sorted(set(group.gene).intersection(idx))
        if not 8 <= len(genes) <= 300:
            continue
        families = {}
        for g in genes:
            at = gt.at[idx[g], "at_hit"]
            f = at.split(".")[0] if pd.notna(at) and at else g
            families.setdefault(f, []).append(idx[g])
        if len(families) >= 4:
            break
    rng = np.random.default_rng(SEED)
    held = []
    for family in rng.permutation(list(families)):
        held.extend(families[family])
        if len(held) >= max(2, len(genes) // 5):
            break
    train = sorted(set(idx[g] for g in genes) - set(held))
    assert all(not (set(grp).intersection(held) and set(grp).intersection(train)) for grp in families.values())
    degree = sparse.load_npz(M1 / "graphs/equal__all.npz").getnnz(1)
    bins = np.floor(np.log2(1 + degree))
    bg = set()
    for node in held:
        pool = np.flatnonzero((degree > 0) & (bins == bins[node]))
        pool = np.setdiff1d(pool, train + held)
        bg.update(rng.choice(pool, min(20, len(pool)), replace=False))
    y = np.zeros(len(gt))
    y[train] = 1 / len(train)
    score = y.copy()
    for _ in range(45):
        score = .65 * (A @ score) + .35 * y
    score[train] = -np.inf
    ranks = [1 + np.sum(score > s) + np.arange(np.sum(score == s)) for s in score[held]]
    pos, neg = score[held], score[sorted(bg)]
    auc = ((pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean())
    return dict(pathway=pathway, held=len(held), recall20=np.mean([np.mean(x <= 20) for x in ranks]),
                recall50=np.mean([np.mean(x <= 50) for x in ranks]),
                mrr=np.mean([np.mean(1 / x) for x in ranks]), auroc_matched=auc)

def replay_expression(gt, A):
    with gzip.open(FUSION / "reference.json.gz") as f:
        mapping = json.load(f)["a2_to_a4"]
    idx = {g: i for i, g in enumerate(gt.id)}

    def normalize(M):
        norm = np.sqrt(np.sum(M * M, axis=1, keepdims=True))
        return M / np.where(norm > 1e-6, norm, 1.)

    def assemble(rows, genes, seed=False):
        active = rows.mean(1) > .5 if seed else rows.max(1) > .5
        active &= np.linalg.norm(rows - rows.mean(1, keepdims=True), axis=1) > 1e-6
        aligned = np.zeros((len(gt), rows.shape[1]))
        for i in np.flatnonzero(active):
            if mapping.get(genes[i]) in idx:
                aligned[idx[mapping[genes[i]]]] = rows[i]
        has = np.any(aligned > 0, axis=1)
        pairs = []
        for u in np.flatnonzero(has):
            sl = slice(A.indptr[u], A.indptr[u + 1])
            vs = A.indices[sl][np.argsort(-A.data[sl])[:10]]
            pairs.extend((u, v) for v in vs if has[v])
        u, v = np.asarray(pairs).T
        z = normalize(aligned - aligned.mean(axis=1, keepdims=True))
        corr = (z[u] * z[v]).sum(1)
        return dict(genes=len(np.unique(u)), pairs=len(u), mean_r=corr.mean(),
                    frac_r_gt_0_5=np.mean(corr > .5)), aligned, u, v

    data = json.loads((DATA / "measurements/measurements.json").read_text())
    with gzip.open(DATA / "measurements/seed_expression.FPKM.json.gz") as f:
        expression = json.load(f)
    samples = data["seed_metabolites"]["samples"]
    order = [data["seed_expression"]["samples"].index(s) for s in samples]
    assert len(set(samples)) == len(set(order)) == 24
    X = np.log2(1 + np.array([g["values"] for g in expression.values()])[:, order])
    Y = np.log10(1 + np.array([g["values"] for g in data["seed_metabolites"]["records"]]))
    b2, X, u, v = assemble(X, list(expression), seed=True)
    groups = np.array([s.rsplit("-", 1)[0] for s in samples])
    assert list(Counter(groups).values()) == [3] * 8
    centered = X.copy()
    for group in np.unique(groups):
        centered[:, groups == group] -= centered[:, groups == group].mean(axis=1, keepdims=True)
    z = normalize(centered)
    b2["mean_r_cond_centred"] = (z[u] * z[v]).sum(1).mean()
    metabolites = normalize(Y - Y.mean(1, keepdims=True))
    x = normalize(X - X.mean(1, keepdims=True))
    profile = normalize(x @ metabolites.T)
    ok = np.linalg.norm(profile, axis=1) > 0
    ok = ok[u] & ok[v]
    b2["metabolome_sig_pairs"] = ok.sum()
    p, q = u[ok], v[ok]
    total = 0.
    for i in range(0, len(p), 10000):
        sl = slice(i, i + 10000)
        total += np.sum(profile[p[sl]] * profile[q[sl]])
    b2["metabolome_sig_cosine"] = total / len(p)

    atlas = pd.read_csv(next((DATA / "transcriptome").glob("*Sreedasyam*samples*")), sep="\t")
    lib = pd.read_csv(next((DATA / "raw").glob("*Libault*.samples.tsv.gz")), sep="\t")
    grn = pd.read_csv(DATA / "regulation/tables/table_s15.tsv", sep="\t", skiprows=1)
    assert set(lib.sra_experiment).isdisjoint(set(atlas.sra_experiment))
    assert set(lib.sra_experiment).isdisjoint(set(grn["Experiment accession number"]))
    df = pd.read_csv(next((DATA / "raw").glob("*Libault*.values.tsv.gz")), sep="\t")
    assert list(df.columns[1:]) == list(lib["#identifier"])
    b3, _, _, _ = assemble(np.log2(1 + df.iloc[:, 1:].to_numpy()),
                           df.iloc[:, 0].str.removeprefix("glyma.Wm82.gnm2.ann1.").tolist())
    return b2, b3

def replay_salt(gt, A):

    with gzip.open(DATA / "measurements/salt_crossomics_correlations.json.gz") as f:
        records = json.load(f)
    pairs = [(r["source"], r["target"]) for r in records
             if r["molecular_level"] == "transcript" and abs(r["pearson_r"]) >= .9 and r["pvalue"] <= .01]
    df = pd.DataFrame(pairs, columns=["gene", "metabolite"])
    incidence = pd.crosstab(df.gene, df.metabolite).clip(upper=1)
    incidence = incidence[incidence.index.isin(gt.id) & (incidence.sum(axis=1) >= 3)]
    incidence = incidence.loc[:, incidence.sum() > 0]
    M = incidence.values
    overlap = M @ M.T
    union = M.sum(1)[:, None] + M.sum(1) - overlap
    pos = np.triu((overlap >= 5) & (10 * overlap >= 3 * union), k=1)
    neg = np.triu(overlap == 0, k=1)

    assert (A != A.T).nnz == 0
    ids = pd.Index(gt.id).get_indexer(incidence.index)
    H = np.zeros((len(gt), len(ids)))
    H[ids, np.arange(len(ids))] = 1
    S = np.zeros_like(H)
    T = .65 * A
    for _ in range(15):
        S += .35 * H
        H = T @ H
    K = S[ids] + H.T @ (S + H)
    K = (K + K.T) / 2
    p, n = K[pos], K[neg]
    auc = mannwhitneyu(p, n, method="asymptotic").statistic / (len(p) * len(n))
    scores = np.r_[p, n]
    k = (len(scores) + 9) // 10
    order = np.argsort(-scores)
    assert scores[order[k - 1]] != scores[order[k]]
    ef = np.mean(order[:k] < len(p)) / (len(p) / len(scores))
    return dict(salt_genes=len(ids), salt_metabolites=M.shape[1], pos_pairs=len(p), neg_pairs=len(n),
                auroc=auc, top10pct_enrichment=ef, mean_pos_score=p.mean(), mean_neg_score=n.mean())

def check_replay(gt):
    A = sparse.load_npz(M1 / "graphs/hcaf__seed.npz").astype(float)
    b1 = replay_pathway(gt, A)
    log("B1 single-family split replay", b1)
    b2, b3 = replay_expression(gt, A)
    log("B2 seed direct raw transcript and metabolite replay", b2)
    log("B3 Libault sample replay", b3)
    b4 = replay_salt(gt, A)
    log("B4 independent incidence matrix and polynomial replay", b4)
    return dict(b1=b1, b2=b2, b3=b3, b4=b4)

def check_eval(gt):
    replay_file = AUDIT / "m1_replay_check.json"
    replay = json.loads(replay_file.read_text()) if replay_file.is_file() else check_replay(gt)
    expected = read_result("m1_eval_summary.json")
    csvs = {
        "benchmark1_pathway": "m1_benchmark1_pathway.csv",
        "benchmark2_seed_multiomics": "m1_benchmark2_seed_multiomics.csv",
        "benchmark3_libault_14tissue": "m1_benchmark3_libault_14tissue.csv",
        "benchmark4_salt_crossomics": "m1_benchmark4_salt_crossomics.csv",
    }
    graphs = sorted(x.stem for x in (M1 / "graphs").glob("*.npz"))
    tables = []
    for key, filename in csvs.items():
        df = pd.read_csv(RES / filename)
        assert sorted(df.graph) == graphs and len(graphs) == 14
        pd.testing.assert_frame_equal(df, pd.DataFrame(expected[key]), rtol=1e-10, atol=1e-13)
        tables.append(df.set_index("graph"))
    b1, b2, b3, b4 = tables
    rows = pd.read_csv(RES / "m1_benchmark1_pathway_rows.csv")
    assert len(rows) == 14 * 152 * 3
    assert not rows.duplicated(subset=["pathway", "graph", "repeat"]).any()
    assert rows.groupby(["pathway", "repeat"]).held.nunique().max() == 1
    assert rows.groupby(["pathway", "repeat"]).size().min() == 14
    keys = ["recall20", "recall50", "mrr", "auroc_matched"]
    agg = rows.groupby(["graph", "pathway"])[keys].mean().groupby("graph").mean()
    np.testing.assert_allclose(agg, b1.sort_index()[keys], rtol=0, atol=1e-12)
    prev = b4.pos_pairs / (b4.pos_pairs + b4.neg_pairs)
    ratio = b4.top10pct_tpr_fpr_ratio
    np.testing.assert_allclose(b4.top10pct_enrichment, ratio / (ratio * prev + (1 - prev)), atol=1e-12)
    assert np.all(b4.top10pct_enrichment <= 1 / prev)
    seed = "hcaf__seed"
    path = replay["b1"]["pathway"]
    row = rows[(rows.graph == seed) & (rows.repeat == 0) & (rows.pathway == path)].iloc[0]
    delta = {}
    for name, row in zip(["b1", "b2", "b3", "b4"], [row, b2.loc[seed], b3.loc[seed], b4.loc[seed]]):
        delta[name] = {}
        for field, val in replay[name].items():
            if field == "pathway":
                continue
            delta[name][field] = float(abs(row[field] - val))
            tol = 1e-6 if name == "b2" and isinstance(val, float) else 1e-10
            np.testing.assert_allclose(row[field], val, rtol=0, atol=tol)
    log("CSV/JSON, aggregate and independent replay checks passed", delta)
    return dict(graphs=len(graphs), pathway_rows=len(rows), differences=delta)

def main():
    checks = {"graph": check_graphs, "anchor": check_anchors, "replay": check_replay, "eval": check_eval}
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=list(checks))
    args = parser.parse_args()
    gt = gene_table()
    assert np.array_equal(gt.idx, np.arange(len(gt)))
    for part, check in checks.items():
        if not args.part or args.part == part:
            dump_json(AUDIT / f"m1_{part}_check.json", check(gt))

if __name__ == "__main__":
    main()
