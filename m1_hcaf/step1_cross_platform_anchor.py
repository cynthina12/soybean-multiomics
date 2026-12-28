# 无监督学习引导的数据整合方法（HCAF）
from __future__ import annotations

import bisect
import gzip
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (
    ART, ATLAS, CONTEXTS, CONTEXT_ATAC, DB_CHROM, FUSION, GENO, GMHAPMAP, RES, SEED, SOYNAM,
    dump_json, log,
)
from common.graph import gene_table

OUT = ART / "m1/anchor"
OUT.mkdir(parents=True, exist_ok=True)

A2_BED = ATLAS / "data/raw/glyma.Wm82.gnm2.ann1.RVB6.gene_models_main.bed.gz"

def _lis_indices(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n == 0:
        return np.array([], dtype=int)
    tails = []
    tail_idx = []
    prev = [-1] * n
    for i, v in enumerate(vals):
        pos = bisect.bisect_left(tails, v)
        if pos == len(tails):
            tails.append(v)
            tail_idx.append(i)
        else:
            tails[pos] = v
            tail_idx[pos] = i
        if pos > 0:
            prev[i] = tail_idx[pos - 1]
    res = []
    k = tail_idx[-1]
    while k != -1:
        res.append(k)
        k = prev[k]
    res.reverse()
    return np.array(res, dtype=int)

def build_a2_to_a4_anchors(gt: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    b = pd.read_csv(A2_BED, sep="\t", header=None, usecols=[0, 1, 2, 6], names=["chrom", "start", "end", "gene"])
    b["chrom"] = b["chrom"].str.split(".").str[-1]
    b["gene"] = b["gene"].str.replace("glyma.Wm82.gnm2.ann1.", "", regex=False)
    g2 = b.groupby(["gene", "chrom"], as_index=False).agg(start=("start", "min"), end=("end", "max"))
    g2["a2_mid"] = (g2["start"] + g2["end"]) // 2

    ref = json.load(gzip.open(FUSION / "reference.json.gz"))["a2_to_a4"]
    gt_idx = gt.set_index("id")
    g2["a4"] = g2["gene"].map(ref)
    g2 = g2.dropna(subset=["a4"])
    g2 = g2[g2["a4"].isin(gt_idx.index)].copy()
    g2["a4_chrom"] = gt_idx.loc[g2["a4"], "chrom"].values
    g2["a4_mid"] = ((gt_idx.loc[g2["a4"], "start"] + gt_idx.loc[g2["a4"], "end"]) // 2).values
    g2 = g2[g2["chrom"] == g2["a4_chrom"]].sort_values(["chrom", "a2_mid"])

    chains: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    total_raw, total_mono = 0, 0
    for chrom, sub in g2.groupby("chrom"):
        sub = sub.drop_duplicates(subset=["a2_mid"]).sort_values("a2_mid")
        a2_pos = sub["a2_mid"].values.astype(np.int64)
        a4_pos = sub["a4_mid"].values.astype(np.int64)
        total_raw += len(a2_pos)
        keep = _lis_indices(a4_pos)
        chains[chrom] = (a2_pos[keep], a4_pos[keep])
        total_mono += len(keep)
    log(f"Synteny anchors (a2->a4): raw={total_raw}, strictly monotonic LIS={total_mono} across {len(chains)} chroms")
    return chains

def normalize_chrom(c: str) -> str:
    c = str(c).strip()
    m = re.search(r"(?:Gm|Chr)(\d+)", c, re.I)
    if m:
        return f"Gm{int(m.group(1)):02d}"
    if c.isdigit():
        return f"Gm{int(c):02d}"
    return c

def lift_positions_vec(
    chains: dict[str, tuple[np.ndarray, np.ndarray]],
    chroms: np.ndarray,
    positions: np.ndarray,
    max_gap: int = 2_000_000,
    max_edge_extrap: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(positions)
    out_pos = np.full(n, -1, dtype=np.int64)
    ok_mask = np.zeros(n, dtype=bool)
    chrom_arr = np.asarray(chroms, dtype=object)
    pos_arr = np.asarray(positions, dtype=np.int64)

    for chrom in np.unique(chrom_arr):
        if chrom not in chains:
            continue
        a2, a4 = chains[chrom]
        idx = np.flatnonzero(chrom_arr == chrom)
        p = pos_arr[idx]
        i = np.searchsorted(a2, p, side="right")

        interior = (i > 0) & (i < len(a2))
        if interior.any():
            ii = i[interior]
            l2, r2 = a2[ii - 1], a2[ii]
            l4, r4 = a4[ii - 1], a4[ii]
            valid = (r2 - l2 <= max_gap) & (r4 > l4)
            frac = (p[interior] - l2) / np.maximum(r2 - l2, 1)
            est = np.rint(l4 + frac * (r4 - l4)).astype(np.int64)
            sub_idx = idx[interior]
            out_pos[sub_idx[valid]] = est[valid]
            ok_mask[sub_idx[valid]] = True

        left = i == 0
        if left.any():
            diff = a2[0] - p[left]
            valid = diff <= max_edge_extrap
            est = np.maximum(1, a4[0] - diff)
            sub_idx = idx[left]
            out_pos[sub_idx[valid]] = est[valid]
            ok_mask[sub_idx[valid]] = True

        right = i == len(a2)
        if right.any():
            diff = p[right] - a2[-1]
            valid = diff <= max_edge_extrap
            est = a4[-1] + diff
            sub_idx = idx[right]
            out_pos[sub_idx[valid]] = est[valid]
            ok_mask[sub_idx[valid]] = True

    return out_pos, ok_mask

def load_epigenomic_priors(gt: pd.DataFrame):
    raw = ATLAS / "data/epigenomics/raw"
    acr_tissue_act: dict[str, dict[str, float]] = defaultdict(dict)
    n_states_total = 0
    for f in sorted(raw.glob("GSE270392_Gm_atlas_*_ACR_4cpm_cellstates_counts.txt.gz")):
        tissue = f.name.split("Gm_atlas_")[1].split("_ACR_")[0]
        with gzip.open(f, "rt") as h:
            hdr = h.readline().rstrip("\n").split("\t")
            n_states_total += len(hdr)
            for line in h:
                p = line.rstrip("\n").split("\t")
                vals = np.fromiter((float(x) for x in p[1:]), dtype=np.float64)

                acr_tissue_act[p[0]][tissue] = float(np.log1p(vals.max()))

    by_chrom: dict[str, list[tuple[int, int, str, dict[str, float]]]] = defaultdict(list)
    for k, d in acr_tissue_act.items():
        chrom, s, e = k.rsplit("_", 2)
        by_chrom[chrom].append((int(s), int(e), k, d))
    for c in by_chrom:
        by_chrom[c].sort()

    con = sqlite3.connect(f"file:{DB_CHROM}?mode=ro", uri=True)
    gidx = {g: i for i, g in enumerate(gt["id"])}
    acr_linked: dict[str, set[int]] = defaultdict(set)
    for g, acr_id in con.execute("SELECT gene_id, acr_id FROM gene_acr"):
        if g in gidx:
            acr_linked[acr_id].add(gidx[g])

    n_gene = len(gt)
    up_meth = np.full(n_gene, np.nan, dtype=np.float64)
    body_meth = np.full(n_gene, np.nan, dtype=np.float64)
    for g, bm, bc, um, uc in con.execute(
        "SELECT gene_id, body_mean, body_coverage, upstream_mean, upstream_coverage FROM gene_methylation"
    ):
        if g in gidx:
            gi = gidx[g]
            if um is not None and uc is not None and uc > 0:
                up_meth[gi] = float(um)
            if bm is not None and bc is not None and bc > 0:
                body_meth[gi] = float(bm)
    con.close()

    med_up = float(np.nanmedian(up_meth))
    active_meth = 1.0 - np.where(np.isfinite(up_meth), up_meth, med_up)
    active_meth = np.clip(active_meth, 0.0, 1.0)
    log(
        f"Epigenomic priors loaded: {len(acr_tissue_act)} ACRs ({n_states_total} cell states), "
        f"{len(acr_linked)} gene-linked ACRs, {int(np.isfinite(up_meth).sum())} genes with CG methylation"
    )
    return by_chrom, acr_linked, active_meth

def annotate_snps_with_acr(
    chroms: np.ndarray,
    positions: np.ndarray,
    by_chrom: dict[str, list[tuple[int, int, str, dict[str, float]]]],
):
    n = len(positions)
    snp_acr_id = [None] * n
    acc_ctx = {ctx: np.zeros(n, dtype=np.float32) for ctx in CONTEXTS}
    chrom_arr = np.asarray(chroms, dtype=object)
    pos_arr = np.asarray(positions, dtype=np.int64)

    for c, lst in by_chrom.items():
        rows = np.flatnonzero(chrom_arr == c)
        if len(rows) == 0:
            continue
        starts = np.array([x[0] for x in lst], dtype=np.int64)
        ends = np.array([x[1] for x in lst], dtype=np.int64)
        p = pos_arr[rows]
        ii = np.searchsorted(starts, p, side="right") - 1
        valid = (ii >= 0) & (p <= ends[np.maximum(ii, 0)])
        for r, idx_a in zip(rows[valid], ii[valid]):
            _, _, acr_id, d = lst[idx_a]
            snp_acr_id[r] = acr_id
            for ctx in CONTEXTS:
                acc_ctx[ctx][r] = max((d.get(t, 0.0) for t in CONTEXT_ATAC[ctx]), default=0.0)

    for ctx in CONTEXTS:
        v = acc_ctx[ctx]
        nz = v > 0
        if nz.any():
            q = float(np.quantile(v[nz], 0.99))
            acc_ctx[ctx] = np.clip(v / max(q, 1e-6), 0.0, 1.0)
    in_acr = np.array([a is not None for a in snp_acr_id], dtype=bool)
    return snp_acr_id, in_acr, acc_ctx

def anchor_variants_to_genes(
    gt: pd.DataFrame,
    chroms: np.ndarray,
    positions: np.ndarray,
    by_chrom_acr,
    acr_linked: dict[str, set[int]],
    active_meth: np.ndarray,
    chrom_corr: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    win_bp: int = 100_000,
    core_bp: int = 20_000,
    tau_bp: int = 20_000,
    is_nonsyn: bool = False,
    min_weight: float = 0.05,
    contexts: list[str] | None = None,
):
    if contexts is None:
        contexts = CONTEXTS
    n_snp = len(positions)
    n_gene = len(gt)
    snp_acr_id, in_acr, acc_ctx = annotate_snps_with_acr(chroms, positions, by_chrom_acr)

    chrom_arr = np.asarray(chroms, dtype=object)
    pos_arr = np.asarray(positions, dtype=np.int64)

    snp_by_chrom = {}
    for c in np.unique(chrom_arr):
        rows = np.flatnonzero(chrom_arr == c)
        order = np.argsort(pos_arr[rows], kind="mergesort")
        snp_by_chrom[c] = (rows[order], pos_arr[rows[order]])

    local_of = {}
    if chrom_corr is not None:
        for c, (rows_c, _) in chrom_corr.items():
            local_of[c] = {int(r): i for i, r in enumerate(rows_c)}

    gene_chrom = gt["chrom"].values
    gs = gt["start"].values
    ge = gt["end"].values

    maps = {c: ([], [], []) for c in contexts}
    win_map = ([], [], [])
    moments = {c: (np.zeros(n_gene), np.zeros(n_gene)) for c in contexts}
    win_moments = (np.zeros(n_gene), np.zeros(n_gene))
    nearest_d = np.full(n_snp, np.inf)
    nearest_g = np.full(n_snp, -1, dtype=np.int32)

    ns_bonus = 1.0 if is_nonsyn else 0.0
    effective_win = 10_000 if is_nonsyn else win_bp
    effective_core = 5_000 if is_nonsyn else core_bp

    for g in range(n_gene):
        c = gene_chrom[g]
        if c not in snp_by_chrom:
            continue
        rows, pos = snp_by_chrom[c]
        lo = np.searchsorted(pos, gs[g] - effective_win)
        hi = np.searchsorted(pos, ge[g] + effective_win, side="right")
        if hi <= lo:
            continue
        r = rows[lo:hi]
        p = pos[lo:hi]
        d = np.where((p >= gs[g]) & (p <= ge[g]), 0, np.minimum(np.abs(p - gs[g]), np.abs(p - ge[g])))

        upd = d < nearest_d[r]
        nearest_d[r[upd]] = d[upd]
        nearest_g[r[upd]] = g

        core = d <= effective_core
        genic = (d == 0).astype(np.float64)
        meth_bonus = 0.20 * active_meth[g]

        if chrom_corr is not None and c in chrom_corr:
            _, C = chrom_corr[c]
            li = np.array([local_of[c][int(x)] for x in r], dtype=np.int32)
            sub = C[np.ix_(li, li)].astype(np.float64)
            r2 = (sub[:, core] ** 2).max(axis=1) if core.any() else np.zeros(len(r))
            r2[core] = 1.0
            base = np.exp(-d / tau_bp) * np.maximum(core.astype(np.float64), r2)
        else:
            sub = None
            base = np.exp(-d / tau_bp) * np.where(core, 1.0, 0.5)

        lk = np.array([snp_acr_id[x] is not None and g in acr_linked.get(snp_acr_id[x], ()) for x in r], dtype=bool)
        for ctx in contexts:
            a = acc_ctx[ctx][r]
            w = base * (1.0 + 0.5 * genic + ns_bonus * genic + meth_bonus + a * np.where(lk, 1.0, 0.5 * in_acr[r]))
            keep = w >= min_weight
            if keep.any():
                rk, wk = r[keep], w[keep]
                ri, ci, wi = maps[ctx]
                ri.extend(rk.tolist())
                ci.extend([g] * len(rk))
                wi.extend(wk.tolist())
                moments[ctx][0][g] = float(wk.sum())
                if sub is not None:
                    Rsub = sub[np.ix_(keep, keep)]
                    moments[ctx][1][g] = float(wk @ (Rsub ** 2) @ wk)
                else:
                    moments[ctx][1][g] = float((wk ** 2).sum())

        if core.any():
            rk = r[core]
            ri, ci, wi = win_map
            ri.extend(rk.tolist())
            ci.extend([g] * len(rk))
            wi.extend([1.0] * len(rk))
            win_moments[0][g] = float(len(rk))
            if sub is not None:
                Rsub = sub[np.ix_(core, core)]
                win_moments[1][g] = float((Rsub ** 2).sum())
            else:
                win_moments[1][g] = float(len(rk))

    W_ctx = {}
    for ctx in contexts:
        ri, ci, wi = maps[ctx]
        W_ctx[ctx] = sparse.csc_matrix((wi, (ri, ci)), shape=(n_snp, n_gene), dtype=np.float32)
    W_win = sparse.csc_matrix((win_map[2], (win_map[0], win_map[1])), shape=(n_snp, n_gene), dtype=np.float32)
    ok_n = nearest_g >= 0
    W_near = sparse.csc_matrix(
        (np.ones(int(ok_n.sum()), dtype=np.float32), (np.flatnonzero(ok_n), nearest_g[ok_n])),
        shape=(n_snp, n_gene),
        dtype=np.float32,
    )
    return W_ctx, moments, W_win, win_moments, W_near, int(in_acr.sum())

def build_grin_ld_panel(snp: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:

    dos = np.load(GENO / "dosage.npy", mmap_mode="r")
    n_snp, n_samp = dos.shape
    rng = np.random.default_rng(SEED)
    panel = np.sort(rng.choice(n_samp, 3000, replace=False))
    X = np.asarray(dos[:, panel], dtype=np.float32).T
    miss = (X < 0) | np.isnan(X)
    call = 1.0 - miss.mean(axis=0)
    X[miss] = np.nan
    mean = np.nanmean(X, axis=0)
    af = mean / 2.0
    maf = np.minimum(af, 1.0 - af)
    kept = np.flatnonzero((maf >= 0.01) & (call >= 0.90) & np.isfinite(mean))
    Xs = X[:, kept]
    na = np.isnan(Xs)
    if na.any():
        Xs[na] = np.take(mean[kept], np.where(na)[1])
    sd = Xs.std(axis=0)
    good = sd > 1e-6
    kept = kept[good]
    Zp = (Xs[:, good] - Xs[:, good].mean(axis=0)) / sd[good]
    del X, Xs

    col_of = np.full(n_snp, -1, dtype=np.int32)
    col_of[kept] = np.arange(len(kept), dtype=np.int32)
    chrom_corr = {}
    for c in sorted(snp["chrom"].unique()):
        rows = np.flatnonzero(snp["chrom"].values == c)
        cols = col_of[rows]
        ok = cols >= 0
        C = np.zeros((len(rows), len(rows)), dtype=np.float32)
        if ok.sum():
            z = Zp[:, cols[ok]]
            sub = (z.T @ z) / (z.shape[0] - 1)
            C[np.ix_(ok, ok)] = sub
        np.fill_diagonal(C, 1.0)
        chrom_corr[c] = (rows, C)
    log(f"GRIN LD panel built: {Zp.shape[0]} accessions x {Zp.shape[1]} QC SNPs")
    return chrom_corr

def load_soynam_6k_meta() -> pd.DataFrame:
    rows = []
    with gzip.open(SOYNAM / "SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz", "rt") as f:
        f.readline()
        for idx, line in enumerate(f):
            p = line.split("\t", 4)
            pos = int(p[3]) if p[3].strip().isdigit() else -1
            chrom = normalize_chrom(p[2]) if pos > 0 else "UNMAPPED"
            rows.append((idx, p[0], chrom, pos))
    return pd.DataFrame(rows, columns=["idx", "ssid", "chrom_a2", "pos_a2"])

def load_soynam_29k_meta() -> pd.DataFrame:
    rows = []
    with gzip.open(SOYNAM / "imputed_5176RILs_29kSNPs_01.txt.gz", "rt") as f:
        f.readline()
        for idx, line in enumerate(f):
            p = line.split("\t", 9)
            pos = int(p[1]) if p[1].strip().isdigit() else -1
            chrom = normalize_chrom(p[0]) if pos > 0 else "UNMAPPED"
            rows.append((idx, p[4], chrom, pos, p[7]))
    return pd.DataFrame(rows, columns=["idx", "ssid", "chrom_a2", "pos_a2", "assay"])

def load_soynam_423k_meta() -> pd.DataFrame:
    rows = []
    with gzip.open(SOYNAM / "imputed_5176RILs_423kSNPs_01.txt.gz", "rt") as f:
        f.readline()
        for idx, line in enumerate(f):
            p = line.split("\t", 7)
            pos = int(p[1]) if p[1].strip().isdigit() else -1
            chrom = normalize_chrom(p[0]) if pos > 0 else "UNMAPPED"
            rows.append((idx, p[2], chrom, pos, p[5]))
    return pd.DataFrame(rows, columns=["idx", "snp_id", "chrom_a2", "pos_a2", "chip_id"])

def load_gmhapmap_nonsyn_meta() -> pd.DataFrame:
    rows = []
    with gzip.open(GMHAPMAP / "NonSynSNPs.vcf.gz", "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split("\t", 3)
            rows.append((len(rows), p[2], normalize_chrom(p[0]), int(p[1])))
    return pd.DataFrame(rows, columns=["idx", "snp_id", "chrom_a2", "pos_a2"])

def load_gmhapmap_gene_haplotypes(gt: pd.DataFrame) -> dict:
    ref = json.load(gzip.open(FUSION / "reference.json.gz"))["a2_to_a4"]
    gt_set = set(gt["id"])
    a2_genes = set()
    a4_genes = set()
    n_rows = n_mapped = 0
    with gzip.open(GMHAPMAP / "haplotypes_by_gene.tsv.gz", "rt") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            g = line.split("\t", 1)[0].strip()
            if g.startswith("Glyma."):
                n_rows += 1
                a2_genes.add(g)
                a4 = ref.get(g)
                if a4 in gt_set:
                    a4_genes.add(a4)
                    n_mapped += 1
    return dict(
        variant_rows=n_rows,
        mapped_rows=n_mapped,
        unique_a2_genes=len(a2_genes),
        mapped_a4_genes=len(a4_genes),
        a4_gene_set=a4_genes,
    )

def blind_liftover_validation(s29: pd.DataFrame, grin_snp: pd.DataFrame, gt: pd.DataFrame) -> dict:
    g_map = grin_snp.set_index("id")[["chrom", "pos"]]
    m = s29[s29["ssid"].isin(g_map.index)].copy()
    m["true_chrom"] = g_map.loc[m["ssid"], "chrom"].values
    m["true_pos"] = g_map.loc[m["ssid"], "pos"].values
    same_chr = m[m["chrom_a2"] == m["true_chrom"]].copy()
    ok = same_chr["pos_a4"] > 0
    ev = same_chr[ok].copy()
    err = np.abs(ev["pos_a4"].values - ev["true_pos"].values)
    vals, freq = np.unique(err, return_counts=True)
    pd.DataFrame({"error_bp": vals, "markers": freq, "cumulative_pct": 100 * freq.cumsum() / len(err)}).to_csv(
        RES / "m1_liftover_cdf.csv", index=False
    )

    by_chr_g = {}
    for c, sub in gt.groupby("chrom"):
        mids = ((sub["start"].values + sub["end"].values) // 2)
        order = np.argsort(mids)
        by_chr_g[c] = (mids[order], sub["idx"].values[order])

    def nearest_gene_id(chroms, positions):
        out = np.full(len(positions), -1, dtype=np.int32)
        for c in np.unique(chroms):
            if c not in by_chr_g:
                continue
            mids, gids = by_chr_g[c]
            idx = np.flatnonzero(chroms == c)
            p = positions[idx]
            ii = np.searchsorted(mids, p)
            l = np.clip(ii - 1, 0, len(mids) - 1)
            r = np.clip(ii, 0, len(mids) - 1)
            pick = np.where(np.abs(p - mids[l]) <= np.abs(p - mids[r]), l, r)
            out[idx] = gids[pick]
        return out

    ng_est = nearest_gene_id(ev["chrom_a2"].values, ev["pos_a4"].values)
    ng_true = nearest_gene_id(ev["true_chrom"].values, ev["true_pos"].values)
    res = dict(
        shared_ssid_total=int(len(m)),
        same_chrom_total=int(len(same_chr)),
        lifted_success=int(ok.sum()),
        lifted_rate=float(len(ev) / len(m)),
        same_chrom_lifted_rate=float(ok.mean()),
        chrom_mismatches=int(len(m) - len(same_chr)),
        lifted_any_chrom=int((m["pos_a4"] > 0).sum()),
        within_5kb_rate_all_shared=float((err <= 5_000).sum() / len(m)),
        median_abs_error_bp=float(np.median(err)),
        iqr_error_bp=[float(np.quantile(err, 0.25)), float(np.quantile(err, 0.75))],
        p90_error_bp=float(np.quantile(err, 0.90)),
        p95_error_bp=float(np.quantile(err, 0.95)),
        within_5kb_rate=float((err <= 5_000).mean()),
        within_20kb_rate=float((err <= 20_000).mean()),
        within_50kb_rate=float((err <= 50_000).mean()),
        nearest_gene_concordance=float((ng_est == ng_true).mean()),
    )
    log("Blind liftover validation (24.7K shared SNPs):", res)
    return res

def _gene_features_from_dosage(X: np.ndarray, W: sparse.csc_matrix) -> tuple[np.ndarray, np.ndarray]:
    if X.shape[1] != W.shape[0]:
        raise ValueError("Mismatch between the SNP dosage and anchor matrix")

    X = X.astype(np.float64, copy=True)
    na = np.isnan(X)
    col_mean = np.nansum(X, axis=0) / np.maximum(1, X.shape[0] - na.sum(axis=0))
    if na.any():
        X[na] = np.take(col_mean, np.where(na)[1])
    X -= X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    valid = (sd.ravel() > 1e-6)
    X[:, valid] /= sd[:, valid]
    X[:, ~valid] = 0.0

    W_col = W.tocsc()
    col_norm = np.sqrt(np.asarray(W_col.power(2).sum(axis=0)).ravel())
    active = np.flatnonzero(col_norm > 0)
    inv = np.zeros_like(col_norm)
    inv[active] = 1.0 / col_norm[active]
    Wn = W_col @ sparse.diags(inv)
    G = X @ Wn[:, active]
    G -= G.mean(axis=0, keepdims=True)
    gsd = G.std(axis=0, keepdims=True)
    ok = gsd.ravel() > 1e-6
    valid_gene = np.zeros(W.shape[1], dtype=bool)
    valid_gene[active[ok]] = True
    return G[:, ok] / gsd[:, ok], valid_gene

def _gene_kernel_from_dosage(X: np.ndarray, W: sparse.csc_matrix) -> np.ndarray:
    G, _ = _gene_features_from_dosage(X, W)
    return (G @ G.T) / G.shape[1]

def _raw_snp_kernel(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64, copy=True)
    na = np.isnan(X)
    col_mean = np.nansum(X, axis=0) / np.maximum(1, X.shape[0] - na.sum(axis=0))
    if na.any():
        X[na] = np.take(col_mean, np.where(na)[1])
    X -= X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    ok = sd.ravel() > 1e-6
    X = X[:, ok] / sd[:, ok]
    return (X @ X.T) / max(X.shape[1], 1)

def test_gmhapmap_vs_grin_concordance(
    W_grin: sparse.csc_matrix,
    W_gm: sparse.csc_matrix,
    gm_ok_mask: np.ndarray,
) -> dict:
    acc = pd.read_csv(GMHAPMAP / "AccessionTable.txt.gz", sep="\t", encoding="latin-1")
    grin_samples = (GENO / "samples.txt").read_text().splitlines()
    grin_norm = {}
    for i, s in enumerate(grin_samples):
        k = re.sub(r"[^A-Z0-9]", "", s.upper())
        grin_norm[k] = i

        m = re.fullmatch(r"PI0*(\d+[A-Z]?)", k)
        if m:
            grin_norm["PI" + m.group(1)] = i

    gm_to_grin, gm_depth = {}, {}
    for r in acc.itertuples(index=False):
        gm_id, raw_name = str(r[0]).strip(), str(r[1])
        m = re.search(r"PI[\s_\-\.]*0*(\d+[\s_\-]*\d*[A-Za-z]?)", raw_name, re.I)
        if m:
            num = re.sub(r"[\s_\-]+", "", m.group(1)).upper().lstrip("0")
            key = "PI" + num
            if key in grin_norm:
                gm_to_grin[gm_id] = grin_norm[key]
                depth = re.search(r"[0-9]+(?:[.][0-9]+)?", str(r[3]))
                gm_depth[gm_id] = float(depth.group()) if depth else -1.0

    matched_gm_cols = []
    matched_grin_rows = []
    with gzip.open(GMHAPMAP / "NonSynSNPs.vcf.gz", "rt") as f:
        for line in f:
            if line.startswith("#CHROM"):
                hdr = line.rstrip("\n").split("\t")

                groups = defaultdict(list)
                for col_i, sname in enumerate(hdr[9:], start=9):
                    if sname in gm_to_grin:
                        groups[gm_to_grin[sname]].append((sname, col_i))
                matched = []
                for gi, group in sorted(groups.items()):
                    group.sort(key=lambda x: (-gm_depth[x[0]], x[0]))
                    matched_gm_cols.append(group[0][1])
                    matched_grin_rows.append(gi)
                    for gm_id, col in group:
                        matched.append(dict(grin_pi=grin_samples[gi], gm_id=gm_id,
                                            depth=gm_depth[gm_id], selected=(col == group[0][1])))
                pd.DataFrame(matched).to_csv(RES / "m1_pi_matching.csv", index=False)
                break
        n_shared = len(matched_gm_cols)
        n_lifted = int(gm_ok_mask.sum())
        X_gm = np.full((n_shared, n_lifted), np.nan, dtype=np.float32)
        gt_map = {"0/0": 0.0, "0|0": 0.0, "0/1": 1.0, "1/0": 1.0, "0|1": 1.0, "1|0": 1.0, "1/1": 2.0, "1|1": 2.0}
        raw_i = 0
        out_i = 0
        for line in f:
            if not gm_ok_mask[raw_i]:
                raw_i += 1
                continue
            parts = line.rstrip("\n").split("\t")
            row_vals = [gt_map.get(parts[c][:3], np.nan) for c in matched_gm_cols]
            X_gm[:, out_i] = row_vals
            out_i += 1
            raw_i += 1

    dos = np.load(GENO / "dosage.npy", mmap_mode="r")

    X_grin = np.asarray(dos[:, matched_grin_rows], dtype=np.float32).T
    X_grin[X_grin < 0] = np.nan

    K_grin_raw = _raw_snp_kernel(X_grin)
    K_gm_raw = _raw_snp_kernel(X_gm)
    G_grin, v_grin = _gene_features_from_dosage(X_grin, W_grin)
    G_gm, v_gm = _gene_features_from_dosage(X_gm, W_gm)
    K_grin_gene = (G_grin @ G_grin.T) / G_grin.shape[1]
    K_gm_gene = (G_gm @ G_gm.T) / G_gm.shape[1]

    shared_g = (W_grin.getnnz(axis=0) > 0) & (W_gm.getnnz(axis=0) > 0)
    variable_shared = v_grin & v_gm
    G_grin = G_grin[:, variable_shared[v_grin]]
    G_gm = G_gm[:, variable_shared[v_gm]]
    K_grin_shared = (G_grin @ G_grin.T) / G_grin.shape[1]
    K_gm_shared = (G_gm @ G_gm.T) / G_gm.shape[1]

    iu = np.triu_indices(n_shared, k=1)
    res = dict(
        matched_wgs_columns=len(matched),
        repeated_grin_accessions=sum(len(x) > 1 for x in groups.values()),
        duplicate_columns_removed=len(matched) - n_shared,
        selection="highest sequencing depth per PI, then ascending GmHapMap ID",
        shared_accessions=int(n_shared),
        shared_variable_genes=int(variable_shared.sum()),
        shared_mapped_genes=int(shared_g.sum()),
        raw_snp_kernel_pearson=float(pearsonr(K_grin_raw[iu], K_gm_raw[iu])[0]),
        raw_snp_kernel_spearman=float(spearmanr(K_grin_raw[iu], K_gm_raw[iu])[0]),
        unified_gene_kernel_pearson=float(pearsonr(K_grin_gene[iu], K_gm_gene[iu])[0]),
        unified_gene_kernel_spearman=float(spearmanr(K_grin_gene[iu], K_gm_gene[iu])[0]),
        shared_gene_kernel_pearson=float(pearsonr(K_grin_shared[iu], K_gm_shared[iu])[0]),
        shared_gene_kernel_spearman=float(spearmanr(K_grin_shared[iu], K_gm_shared[iu])[0]),
    )
    log("Cross-platform GmHapMap NonSyn WGS <-> GRIN 50K concordance:", res)
    return res

def test_soynam_density_concordance(
    W_6k: sparse.csc_matrix, ok_6k: np.ndarray,
    W_29k: sparse.csc_matrix, ok_29k: np.ndarray,
    W_423k: sparse.csc_matrix, ok_423k: np.ndarray,
    n_sub: int = 600,
) -> dict:

    with gzip.open(SOYNAM / "SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz", "rt") as f:
        h6 = f.readline().rstrip("\n").split("\t")
    with gzip.open(SOYNAM / "imputed_5176RILs_29kSNPs_01.txt.gz", "rt") as f:
        h29 = f.readline().rstrip("\n").split("\t")
    with gzip.open(SOYNAM / "imputed_5176RILs_423kSNPs_01.txt.gz", "rt") as f:
        h423 = f.readline().rstrip("\n").split("\t")

    def _norm_ril(s: str) -> str:
        s = s.strip()
        if s.startswith("Parent_"):
            return s[len("Parent_"):]
        return re.sub(r"^(DS\d{2})-", r"\1N", s)

    idx6 = {_norm_ril(s): i for i, s in enumerate(h6) if i >= 4}
    idx29 = {_norm_ril(s): i for i, s in enumerate(h29) if i >= 9}
    idx423 = {_norm_ril(s): i for i, s in enumerate(h423) if i >= 7}
    common = sorted(s for s in set(idx6) & set(idx29) & set(idx423) if s.startswith("DS"))
    rng = np.random.default_rng(SEED)
    sel = sorted(rng.choice(common, min(n_sub, len(common)), replace=False).tolist())
    c6 = [idx6[s] for s in sel]
    c29 = [idx29[s] for s in sel]
    c423 = [idx423[s] for s in sel]

    def read_ab_file(path, cols, ok_mask):
        X = np.full((len(cols), int(ok_mask.sum())), np.nan, dtype=np.float32)

        mp = {"B": 0.0, "H": 1.0, "A": 2.0}
        with gzip.open(path, "rt") as f:
            f.readline()
            ri, oi = 0, 0
            for line in f:
                if not ok_mask[ri]:
                    ri += 1
                    continue
                p = line.rstrip("\n").split("\t")
                if p[idx6["IA3023"]] != "B":
                    raise ValueError("Unexpected SoyNAM founder coding")
                X[:, oi] = [mp.get(p[c], np.nan) for c in cols]
                oi += 1
                ri += 1
        return X

    def read_01_file(path, cols, ok_mask, stride=1):

        keep_idx = np.flatnonzero(ok_mask)[::stride]
        keep_set = set(keep_idx.tolist())
        X = np.full((len(cols), len(keep_idx)), np.nan, dtype=np.float32)
        mp = {"0/0": 0.0, "0/1": 1.0, "1/0": 1.0, "1/1": 2.0}
        with gzip.open(path, "rt") as f:
            f.readline()
            ri, oi = 0, 0
            for line in f:
                if ri in keep_set:
                    p = line.rstrip("\n").split("\t")
                    X[:, oi] = [mp.get(p[c], np.nan) for c in cols]
                    oi += 1
                ri += 1
        return X, keep_idx

    log(f"Reading SoyNAM 6K / 29K / 423K for {len(sel)} common RILs...")
    X6 = read_ab_file(SOYNAM / "SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz", c6, ok_6k)
    X29, _ = read_01_file(SOYNAM / "imputed_5176RILs_29kSNPs_01.txt.gz", c29, ok_29k, stride=1)

    X423, idx_423_sub = read_01_file(SOYNAM / "imputed_5176RILs_423kSNPs_01.txt.gz", c423, ok_423k, stride=4)

    raw_to_lifted = np.full(len(ok_423k), -1, dtype=np.int32)
    raw_to_lifted[ok_423k] = np.arange(int(ok_423k.sum()), dtype=np.int32)
    W_423k_sub = W_423k[raw_to_lifted[idx_423_sub], :]

    K6 = _gene_kernel_from_dosage(X6, W_6k)
    K29 = _gene_kernel_from_dosage(X29, W_29k)
    K423 = _gene_kernel_from_dosage(X423, W_423k_sub)

    iu = np.triu_indices(len(sel), k=1)
    res = dict(
        common_rils_total=len(common),
        evaluated_rils=len(sel),
        sampling_seed=SEED,
        wgs_stride=4,
        wgs_snps_sampled_for_kernel=int(X423.shape[1]),
        gene_kernel_r_6k_vs_29k=float(pearsonr(K6[iu], K29[iu])[0]),
        gene_kernel_r_6k_vs_423k=float(pearsonr(K6[iu], K423[iu])[0]),
        gene_kernel_r_29k_vs_423k=float(pearsonr(K29[iu], K423[iu])[0]),
        gene_kernel_rho_6k_vs_29k=float(spearmanr(K6[iu], K29[iu])[0]),
        gene_kernel_rho_6k_vs_423k=float(spearmanr(K6[iu], K423[iu])[0]),
        gene_kernel_rho_29k_vs_423k=float(spearmanr(K29[iu], K423[iu])[0]),
    )
    log("SoyNAM multi-density concordance (6K vs 29K vs 423K WGS):", res)
    return res

def window_coverage(gt, **masks):
    width = 5_000_000
    bins = ((gt.start + gt.end) // 2 - 1) // width
    data = pd.DataFrame(masks).assign(chrom=gt.chrom, bin=bins)
    groups = data[data.chrom.str.fullmatch("Gm[0-9]{2}")].groupby(["chrom", "bin"])
    counts = groups[list(masks)].sum()
    ix = counts.index.get_level_values("bin")
    counts.insert(0, "first_bp", ix * width + 1)
    counts.insert(1, "last_bp", (ix + 1) * width)
    counts.insert(2, "n_genes", groups.size())
    for key in masks:
        counts[key + "_pct"] = 100 * counts[key] / counts.n_genes
    counts.to_csv(RES / "m1_coverage_windows.csv")

def main():
    gt = gene_table()
    n_gene = len(gt)
    log(f"Reference Wm82.a4 genes: {n_gene}")

    if "--reuse-anchors" in sys.argv:

        def load_panel(prefix):
            df = pd.read_csv(OUT / f"{prefix}_lifted_a4.tsv.gz", sep="\t")
            ok = df["pos_a4"].to_numpy() > 0
            W = sparse.load_npz(OUT / f"{prefix}_anchor_all.npz")
            if not np.array_equal(df["idx"], np.arange(len(df))) or W.shape != (int(ok.sum()), n_gene):
                raise ValueError(f"{prefix} row order or shape is inconsistent")
            return df, ok, {"all": W}

        grin_snp = pd.read_csv(GENO / "snps.tsv", sep="\t")
        W_grin = {"all": sparse.load_npz(OUT / "grin50k_anchor_all.npz")}
        W_grin_win = sparse.load_npz(OUT / "grin50k_anchor_window.npz")
        s6, ok6, W_6k = load_panel("soynam6k")
        s29, ok29, W_29k = load_panel("soynam29k")
        s423, ok423, W_423k = load_panel("soynam423k")
        gm, ok_gm, W_gm = load_panel("gmhapmap_nonsyn")
        liftover_val = blind_liftover_validation(s29, grin_snp, gt)
        by_chrom_acr, _, _ = load_epigenomic_priors(gt)

        def count_acr(df, chrom="chrom_a2", pos="pos_a4"):
            _, in_acr, _ = annotate_snps_with_acr(df[chrom].values, df[pos].values, by_chrom_acr)
            return int(in_acr.sum())

        grin_in_acr = count_acr(grin_snp, "chrom", "pos")
        n_acr_6k = count_acr(s6.loc[ok6])
        n_acr_29k = count_acr(s29.loc[ok29])
        n_acr_423k = count_acr(s423.loc[ok423])
        n_acr_gm = count_acr(gm.loc[ok_gm])
    else:

        chains = build_a2_to_a4_anchors(gt)

        by_chrom_acr, acr_linked, active_meth = load_epigenomic_priors(gt)
        np.save(OUT / "gene_active_methylation.npy", active_meth.astype(np.float32))

        grin_snp = pd.read_csv(GENO / "snps.tsv", sep="\t")
        chrom_corr = build_grin_ld_panel(grin_snp)
        W_grin, mom_grin, W_grin_win, mom_grin_win, W_grin_near, grin_in_acr = anchor_variants_to_genes(
            gt, grin_snp["chrom"].values, grin_snp["pos"].values,
            by_chrom_acr, acr_linked, active_meth, chrom_corr=chrom_corr,
            contexts=CONTEXTS,
        )
        for ctx in CONTEXTS:
            sparse.save_npz(OUT / f"grin50k_anchor_{ctx}.npz", W_grin[ctx])
            np.savez(OUT / f"grin50k_moments_{ctx}.npz", m1=mom_grin[ctx][0], m2=mom_grin[ctx][1])
        sparse.save_npz(OUT / "grin50k_anchor_window.npz", W_grin_win)
        np.savez(OUT / "grin50k_moments_window.npz", m1=mom_grin_win[0], m2=mom_grin_win[1])
        sparse.save_npz(OUT / "grin50k_anchor_nearest.npz", W_grin_near)
        del chrom_corr

        s6 = load_soynam_6k_meta()
        p4, ok6 = lift_positions_vec(chains, s6["chrom_a2"].values, s6["pos_a2"].values)
        s6["pos_a4"] = p4
        s6.to_csv(OUT / "soynam6k_lifted_a4.tsv.gz", sep="\t", index=False, compression="gzip")
        W_6k, _, _, _, _, n_acr_6k = anchor_variants_to_genes(
            gt, s6.loc[ok6, "chrom_a2"].values, s6.loc[ok6, "pos_a4"].values,
            by_chrom_acr, acr_linked, active_meth, chrom_corr=None, contexts=["all"],
        )
        sparse.save_npz(OUT / "soynam6k_anchor_all.npz", W_6k["all"])

        s29 = load_soynam_29k_meta()
        p4, ok29 = lift_positions_vec(chains, s29["chrom_a2"].values, s29["pos_a2"].values)
        s29["pos_a4"] = p4
        s29.to_csv(OUT / "soynam29k_lifted_a4.tsv.gz", sep="\t", index=False, compression="gzip")
        liftover_val = blind_liftover_validation(s29, grin_snp, gt)
        W_29k, _, _, _, _, n_acr_29k = anchor_variants_to_genes(
            gt, s29.loc[ok29, "chrom_a2"].values, s29.loc[ok29, "pos_a4"].values,
            by_chrom_acr, acr_linked, active_meth, chrom_corr=None, contexts=["all"],
        )
        sparse.save_npz(OUT / "soynam29k_anchor_all.npz", W_29k["all"])

        s423 = load_soynam_423k_meta()
        p4, ok423 = lift_positions_vec(chains, s423["chrom_a2"].values, s423["pos_a2"].values)
        s423["pos_a4"] = p4
        s423.to_csv(OUT / "soynam423k_lifted_a4.tsv.gz", sep="\t", index=False, compression="gzip")
        W_423k, _, W_423k_win, _, _, n_acr_423k = anchor_variants_to_genes(
            gt, s423.loc[ok423, "chrom_a2"].values, s423.loc[ok423, "pos_a4"].values,
            by_chrom_acr, acr_linked, active_meth, chrom_corr=None, contexts=CONTEXTS,
        )
        for ctx in CONTEXTS:
            sparse.save_npz(OUT / f"soynam423k_anchor_{ctx}.npz", W_423k[ctx])
        sparse.save_npz(OUT / "soynam423k_anchor_window.npz", W_423k_win)

        gm = load_gmhapmap_nonsyn_meta()
        p4, ok_gm = lift_positions_vec(chains, gm["chrom_a2"].values, gm["pos_a2"].values)
        gm["pos_a4"] = p4
        gm.to_csv(OUT / "gmhapmap_nonsyn_lifted_a4.tsv.gz", sep="\t", index=False, compression="gzip")
        W_gm, _, _, _, _, n_acr_gm = anchor_variants_to_genes(
            gt, gm.loc[ok_gm, "chrom_a2"].values, gm.loc[ok_gm, "pos_a4"].values,
            by_chrom_acr, acr_linked, active_meth, chrom_corr=None,
            is_nonsyn=True, contexts=["all"],
        )
        sparse.save_npz(OUT / "gmhapmap_nonsyn_anchor_all.npz", W_gm["all"])
    hap_info = load_gmhapmap_gene_haplotypes(gt)

    def cov_mask(W):
        return np.asarray(W.getnnz(axis=0) > 0, dtype=bool)

    m_grin = cov_mask(W_grin["all"])
    m_grin_win = cov_mask(W_grin_win)
    m_6k = cov_mask(W_6k["all"])
    m_29k = cov_mask(W_29k["all"])
    m_423k = cov_mask(W_423k["all"])
    m_gm = cov_mask(W_gm["all"])
    gidx = {g: i for i, g in enumerate(gt["id"])}
    m_hap = np.zeros(n_gene, dtype=bool)
    for g in hap_info["a4_gene_set"]:
        m_hap[gidx[g]] = True
    m_union = m_grin | m_6k | m_29k | m_423k | m_gm | m_hap

    window_coverage(gt, soynam6k=m_6k, soynam29k=m_29k, soynam423k=m_423k, grin50k=m_grin,
                    hap=m_hap, gmhapmap_nonsyn=m_gm, union=m_union)
    coverage_rows = [
        dict(platform="SoyNAM_6K", assembly="Wm82.a2->a4", raw_variants=len(s6), lifted_variants=int(ok6.sum()),
             variants_in_acr=n_acr_6k, genes_covered=int(m_6k.sum()), coverage_pct=100.0 * m_6k.mean(),
             mean_variants_per_covered_gene=float(W_6k["all"].getnnz(0)[m_6k].mean())),
        dict(platform="SoyNAM_29K", assembly="Wm82.a2->a4", raw_variants=len(s29), lifted_variants=int(ok29.sum()),
             variants_in_acr=n_acr_29k, genes_covered=int(m_29k.sum()), coverage_pct=100.0 * m_29k.mean(),
             mean_variants_per_covered_gene=float(W_29k["all"].getnnz(0)[m_29k].mean())),
        dict(platform="GRIN_50K_window20kb", assembly="Wm82.a4", raw_variants=len(grin_snp), lifted_variants=len(grin_snp),
             variants_in_acr=grin_in_acr, genes_covered=int(m_grin_win.sum()), coverage_pct=100.0 * m_grin_win.mean(),
             mean_variants_per_covered_gene=float(W_grin_win.getnnz(0)[m_grin_win].mean())),
        dict(platform="GRIN_50K_HCAF", assembly="Wm82.a4", raw_variants=len(grin_snp), lifted_variants=len(grin_snp),
             variants_in_acr=grin_in_acr, genes_covered=int(m_grin.sum()), coverage_pct=100.0 * m_grin.mean(),
             mean_variants_per_covered_gene=float(W_grin["all"].getnnz(0)[m_grin].mean())),
        dict(platform="SoyNAM_423K_WGS", assembly="Wm82.a2->a4", raw_variants=len(s423), lifted_variants=int(ok423.sum()),
             variants_in_acr=n_acr_423k, genes_covered=int(m_423k.sum()), coverage_pct=100.0 * m_423k.mean(),
             mean_variants_per_covered_gene=float(W_423k["all"].getnnz(0)[m_423k].mean())),
        dict(platform="GmHapMap_NonSyn_WGS", assembly="Wm82.a2->a4", raw_variants=len(gm), lifted_variants=int(ok_gm.sum()),
             variants_in_acr=n_acr_gm, genes_covered=int(m_gm.sum()), coverage_pct=100.0 * m_gm.mean(),
             mean_variants_per_covered_gene=float(W_gm["all"].getnnz(0)[m_gm].mean())),
        dict(platform="GmHapMap_GeneHaplotypes", assembly="Wm82.a2->a4", raw_variants=hap_info["variant_rows"],
             lifted_variants=hap_info["mapped_rows"], variants_in_acr=None, genes_covered=int(m_hap.sum()),
             coverage_pct=100.0 * m_hap.mean(), mean_variants_per_covered_gene=np.nan),
        dict(platform="Unified_MultiPlatform_Union", assembly="Wm82.a4_unified",
             raw_variants=len(s6) + len(s29) + len(grin_snp) + len(s423) + len(gm),
             lifted_variants=int(ok6.sum() + ok29.sum() + len(grin_snp) + ok423.sum() + ok_gm.sum()),
             variants_in_acr=n_acr_6k + n_acr_29k + grin_in_acr + n_acr_423k + n_acr_gm,
             genes_covered=int(m_union.sum()), coverage_pct=100.0 * m_union.mean(),
             mean_variants_per_covered_gene=np.nan),
    ]
    cov_df = pd.DataFrame(coverage_rows)
    cov_df.to_csv(RES / "m1_cross_platform_coverage.csv", index=False)
    print("\n=== Cross-Platform Gene Coverage ===")
    print(cov_df.to_string(index=False))

    gm_grin_conc = test_gmhapmap_vs_grin_concordance(W_grin["all"], W_gm["all"], ok_gm)
    soynam_conc = test_soynam_density_concordance(W_6k["all"], ok6, W_29k["all"], ok29, W_423k["all"], ok423)

    summary = dict(
        reference_genes=n_gene,
        blind_liftover_validation=liftover_val,
        gmhapmap_vs_grin_concordance=gm_grin_conc,
        soynam_density_concordance=soynam_conc,
        variant_count_scope="Union counts sum SNP/variant records across five panels without deduplication. Gene coverage also includes gene haplotypes.",
        genes_covered_without_haplotypes=int((m_grin | m_6k | m_29k | m_423k | m_gm).sum()),
        coverage=[{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in coverage_rows],
    )
    dump_json(RES / "m1_anchor_summary.json", summary)
    log("Step 1 completed successfully.")

if __name__ == "__main__":
    main()
