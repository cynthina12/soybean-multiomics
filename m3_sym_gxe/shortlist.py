# 基于符号回归的多基因组合分析方法（SymG×E）
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import sparse
from common.graph import rwr
from m2_ld_tcr.loci import gene_pool

def directional_screen(
    snp_z_signed: np.ndarray,
    W_anchor: sparse.csc_matrix,
    A_ctx: sparse.csr_matrix,
    bio_prior: np.ndarray,
    gt: pd.DataFrame,
    n_select: int = 50,
    min_sep_bp: int = 1_500_000,
) -> tuple[list[int], np.ndarray]:
    n_gene = len(gt)
    z2 = snp_z_signed**2

    num = np.asarray(W_anchor.T @ z2).ravel()
    w1 = np.asarray(W_anchor.sum(axis=0)).ravel()
    z_g = np.where(w1 > 0, np.sqrt(np.maximum(num / np.maximum(w1, 1e-9), 0.0)), 0.0)

    abs_z = np.abs(snp_z_signed)
    col = np.repeat(np.arange(n_gene), np.diff(W_anchor.indptr))
    max_z = np.zeros(n_gene, dtype=np.float64)
    np.maximum.at(max_z, col, abs_z[W_anchor.indices] * np.sqrt(W_anchor.data))
    z_gene = 0.55 * z_g + 0.45 * max_z

    chroms = gt["chrom"].values
    mids = ((gt["start"].values + gt["end"].values) // 2).astype(np.int64)
    uniq_chr = sorted(c for c in np.unique(chroms) if str(c).startswith("Gm"))
    seed = np.where(z_gene > 1.5, np.log1p(z_gene**2), 0.0)
    Y_chr = np.zeros((n_gene, len(uniq_chr)), dtype=np.float64)
    for i, c in enumerate(uniq_chr):
        m = chroms == c
        Y_chr[m, i] = seed[m]
    F_chr = rwr(A_ctx, Y_chr, restart=0.45, iters=15)
    F_tot = F_chr.sum(axis=1)
    F_trans = np.zeros(n_gene, dtype=np.float64)
    for i, c in enumerate(uniq_chr):
        m = chroms == c
        F_trans[m] = np.maximum(F_tot[m] - F_chr[m, i], 0.0)
    deg = np.asarray(A_ctx.sum(axis=1)).ravel()
    F_tn = F_trans / np.maximum(np.sqrt(deg), 0.35)
    ts = float(np.quantile(F_tn[F_tn > 0], 0.99)) if (F_tn > 0).any() else 1.0
    t_norm = np.clip(F_tn / max(ts, 1e-9), 0.0, 1.5)

    pc_all = 0.55 * t_norm + 0.45 * bio_prior
    loc_rel = np.ones(n_gene, dtype=np.float64)
    for c in uniq_chr:
        idx = np.flatnonzero(chroms == c)
        ord_c = np.argsort(mids[idx])
        idx = idx[ord_c]
        pos = mids[idx]
        pc = pc_all[idx]
        lo = np.searchsorted(pos, pos - 500_000, side="left")
        hi = np.searchsorted(pos, pos + 500_000, side="right")
        cs = np.r_[0.0, np.cumsum(pc)]
        wm = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
        loc_rel[idx] = np.clip((pc + 0.15) / (wm + 0.15), 0.45, 2.20)

    ld_tcr = z_gene * (0.45 + 0.55 * loc_rel) * (
        1.0 + 0.45 * t_norm + 0.35 * bio_prior
    ) + 1.0 * t_norm * bio_prior * np.minimum(z_gene, 3.0)

    order = np.argsort(-ld_tcr, kind="stable")
    selected: list[int] = []
    by_chr_pos: dict[str, list[int]] = defaultdict(list)
    for g in order:
        if len(selected) >= n_select:
            break
        if w1[g] <= 0 or z_gene[g] < 1.2:
            continue
        c = str(chroms[g])
        p = int(mids[g])
        if any(abs(p - op) < min_sep_bp for op in by_chr_pos[c]):
            continue
        by_chr_pos[c].append(p)
        selected.append(int(g))
    return selected, ld_tcr

def combined_pool(ranked, direct, w, z, tested, budget=25):

    mined = gene_pool(ranked["ld_tcr"], ranked["marker"], ranked["ld_group"], w, z, tested, budget)
    quota = budget // 3
    w = w.copy()
    w.data[~tested[w.indices]] = 0.0
    w.eliminate_zeros()
    signatures = set()
    counts = defaultdict(int)
    chosen = []
    sources = []

    def choose(i, source):
        if ranked["marker"][i] < 0 or i in chosen:
            return
        k = int(ranked["ld_group"][i])
        if counts.get(k, 0) >= 2 or (k in counts and len(chosen) - len(counts) >= 5):
            return
        a, b = w.indptr[i : i + 2]
        idx = w.indices[a:b]
        weights = w.data[a:b] * np.maximum(np.abs(z[idx]), 0.25)
        top = np.argsort(-weights)[:3]
        sig = tuple(sorted(zip(idx[top], np.round(weights[top] / weights[top].sum(), 9))))
        if sig in signatures:
            return
        signatures.add(sig)
        counts[k] += 1
        chosen.append(int(i))
        sources.append(source)

    for i in mined[:quota]:
        choose(i, "LD-TCR")
    for label, order in (("direct", direct), ("LD-TCR", mined[quota:])):
        for i in order:
            if len(chosen) == budget:
                break
            choose(i, label)
    assert len(chosen) == budget and len(counts) >= budget - 5

    perm = sorted(
        range(len(chosen)), key=lambda j: 3 * j if j < quota else 3 * ((j - quota) // 2) + 1 + (j - quota) % 2
    )
    return [chosen[j] for j in perm], [sources[j] for j in perm]
