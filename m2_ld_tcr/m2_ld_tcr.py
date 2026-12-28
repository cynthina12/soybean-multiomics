# 跨染色体多组学网络驱动的基因挖掘方法（LD-TCR / LD-TCR-Set）
from __future__ import annotations

import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.stats import hypergeom, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ART, DB_OMICS, RES, SEED, dump_json, log
from common.graph import gene_table, load_graph, rwr

from m2_ld_tcr.loci import prioritize, anchor

OUT = ART / "m2"

GRIN_TRAITS = ["OIL", "PROTEIN", "OLEIC", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
NAM_TRAITS = ["OIL", "PROTEIN", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
SHARED_TRAITS = ["OIL", "PROTEIN", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
TRAIT_CTX = {
    "OIL": "seed",
    "PROTEIN": "seed",
    "OLEIC": "seed",
    "SEEDWEIGHT": "seed",
    "HEIGHT": "shoot",
    "YIELD": "shoot",
    "FLOWERDATE": "flower",
    "MATDATE": "flower",
}

def load_multimodal_priors(gt: pd.DataFrame) -> dict[str, np.ndarray]:

    g_all = np.load(ART / "m1/g_activity_all.npy").astype(np.float64)

    W_gm = sparse.load_npz(ART / "m1/anchor/gmhapmap_nonsyn_anchor_all.npz")
    ns_cnt = np.log1p(np.asarray(W_gm.getnnz(axis=0), dtype=np.float64))
    ns_norm = ns_cnt / max(float(np.quantile(ns_cnt, 0.99)), 1e-6)
    ns_norm = np.clip(ns_norm, 0.0, 1.0)

    act_meth = np.load(ART / "m1/anchor/gene_active_methylation.npy").astype(np.float64)

    B_dap = sparse.load_npz(ART / "m1/dap_directed_tf_target.npz")
    is_tf = (np.asarray(B_dap.sum(axis=1)).ravel() > 0).astype(np.float64)

    priors = {}
    for ctx in ("seed", "flower", "shoot", "all"):
        gc = np.load(ART / f"m1/g_activity_{ctx}.npy").astype(np.float64)
        spec = np.clip((gc - g_all) / (np.std(gc - g_all) + 1e-6), -1.0, 3.0)
        spec01 = np.clip((spec + 1.0) / 4.0, 0.0, 1.0)

        b = 0.40 * gc + 0.25 * spec01 + 0.15 * ns_norm + 0.10 * act_meth + 0.10 * is_tf
        priors[ctx] = b
    return priors

def load_gene_sets(gt: pd.DataFrame) -> dict[str, np.ndarray]:
    gidx = {g: i for i, g in enumerate(gt["id"])}
    sets: dict[str, set[int]] = defaultdict(set)

    con = sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True)
    for pw, g in con.execute("SELECT pathway, gene FROM pathway_gene"):
        if g in gidx:
            sets[f"PW:{pw}"].add(gidx[g])
    con.close()

    go_re = re.compile(r"GO:\d{7}")
    for gi, desc in enumerate(gt["description"].fillna("")):
        for go in go_re.findall(desc):
            sets[go].add(gi)

    filtered = {k: np.array(sorted(v), dtype=np.int32) for k, v in sets.items() if 8 <= len(v) <= 300}
    n_pw = sum(1 for k in filtered if k.startswith("PW:"))
    n_go = len(filtered) - n_pw
    log(f"Loaded functional gene sets (8..300 genes): total={len(filtered)} (pathways={n_pw}, GO={n_go})")
    return filtered

def compute_ld_tcr_scores(
    z_gene: np.ndarray,
    A_ctx: sparse.csr_matrix,
    bio_prior: np.ndarray,
    gt: pd.DataFrame,
    restart: float = 0.45,
    iters: int = 20,
    locus_radius_bp: int = 500_000,
):
    n = len(z_gene)
    chroms = gt["chrom"].values
    mids = ((gt["start"].values + gt["end"].values) // 2).astype(np.int64)
    uniq_chr = sorted(c for c in np.unique(chroms) if str(c).startswith("Gm"))

    z_pos = np.maximum(np.nan_to_num(z_gene, nan=0.0), 0.0)

    source = np.arange(n)
    z_ld = z_pos.copy()
    decay_bp = 220_000.0
    for c in uniq_chr:
        idx = np.flatnonzero(chroms == c)
        ord_c = np.argsort(mids[idx])
        idx = idx[ord_c]
        pos = mids[idx]
        zv = z_pos[idx]

        peaks = np.flatnonzero(zv >= 3.0)
        if len(peaks) == 0:
            continue
        p_pos = pos[peaks]
        p_val = zv[peaks]

        lo = np.searchsorted(pos, p_pos - locus_radius_bp, side="left")
        hi = np.searchsorted(pos, p_pos + locus_radius_bp, side="right")
        loc_pot = zv.copy()
        for k_i in range(len(peaks)):
            s, e = lo[k_i], hi[k_i]
            d = np.abs(pos[s:e] - p_pos[k_i])
            pot = p_val[k_i] * np.exp(-d / decay_bp) * 0.85
            source[idx[s:e][pot > loc_pot[s:e]]] = idx[peaks[k_i]]
            loc_pot[s:e] = np.maximum(loc_pot[s:e], pot)
        z_ld[idx] = loc_pot

    seed = np.where(z_pos > 1.5, np.log1p(z_pos**2), 0.0)

    std_rwr = rwr(A_ctx, seed, restart=0.35, iters=30)

    Y_chr = np.zeros((n, len(uniq_chr)), dtype=np.float64)
    for i, c in enumerate(uniq_chr):
        m = chroms == c
        Y_chr[m, i] = seed[m]
    F_chr = rwr(A_ctx, Y_chr, restart=restart, iters=iters)
    F_total = F_chr.sum(axis=1)
    F_trans = np.zeros(n, dtype=np.float64)
    for i, c in enumerate(uniq_chr):
        m = chroms == c
        F_trans[m] = np.maximum(F_total[m] - F_chr[m, i], 0.0)

    null_deg = np.asarray(A_ctx.sum(axis=1)).ravel()
    F_trans_norm = F_trans / np.maximum(np.sqrt(null_deg), 0.35)
    t_scale = float(np.quantile(F_trans_norm[F_trans_norm > 0], 0.99)) if (F_trans_norm > 0).any() else 1.0
    t_norm = np.clip(F_trans_norm / max(t_scale, 1e-9), 0.0, 1.5)

    prior_comb = 0.55 * t_norm + 0.45 * bio_prior
    local_rel = np.ones(n, dtype=np.float64)
    for c in uniq_chr:
        idx = np.flatnonzero(chroms == c)
        order = np.argsort(mids[idx])
        idx = idx[order]
        pos = mids[idx]
        pc = prior_comb[idx]
        lo = np.searchsorted(pos, pos - locus_radius_bp, side="left")
        hi = np.searchsorted(pos, pos + locus_radius_bp, side="right")
        csum = np.r_[0.0, np.cumsum(pc)]
        w_mean = (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)
        adv = (pc + 0.12) / (w_mean + 0.12)
        local_rel[idx] = np.clip(adv, 0.35, 2.80)

    ld_tcr = z_ld * (0.25 + 0.75 * local_rel) * (
        1.0 + 0.65 * t_norm + 0.55 * bio_prior
    ) + 0.85 * t_norm * bio_prior * np.minimum(z_ld + 0.5, 3.0)
    return ld_tcr, std_rwr, t_norm, local_rel, source

@lru_cache(maxsize=3)
def diffusion_operator(context):

    return (0.75 * load_graph("consensus", context) + 0.25 * load_graph("hcaf", context)).tocsr()

def rank_panel(pop, tr, d, A, prior, gt, sample):
    z = d["z_hcaf"].astype(float)
    base, std, trans, local, source = compute_ld_tcr_scores(z, diffusion_operator(TRAIT_CTX[tr]), prior, gt)
    data = prioritize(
        pop,
        sample,
        gt,
        anchor(pop, TRAIT_CTX[tr]),
        d["z_snp"],
        d["tested_snp"],
        z,
        d["z_win"],
        base,
        source,
        prior,
        trans,
    )
    data.update(std_rwr=std, t_trans=trans, local_rel=local, z_hcaf=z, tested_hcaf=d["tested_hcaf"])
    return data

ORA = {"ORA_strict_1e5": 1e-5, "ORA_mod_1e3": 1e-3, "ORA_loose_1e2": 1e-2}
SET_METHODS = (*ORA, "WeightedKS", "CompetitiveMeanZ", "Standard_RWR_Set", "LD_TCR_Set")
GENE_METHODS = ("GWAS_HCAF_z", "WeightedMeanAbsZ", "Standard_RWR", "LD_TCR")

def unique_gene_sets(gene_sets: dict[str, np.ndarray]):
    seen, unique, aliases = {}, {}, []
    for key in sorted(gene_sets):
        members = tuple(sorted(set(map(int, gene_sets[key]))))
        representative = seen.setdefault(members, key)
        if representative == key:
            unique[key] = np.array(members, dtype=int)
        aliases.append(dict(set_id=key, representative=representative, n_members=len(members)))
    return unique, pd.DataFrame(aliases)

def _weighted_ks(weights: np.ndarray, end_ranks: np.ndarray, idx: np.ndarray):
    n, size = len(weights), idx.shape[1]
    order = np.argsort(end_ranks[idx], axis=1)
    pos = np.take_along_axis(idx, order, axis=1)
    hits = np.cumsum(weights[pos], axis=1)
    total = hits[:, -1:]
    hits = np.divide(hits, total, where=total > 0, out=np.zeros_like(hits))
    misses = (end_ranks[pos] - np.arange(1, size + 1)) / (n - size)
    return np.maximum(0.0, (hits - misses).max(axis=1))

def _ks_scores(p: np.ndarray, sets: dict[str, np.ndarray], n_perm: int = 300):
    n = len(p)
    end_ranks = rankdata(p, method="max")
    weights = -np.log10(np.clip(p, np.finfo(float).tiny, 1.0))
    by_size = defaultdict(list)
    for key, idx in sets.items():
        by_size[len(idx)].append(key)

    out = {}
    for size, keys in sorted(by_size.items()):
        rng = np.random.default_rng([SEED, n, size])
        null_ix = np.stack([rng.choice(n, size, replace=False) for _ in range(n_perm)])
        null = _weighted_ks(weights, end_ranks, null_ix)
        obs = _weighted_ks(weights, end_ranks, np.stack([sets[k] for k in keys]))
        std = null.std()
        normalized = (obs - null.mean()) / std if std > 1e-12 else np.zeros_like(obs)
        out.update(zip(keys, map(float, normalized)))
    return out

def rank_gene_sets_all_methods(
    z_gene: np.ndarray,
    p_gene: np.ndarray,
    ld_tcr_score: np.ndarray,
    std_rwr_score: np.ndarray,
    t_trans: np.ndarray,
    A_ctx: sparse.csr_matrix,
    gene_sets: dict[str, np.ndarray],
    *,
    tested_hcaf: np.ndarray,
    ld_group: np.ndarray,
) -> dict[str, dict[str, float]]:
    if tested_hcaf.dtype != np.bool_ or tested_hcaf.shape != z_gene.shape:
        raise ValueError("tested_hcaf must be a per-gene boolean QC mask")
    tested = np.flatnonzero(tested_hcaf)
    n = len(tested)
    if n < 5:
        raise ValueError("Insufficient tested genes")
    z, p, tcr, rwr_values, trans = (
        np.asarray(v[tested], dtype=float) for v in (z_gene, p_gene, ld_tcr_score, std_rwr_score, t_trans)
    )
    if not np.isfinite([z, p, tcr, rwr_values, trans]).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid scores in the tested gene universe")

    local = np.full(len(z_gene), -1, dtype=int)
    local[tested] = np.arange(n)
    members = {}
    for key, indices in gene_sets.items():
        idx = local[indices]
        idx = idx[idx >= 0]
        if 4 <= len(idx) < n:
            members[key] = idx
    scores = {m: {} for m in SET_METHODS}
    scores["WeightedKS"] = _ks_scores(p, members)
    significant = {key: p < cutoff for key, cutoff in ORA.items()}
    totals = {key: int(mask.sum()) for key, mask in significant.items()}

    def center_scale(x):
        sd = x.std()
        return (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)

    zz = center_scale(z)
    zr = center_scale(rwr_values)
    zt = center_scale(trans)
    u = (rankdata(-tcr, method="average") - 0.5) / n
    tail = center_scale(np.maximum(-np.log10(u) - 1.30, 0.0))
    signal = np.log1p(np.maximum(tcr - np.median(tcr), 0.0))
    signal /= max(float(np.quantile(signal, 0.995)), 1e-6)
    graph = A_ctx[tested][:, tested].tocsr()
    degree = np.asarray(graph.sum(axis=1)).ravel()
    total_weight = float(degree.sum()) + 1e-9

    independent_view, network_view, support = [], [], []

    groups = ld_group[tested]
    group, gi, gsizes = np.unique(groups, return_inverse=True, return_counts=True)
    locus_min = np.ones(len(group))
    np.minimum.at(locus_min, gi, p)
    locus_deg = np.bincount(gi, weights=degree) / gsizes

    stratum = np.minimum(np.floor(np.log2(gsizes)).astype(int), 3)
    s2 = 2 * stratum
    for a in np.unique(stratum):
        hit = stratum == a
        s2[hit] += (locus_deg[hit] > np.median(locus_deg[hit])).astype(int)
    cuts = np.array(list(ORA.values()))
    probs = np.stack([np.bincount(s2, weights=locus_min < t, minlength=8) for t in cuts], axis=1)
    probs /= np.maximum(np.bincount(s2, minlength=8), 1)[:, None]

    for key, idx in members.items():
        size = len(idx)
        for method, mask in significant.items():
            hits = int(mask[idx].sum())
            lp = hypergeom.logsf(hits - 1, n, totals[method], size) if hits else 0.0
            scores[method][key] = float(-lp / np.log(10.0))

        scale = np.sqrt(size * (n - size) / (n - 1))
        scores["CompetitiveMeanZ"][key] = float(zz[idx].sum() / scale)
        scores["Standard_RWR_Set"][key] = float(zr[idx].sum() / scale)

        tail_z = float(tail[idx].sum() / scale)
        trans_z = float(zt[idx].sum() / scale)
        s = signal[idx]
        observed = float(s @ (graph[idx][:, idx] @ s))
        expected = float(degree[idx].sum()) ** 2 / total_weight
        cohesion = np.log1p(observed / max(expected * (s.mean() ** 2 + 0.05), 1e-4))
        net = tail_z + 0.35 * max(trans_z, 0.0) + 0.20 * min(cohesion, 4.0) * max(tail_z, 0.0)
        loc, loc_idx = np.unique(gi[idx], return_inverse=True)
        loc_p = np.ones(len(loc))
        np.minimum.at(loc_p, loc_idx, p[idx])
        hits = (loc_p[:, None] < cuts).sum(axis=0)
        expected_hits = probs[s2[loc]].sum(axis=0)

        dev = 2.0 * (
            hits * np.log(np.maximum(1, hits) / np.maximum(expected_hits, 1.0e-8)) - hits + expected_hits
        )
        excess = np.where(hits > expected_hits, np.sqrt(np.maximum(0, dev)), 0.0)
        independent = 0.5 * (excess.max() + excess.mean())
        independent_view.append(independent)
        network_view.append(net)
        support.append(hits.tolist())

    def vote(values):
        r = rankdata(-np.asarray(values))
        return 20.0 / (20.0 + r)

    assoc = np.array([list(scores[k].values()) for k in ORA]).T
    count = np.asarray(support)
    weighted = assoc * np.minimum(1.0, count / 2.0)

    joint = (
        0.5 * vote(weighted[:, 0])
        + vote(weighted[:, 1])
        + vote(weighted[:, 2])
        + vote(independent_view)
        + vote(network_view)
    )
    scores["LD_TCR_Set"] = dict(zip(members, map(float, joint)))
    return scores

def extract_compact_core_module(
    ld_tcr_score: np.ndarray,
    z_gene: np.ndarray,
    A_ctx: sparse.csr_matrix,
    gt: pd.DataFrame,
    n_peaks: int = 20,
    ld_group: np.ndarray | None = None,
    n_partners: int = 5,
) -> list[dict]:
    chroms = gt["chrom"].values
    mids = ((gt["start"].values + gt["end"].values) // 2).astype(np.int64)
    gids = gt["id"].values
    order = np.argsort(-ld_tcr_score, kind="stable")

    selected: list[int] = []
    sel_meta: list[dict] = []
    by_chr_pos: dict[str, list[int]] = defaultdict(list)

    seen_groups = set()
    for g in order:
        if len(selected) >= n_peaks:
            break
        if ld_group[g] in seen_groups:
            continue
        c = str(chroms[g])
        p = int(mids[g])
        seen_groups.add(ld_group[g])
        by_chr_pos[c].append(p)
        selected.append(int(g))
        sel_meta.append(
            dict(
                gene_idx=int(g),
                gene=str(gids[g]),
                chrom=c,
                pos=p,
                role="lead_locus",
                ld_tcr=float(ld_tcr_score[g]),
                z_gwas=float(z_gene[g]),
            )
        )

    if selected and n_partners > 0:
        sel_arr = np.array(selected, dtype=np.int32)
        conn = np.asarray(A_ctx[:, sel_arr].sum(axis=1)).ravel()
        conn_cnt = np.asarray((A_ctx[:, sel_arr] > 0).sum(axis=1)).ravel()
        conn[sel_arr] = -1.0

        cand = np.flatnonzero((conn_cnt >= 2) & (z_gene > 1.2) & (conn > 0))
        if len(cand) > 0:
            p_score = conn[cand] * np.log1p(z_gene[cand])
            for gi in cand[np.argsort(-p_score, kind="stable")]:
                if len(sel_meta) >= len(selected) + n_partners:
                    break
                c = str(chroms[gi])
                p = int(mids[gi])
                if ld_group[gi] in seen_groups:
                    continue
                seen_groups.add(ld_group[gi])
                by_chr_pos[c].append(p)
                sel_meta.append(
                    dict(
                        gene_idx=int(gi),
                        gene=str(gids[gi]),
                        chrom=c,
                        pos=p,
                        role="network_bridge",
                        ld_tcr=float(ld_tcr_score[gi]),
                        z_gwas=float(z_gene[gi]),
                    )
                )
    return sel_meta

def evaluate_known_genes(
    pop: str,
    traits: list[str],
    gene_scores: dict[str, dict[str, np.ndarray]],
    gt: pd.DataFrame,
    known_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    chroms = gt["chrom"].values
    mids = ((gt["start"].values + gt["end"].values) // 2).astype(np.int64)
    methods = list(next(iter(gene_scores.values())).keys())

    detail_rows = []
    for tr in traits:
        sub_k = known_df[known_df["traits"].str.contains(rf"(?:^|;){tr}(?:$|;)", regex=True)]

        gw_ranks = {}
        for m in methods:
            s = gene_scores[tr][m]
            if not np.isfinite(s).all():
                raise ValueError(f"Nonfinite scores for {pop} {tr} {m}")
            gw_ranks[m] = rankdata(-s, method="average")

        for r in sub_k.itertuples(index=False):
            gi = int(r.gene_idx)
            c = r.chrom
            p = int((r.start + r.end) // 2)

            loc_mask = (chroms == c) & (np.abs(mids - p) <= 500_000)
            loc_idx = np.flatnonzero(loc_mask)
            n_loc = len(loc_idx)

            peak_z = float(np.max(gene_scores[tr]["GWAS_HCAF_z"][loc_idx]))

            for m in methods:
                s = gene_scores[tr][m]
                loc_s = s[loc_idx]

                loc_rank = 0.5 + np.sum(loc_s > s[gi]) + 0.5 * np.sum(loc_s == s[gi])
                detail_rows.append(
                    dict(
                        population=pop,
                        trait=tr,
                        gene=r.gene,
                        symbol=r.symbol,
                        chrom=c,
                        method=m,
                        gw_rank=float(gw_ranks[m][gi]),
                        loc_rank=loc_rank,
                        loc_n_genes=n_loc,
                        loc_pct=loc_rank / max(n_loc, 1),
                        peak_z_500kb=peak_z,
                        active_pair=bool(peak_z >= 3.0),
                        gene_score=float(s[gi]),
                    )
                )

    ddf = pd.DataFrame(detail_rows)
    summ_rows = []
    for m, sub in ddf.groupby("method"):
        act = sub[sub["active_pair"]]
        summ_rows.append(
            dict(
                population=pop,
                method=m,
                n_pairs_total=len(sub),
                gw_top20=int((sub["gw_rank"] <= 20).sum()),
                gw_top100=int((sub["gw_rank"] <= 100).sum()),
                gw_top500=int((sub["gw_rank"] <= 500).sum()),
                gw_top1000=int((sub["gw_rank"] <= 1000).sum()),
                gw_median_rank=float(sub["gw_rank"].median()),
                gw_mrr=float(np.mean(1.0 / sub["gw_rank"])),
                n_active_pairs=len(act),
                loc_top1=int((act["loc_rank"] <= 1).sum()) if len(act) else 0,
                loc_top3=int((act["loc_rank"] <= 3).sum()) if len(act) else 0,
                loc_top5=int((act["loc_rank"] <= 5).sum()) if len(act) else 0,
                loc_top10=int((act["loc_rank"] <= 10).sum()) if len(act) else 0,
                loc_median_rank=float(act["loc_rank"].median()) if len(act) else np.nan,
                loc_median_pct=float(act["loc_pct"].median()) if len(act) else np.nan,
                loc_mrr=float(np.mean(1.0 / act["loc_rank"])) if len(act) else np.nan,
            )
        )
    sdf = pd.DataFrame(summ_rows).sort_values("loc_mrr", ascending=False)
    return ddf, sdf

def evaluate_pathway_ranking(pop, traits, set_scores, gene_sets, known_df, tested_by_trait):
    rows, score_rows = [], []
    for tr in traits:
        tested = tested_by_trait[tr]
        selected = known_df["traits"].str.contains(rf"(?:^|;){tr}(?:$|;)", regex=True)
        known_idx = set(known_df.loc[selected, "gene_idx"].astype(int))
        keys = sorted(set_scores[tr]["LD_TCR_Set"])
        values = {m: np.array([score[s] for s in keys]) for m, score in set_scores[tr].items()}
        if any(sorted(v) != keys for v in set_scores[tr].values()):
            raise ValueError("Functional methods must score the same sets")
        ref = np.array([bool(known_idx.intersection(gene_sets[s])) for s in keys], dtype=bool)
        n_pos = int(ref.sum())
        n_neg = len(keys) - n_pos
        for i, key in enumerate(keys):
            idx = gene_sets[key]
            score_rows.append(
                dict(
                    population=pop,
                    trait=tr,
                    set_id=key,
                    n_members=len(idx),
                    n_tested=int(tested[idx].sum()),
                    background=int(tested.sum()),
                    reference_positive=ref[i],
                    tested_reference_member=bool(known_idx.intersection(idx[tested[idx]])),
                    **{m: score[i] for m, score in values.items()},
                )
            )
        if n_pos < 2 or n_neg == 0:
            continue
        for method, arr in values.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"Invalid set scores for {pop}, {tr}, {method}")
            ranks = rankdata(-arr, method="average")[ref]
            pairs_lost = ranks.sum() - n_pos * (n_pos + 1) / 2
            rows.append(
                dict(
                    population=pop,
                    trait=tr,
                    method=method,
                    n_gold_sets=n_pos,
                    n_eligible_sets=len(keys),
                    background=int(tested.sum()),
                    auroc=float(1.0 - pairs_lost / (n_pos * n_neg)),
                    expected_hits20=float(top_weights(arr, 20, positive_only=False)[ref].sum()),
                    recall20=float(np.mean(ranks <= 20)),
                    recall50=float(np.mean(ranks <= 50)),
                    mrr=float(np.mean(1.0 / ranks)),
                    median_rank=float(np.median(ranks)),
                    positive_score_sets=int(np.sum(arr > 0)),
                )
            )
    df = pd.DataFrame(rows)
    summ = (
        df.groupby(["population", "method"], as_index=False)
        .agg(
            traits_eval=("trait", "nunique"),
            mean_auroc=("auroc", "mean"),
            hits20=("expected_hits20", "sum"),
            mean_recall20=("recall20", "mean"),
            mean_recall50=("recall50", "mean"),
            mean_mrr=("mrr", "mean"),
            median_rank=("median_rank", "median"),
            mean_positive_score_sets=("positive_score_sets", "mean"),
        )
        .sort_values("mean_auroc", ascending=False)
    )
    df.to_csv(RES / f"m2_pathway_ranking_{pop}_per_trait.csv", index=False)
    pd.DataFrame(score_rows).to_csv(RES / f"m2_set_scores_{pop}.csv.gz", index=False)
    return summ

def top_weights(scores: np.ndarray, k: int, *, positive_only: bool = True) -> np.ndarray:
    eligible = scores > 0 if positive_only else np.ones(len(scores), dtype=bool)
    if eligible.sum() <= k:
        return eligible.astype(float)
    cutoff = np.partition(scores[eligible], -k)[-k]
    w = (scores > cutoff).astype(float)
    tied = scores == cutoff
    w[tied] = (k - w.sum()) / int(tied.sum())
    return w

def top_overlap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if not a.any() or not b.any():
        return np.nan, np.nan
    ov = float(a @ b)
    return ov, float(ov / (a.sum() + b.sum() - ov))

def evaluate_cross_population_replication(
    grin_gene_scores,
    nam_gene_scores,
    grin_set_scores,
    nam_set_scores,
    grin_tested,
    nam_tested,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    g_rows, s_rows, ora_instability = [], [], []
    for tr in SHARED_TRAITS:
        common = grin_tested[tr] & nam_tested[tr]
        n = int(common.sum())
        if n < 200:
            raise ValueError(f"Fewer than 200 shared tested genes for {tr}")
        for method in GENE_METHODS:
            sg = grin_gene_scores[tr][method][common]
            sn = nam_gene_scores[tr][method][common]
            wg = top_weights(sg, 200)
            wn = top_weights(sn, 200)
            ov, _ = top_overlap(wg, wn)
            expected = float(wg.sum() * wn.sum() / n)
            g_rows.append(
                dict(
                    trait=tr,
                    method=method,
                    common_tested_genes=n,
                    top_grin=round(wg.sum()),
                    top_soynam=round(wn.sum()),
                    top200_overlap=ov,
                    expected_uniform_overlap=expected,
                    enrichment_over_null=ov / expected if expected else np.nan,
                    spearman_rho=float(stats.spearmanr(sg, sn).statistic),
                )
            )

        for pop, sc in (("GRIN", grin_set_scores[tr]), ("SoyNAM", nam_set_scores[tr])):
            keys = sorted(sc["LD_TCR_Set"])
            strict, mod, loose = [top_weights(np.array([sc[m][key] for key in keys]), 30) for m in ORA]
            ora_instability.append(
                dict(
                    population=pop,
                    trait=tr,
                    n_strict=round(strict.sum()),
                    n_mod=round(mod.sum()),
                    n_loose=round(loose.sum()),
                    jaccard_strict_mod=top_overlap(strict, mod)[1],
                    jaccard_mod_loose=top_overlap(mod, loose)[1],
                    jaccard_strict_loose=top_overlap(strict, loose)[1],
                )
            )

        for method in SET_METHODS:
            g = grin_set_scores[tr][method]
            s = nam_set_scores[tr][method]
            keys = sorted(g.keys() & s.keys())
            tg = top_weights(np.array([g[key] for key in keys]), 30)
            tn = top_weights(np.array([s[key] for key in keys]), 30)
            ov, jac = top_overlap(tg, tn)
            s_rows.append(
                dict(
                    trait=tr,
                    method=method,
                    common_eligible_sets=len(keys),
                    top_grin=round(tg.sum()),
                    top_soynam=round(tn.sum()),
                    top30_overlap=ov,
                    top30_jaccard=jac,
                )
            )

    gdf = pd.DataFrame(g_rows)
    gsumm = (
        gdf.groupby("method", as_index=False)
        .agg(
            traits_eval=("top200_overlap", "count"),
            mean_top200_overlap=("top200_overlap", "mean"),
            mean_enrichment=("enrichment_over_null", "mean"),
            mean_spearman=("spearman_rho", "mean"),
        )
        .sort_values("mean_enrichment", ascending=False)
    )
    sdf = pd.DataFrame(s_rows)
    ssumm = (
        sdf.groupby("method", as_index=False)
        .agg(
            traits_eval=("top30_overlap", "count"),
            mean_top30_overlap=("top30_overlap", "mean"),
            mean_top30_jaccard=("top30_jaccard", "mean"),
        )
        .sort_values("mean_top30_jaccard", ascending=False)
    )
    gdf.to_csv(RES / "m2_cross_pop_gene_per_trait.csv", index=False)
    sdf.to_csv(RES / "m2_cross_pop_pathway_per_trait.csv", index=False)
    pd.DataFrame(ora_instability).to_csv(RES / "m2_ora_threshold_instability.csv", index=False)
    return gsumm, ssumm

def run_panel(pop, traits, gt, known_df, priors, gene_sets, graphs):
    tag = pop.lower()
    gene_scores, set_scores, modules, tested_by_trait = {}, {}, {}, {}
    for tr in traits:
        ctx = TRAIT_CTX[tr]
        with np.load(ART / "gwas" / tag / f"gwas_{tr}.npz") as d:
            z = d["z_hcaf"].astype(float)
            p = d["p_hcaf"].astype(float)
            tested = d["tested_hcaf"]
            tested_by_trait[tr] = tested
            if "--sets-only" in sys.argv:
                with np.load(OUT / f"scores_{tag}_{tr}.npz") as saved:
                    data = {k: saved[k] for k in saved.files}
                np.testing.assert_array_equal(data["z_hcaf"], z)
            else:
                data = rank_panel(tag, tr, d, graphs[ctx], priors[ctx], gt, d["sample_idx"])
            ld_tcr, std_rwr, t_norm = data["ld_tcr"], data["std_rwr"], data["t_trans"]
            gene_scores[tr] = dict(
                GWAS_Nearest=d["maxz_near"].astype(float),
                GWAS_Window20kb=d["z_win"].astype(float),
                WeightedMeanAbsZ=d["meanz_hcaf"].astype(float),
                GWAS_HCAF_z=z,
                Standard_RWR=std_rwr,
                LD_TCR=ld_tcr,
            )
        if "--sets-only" not in sys.argv:
            np.savez_compressed(OUT / f"scores_{tag}_{tr}.npz", **data)
        set_scores[tr] = rank_gene_sets_all_methods(
            z,
            p,
            ld_tcr,
            std_rwr,
            t_norm,
            graphs[ctx],
            gene_sets,
            tested_hcaf=tested,
            ld_group=data["ld_group"],
        )
        modules[tr] = extract_compact_core_module(ld_tcr, z, graphs[ctx], gt, ld_group=data["ld_group"])
        log(
            f"[M2 {pop} {tr}] {tested.sum()} tested genes, "
            f"{len(set_scores[tr]['LD_TCR_Set'])} eligible sets, {len(modules[tr])} module genes"
        )
    dump_json(OUT / f"compact_modules_{tag}.json", modules)
    details, ks = evaluate_known_genes(pop, traits, gene_scores, gt, known_df)
    details.to_csv(RES / f"m2_known_genes_detail_{tag}.csv", index=False)
    ps = evaluate_pathway_ranking(pop, traits, set_scores, gene_sets, known_df, tested_by_trait)
    return gene_scores, set_scores, tested_by_trait, ks, ps

def main():
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    if mode not in ("grin", "soynam", "all"):
        raise SystemExit("Usage: m2_ld_tcr.py [all|grin|soynam]")
    OUT.mkdir(exist_ok=True, parents=True)
    gt = gene_table()
    known = pd.read_csv(ART / "curated_known_genes.csv")
    loci = ["chrom", "start", "end"]
    expected = gt.iloc[known["gene_idx"]][["id", *loci]].rename(columns={"id": "gene"})
    if not expected.reset_index(drop=True).equals(known[["gene", *loci]]):
        raise ValueError("Reference gene indices or coordinates do not match the gene table")
    labels = known.assign(trait=known["traits"].str.split(";")).explode("trait")
    if not known["gene"].is_unique or labels.duplicated(["gene", "trait"]).any():
        raise ValueError("Duplicate reference gene or gene–trait pair")
    if not labels["trait"].isin(GRIN_TRAITS + NAM_TRAITS).all():
        raise ValueError("Unrecognized trait in reference gene table")
    priors = load_multimodal_priors(gt)
    gene_sets, aliases = unique_gene_sets(load_gene_sets(gt))
    aliases.to_csv(RES / "m2_set_aliases.csv", index=False)
    graphs = {ctx: load_graph("hcaf", ctx) for ctx in sorted(set(TRAIT_CTX.values()))}
    out = {}
    for pop, traits in (("GRIN", GRIN_TRAITS), ("SoyNAM", NAM_TRAITS)):
        if mode in ("all", pop.lower()):
            out[pop] = run_panel(pop, traits, gt, known, priors, gene_sets, graphs)
    ks = pd.concat([panel[3] for panel in out.values()], ignore_index=True)
    ps = pd.concat([panel[4] for panel in out.values()], ignore_index=True)
    print(ks.to_string(index=False), ps.to_string(index=False), sep="\n")
    if mode == "all":
        grin, nam = out["GRIN"], out["SoyNAM"]
        genes, sets = evaluate_cross_population_replication(grin[0], nam[0], grin[1], nam[1], grin[2], nam[2])
        ks.to_csv(RES / "m2_known_genes_summary.csv", index=False)
        ps.to_csv(RES / "m2_pathway_ranking_summary.csv", index=False)
        genes.to_csv(RES / "m2_cross_pop_gene_replication.csv", index=False)
        sets.to_csv(RES / "m2_cross_pop_pathway_replication.csv", index=False)
        print(genes.to_string(index=False), sets.to_string(index=False), sep="\n")
        dump_json(
            RES / "m2_summary.json",
            dict(
                n_source_sets=len(aliases),
                n_unique_sets=len(gene_sets),
                known_genes_summary=ks.to_dict("records"),
                pathway_ranking_summary=ps.to_dict("records"),
                cross_pop_gene_replication=genes.to_dict("records"),
                cross_pop_pathway_replication=sets.to_dict("records"),
            ),
        )
    log(f"Method 2 (LD-TCR, mode={mode}) completed successfully.")

if __name__ == "__main__":
    main()
