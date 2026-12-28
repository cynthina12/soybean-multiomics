# 基于符号回归的多基因组合分析方法（SymG×E）
from __future__ import annotations

import json
import warnings
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import linalg, sparse, stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, GroupKFold

import os

WORKERS = int(os.environ.get("M3_THREADS", "1"))

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ART, EXP, GENO, RES, SEED, dump_json, log
from common.graph import gene_table, load_graph

OUT = ART / "m3"
OUT.mkdir(parents=True, exist_ok=True)

NAM_TRAITS = ["MATDATE", "FLOWERDATE", "HEIGHT", "SEEDWEIGHT", "OIL", "PROTEIN", "YIELD"]
GRIN_TRAITS = ["OLEIC", "MATDATE", "FLOWERDATE", "HEIGHT", "OIL", "PROTEIN", "SEEDWEIGHT", "YIELD"]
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
WEATHER_COLS = ["daylen_solstice", "gdd10_mjjas", "prcp_mjjas", "hotdays32", "tmax_jul", "srad_mean"]
WEATHER_SHORT = {
    "daylen_solstice": "Daylen",
    "gdd10_mjjas": "GDD10",
    "prcp_mjjas": "Prcp",
    "hotdays32": "HotDays32",
    "tmax_jul": "TmaxJul",
    "srad_mean": "SRad",
}

def load_priors_and_graphs(gt: pd.DataFrame):
    g_all = np.load(ART / "m1/g_activity_all.npy").astype(np.float64)
    W_gm = sparse.load_npz(ART / "m1/anchor/gmhapmap_nonsyn_anchor_all.npz")
    ns_cnt = np.log1p(np.asarray(W_gm.getnnz(axis=0), dtype=np.float64))
    ns_norm = np.clip(ns_cnt / max(float(np.quantile(ns_cnt, 0.99)), 1e-6), 0.0, 1.0)
    act_meth = np.load(ART / "m1/anchor/gene_active_methylation.npy").astype(np.float64)
    B_dap = sparse.load_npz(ART / "m1/dap_directed_tf_target.npz")
    is_tf = (np.asarray(B_dap.sum(axis=1)).ravel() > 0).astype(np.float64)

    priors, graphs, graphs_2hop = {}, {}, {}
    for ctx in ("seed", "flower", "shoot"):
        gc = np.load(ART / f"m1/g_activity_{ctx}.npy").astype(np.float64)
        spec = np.clip((gc - g_all) / (np.std(gc - g_all) + 1e-6), -1.0, 3.0)
        spec01 = np.clip((spec + 1.0) / 4.0, 0.0, 1.0)
        priors[ctx] = 0.40 * gc + 0.25 * spec01 + 0.15 * ns_norm + 0.10 * act_meth + 0.10 * is_tf
        A = load_graph("hcaf", ctx)
        graphs[ctx] = A

        deg = np.asarray(A.sum(axis=1)).ravel()
        inv_d = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        graphs_2hop[ctx] = (sparse.diags(inv_d) @ A).tocsr()
    return priors, graphs, graphs_2hop

class KnownGeneAnnotator:

    def __init__(self, gt: pd.DataFrame):
        self.gt = gt
        self.chroms = gt["chrom"].values
        self.mids = ((gt["start"].values + gt["end"].values) // 2).astype(np.int64)
        self.gids = gt["id"].values
        self.kdf = pd.read_csv(ART / "curated_known_genes.csv")
        self.exact = {int(r.gene_idx): str(r.symbol) for r in self.kdf.itertuples(index=False)}
        self.by_chr = defaultdict(list)
        for r in self.kdf.itertuples(index=False):
            self.by_chr[str(r.chrom)].append(
                (int((r.start + r.end) // 2), int(r.gene_idx), str(r.symbol), str(r.traits))
            )

    def annotate(self, gene_idx: int, trait: str | None = None, radius_bp: int = 350_000) -> dict:
        gid = str(self.gids[gene_idx])
        c = str(self.chroms[gene_idx])
        p = int(self.mids[gene_idx])
        if gene_idx in self.exact:
            return dict(
                label=self.exact[gene_idx],
                exact=True,
                near_known=self.exact[gene_idx],
                dist_kb=0.0,
                gene=gid,
                chrom=c,
                pos_mb=round(p / 1e6, 2),
            )
        best = None
        for kp, kidx, ksym, ktr in self.by_chr.get(c, []):
            d = abs(p - kp)
            if d <= radius_bp:

                rel = (trait is not None) and (trait in ktr.split(";"))
                key = (0 if rel else 1, d)
                if best is None or key < best[0]:
                    best = (key, ksym, d / 1000.0)
        if best is not None:
            _, ksym, dkb = best
            return dict(
                label=f"{ksym}*",
                exact=False,
                near_known=ksym,
                dist_kb=round(dkb, 1),
                gene=gid,
                chrom=c,
                pos_mb=round(p / 1e6, 2),
            )
        short_id = gid.replace("Glyma.", "")
        return dict(
            label=short_id,
            exact=False,
            near_known="",
            dist_kb=np.nan,
            gene=gid,
            chrom=c,
            pos_mb=round(p / 1e6, 2),
        )

from m2_ld_tcr.m2_ld_tcr import rank_panel
from m2_ld_tcr.loci import anchor
from m3_sym_gxe.shortlist import directional_screen, combined_pool
from m3_sym_gxe.calibration import env_centre, offsets, resolve_offsets, shrinkage

def build_aligned_gene_dosage(
    X_all: np.ndarray,
    selected_genes: list[int],
    W_anchor: sparse.csc_matrix,
    snp_z_signed_tr: np.ndarray,
    impute_means: np.ndarray,
) -> np.ndarray:
    n_ind = X_all.shape[0]
    G = np.zeros((n_ind, len(selected_genes)), dtype=np.float64)
    indptr, indices, data = W_anchor.indptr, W_anchor.indices, W_anchor.data
    for j, g in enumerate(selected_genes):
        s, e = indptr[g], indptr[g + 1]
        if s >= e:
            continue
        snps = indices[s:e]
        w = data[s:e].astype(np.float64)

        zt = snp_z_signed_tr[snps]
        eff_w = w * np.maximum(np.abs(zt), 0.25)

        if len(snps) > 3:
            top3 = np.argsort(-eff_w)[:3]
            snps, eff_w, zt = snps[top3], eff_w[top3], zt[top3]
        eff_w = eff_w / max(float(eff_w.sum()), 1e-12)
        sgn = np.where(zt >= 0, 1.0, -1.0)

        sub_X = X_all[:, snps].astype(np.float64)
        sub_X = np.where(sub_X < 0, impute_means[snps], sub_X)
        aligned = np.where(sgn[None, :] > 0, sub_X, 2.0 - sub_X)
        G[:, j] = aligned @ eff_w
    return G

def weather_ridge(E, y):
    if E is None or not E.shape[1]:
        return 0.0
    x, inv, counts = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    means = np.bincount(inv.ravel(), weights=y) / counts
    if len(x) < 3:
        return 1.0
    grid = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    loss = np.zeros(len(grid))
    for i in range(len(x)):
        m = np.arange(len(x)) != i
        w = counts[m] / counts[m].sum()
        cen = w @ x[m]
        sd = np.sqrt(w @ ((x[m] - cen) ** 2))
        z = (x - cen) / np.where(sd > 1e-8, sd, 1.0)
        z[:, sd <= 1e-8] = 0.0
        y0 = w @ means[m]
        A = z[m].T @ (w[:, None] * z[m])
        b = z[m].T @ (w * (means[m] - y0))
        for j, rho in enumerate(grid):
            err = y0 + z[i] @ np.linalg.solve(A + rho * np.eye(len(b)), b) - means[i]
            loss[j] += err * err
    return float(grid[loss.argmin()])

class SymGxEModel:

    def __init__(
        self,
        max_main: int = 12,
        max_gxg: int = 4,
        max_gxe: int = 6,
        n_boot: int = 10,
        stab_thresh: float = 0.40,
        seed: int = SEED,
    ):
        self.max_main = max_main
        self.max_gxg = max_gxg
        self.max_gxe = max_gxe
        self.n_boot = n_boot
        self.stab_thresh = stab_thresh
        self.seed = seed
        self.terms_: list[dict] = []
        self.intercept_: float = 0.0
        self.g_means_: np.ndarray = np.array([])
        self.e_means_: np.ndarray = np.array([])
        self.e_stds_: np.ndarray = np.array([])
        self.env_betas_: np.ndarray = np.array([])

    def _compute_hcaf_pair_support(
        self,
        selected_genes: list[int],
        A_ctx: sparse.csr_matrix,
        P_ctx: sparse.csr_matrix,
    ) -> np.ndarray:
        idx = np.array(selected_genes, dtype=np.int32)
        direct = A_ctx[idx][:, idx].toarray()

        P_sub = P_ctx[idx]
        two_hop = (P_sub @ P_sub.T).toarray()
        np.fill_diagonal(direct, 0.0)
        np.fill_diagonal(two_hop, 0.0)

        s1 = direct / max(float(direct.max()), 1e-6) if direct.max() > 0 else direct
        s2 = two_hop / max(float(two_hop.max()), 1e-6) if two_hop.max() > 0 else two_hop
        return np.clip(0.70 * s1 + 0.30 * s2, 0.0, 1.0)

    def fit(
        self,
        G_tr: np.ndarray,
        E_tr: np.ndarray | None,
        y_tr: np.ndarray,
        selected_genes: list[int],
        A_ctx: sparse.csr_matrix,
        P_ctx: sparse.csr_matrix,
        group_ids: np.ndarray | None = None,
        env_names: list[str] | None = None,
        family_ids=None,
        environment_ids=None,
    ):
        self.env_offsets_ = []
        n_obs, k = G_tr.shape
        self.g_means_ = G_tr.mean(axis=0)
        Gc = G_tr - self.g_means_[None, :]
        has_env = (E_tr is not None) and (E_tr.shape[1] > 0)
        m_env = E_tr.shape[1] if has_env else 0

        if has_env:
            self.e_means_ = E_tr.mean(axis=0)
            self.e_stds_ = np.maximum(E_tr.std(axis=0), 1e-8)
            Es = (E_tr - self.e_means_[None, :]) / self.e_stds_[None, :]
        else:
            Es = np.zeros((n_obs, 0), dtype=np.float64)

        if group_ids is not None:
            uniq_g = np.unique(group_ids)
            n_ind = len(uniq_g)
            n_eff = float(np.sqrt(n_ind * n_obs))
        else:
            uniq_g = None
            n_ind = n_obs
            n_eff = float(n_obs)

        X_base = np.column_stack([np.ones(n_obs), Es]) if has_env else np.ones((n_obs, 1))
        n_base = X_base.shape[1]

        pair_sup = self._compute_hcaf_pair_support(selected_genes, A_ctx, P_ctx)

        cand_cols: list[np.ndarray] = []
        cand_meta: list[dict] = []

        for i in range(k):
            cand_cols.append(Gc[:, i])
            cand_meta.append(dict(kind="main", i=i, j=-1, e=-1, prior_pen=1.0, hcaf_sup=1.0))

        gxg_pairs = []
        for i in range(k):
            for j in range(i + 1, k):
                sup = float(pair_sup[i, j])

                if sup > 0.03 or (i < 10 and j < 10):
                    gxg_pairs.append((sup, i, j))

        gxg_pairs.sort(key=lambda x: (-x[0], x[1] + x[2]))
        for sup, i, j in gxg_pairs[:80]:
            col = Gc[:, i] * Gc[:, j]
            if np.std(col) < 1e-6:
                continue

            pen = 1.25 + 0.85 * (1.0 - min(sup * 3.0, 1.0))
            cand_cols.append(col)
            cand_meta.append(dict(kind="gxg", i=i, j=j, e=-1, prior_pen=pen, hcaf_sup=sup))

        if has_env:
            for i in range(min(k, 14)):
                for ek in range(m_env):
                    col = Gc[:, i] * Es[:, ek]
                    if np.std(col) < 1e-6:
                        continue
                    cand_cols.append(col)
                    cand_meta.append(
                        dict(
                            kind="gxe",
                            i=i,
                            j=-1,
                            e=ek,
                            env_name=env_names[ek] if env_names else f"E{ek}",
                            prior_pen=1.35,
                            hcaf_sup=1.0,
                        )
                    )

        self.weather_penalty_ = weather_ridge(E_tr, y_tr)
        reg = np.zeros(n_base)
        reg[1:] = n_obs * self.weather_penalty_
        if not cand_cols:
            beta_b = np.linalg.solve(X_base.T @ X_base + np.diag(reg), X_base.T @ y_tr)
            self.intercept_ = float(beta_b[0])
            self.env_betas_ = beta_b[1:] if has_env else np.array([])
            self.terms_ = []
            return self

        C_mat = np.column_stack(cand_cols)
        raw_response = y_tr
        raw_C = C_mat
        if environment_ids is not None:

            C_mat = env_centre(C_mat, environment_ids)
            y_tr = env_centre(y_tr, environment_ids)
            X_base = np.ones((n_obs, 1))
            n_base = 1
            reg = np.zeros(1)
        c_std = np.maximum(C_mat.std(axis=0), 1e-8)
        C_norm = C_mat / c_std[None, :]
        n_cand = C_mat.shape[1]

        beta_b0, *_ = np.linalg.lstsq(X_base, y_tr, rcond=None)
        y_res = y_tr - X_base @ beta_b0

        Q_base = linalg.orth(X_base)
        C_orth = C_norm - Q_base @ (Q_base.T @ C_norm)
        co_sd = np.maximum(np.linalg.norm(C_orth, axis=0), 1e-8)
        C_unit = C_orth / co_sd[None, :]

        rng = np.random.default_rng(self.seed)
        sel_counts = np.zeros(n_cand, dtype=np.float64)
        pen_vec = np.array([m["prior_pen"] for m in cand_meta], dtype=np.float64)

        selected_signs = np.zeros(n_cand, dtype=float)
        for b in range(self.n_boot):
            if family_ids is not None and b % 2 == 0:
                families = np.unique(family_ids)
                mask = np.isin(
                    family_ids, rng.choice(families, size=max(1, int(0.8 * len(families))), replace=False)
                )
            elif uniq_g is not None:
                sub_g = rng.choice(uniq_g, size=int(0.80 * len(uniq_g)), replace=False)
                mask = np.isin(group_ids, sub_g)
            else:
                idx_b = rng.choice(n_obs, size=int(0.80 * n_obs), replace=False)
                mask = np.zeros(n_obs, dtype=bool)
                mask[idx_b] = True

            Cs = C_unit[mask]

            gram_b = Cs.T @ Cs
            rhs_b = Cs.T @ y_res[mask]
            residual = rhs_b.copy()
            chosen = []
            for _ in range(min(22, n_cand)):
                corr = np.abs(residual) / np.sqrt(pen_vec * np.maximum(np.diag(gram_b), 1.0e-10))
                corr[chosen] = -1.0
                ci = int(np.argmax(corr))
                if corr[ci] <= 1.0e-6:
                    break
                chosen.append(ci)
                bc = linalg.lstsq(gram_b[np.ix_(chosen, chosen)], rhs_b[chosen], cond=1.0e-9)[0]
                residual = rhs_b - gram_b[:, chosen] @ bc
            if chosen:
                sel_counts[chosen] += 1.0
                selected_signs[chosen] += np.sign(bc)
        stab_prob = (sel_counts + abs(selected_signs)) / (2 * self.n_boot)

        pool = [
            idx
            for idx, m in enumerate(cand_meta)
            if (m["kind"] == "main" and stab_prob[idx] >= 0.25)
            or (m["kind"] != "main" and stab_prob[idx] >= self.stab_thresh)
        ]
        if len(pool) < 5:
            pool = list(np.argsort(-stab_prob)[: min(25, n_cand)])

        log_neff = np.log(max(n_eff, 10.0))

        design = np.column_stack((X_base, C_mat))
        gram = design.T @ design
        gram[np.arange(n_base), np.arange(n_base)] += reg
        rhs = design.T @ y_tr
        yss = y_tr @ y_tr

        def eval_bic(active_idxs):
            ix = list(range(n_base)) + [n_base + i for i in active_idxs]
            normal = gram[np.ix_(ix, ix)]
            beta = linalg.lstsq(normal, rhs[ix], cond=1.0e-11)[0]
            rss = max(yss - rhs[ix] @ beta, 1.0e-12)
            pen_sum = sum(cand_meta[idx]["prior_pen"] for idx in active_idxs)
            bic = n_eff * np.log(max(rss / n_obs, 1e-12)) + pen_sum * log_neff
            return bic, beta, rss

        active: list[int] = []
        best_bic, best_beta, _ = eval_bic(active)
        counts = {"main": 0, "gxg": 0, "gxe": 0}
        limits = {"main": self.max_main, "gxg": self.max_gxg, "gxe": self.max_gxe}
        active_main_genes: set[int] = set()

        for phase in ("main_only", "all"):
            improved = True
            while improved:
                improved = False
                best_cand = None
                cand_bic = best_bic

                X_cur = np.column_stack([X_base, C_mat[:, active]]) if active else X_base
                _, b_cur, _ = eval_bic(active)
                r_cur = y_tr - X_cur @ b_cur
                eligible = []
                for idx in pool:
                    if idx in active:
                        continue
                    m = cand_meta[idx]
                    if phase == "main_only" and m["kind"] != "main":
                        continue
                    if counts[m["kind"]] >= limits[m["kind"]]:
                        continue

                    if m["kind"] == "gxg" and (
                        m["i"] not in active_main_genes and m["j"] not in active_main_genes
                    ):
                        continue
                    if m["kind"] == "gxe" and (m["i"] not in active_main_genes):
                        continue
                    eligible.append(idx)
                if not eligible:
                    break
                el_arr = np.array(eligible, dtype=np.int32)
                scores = np.abs(C_unit[:, el_arr].T @ r_cur) / np.sqrt(pen_vec[el_arr])
                top_try = el_arr[np.argsort(-scores)[:12]]

                for idx in top_try:
                    b_try, _, _ = eval_bic(active + [int(idx)])
                    if b_try < cand_bic - 1.5:
                        cand_bic = b_try
                        best_cand = int(idx)
                if best_cand is not None:
                    active.append(best_cand)
                    best_bic = cand_bic
                    mk = cand_meta[best_cand]["kind"]
                    counts[mk] += 1
                    if mk == "main":
                        active_main_genes.add(cand_meta[best_cand]["i"])
                    improved = True

        pruned = True
        while pruned and len(active) > 1:
            pruned = False
            for pos in range(len(active)):
                trial = active[:pos] + active[pos + 1 :]
                retained = {cand_meta[i]["i"] for i in trial if cand_meta[i]["kind"] == "main"}
                if any(
                    cand_meta[i]["kind"] != "main" and not ({cand_meta[i]["i"], cand_meta[i]["j"]} & retained)
                    for i in trial
                ):
                    continue
                b_try, _, _ = eval_bic(trial)
                if b_try <= best_bic:
                    active = trial
                    best_bic = b_try
                    pruned = True
                    break

        X_fin = np.column_stack([X_base, C_mat[:, active]]) if active else X_base
        penalty = np.zeros((n_base, X_fin.shape[1]))
        penalty[:, :n_base] = np.diag(np.sqrt(reg))
        beta_fin = linalg.lstsq(np.vstack((X_fin, penalty)), np.r_[y_tr, np.zeros(n_base)])[0]
        self.intercept_ = float(beta_fin[0])
        self.env_betas_ = beta_fin[1:n_base].copy() if has_env else np.array([])
        self.terms_ = []
        for pos, idx in enumerate(active):
            m = dict(cand_meta[idx])
            m["coef"] = float(beta_fin[n_base + pos])
            m["stab_prob"] = float(stab_prob[idx])
            m["gene_i_idx"] = int(selected_genes[m["i"]])
            m["gene_j_idx"] = int(selected_genes[m["j"]]) if m["j"] >= 0 else -1
            self.terms_.append(m)
        self.training_basis_ = raw_C[:, active]
        if environment_ids is not None:
            adjusted = raw_response - self.training_basis_ @ beta_fin[n_base:]
            self.env_offsets_ = offsets(self, E_tr, adjusted, WEATHER_COLS)
        return self

    def _eval_terms_matrix(self, G: np.ndarray, E: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        n = G.shape[0]
        Gc = G - self.g_means_[None, :]
        has_env = (E is not None) and (E.shape[1] > 0) and (len(self.env_betas_) > 0)
        if has_env:
            Es = (E - self.e_means_[None, :]) / self.e_stds_[None, :]
            y_env = self.intercept_ + Es @ self.env_betas_ + resolve_offsets(E, self.env_offsets_)
        else:
            Es = np.zeros((n, 0), dtype=np.float64)
            y_env = np.full(n, self.intercept_, dtype=np.float64)

        y_sym = np.zeros(n, dtype=np.float64)
        for t in self.terms_:
            if t["kind"] == "main":
                y_sym += t["coef"] * Gc[:, t["i"]]
            elif t["kind"] == "gxg":
                y_sym += t["coef"] * (Gc[:, t["i"]] * Gc[:, t["j"]])
            elif t["kind"] == "gxe":
                y_sym += t["coef"] * (Gc[:, t["i"]] * Es[:, t["e"]])
        return y_env, y_sym

    def predict(self, G: np.ndarray, E: np.ndarray | None = None) -> np.ndarray:
        y_env, y_sym = self._eval_terms_matrix(G, E)
        return y_env + y_sym

def fit_predict_gblup_and_rn(
    K_all: np.ndarray,
    ril_idx_tr: np.ndarray,
    E_tr: np.ndarray | None,
    y_tr: np.ndarray,
    ril_idx_te: np.ndarray,
    E_te: np.ndarray | None,
    eigen=None,
) -> tuple[np.ndarray, np.ndarray]:
    has_env = (E_tr is not None) and (E_tr.shape[1] > 0)
    if has_env:
        em, es = E_tr.mean(axis=0), np.maximum(E_tr.std(axis=0), 1e-8)
        Es_tr = (E_tr - em) / es
        Es_te = (E_te - em) / es
        Xb_tr = np.column_stack([np.ones(len(y_tr)), Es_tr])
        Xb_te = np.column_stack([np.ones(len(E_te)), Es_te])
    else:
        Es_tr = np.zeros((len(y_tr), 0))
        Es_te = np.zeros((len(ril_idx_te), 0))
        Xb_tr = np.ones((len(y_tr), 1))
        Xb_te = np.ones((len(ril_idx_te), 1))

    penalty = np.eye(Xb_tr.shape[1]) * len(y_tr) * weather_ridge(E_tr, y_tr)
    penalty[0, 0] = 0.0
    b_e = np.linalg.solve(Xb_tr.T @ Xb_tr + penalty, Xb_tr.T @ y_tr)
    y_res_tr = y_tr - Xb_tr @ b_e

    uniq_tr, inv_tr = np.unique(ril_idx_tr, return_inverse=True)
    cnt = np.bincount(inv_tr).astype(np.float64)
    y_bar = np.bincount(inv_tr, weights=y_res_tr) / np.maximum(cnt, 1.0)

    K_tt = K_all[np.ix_(uniq_tr, uniq_tr)].astype(np.float64)
    n_u = len(uniq_tr)
    if n_u <= 4500:

        w, V = eigen if eigen is not None else linalg.eigh(K_tt)
        w = np.maximum(w, 0.0)
        Vty = V.T @ y_bar
        best_lam, best_gcv = 1.0, 1e30
        for lam in (0.05, 0.15, 0.35, 0.75, 1.5, 3.0, 6.0):
            shrink = w / (w + lam)
            rss = float(np.sum(((1.0 - shrink) * Vty) ** 2))
            df_res = max(n_u - float(np.sum(shrink)), 1.0)
            gcv = rss / (df_res**2)
            if gcv < best_gcv:
                best_gcv, best_lam = gcv, lam
        alpha_g = V @ (Vty / (w + best_lam))
    else:

        rng_l = np.random.default_rng(SEED)
        sub_l = rng_l.choice(n_u, 2000, replace=False)
        ws, Vs = linalg.eigh(K_tt[np.ix_(sub_l, sub_l)])
        ws = np.maximum(ws, 0.0)
        Vsy = Vs.T @ y_bar[sub_l]
        best_lam, best_gcv = 0.5, 1e30
        for lam in (0.08, 0.20, 0.50, 1.2, 3.0):
            sh = ws / (ws + lam)
            rss = float(np.sum(((1.0 - sh) * Vsy) ** 2))
            df_r = max(2000 - float(np.sum(sh)), 1.0)
            gcv = rss / (df_r**2)
            if gcv < best_gcv:
                best_gcv, best_lam = gcv, lam
        K_reg = K_tt.copy(order="F")
        K_reg[np.diag_indices(n_u)] += best_lam
        c_fac = linalg.cho_factor(K_reg, overwrite_a=True, check_finite=False)
        alpha_g = linalg.cho_solve(c_fac, y_bar, check_finite=False)
        w, V = None, None

    uniq_te, inv_te = np.unique(ril_idx_te, return_inverse=True)
    u_g_te_u = K_all[np.ix_(uniq_te, uniq_tr)].astype("d") @ alpha_g
    u_g_tr_u = K_tt @ alpha_g if has_env else None
    pred_gblup = (Xb_te @ b_e) + u_g_te_u[inv_te]

    if not has_env:
        return pred_gblup, pred_gblup.copy()

    res_after_g = y_res_tr - u_g_tr_u[inv_tr]
    pred_rn = pred_gblup.copy()

    U_e, s_e, Vt_e = np.linalg.svd(Es_tr, full_matrices=False)
    n_epc = min(3, Vt_e.shape[0])
    Epc_tr = Es_tr @ Vt_e[:n_epc].T
    Epc_te = Es_te @ Vt_e[:n_epc].T
    for k in range(n_epc):
        ek_tr = Epc_tr[:, k]

        num_k = np.bincount(inv_tr, weights=res_after_g * ek_tr)
        den_k = np.bincount(inv_tr, weights=ek_tr**2) + 2.0
        slope_bar = num_k / den_k
        lam_ge = max(best_lam * 4.0, 2.5)
        if V is not None:
            Vts = V.T @ slope_bar
            alpha_ge = V @ (Vts / (w + lam_ge))
        else:
            K_ge = K_tt.copy(order="F")
            K_ge[np.diag_indices(n_u)] += lam_ge
            c_ge = linalg.cho_factor(K_ge, overwrite_a=True, check_finite=False)
            alpha_ge = linalg.cho_solve(c_ge, slope_bar, check_finite=False)
        slope_te_u = K_all[np.ix_(uniq_te, uniq_tr)].astype("d") @ alpha_ge
        pred_rn += slope_te_u[inv_te] * Epc_te[:, k]
    return pred_gblup, pred_rn

def fit_predict_lightgbm(
    X_geno_tr: np.ndarray,
    E_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_geno_te: np.ndarray,
    E_te: np.ndarray | None,
) -> np.ndarray:
    has_env = (E_tr is not None) and (E_tr.shape[1] > 0)
    F_tr = np.column_stack([X_geno_tr, E_tr]) if has_env else X_geno_tr
    F_te = np.column_stack([X_geno_te, E_te]) if has_env else X_geno_te
    model = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=23,
        subsample_for_bin=20000,
        colsample_bytree=0.7,
        subsample=0.8,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=5.0,
        n_jobs=WORKERS,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(F_tr, y_tr)
    return model.predict(F_te)

def group_lasso(X, y, test, groups, sub, n_alpha):
    from sklearn.linear_model import lasso_path
    from sklearn.exceptions import ConvergenceWarning

    feat, target = X[sub], y[sub]
    amax = np.max(np.abs(feat.T @ (target - target.mean()))) / len(sub)
    grid = max(amax, 1.0e-12) * np.geomspace(1.0, 1.0e-3, n_alpha)
    errors = np.zeros(n_alpha)

    def fit_path(x, y_, penalties):
        xmu = x.mean(axis=0)
        ymu = y_.mean()
        xx = np.asfortranarray(x - xmu)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                _, beta, gaps = lasso_path(
                    xx, y_ - ymu, alphas=penalties, precompute=True, max_iter=50000, tol=1.0e-4
                )
            except ConvergenceWarning:

                log("Retrying Lasso path with a higher iteration limit", xx.shape)
                _, beta, gaps = lasso_path(
                    xx, y_ - ymu, alphas=penalties, precompute=True, max_iter=1_000_000, tol=1.0e-4
                )
        if not np.all(np.isfinite(gaps)):
            raise ValueError("Non-finite Lasso duality gap")
        return beta, ymu - xmu @ beta

    for a, b in GroupKFold(3).split(feat, target, groups[sub]):
        co, const = fit_path(feat[a], target[a], grid)
        errors += np.mean((feat[b] @ co + const - target[b, None]) ** 2, axis=0)
    best = int(errors.argmin())

    co, const = fit_path(X, y, grid[: best + 1])
    return test @ co[:, -1] + const[-1], int((np.abs(co[:, -1]) > 1.0e-4).sum())

def fit_predict_unconstrained_lasso(
    X_top_tr: np.ndarray,
    E_tr: np.ndarray | None,
    y_tr: np.ndarray,
    X_top_te: np.ndarray,
    E_te: np.ndarray | None,
    groups: np.ndarray,
) -> tuple[np.ndarray, int]:
    has_env = (E_tr is not None) and (E_tr.shape[1] > 0)
    mu_x = X_top_tr.mean(axis=0)
    sd_x = np.maximum(X_top_tr.std(axis=0), 1e-8)
    Z_tr = (X_top_tr - mu_x) / sd_x
    Z_te = (X_top_te - mu_x) / sd_x

    feats_tr, feats_te = [Z_tr], [Z_te]
    k = Z_tr.shape[1]

    gxg_tr, gxg_te = [], []
    for i in range(k):
        for j in range(i + 1, k):
            gxg_tr.append(Z_tr[:, i] * Z_tr[:, j])
            gxg_te.append(Z_te[:, i] * Z_te[:, j])
    if gxg_tr:
        feats_tr.append(np.column_stack(gxg_tr))
        feats_te.append(np.column_stack(gxg_te))

    if has_env:
        em, es = E_tr.mean(axis=0), np.maximum(E_tr.std(axis=0), 1e-8)
        Es_tr = (E_tr - em) / es
        Es_te = (E_te - em) / es
        feats_tr.append(Es_tr)
        feats_te.append(Es_te)
        gxe_tr, gxe_te = [], []
        for i in range(k):
            for e in range(Es_tr.shape[1]):
                gxe_tr.append(Z_tr[:, i] * Es_tr[:, e])
                gxe_te.append(Z_te[:, i] * Es_te[:, e])
        feats_tr.append(np.column_stack(gxe_tr))
        feats_te.append(np.column_stack(gxe_te))

    F_tr = np.column_stack(feats_tr)
    F_te = np.column_stack(feats_te)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(y_tr), 12000, replace=False) if len(y_tr) > 12000 else np.arange(len(y_tr))
    return group_lasso(F_tr, y_tr, F_te, groups, sub, 12)

def fit_predict_rulefit_compact(
    G_tr: np.ndarray,
    E_tr: np.ndarray | None,
    y_tr: np.ndarray,
    G_te: np.ndarray,
    E_te: np.ndarray | None,
    groups: np.ndarray,
) -> tuple[np.ndarray, int]:
    has_env = (E_tr is not None) and (E_tr.shape[1] > 0)
    F_tr = np.column_stack([G_tr, E_tr]) if has_env else G_tr
    F_te = np.column_stack([G_te, E_te]) if has_env else G_te

    mu, sd = F_tr.mean(axis=0), np.maximum(F_tr.std(axis=0), 1e-8)
    Fl_tr, Fl_te = (F_tr - mu) / sd, (F_te - mu) / sd

    sub_n = min(len(y_tr), 10000)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(y_tr), sub_n, replace=False) if len(y_tr) > sub_n else np.arange(len(y_tr))
    gb = GradientBoostingRegressor(n_estimators=25, max_depth=2, learning_rate=0.08, random_state=SEED)
    gb.fit(F_tr[sub], y_tr[sub])

    leaves_tr = gb.apply(F_tr)
    leaves_te = gb.apply(F_te)
    rules_tr, rules_te = [], []
    for t in range(leaves_tr.shape[1]):
        uniq = np.unique(leaves_tr[:, t])
        for u in uniq[1:]:
            rules_tr.append((leaves_tr[:, t] == u).astype(np.float64))
            rules_te.append((leaves_te[:, t] == u).astype(np.float64))
    R_tr = np.column_stack([Fl_tr] + rules_tr) if rules_tr else Fl_tr
    R_te = np.column_stack([Fl_te] + rules_te) if rules_te else Fl_te
    return group_lasso(R_tr, y_tr, R_te, groups, sub, 10)

def eval_env_predictions(y_true: np.ndarray, y_pred: np.ndarray, envs: np.ndarray | None) -> dict:
    r_all = float(stats.pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-9 else 0.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-12
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)
    if envs is not None:
        env_rs = []
        n_constant = 0
        for e in np.unique(envs):
            m = envs == e
            if m.sum() < 15 or np.std(y_true[m]) <= 1e-9:
                continue
            if np.std(y_pred[m]) <= 1e-9:

                env_rs.append(0.0)
                n_constant += 1
            else:
                env_rs.append(float(stats.pearsonr(y_true[m], y_pred[m])[0]))
        if not env_rs:
            raise ValueError("No evaluable test environment")
        r_within = float(np.mean(env_rs))
        n_eval = len(env_rs)
    else:
        r_within = r_all
        n_eval, n_constant = 1, int(np.std(y_pred) <= 1e-9)
    return dict(
        r_within_env=r_within, r_overall=r_all, r2=r2, rmse=rmse, n_eval_env=n_eval, n_constant_env=n_constant
    )

def mean_pairwise_jaccard(sets_list: list[set]) -> float:
    if len(sets_list) < 2:
        return 1.0
    vals = []
    for i in range(len(sets_list)):
        for j in range(i + 1, len(sets_list)):
            u = len(sets_list[i] | sets_list[j])
            vals.append(len(sets_list[i] & sets_list[j]) / u if u > 0 else 0.0)
    return float(np.mean(vals))

from m3_sym_gxe.fold_data import (
    adjusted_scores,
    impute_cols,
    soynam_kernel,
    train_pcs,
    train_stats,
)
from m3_sym_gxe.equations import export_equation, replay_equation, refresh_annotations

def cohort(pop, trait):
    if pop == "soynam":
        raw = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")
        path = ART / "soynam"
        ph = pd.read_csv(path / "soynam_env_pheno.csv.gz").dropna(subset=[trait])
        wx = pd.read_csv(path / "env_weather.csv")[["Env", "Year"] + WEATHER_COLS]
        sp = pd.read_csv(path / "soynam_cv_splits.csv")
        df = ph.merge(wx, on=["Env", "Year"], how="left", validate="many_to_one").merge(
            sp[["ril_idx", "fam_no", "fold_s1_ril", "fold_s2_fam"]],
            on=["ril_idx", "fam_no"],
            how="left",
            validate="many_to_one",
        )
        assert not df[WEATHER_COLS + ["fold_s1_ril", "fold_s2_fam"]].isna().any().any()
        splits = dict(
            S1_RIL=df.fold_s1_ril.to_numpy(int),
            S2_Family=df.fold_s2_fam.to_numpy(int),
            S3_UnseenYear=np.where(df.Year == 2013, 0, -1),
        )
        return (
            raw,
            df.ril_idx.to_numpy(int),
            df.ril_idx.to_numpy(int),
            df[trait].to_numpy(float),
            df.Env.to_numpy(str),
            df.fam_no.to_numpy(int),
            df[WEATHER_COLS].to_numpy(float),
            splits,
        )
    ph = pd.read_csv(EXP / f"artifacts/pheno_mean_{trait}.csv.gz")
    ids = ph.gidx.to_numpy(int)
    assert len(np.unique(ids)) == len(ids)
    raw = np.load(GENO / "dosage.npy", mmap_mode="r")[:, ids].T
    mg = ph.mg.fillna("OTHER").astype(str)
    strata = mg.where(mg.map(mg.value_counts()) >= 5, "OTHER")
    folds = np.full(len(ph), -1)
    for i, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(ids, strata)):
        folds[te] = i
    return (
        raw,
        np.arange(len(ph)),
        ids,
        ph.y.to_numpy(float),
        np.repeat("GRIN", len(ph)),
        np.full(len(ph), -1),
        None,
        dict(G=folds),
    )

def run_trait(pop, tr):
    import gc, time

    started = time.time()
    nam = pop == "soynam"
    ctx = TRAIT_CTX[tr]
    gt = gene_table()
    priors, graphs, hops = load_priors_and_graphs(gt)
    annot = KnownGeneAnnotator(gt)
    W = anchor(pop, ctx)
    direct_graph = load_graph("consensus", ctx)
    raw, ix, ids, y, env, fam, E, splits = cohort(pop, tr)
    names = [WEATHER_SHORT[c] for c in WEATHER_COLS] if nam else None
    assert W.shape == (raw.shape[1], len(gt)) and np.all(np.isfinite(y))
    dest = OUT / pop
    dest.mkdir(exist_ok=True)
    log("Start", pop, tr, len(y), len(np.unique(ids)))
    bundle = dict(y=y, id=ids, env=env, family=fam)
    checks, summary, stability, foldrows = [], [], [], []
    eq = None

    def fit(tr_i, te_i, prot, fi):
        full = te_i is None
        u, inv = np.unique(ix[tr_i], return_inverse=True)
        ym = y[tr_i]
        Et = E[tr_i] if nam else None
        means, keep = train_stats(raw, u, 0.85 if nam else 0.9)
        from m3_sym_gxe.scan import fingerprint
        from m3_sym_gxe.fold_data import cached_grin

        source = ART / (f"gwas/{pop}/gwas_{tr}.npz" if full else f"scans/{pop}/{tr}/{prot}_{fi}.npz")
        if os.getenv("WAIT_FOR_SCANS", "0") == "1" and not source.exists():
            log("Waiting for", source.name)
            deadline = time.monotonic() + 1800
            while not source.exists() and time.monotonic() < deadline:
                time.sleep(3.0)
        with np.load(source) as scan:
            if not full:
                assert str(scan["hash_train"]) == fingerprint(tr_i, ym)
                np.testing.assert_array_equal(scan["sample_idx"], u)
            z = scan["z_snp"]
            rank_keep = scan["tested_snp"]
            assert not np.any(rank_keep & ~keep)
            if full:
                np.testing.assert_array_equal(np.sort(np.unique(ids)), scan["sample_idx"])
                rank_file = ART / f"m2/scores_{pop}_{tr}.npz"
                with np.load(rank_file) as fixed:
                    ranked = {key: fixed[key] for key in ["ld_tcr", "ld_group", "marker"]}
            else:
                idx = u if nam else ids[u]
                ranked = rank_panel(pop, tr, scan, graphs[ctx], priors[ctx], gt, idx)
        Wa = W.copy()
        Wa.data[~rank_keep[Wa.indices]] = 0.0
        Wa.eliminate_zeros()
        eigen = None
        if nam:
            if not full:
                K, eigen = soynam_kernel(raw, u, means, keep)
            _, first = np.unique(ix[tr_i], return_index=True)
            cov = pd.get_dummies(fam[tr_i][first], dtype=float).to_numpy()
            yc = env_centre(ym, env[tr_i])
            yu = np.bincount(inv, weights=yc) / np.bincount(inv)
        else:
            K = cached_grin(raw, means, keep, ids)
            cov = train_pcs(K, u)
            yu = ym
        z_control = adjusted_scores(raw, u, yu, cov, means, keep)
        Wd = anchor(pop, "all").copy()
        Wd.data[(~keep | (z_control == 0))[Wd.indices]] = 0.0
        Wd.eliminate_zeros()
        direct, _ = directional_screen(z_control, Wd, direct_graph, priors[ctx], gt)
        genes, sources = combined_pool(ranked, direct, Wa, z, rank_keep)
        if not genes:
            raise ValueError("No eligible gene dosage")
        G = build_aligned_gene_dosage(raw, genes, Wa, z, means)
        assert G.min() >= -1e-9 and G.max() <= 2.00000001
        Gt = G[ix[tr_i]]
        sym = SymGxEModel(
            max_main=12,
            max_gxg=4 if nam else 5,
            max_gxe=6 if nam else 0,
            n_boot=24 if full else 16,
            stab_thresh=0.55,
            seed=SEED + fi,
        )
        sym.fit(
            Gt,
            Et,
            ym,
            genes,
            graphs[ctx],
            hops[ctx],
            group_ids=ix[tr_i] if nam else None,
            env_names=names,
            family_ids=fam[tr_i] if nam else None,
            environment_ids=env[tr_i] if nam else None,
        )
        eq_info = export_equation(sym, annot, tr, names, genes, Wa, z, means)
        eq_info["direct_order"] = direct
        eq_info["candidate_sources"] = sources
        eq_info["candidate_ranks"] = [int((ranked["ld_tcr"] > ranked["ld_tcr"][g]).sum() + 1) for g in genes]
        eq_info["ld_groups"] = [int(ranked["ld_group"][g]) for g in genes]
        eq_info["ranking_source"] = str(source.relative_to(ART))
        eq_info["weather_columns"] = WEATHER_COLS if nam else []
        eq_info["weather_penalty_per_observation"] = sym.weather_penalty_
        eq_info["population"] = pop
        eq_info["fit_scope"] = "full" if full else f"{prot}/fold-{fi}"
        replay_ix = tr_i if full else te_i
        original = sym.predict(G[ix[replay_ix]], E[replay_ix] if nam else None)
        replay = np.concatenate(
            [
                replay_equation(eq_info, raw[ix[c]], E[c] if nam else None)
                for c in np.array_split(replay_ix, max(1, (len(replay_ix) + 1023) // 1024))
            ]
        )
        diff = float(np.max(np.abs(original - replay)))
        assert diff < 1.0e-8, diff
        info = dict(
            population=pop,
            trait=tr,
            protocol=prot,
            fold=fi,
            n_train=len(tr_i),
            n_train_genotypes=len(u),
            n_test=0 if full else len(te_i),
            n_train_envs=int(len(np.unique(env[tr_i]))),
            weather_ridge=sym.weather_penalty_,
            retained_markers=int(keep.sum()),
            n_candidates=len(genes),
            min_dosage=float(G.min()),
            max_dosage=float(G.max()),
            max_replay_error=diff,
        )
        checks.append(info)
        if full:
            bundle["full_explicit_fit"] = original
            return eq_info

        eq_dir = dest / (tr + "_folds")
        eq_dir.mkdir(exist_ok=True)
        dump_json(eq_dir / f"{prot}_{fi}.json", eq_info)
        r, t = ix[tr_i], ix[te_i]
        if prot != "S3_UnseenYear":
            assert not np.intersect1d(r, t).size
        if prot == "S2_Family":
            assert not np.intersect1d(fam[tr_i], fam[te_i]).size
        if prot == "S3_UnseenYear":
            assert not np.intersect1d(env[tr_i], env[te_i]).size
        Ee = E[te_i] if nam else None
        top = np.argsort(-np.abs(z_control), kind="stable")[:100]
        assert keep[top].all()
        X = impute_cols(raw, means, top)
        groups = {"S2_Family": fam, "S3_UnseenYear": env}.get(prot, ix)[tr_i]
        pred = {}
        add, react = fit_predict_gblup_and_rn(K, r, Et, ym, t, Ee, eigen=eigen)
        pred["GBLUP"] = (add, None)
        if nam:
            pred["ReactionNorm_GxE"] = (react, None)
        nt = len(sym.terms_)
        pred["SymGxE"] = (original, nt)
        residual = ym - sym.predict(Gt, Et)
        correction, _ = fit_predict_gblup_and_rn(K, r, None, residual, t, None, eigen=eigen)

        alpha, inner = shrinkage(K, r, groups, env[tr_i], ym, sym.training_basis_, prot)
        if nam:
            bg, _ = fit_predict_gblup_and_rn(K, r, None, env_centre(ym, env[tr_i]), t, None, eigen=eigen)
            baseline = sym._eval_terms_matrix(G[t], Ee)[0] + bg

            from types import SimpleNamespace

            base_env = SimpleNamespace(
                e_means_=sym.e_means_, e_stds_=sym.e_stds_, weather_penalty_=sym.weather_penalty_
            )
            lookup = offsets(base_env, Et, ym, WEATHER_COLS)
            climate = base_env.intercept_ + (Ee - base_env.e_means_) / base_env.e_stds_ @ base_env.env_betas_
            pred["GBLUP_Env"] = (bg + climate + resolve_offsets(Ee, lookup), None)
        else:
            baseline = add
        blended = baseline + alpha * (original + correction - baseline)
        pred["Poly+SymGxE"] = (blended, nt)
        info["increment_weight"] = alpha
        info["calibration_folds"] = len(inner)
        bundle[f"conditional_cv_{prot}_{fi}"] = np.asarray(inner)
        for key, val in [("background", baseline), ("unshrunk", original + correction)]:
            key = f"{key}_{prot}"
            if key not in bundle:
                bundle[key] = np.full(len(y), np.nan)
            bundle[key][te_i] = val
        del K, eigen
        pred["LightGBM"] = (fit_predict_lightgbm(X[r], Et, ym, X[t], Ee), None)
        unc = "Unconstrained_Lasso_GxE" if nam else "Unconstrained_Lasso_GxG"
        pred[unc] = fit_predict_unconstrained_lasso(X[r, :25], Et, ym, X[t, :25], Ee, groups)
        pred["RuleFit_Compact"] = fit_predict_rulefit_compact(Gt, Et, ym, G[t], Ee, groups)
        sg = {term["gene_i_idx"] for term in sym.terms_}
        sg.update(term["gene_j_idx"] for term in sym.terms_ if term["gene_j_idx"] >= 0)
        return pred, sg, set(top[:25].tolist()), pred[unc][1]

    for prot, labels in splits.items():
        bundle["fold_" + prot] = labels
        hist = defaultdict(list)
        genes_history = []
        top_history = []
        lasso_history = []
        for f in np.unique(labels[labels >= 0]):
            fi = int(f)
            tr_i = np.flatnonzero(labels != fi)
            te_i = np.flatnonzero(labels == fi)
            pred, genes, top, nlasso = fit(tr_i, te_i, prot, fi)
            genes_history.append(genes)
            top_history.append(top)
            lasso_history.append(nlasso)
            for model, (yp, nterms) in pred.items():
                key = f"pred_{prot}__{model}"
                if key not in bundle:
                    bundle[key] = np.full(len(y), np.nan)
                assert np.isfinite(yp).all() and np.isnan(bundle[key][te_i]).all()
                bundle[key][te_i] = yp
                met = eval_env_predictions(y[te_i], yp, env[te_i] if nam else None)
                row = dict(
                    population="SoyNAM" if nam else "GRIN",
                    trait=tr,
                    protocol=prot,
                    fold=fi,
                    model=model,
                    n_terms=nterms,
                    **met,
                )
                foldrows.append(row)
                hist[model].append(row)
            log(
                pop,
                tr,
                prot,
                fi,
                "r(Poly+Sym)",
                round(hist["Poly+SymGxE"][-1]["r_within_env"], 4),
                f"{time.time() - started:.0f}s",
            )
            gc.collect()
        mask = labels >= 0
        for model, rows in hist.items():
            out = bundle[f"pred_{prot}__{model}"][mask]
            assert np.isfinite(out).all()
            met = eval_env_predictions(y[mask], out, env[mask] if nam else None)
            summary.append(
                dict(
                    population=rows[0]["population"],
                    trait=tr,
                    protocol=prot,
                    model=model,
                    **met,
                    fold_mean_r_within_env=float(np.mean([a["r_within_env"] for a in rows])),
                    mean_n_terms=np.mean([a["n_terms"] for a in rows])
                    if rows[0]["n_terms"] is not None
                    else None,
                )
            )
        if len(genes_history) > 1:
            stability.append(
                dict(
                    population=pop,
                    trait=tr,
                    protocol=prot,
                    sym_gene_jaccard=mean_pairwise_jaccard(genes_history),
                    top25_screened_snp_jaccard=mean_pairwise_jaccard(top_history),
                    mean_sym_terms=np.mean([a["n_terms"] for a in hist["SymGxE"]]),
                    mean_ulasso_terms=np.mean(lasso_history),
                )
            )
    eq = fit(np.arange(len(y)), None, "full", 0)
    np.savez_compressed(dest / (tr + ".npz"), **bundle)
    dump_json(
        dest / (tr + ".json"),
        dict(eq=eq, benchmark=summary, checks=checks, fold_metrics=foldrows, stability=stability),
    )
    log("DONE", pop, tr, f"{time.time() - started:.1f}s")

def recompute_report(pop, tr, annot):
    root = OUT / pop
    path = root / (tr + ".json")
    report = json.loads(path.read_text())
    with np.load(root / (tr + ".npz")) as z:
        y, env = z["y"], z["env"]
        for summary in report["benchmark"]:
            proto, name = summary["protocol"], summary["model"]
            yp = z[f"pred_{proto}__{name}"]
            fold = z["fold_" + proto]

            def measure(mask):
                if not np.isfinite(yp[mask]).all():
                    raise ValueError(f"Missing predictions for {tr} {proto} {name}")
                return eval_env_predictions(y[mask], yp[mask], env[mask] if pop == "soynam" else None)

            rows = [r for r in report["fold_metrics"] if r["protocol"] == proto and r["model"] == name]
            for row in rows:
                row.update(measure(fold == row["fold"]))
            summary.update(measure(fold >= 0))
            summary["fold_mean_r_within_env"] = float(np.mean([r["r_within_env"] for r in rows]))
    refresh_annotations(report["eq"], annot)
    for fold_path in sorted((root / (tr + "_folds")).glob("*.json")):
        fold_eq = json.loads(fold_path.read_text())
        dump_json(fold_path, refresh_annotations(fold_eq, annot))
    dump_json(path, report)
    return report

def aggregate(pop):
    traits = NAM_TRAITS if pop == "soynam" else GRIN_TRAITS
    annot = KnownGeneAnnotator(gene_table())
    reports = {tr: recompute_report(pop, tr, annot) for tr in traits}
    prefix = str(RES / f"m3_{pop}_")

    controls = {"GBLUP", "ReactionNorm_GxE", "RuleFit_Compact",
                "Unconstrained_Lasso_GxG", "Unconstrained_Lasso_GxE"}
    for key in ["fold_metrics", "benchmark"]:
        df = pd.DataFrame([row for d in reports.values() for row in d[key] if row["model"] in controls])
        df.to_csv(prefix + key + ".csv", index=False)
    group = ["protocol", "model"] if pop == "soynam" else ["model"]
    df["avg_fold_r"] = df.fold_mean_r_within_env
    agg = {
        "mean_fold_r_within_env": ("avg_fold_r", "mean"),
        "mean_r2": ("r2", "mean"),
        "mean_n_terms": ("mean_n_terms", "mean"),
    }
    if pop == "soynam":
        agg.update(mean_r_within_env=("r_within_env", "mean"), mean_r_overall=("r_overall", "mean"))
    else:
        agg.update(mean_r=("r_overall", "mean"))
    out = (
        df.groupby(group, as_index=False)
        .agg(**agg)
        .sort_values(group[:-1] + ["mean_fold_r_within_env"], ascending=[True] * (len(group) - 1) + [False])
    )
    out.to_csv(prefix + "summary.csv", index=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("population", choices=["soynam", "grin", "all"], default="all", nargs="?")
    parser.add_argument("--trait")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    for cohort_name in ["soynam", "grin"] if args.population == "all" else [args.population]:
        traits = NAM_TRAITS if cohort_name == "soynam" else GRIN_TRAITS
        if not args.aggregate:
            for trait in [args.trait] if args.trait else traits:
                if trait not in traits:
                    parser.error("Unknown trait")
                run_trait(cohort_name, trait)
        if not args.trait:
            aggregate(cohort_name)
