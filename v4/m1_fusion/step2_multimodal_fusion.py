from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import (  # noqa: E402
    ART,
    ATLAS,
    CONTEXTS,
    CONTEXT_ATAC,
    CONTEXT_SCRNA_PREFIX,
    CONTEXT_TISSUES,
    DB_CHROM,
    DB_OMICS,
    FUSION,
    OMICS_DIR,
    RES,
    SEED,
    VIEWS,
    dump_json,
    log,
)
from v4.common.graph import gene_ids, gene_index, row_topk, save_graph, sym_norm, symmetrize  # noqa: E402

OUT = ART / "m1"
GDIR = OUT / "graphs"
GDIR.mkdir(parents=True, exist_ok=True)

def build_knn_graph(
    X: np.ndarray,
    active_mask: np.ndarray,
    k: int = 20,
    min_sim: float = 0.35,
    mutual_boost: float = 1.5,
    block: int = 4000,
) -> sparse.csr_matrix:
    n = X.shape[0]
    idx = np.flatnonzero(active_mask)
    if len(idx) == 0:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    Xs = X[idx].astype(np.float32, copy=True)

    Xs -= Xs.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(Xs, axis=1, keepdims=True)
    good = nrm.ravel() > 1e-6
    idx = idx[good]
    Xs = Xs[good] / nrm[good]

    rows, cols, vals = [], [], []
    m = len(idx)
    kk = min(k, m - 1)
    for s in range(0, m, block):
        e = min(s + block, m)
        S = Xs[s:e] @ Xs.T
        for i in range(e - s):
            S[i, s + i] = -2.0
        top = np.argpartition(-S, kk, axis=1)[:, :kk]
        sv = np.take_along_axis(S, top, axis=1)
        keep = sv >= min_sim
        if keep.any():
            r = np.repeat(idx[s:e], kk)[keep.ravel()]
            c = idx[top].ravel()[keep.ravel()]
            v = sv.ravel()[keep.ravel()].astype(np.float64)
            rows.append(r)
            cols.append(c)
            vals.append(v)
    if not rows:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    D = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )

    mut = D.minimum(D.T)
    sym = symmetrize(D)
    A = sym + (mutual_boost - 1.0) * mut
    A.setdiag(0.0)
    A.eliminate_zeros()
    return A.tocsr()

def build_view_bulk(n: int) -> sparse.csr_matrix:
    A = symmetrize(sparse.load_npz(FUSION / "bulk.npz"))
    A = row_topk(A, 35)
    return symmetrize(A)

def build_view_sc(n: int) -> tuple[sparse.csr_matrix, np.ndarray, list[str]]:
    cp = np.load(FUSION / "cell_profiles.npz", allow_pickle=True)
    X = np.log1p(np.nan_to_num(cp["values"].astype(np.float64)))
    states = [str(s) for s in cp["states"]]

    active = ((X > 0.2).sum(axis=1) >= 2) & (X.std(axis=1) > 0.15)
    A_knn = build_knn_graph(X, active, k=20, min_sim=0.45, mutual_boost=1.6)

    A_core = symmetrize(sparse.load_npz(FUSION / "single_cell.npz"))
    if A_core.nnz > 0:
        A_core.data = np.clip(A_core.data / np.quantile(A_core.data, 0.99), 0.0, 1.0)
    if A_knn.nnz > 0:
        A_knn.data = np.clip(A_knn.data / np.quantile(A_knn.data, 0.99), 0.0, 1.0)
    A = symmetrize(0.60 * A_core + 0.40 * A_knn)
    A = symmetrize(row_topk(A, 30))
    return A, X, states

def directed_soydap() -> sparse.csr_matrix:
    idx = gene_index()
    with gzip.open(FUSION / "dap_directed.json.gz", "rt") as f:
        links = json.load(f)
    source = np.fromiter((idx[r[0]] for r in links), dtype=np.int32)
    target = np.fromiter((idx[r[1]] for r in links), dtype=np.int32)
    B = sparse.csr_matrix((np.ones(len(links)), (source, target)), shape=(len(idx), len(idx)))
    B.data.fill(1.0)
    if B.nnz == 0 or (B != B.T).nnz == 0:
        raise ValueError("SoyDAP source-target edges are empty or have been symmetrized")
    log(f"SoyDAP: {B.nnz:,} TF-to-target links, {(B.getnnz(1) > 0).sum():,} TFs")
    return B

def build_view_dap_coreg(n: int) -> sparse.csr_matrix:
    B = directed_soydap()
    sparse.save_npz(OUT / "dap_directed_tf_target.npz", B.astype(np.float32))

    tf_deg = np.asarray(B.sum(axis=1)).ravel()
    tf_active = tf_deg >= 5
    idf = np.zeros_like(tf_deg)
    idf[tf_active] = 1.0 / np.log2(2.0 + tf_deg[tf_active])
    Bw = sparse.diags(idf) @ B

    tgt_deg = np.asarray((B > 0).sum(axis=0)).ravel()
    col_norm = np.sqrt(np.asarray(Bw.power(2).sum(axis=0)).ravel())
    ok_tgt = (tgt_deg >= 2) & (col_norm > 1e-9)
    idx = np.flatnonzero(ok_tgt)

    inv_cn = np.zeros_like(col_norm)
    inv_cn[idx] = 1.0 / col_norm[idx]
    Bn = (Bw @ sparse.diags(inv_cn)).tocsc()[:, idx]
    BnT = Bn.T.tocsr()

    m = len(idx)
    k = 18
    block = 1250
    rows, cols, vals = [], [], []
    for s in range(0, m, block):
        e = min(s + block, m)
        S = (BnT[s:e] @ Bn).toarray()
        for i in range(e - s):
            S[i, s + i] = 0.0
        top = np.argpartition(-S, min(k, m - 1), axis=1)[:, : min(k, m - 1)]
        sv = np.take_along_axis(S, top, axis=1)
        keep = sv >= 0.30
        if keep.any():
            rows.append(np.repeat(idx[s:e], top.shape[1])[keep.ravel()])
            cols.append(idx[top].ravel()[keep.ravel()])
            vals.append(sv.ravel()[keep.ravel()])

    A_coreg = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.float64,
    )

    mut = A_coreg.minimum(A_coreg.T)
    A = symmetrize(A_coreg) + 0.6 * mut

    spec_tf = (tf_deg >= 5) & (tf_deg <= 300)
    if spec_tf.any():
        B_spec = sparse.diags(np.where(spec_tf, 0.35 / np.sqrt(np.maximum(tf_deg, 1.0)), 0.0)) @ B
        A = symmetrize(A + symmetrize(B_spec))
    A = symmetrize(row_topk(A, 25))
    return A

def build_view_epi_atac(n: int) -> tuple[sparse.csr_matrix, np.ndarray, list[str]]:
    gidx = gene_index()
    con = sqlite3.connect(f"file:{DB_CHROM}?mode=ro", uri=True)

    rel_w = {"upstream_2kb": 1.0, "gene_body": 0.7, "downstream_2kb": 0.4}
    acr_to_genes: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for g, acr_id, rel in con.execute("SELECT gene_id, acr_id, relation FROM gene_acr"):
        gi = gidx.get(g)
        if gi is not None:
            acr_to_genes[acr_id].append((gi, rel_w.get(rel, 0.5)))

    meth = np.full((n, 3), np.nan, dtype=np.float64)
    for g, bm, bc, um, uc, dm, dc in con.execute(
        "SELECT gene_id, body_mean, body_coverage, upstream_mean, upstream_coverage, "
        "downstream_mean, downstream_coverage FROM gene_methylation"
    ):
        gi = gidx.get(g)
        if gi is not None:
            if bm is not None and bc and bc > 0:
                meth[gi, 0] = float(bm)
            if um is not None and uc and uc > 0:
                meth[gi, 1] = float(um)
            if dm is not None and dc and dc > 0:
                meth[gi, 2] = float(dm)
    con.close()

    raw_dir = ATLAS / "data/epigenomics/raw"
    files = sorted(raw_dir.glob("GSE270392_Gm_atlas_*_ACR_4cpm_cellstates_counts.txt.gz"))
    state_names = []
    mats = []
    for f in files:
        tissue = f.name.split("Gm_atlas_")[1].split("_ACR_")[0]
        with gzip.open(f, "rt") as h:
            hdr_cols = h.readline().rstrip("\n").split("\t")
            first_line = h.readline().rstrip("\n")
            first_parts = first_line.split("\t")

            cols = hdr_cols if len(hdr_cols) == len(first_parts) - 1 else hdr_cols[1:]
            k_st = len(cols)
            state_names.extend([f"{tissue}|{c}" for c in cols])
            M = np.zeros((n, k_st), dtype=np.float32)

            def _accum(parts):
                links = acr_to_genes.get(parts[0])
                if not links:
                    return
                vals = np.fromiter((float(x) for x in parts[1 : 1 + k_st]), dtype=np.float32, count=k_st)
                for gi, rw in links:
                    M[gi] += rw * vals

            _accum(first_parts)
            for line in h:
                _accum(line.rstrip("\n").split("\t"))
            mats.append(np.log1p(M))

    X_atac = np.hstack(mats).astype(np.float32)
    np.savez_compressed(
        OUT / "gene_epi_137states.npz",
        atac=X_atac,
        states=np.array(state_names),
        meth=meth.astype(np.float32),
    )

    active = (X_atac.max(axis=1) > 0.3) & (X_atac.std(axis=1) > 0.15)

    A = build_knn_graph(X_atac.astype(np.float64), active, k=18, min_sim=0.50, mutual_boost=1.6)
    A = symmetrize(row_topk(A, 25))
    return A, X_atac, state_names

def build_view_ppi_experimental(n: int) -> sparse.csr_matrix:
    gidx = gene_index()
    rows, cols, vals = [], [], []
    pfile = ATLAS / "data/protein/edges.physical.tsv.gz"
    with gzip.open(pfile, "rt") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ei = hdr.index("experimental_score")
        for line in f:
            p = line.split("\t")
            es = int(p[ei])
            if es < 350:
                continue
            u = gidx.get(p[0])
            v = gidx.get(p[1])
            if u is not None and v is not None and u != v:
                w = (es / 1000.0) ** 1.5
                rows.append(u)
                cols.append(v)
                vals.append(w)
    A_exp = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    A_exp = symmetrize(A_exp)

    A_dir = symmetrize(sparse.load_npz(FUSION / "ppi_direct.npz").astype(np.float64))
    if A_dir.nnz > 0:
        A_dir.data = np.clip(A_dir.data / max(A_dir.data.max(), 1e-6), 0.0, 1.0)

    A = symmetrize(row_topk(A_exp + A_dir, 35))
    return A

def load_bulk_context_expr(ctx: str, n: int):
    con = sqlite3.connect(f"file:{DB_OMICS}?mode=ro", uri=True)
    tissues = dict(con.execute("SELECT idx, tissue FROM expr_sample").fetchall())
    con.close()
    tpm = np.load(OMICS_DIR / "expr_tpm.npy")
    genes = (OMICS_DIR / "expr_genes.txt").read_text().split()
    cols = [i for i in range(tpm.shape[1]) if tissues[i] in CONTEXT_TISSUES[ctx]]
    X = np.log2(1.0 + tpm[:, cols].astype(np.float64))
    gi = gene_index()
    Z = np.zeros((n, len(cols)), dtype=np.float64)
    has = np.zeros(n, dtype=bool)
    mean = np.zeros(n, dtype=np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    nrm = np.linalg.norm(Xc, axis=1)
    for r, g in enumerate(genes):
        idx = gi.get(g)
        if idx is not None:
            mean[idx] = float(X[r].mean())
            if nrm[r] > 1e-6:
                Z[idx] = Xc[r] / nrm[r]
                has[idx] = True
    return Z, has, mean

def multimodal_context_activity(
    ctx: str,
    bulk_mean_ctx: np.ndarray,
    bulk_mean_all: np.ndarray,
    X_sc: np.ndarray,
    sc_states: list[str],
    X_atac: np.ndarray,
    atac_states: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(bulk_mean_ctx)

    def norm01(v):
        q98 = float(np.quantile(v, 0.98)) if v.max() > 0 else 1.0
        return np.clip(v / max(q98, 1e-6), 0.0, 1.0)

    a_bulk = norm01(bulk_mean_ctx)
    spec_bulk = np.clip(
        (bulk_mean_ctx - bulk_mean_all) / (np.std(bulk_mean_ctx - bulk_mean_all) + 1e-6), -2.0, 3.0
    )
    spec_bulk = (spec_bulk + 2.0) / 5.0

    sc_cols = [i for i, s in enumerate(sc_states) if any(s.startswith(p) for p in CONTEXT_SCRNA_PREFIX[ctx])]
    a_sc = norm01(X_sc[:, sc_cols].mean(axis=1)) if sc_cols else np.zeros(n)

    atac_cols = [
        i for i, s in enumerate(atac_states) if any(s.startswith(t + "|") for t in CONTEXT_ATAC[ctx])
    ]
    a_atac = norm01(X_atac[:, atac_cols].mean(axis=1)) if atac_cols else np.zeros(n)

    if ctx == "all":
        g_ctx = 0.40 * a_bulk + 0.35 * a_sc + 0.25 * a_atac
    else:
        g_ctx = 0.30 * a_bulk + 0.20 * spec_bulk + 0.30 * a_sc + 0.20 * a_atac

    parts = []
    if len(sc_cols) >= 4:
        Ms = X_sc[:, sc_cols].astype(np.float64)
        Ms = Ms - Ms.mean(axis=1, keepdims=True)
        nr = np.linalg.norm(Ms, axis=1, keepdims=True)
        Ms = np.divide(Ms, nr, out=np.zeros_like(Ms), where=nr > 1e-6)
        parts.append(Ms)
    if len(atac_cols) >= 4:
        Ma = X_atac[:, atac_cols].astype(np.float64)
        Ma = Ma - Ma.mean(axis=1, keepdims=True)
        nr = np.linalg.norm(Ma, axis=1, keepdims=True)
        Ma = np.divide(Ma, nr, out=np.zeros_like(Ma), where=nr > 1e-6)
        parts.append(0.6 * Ma)
    Z_mm = np.hstack(parts) if parts else np.zeros((n, 1))
    nr = np.linalg.norm(Z_mm, axis=1, keepdims=True)
    Z_mm = np.divide(Z_mm, nr, out=np.zeros_like(Z_mm), where=nr > 1e-6)
    return np.clip(g_ctx, 0.0, 1.0), Z_mm

def calibrate_view_probabilities(views: dict[str, sparse.csr_matrix]) -> dict[str, sparse.csr_matrix]:
    probs = {}
    for v in VIEWS:
        An = sym_norm(views[v]).tocsr()
        if An.nnz == 0:
            probs[v] = An
            continue
        q99 = float(np.quantile(An.data, 0.99))
        q50 = float(np.quantile(An.data, 0.50))
        scale = max(q99, 1e-6)
        P = An.copy()
        x = np.clip(P.data / scale, 0.0, 1.5)
        med = max(q50 / scale, 0.05)

        P.data = np.clip(0.92 * (x / (x + med)), 0.0, 0.92)
        probs[v] = P.tocsr()
    return probs

def compute_lovo_reliability(probs: dict[str, sparse.csr_matrix]) -> tuple[np.ndarray, dict]:
    n = probs[VIEWS[0]].shape[0]
    deg = {v: np.asarray((probs[v] > 0).sum(axis=1)).ravel() for v in VIEWS}

    gene_rel = np.full((n, len(VIEWS)), np.nan, dtype=np.float64)
    view_prec = {}
    view_edge_support = {}

    for j_idx, v in enumerate(VIEWS):

        O = None
        for u in VIEWS:
            if u == v:
                continue
            O = probs[u] if O is None else (O + probs[u])
        O = O.tocsr()

        rn = np.sqrt(np.asarray(O.power(2).sum(axis=1)).ravel())
        inv_rn = np.divide(1.0, rn, out=np.zeros_like(rn), where=rn > 0)
        On = (sparse.diags(inv_rn) @ O).tocsr()

        A = probs[v].tocoo()

        s1 = np.asarray(O[A.row, A.col]).ravel()

        s2 = np.zeros(A.nnz, dtype=np.float64)
        chunk = 250_000
        for st in range(0, A.nnz, chunk):
            ed = min(st + chunk, A.nnz)
            s2[st:ed] = np.asarray(On[A.row[st:ed]].multiply(On[A.col[st:ed]]).sum(axis=1)).ravel()

        conf = np.clip(0.65 * np.minimum(s1, 1.0) + 0.35 * np.minimum(s2, 1.0), 0.0, 1.0)

        num = np.bincount(A.row, weights=A.data * conf, minlength=n)
        den = np.bincount(A.row, weights=A.data, minlength=n)
        ok = den > 0
        gene_rel[ok, j_idx] = num[ok] / den[ok]

        other_deg = np.asarray((O > 0).sum(axis=1)).ravel()
        eval_mask = ok & (other_deg > 0)
        view_prec[v] = float(np.mean(gene_rel[eval_mask, j_idx])) if eval_mask.any() else 0.0
        view_edge_support[v] = (
            float(np.mean(conf[other_deg[A.row] > 0])) if (other_deg[A.row] > 0).any() else 0.0
        )
        log(
            f"LOVO cross-modal precision [{v}]: gene_mean={view_prec[v]:.4f}, edge_mean={view_edge_support[v]:.4f}, covered_genes={int(ok.sum())}"
        )

    vp_edge = np.array([max(view_edge_support[v], 1e-4) for v in VIEWS])
    vp_prior = np.log(vp_edge / vp_edge.mean())

    S = np.full((n, len(VIEWS)), -np.inf, dtype=np.float64)
    tau_temp = 1.05
    for j_idx, v in enumerate(VIEWS):
        col = gene_rel[:, j_idx]
        ok = deg[v] > 0
        valid = ok & np.isfinite(col)
        mu = float(np.mean(col[valid])) if valid.any() else 0.0
        sd = float(np.std(col[valid])) + 1e-6 if valid.any() else 1.0
        z_local = np.where(valid, np.clip((col - mu) / sd, -2.0, 2.5), 0.0)
        S[ok, j_idx] = (1.35 * vp_prior[j_idx] + 0.50 * z_local[ok]) / tau_temp

    mx = np.max(S, axis=1, keepdims=True)
    E = np.where(np.isfinite(S), np.exp(S - np.where(np.isfinite(mx), mx, 0.0)), 0.0)
    pi = np.divide(
        E, E.sum(axis=1, keepdims=True), out=np.zeros_like(E), where=E.sum(axis=1, keepdims=True) > 0
    )

    info = dict(
        lovo_view_precision=view_prec,
        lovo_edge_support=view_edge_support,
        mean_weight_where_present={v: float(pi[deg[v] > 0, j].mean()) for j, v in enumerate(VIEWS)},
        share_of_total_weight={v: float(pi[:, j].sum() / max(pi.sum(), 1e-9)) for j, v in enumerate(VIEWS)},
        genes_covered={v: int((deg[v] > 0).sum()) for v in VIEWS},
    )
    return pi, info

def fuse_hcaf_noisy_or(
    probs: dict[str, sparse.csr_matrix],
    pi: np.ndarray,
    view_edge_prec: dict[str, float],
    prune_k: int = 65,
) -> sparse.csr_matrix:
    n = pi.shape[0]
    n_active = (pi > 0).sum(axis=1).astype(np.float64)

    vp = np.array([max(view_edge_prec[v], 1e-4) for v in VIEWS])
    vp_norm = (vp / vp.max()) ** 1.15

    log_not = None
    support_cnt = None
    lin_sum = None
    for j_idx, v in enumerate(VIEWS):
        P = probs[v].tocoo()
        if P.nnz == 0:
            continue

        eff_i = np.clip(n_active[P.row] * pi[P.row, j_idx], 0.25, 2.2)
        eff_j = np.clip(n_active[P.col] * pi[P.col, j_idx], 0.25, 2.2)
        local_mult = np.sqrt(eff_i * eff_j)

        q = np.clip(0.88 * vp_norm[j_idx] * (local_mult**0.5) * P.data, 0.0, 0.96)
        term = sparse.csr_matrix((np.log1p(-q), (P.row, P.col)), shape=(n, n), dtype=np.float64)
        cnt = sparse.csr_matrix((np.ones(P.nnz, dtype=np.float64), (P.row, P.col)), shape=(n, n))

        sharp = sparse.csr_matrix(
            ((vp_norm[j_idx] ** 1.5) * (P.data**2) * local_mult, (P.row, P.col)),
            shape=(n, n),
            dtype=np.float64,
        )
        log_not = term if log_not is None else (log_not + term)
        support_cnt = cnt if support_cnt is None else (support_cnt + cnt)
        lin_sum = sharp if lin_sum is None else (lin_sum + sharp)

    W = log_not.tocsr()
    W.data = 1.0 - np.exp(W.data)
    S_cnt = support_cnt.tocsr()
    W_coo = W.tocoo()
    c_vals = np.asarray(S_cnt[W_coo.row, W_coo.col]).ravel()
    bonus = 1.0 + 0.30 * np.log1p(np.maximum(c_vals - 1.0, 0.0))
    W_or = sparse.csr_matrix((W_coo.data * bonus, (W_coo.row, W_coo.col)), shape=(n, n), dtype=np.float64)

    W_comb = W_or + 0.85 * lin_sum.tocsr()
    W_comb = symmetrize(row_topk(W_comb, prune_k))
    return W_comb

def apply_context_gating(
    W_base: sparse.csr_matrix,
    g_ctx: np.ndarray,
    Z_bulk_ctx: np.ndarray,
    has_bulk_ctx: np.ndarray,
    Z_mm_ctx: np.ndarray,
    ctx: str,
) -> sparse.csr_matrix:
    W = W_base.tocoo()

    lam0 = 0.65 if ctx == "all" else 0.40
    node_gate = lam0 + (1.0 - lam0) * np.sqrt(np.maximum(g_ctx[W.row] * g_ctx[W.col], 0.0))

    def edge_dot(Z, row, col):
        values = np.empty(len(row), dtype=np.float64)
        for start in range(0, len(row), 80_000):
            sl = slice(start, start + 80_000)
            values[sl] = np.einsum("ij,ij->i", Z[row[sl]], Z[col[sl]])
        return values

    r_mm = edge_dot(Z_mm_ctx, W.row, W.col)
    both_b = has_bulk_ctx[W.row] & has_bulk_ctx[W.col]
    r_bulk = np.zeros(W.nnz, dtype=np.float64)
    if both_b.any():
        r_bulk[both_b] = edge_dot(Z_bulk_ctx, W.row[both_b], W.col[both_b])

    r_ctx = 0.55 * np.maximum(r_mm, 0.0) + 0.45 * np.maximum(r_bulk, 0.0)
    gamma = 0.35 if ctx == "all" else 0.65
    edge_gate = 1.0 + gamma * r_ctx

    anti = np.where((both_b & (r_bulk < -0.25)) | (r_mm < -0.25), 0.70, 1.0)

    vals = W.data * node_gate * edge_gate * anti
    A_ctx = sparse.csr_matrix((vals, (W.row, W.col)), shape=W.shape, dtype=np.float64)
    A_ctx = symmetrize(row_topk(A_ctx, 60))
    return sym_norm(A_ctx)

def run_snf(
    views: dict[str, sparse.csr_matrix], k: int = 10, prune: int = 25, iters: int = 2, block: int = 4000
):

    def norm_rows(M):
        rs = np.asarray(M.sum(axis=1)).ravel()
        return (sparse.diags(np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 0)) @ M).tocsr()

    S = {v: norm_rows(row_topk(views[v], k)) for v in VIEWS}
    P = {v: norm_rows(row_topk(views[v], prune)) for v in VIEWS}
    for it in range(iters):
        newP = {}
        for v in VIEWS:
            others = sum(P[u] for u in VIEWS if u != v) / (len(VIEWS) - 1)
            parts = []
            for st in range(0, S[v].shape[0], block):
                B = (S[v][st : st + block] @ others @ S[v].T).tocsr()
                parts.append(norm_rows(row_topk(B, prune)))
            newP[v] = sparse.vstack(parts).tocsr()
        P = newP
        log(f"SNF iteration {it + 1}/{iters} done")
    F = sum(P.values()) / len(VIEWS)
    return sym_norm(symmetrize(F))

def run_legacy_bulk_self_eval(views: dict[str, sparse.csr_matrix], Z_bulk: np.ndarray, has_bulk: np.ndarray):
    n = len(has_bulk)
    union = {v: (views[v] > 0).astype(np.float64) for v in VIEWS}
    deg = {v: np.asarray(union[v].sum(1)).ravel() for v in VIEWS}
    coh, cons, prior = {}, {}, {}
    for v in VIEWS:
        A = views[v].tocoo()
        both = has_bulk[A.row] & has_bulk[A.col]
        r = np.zeros(A.nnz)
        r[both] = np.einsum("ij,ij->i", Z_bulk[A.row[both]], Z_bulk[A.col[both]])
        w = np.abs(A.data) * both
        num = np.bincount(A.row, weights=w * r, minlength=n)
        den = np.bincount(A.row, weights=w, minlength=n)
        coh[v] = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
        other = sum(union[u] for u in VIEWS if u != v)
        sup = np.asarray(other[A.row, A.col]).ravel() > 0
        num = np.bincount(A.row, weights=np.abs(A.data) * sup, minlength=n)
        den = np.bincount(A.row, weights=np.abs(A.data), minlength=n)
        cons[v] = np.divide(num, den, out=np.full(n, np.nan), where=den > 0)
        prior[v] = float(np.nanmean(coh[v])) if np.isfinite(coh[v]).any() else 0.0
    S = np.full((n, len(VIEWS)), -np.inf)
    pz = np.array([prior[v] for v in VIEWS])
    pz = (pz - pz.mean()) / (pz.std() + 1e-9)
    for j, v in enumerate(VIEWS):
        c, s = coh[v], cons[v]
        zc = np.where(np.isfinite(c), (c - np.nanmean(c)) / (np.nanstd(c) + 1e-9), 0.0)
        zs = np.where(np.isfinite(s), (s - np.nanmean(s)) / (np.nanstd(s) + 1e-9), 0.0)
        S[:, j] = np.where(deg[v] > 0, zc + zs + pz[j], -np.inf)
    mx = S.max(1, keepdims=True)
    E = np.where(np.isfinite(S), np.exp(S - np.where(np.isfinite(mx), mx, 0)), 0.0)
    pi_leg = np.divide(E, E.sum(1, keepdims=True), out=np.zeros_like(E), where=E.sum(1, keepdims=True) > 0)
    A = None
    for j, v in enumerate(VIEWS):
        D = sparse.diags(np.sqrt(pi_leg[:, j]))
        term = D @ sym_norm(views[v]) @ D
        A = term if A is None else A + term
    return sym_norm(A.tocsr()), pi_leg

def compute_node_embedding(
    A: sparse.csr_matrix,
    views: dict[str, sparse.csr_matrix],
    pi: np.ndarray,
    g_ctx: np.ndarray,
    dim: int = 32,
):
    u, s, _ = svds(A.astype(np.float64), k=dim, random_state=SEED)
    emb = u * np.sqrt(np.maximum(s, 0.0))
    degs = np.column_stack([np.log1p(np.asarray((views[v] > 0).sum(1)).ravel()) for v in VIEWS])
    F = np.column_stack([emb, g_ctx, degs, pi])
    F = (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-9)
    return F.astype(np.float32)

def main():
    n = len(gene_ids())
    reuse = "--reuse-views" in sys.argv
    raw_dir = OUT / "raw_views"
    raw_dir.mkdir(parents=True, exist_ok=True)
    views = {}

    cached = [v for v in VIEWS if v != "dap"]
    if (
        reuse
        and all((raw_dir / f"{v}.npz").exists() for v in cached)
        and (OUT / "gene_epi_137states.npz").exists()
    ):
        log("Reusing bulk, sc, epi, ppi. Recomputing SoyDAP and all derived results.")
        for v in cached:
            views[v] = sparse.load_npz(raw_dir / f"{v}.npz").astype(np.float64).tocsr()
        cp = np.load(FUSION / "cell_profiles.npz", allow_pickle=True)
        X_sc = np.log1p(np.nan_to_num(cp["values"].astype(np.float64)))
        sc_states = [str(s) for s in cp["states"]]
        epi_d = np.load(OUT / "gene_epi_137states.npz", allow_pickle=True)
        X_atac = epi_d["atac"]
        atac_states = [str(s) for s in epi_d["states"]]
    else:
        log(f"Building 5 semantically aligned views on {n} Wm82.a4 genes...")
        views["bulk"] = build_view_bulk(n)
        sparse.save_npz(raw_dir / "bulk.npz", views["bulk"].astype(np.float32))
        log(f"  [bulk] edges={views['bulk'].nnz // 2}, genes={int((views['bulk'].getnnz(1) > 0).sum())}")

        views["sc"], X_sc, sc_states = build_view_sc(n)
        sparse.save_npz(raw_dir / "sc.npz", views["sc"].astype(np.float32))
        log(f"  [sc]   edges={views['sc'].nnz // 2}, genes={int((views['sc'].getnnz(1) > 0).sum())}")

        views["epi"], X_atac, atac_states = build_view_epi_atac(n)
        sparse.save_npz(raw_dir / "epi.npz", views["epi"].astype(np.float32))
        log(f"  [epi]  edges={views['epi'].nnz // 2}, genes={int((views['epi'].getnnz(1) > 0).sum())}")

        views["ppi"] = build_view_ppi_experimental(n)
        sparse.save_npz(raw_dir / "ppi.npz", views["ppi"].astype(np.float32))
        log(f"  [ppi]  edges={views['ppi'].nnz // 2}, genes={int((views['ppi'].getnnz(1) > 0).sum())}")

    views["dap"] = build_view_dap_coreg(n)
    sparse.save_npz(raw_dir / "dap.npz", views["dap"].astype(np.float32))
    log(f"  [dap]  edges={views['dap'].nnz // 2}, genes={int((views['dap'].getnnz(1) > 0).sum())}")

    views = {v: views[v].astype(np.float32).astype(np.float64).tocsr() for v in VIEWS}
    if not np.array_equal(np.load(FUSION / "cell_profiles.npz", allow_pickle=True)["genes"], gene_ids()):
        raise ValueError("scRNA row order does not match Wm82.a4 genes")
    Z_bulk_all, has_bulk_all, mean_bulk_all = load_bulk_context_expr("all", n)

    log("Computing LOVO cross-modal reliability...")
    probs = calibrate_view_probabilities(views)
    pi_hcaf, lovo_info = compute_lovo_reliability(probs)
    np.save(OUT / "pi_hcaf.npy", pi_hcaf.astype(np.float32))

    W_base = fuse_hcaf_noisy_or(probs, pi_hcaf, lovo_info["lovo_edge_support"], prune_k=65)
    save_graph(GDIR / "hcaf_base__all.npz", sym_norm(W_base))
    log(f"HCAF base Noisy-OR graph built: edges={W_base.nnz // 2}, genes={int((W_base.getnnz(1) > 0).sum())}")

    from v4.m1_fusion.preserve import evidence, protect

    extra, multiplier = evidence(views, pi_hcaf, lovo_info["lovo_edge_support"])
    log("LOVO edge retention weights", multiplier)
    ctx_meta = {}
    for ctx in CONTEXTS:
        Z_b, has_b, mean_b = (
            (Z_bulk_all, has_bulk_all, mean_bulk_all) if ctx == "all" else load_bulk_context_expr(ctx, n)
        )
        g_ctx, Z_mm = multimodal_context_activity(
            ctx, mean_b, mean_bulk_all, X_sc, sc_states, X_atac, atac_states
        )
        A_ctx = apply_context_gating(W_base, g_ctx, Z_b, has_b, Z_mm, ctx)
        save_graph(GDIR / f"consensus__{ctx}.npz", A_ctx)
        A_ctx = protect(A_ctx, extra)
        save_graph(GDIR / f"hcaf__{ctx}.npz", A_ctx)
        np.save(OUT / f"g_activity_{ctx}.npy", g_ctx.astype(np.float32))
        ctx_meta[ctx] = dict(edges=int(A_ctx.nnz // 2), active_genes=int((A_ctx.getnnz(1) > 0).sum()))
        log(f"  [hcaf__{ctx}] edges={ctx_meta[ctx]['edges']}, active_genes={ctx_meta[ctx]['active_genes']}")

    log("HCAF_CONTEXT_GRAPHS_READY")
    for ctx in CONTEXTS:
        A_ctx = sparse.load_npz(GDIR / f"hcaf__{ctx}.npz").astype(np.float64)
        g_ctx = np.load(OUT / f"g_activity_{ctx}.npy")
        emb = compute_node_embedding(A_ctx, views, pi_hcaf, g_ctx, dim=32)
        np.save(OUT / f"Z_{ctx}.npy", emb)

    for v in VIEWS:
        save_graph(GDIR / f"{v}_only__all.npz", sym_norm(views[v]))
    eq = sym_norm(sum(sym_norm(views[v]) for v in VIEWS) / len(VIEWS))
    save_graph(GDIR / "equal__all.npz", eq)
    mpac = symmetrize(sparse.load_npz(FUSION / "transition_core.npz"))
    save_graph(GDIR / "mpac__all.npz", sym_norm(mpac))
    log("Running SNF baseline...")
    save_graph(GDIR / "snf__all.npz", run_snf(views))
    A_leg, pi_leg = run_legacy_bulk_self_eval(views, Z_bulk_all, has_bulk_all)
    save_graph(GDIR / "legacy_adaptive__all.npz", A_leg)
    np.save(OUT / "pi_legacy_all.npy", pi_leg.astype(np.float32))

    w_rows = []
    for j, v in enumerate(VIEWS):
        deg_v = views[v].getnnz(1) > 0
        w_rows.append(
            dict(
                view=v,
                edges=int(views[v].nnz // 2),
                genes_covered=int(deg_v.sum()),
                lovo_precision=lovo_info["lovo_view_precision"][v],
                hcaf_mean_weight_present=float(pi_hcaf[deg_v, j].mean()),
                hcaf_total_share=float(pi_hcaf[:, j].sum() / pi_hcaf.sum()),
                legacy_mean_weight_present=float(pi_leg[deg_v, j].mean()),
                legacy_total_share=float(pi_leg[:, j].sum() / pi_leg.sum()),
            )
        )
    w_df = pd.DataFrame(w_rows)
    w_df.to_csv(RES / "m1_view_weights_comparison.csv", index=False)
    print("\n=== View Weights: LOVO HCAF vs Legacy Bulk Self-Eval ===")
    print(w_df.to_string(index=False))

    dump_json(
        RES / "m1_fusion_summary.json",
        dict(
            views=VIEWS,
            sc_atac_states=len(atac_states),
            sc_rna_states=len(sc_states),
            soydap_source="dap_directed.json.gz",
            soydap_tf_count=int(
                np.count_nonzero(sparse.load_npz(OUT / "dap_directed_tf_target.npz").getnnz(1))
            ),
            soydap_edge_count=int(sparse.load_npz(OUT / "dap_directed_tf_target.npz").nnz),
            lovo=lovo_info,
            contexts=ctx_meta,
            retention_weights=multiplier,
            weight_table=w_rows,
        ),
    )
    log("Step 2 completed successfully.")

if __name__ == "__main__":
    main()
