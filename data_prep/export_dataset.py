import gzip
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common.config import ART as art, GENO as geno, EXTERNAL, FUSION, GMHAPMAP, WORK
from common.graph import gene_table
from m2_ld_tcr.m2_ld_tcr import load_gene_sets, unique_gene_sets

anchor = art / "m1/anchor"
nam = art / "soynam"
d = art / "dosage"
dst = WORK / "Soybean_Integrated_v1"
paths = {
    "soynam6k": ("soynam/SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz", 4),
    "soynam423k": ("soynam/imputed_5176RILs_423kSNPs_01.txt.gz", 7),
    "gmhapmap_nonsyn": ("gmhapmap/NonSynSNPs.vcf.gz", 9),
}
g = art / "m1/graphs"
panels = {
    "GRIN50K": "grin50k",
    "SoyNAM6K": "soynam6k",
    "SoyNAM29K": "soynam29k",
    "SoyNAM423K": "soynam423k",
    "GmHapMap": "gmhapmap_nonsyn",
}

def input_matrix(k, n, use):
    if k == "grin50k":
        return (geno / "samples.txt").read_text().splitlines(), np.load(
            geno / "dosage.npy", mmap_mode="r"
        )
    if k == "soynam29k":
        m = np.load(nam / "geno_29k_lifted.npy", mmap_mode="r")
        df = pd.read_csv(anchor / (k + "_lifted_a4.tsv.gz"), sep="\t")
        p = pd.read_csv(nam / "snps_29k_lifted.tsv.gz", sep="\t")
        pd.testing.assert_frame_equal(df[df.pos_a4 > 0].reset_index(drop=True), p)
        assert np.array_equal(
            np.asarray((nam / "ril_ids.txt").read_text().splitlines())[use.ril_idx], use.ril_id
        )
        return use.ril_id.tolist(), np.ascontiguousarray(m[use.ril_idx].T)
    file, skip = paths[k]
    mask = (
        pd.read_csv(anchor / (k + "_lifted_a4.tsv.gz"), sep="\t", usecols=["pos_a4"]).pos_a4.to_numpy()
        > 0
    )
    assert mask.sum() == n
    with gzip.open(EXTERNAL / file, "rb") as f:
        hdr = next(s for s in f if not s.startswith(b"##")).decode().strip().split("\t")[skip:]
        idx = {re.sub(r"^(DS\d\d)-", r"\1N", x.strip()): i for i, x in enumerate(hdr)}
        ids = hdr if k.startswith("gm") else [a for a in use.ril_id if a in idx]
        cols = [idx[a] for a in ids]
        X = np.empty((n, len(ids)), np.int8)
        size = len(hdr)
        code = {b"0/0": 0, b"0/1": 1, b"1/0": 1, b"1/1": 2, b"0|0": 0, b"0|1": 1, b"1|0": 1, b"1|1": 2}
        if k == "soynam6k":
            code = {b"B": 0, b"H": 1, b"A": 2}
        j = 0

        lut = np.full(256, -1, dtype="i1")
        for key, val in code.items():
            lut[key[0] if len(key) == 1 else (key[0] - 48) * 4 + (key[2] - 48)] = val
        for keep, line in zip(mask, f, strict=True):
            if not keep:
                continue
            raw = line.rstrip(b"\r\n").split(b"\t", skip)[-1]
            if k == "soynam6k" and len(raw) == size * 2 - 1:
                x = lut[np.frombuffer(raw, "u1")[::2]]
            elif k != "soynam6k" and len(raw) == size * 4 - 1:
                b = np.frombuffer(raw, "u1")
                x = lut[(b[::4] - 48) * 4 + (b[2::4] - 48)]
                x[(b[::4] < 48) | (b[2::4] < 48) | (b[::4] > 49) | (b[2::4] > 49)] = -1
            else:
                x = np.array([code.get(v[:3], -1) for v in raw.split(b"\t")], dtype="i1")
            if j % 10000 == 0:
                np.testing.assert_array_equal(x, [code.get(v[:3], -1) for v in raw.split(b"\t")])
            X[j] = np.take(x, cols)
            j += 1
        assert j == n
        return ids, X

def project(k, genes, use):
    target = d / (k + ".h5")
    W = sparse.load_npz(anchor / (k + "_anchor_all.npz")).tocsc()
    ids, X = input_matrix(k, W.shape[0], use)
    assert (
        len(ids) == len(set(ids))
        and X.shape == (W.shape[0], len(ids))
        and X.min() >= -1
        and X.max() <= 2
    )
    print(k, X.shape, flush=True)
    mean = np.zeros(len(X), "d")
    sd = mean.copy()
    for a in range(0, len(X), 1024):
        s = slice(a, a + 1024)
        b = X[s].astype("d")
        bad = b < 0
        b[bad] = 0
        mean[s] = b.sum(axis=1) / np.maximum(1, len(ids) - bad.sum(axis=1))
        b -= mean[s, None]
        b[bad] = 0
        sd[s] = np.sqrt(np.mean(b**2, axis=1))
    inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-6)
    norm = np.sqrt(np.asarray(W.astype("d").power(2).sum(0)).ravel())
    valid = norm > 0
    var = np.zeros(len(genes), bool)
    with h5py.File(target.with_suffix(".part"), "w") as f:
        f.attrs.update(assembly="Wm82.a4.v1", panel=k, release="1.0", orientation="gene x sample")
        values = f.create_dataset(
            "G",
            shape=(len(genes), len(ids)),
            dtype="<f4",
            compression="gzip",
            compression_opts=3,
            chunks=(16, min(2048, len(ids))),
            shuffle=False,
            fletcher32=True,
            fillvalue=np.nan,
        )
        for a in range(0, len(genes), 128):
            sl = slice(a, a + 128)
            A = W[:, sl].T.tocsr().astype("d")
            rows, ix = np.unique(A.indices, return_inverse=True)
            A = sparse.csr_matrix((A.data, ix, A.indptr), shape=(A.shape[0], len(rows)))
            Z = X[rows].astype("d")
            bad = Z < 0
            Z -= mean[rows, None]
            Z[bad] = 0
            Z *= inv[rows, None]
            Y = A @ Z
            Y /= np.where(valid[sl], norm[sl], 1)[:, None]
            var[sl] = Y.std(axis=1) > 1e-6
            Y[~valid[sl]] = np.nan
            values[sl] = Y.astype("f")
        f["gene_id"] = np.asarray(genes.id.tolist(), dtype="S")
        f["sample_id"] = np.asarray(ids, dtype="S")
        f["mapped"] = valid
        f["variable"] = var
        f["marker_mean"] = mean
        f["marker_sd"] = sd
        f["weight_l2"] = norm
        assert np.array_equal(valid, W.getnnz(axis=0) > 0)
        for g in [5, 12498, 33442, 48001]:
            if not valid[g]:
                continue
            z = W.getcol(g).tocoo()
            v = np.asarray(X[z.row], dtype="d")
            v = np.where(v < 0, 0, (v - mean[z.row, None]) * inv[z.row, None])
            test = z.data.astype("d") @ v / np.linalg.norm(z.data.astype("d"))
            np.testing.assert_allclose(values[g], test, atol=1e-5)
    target.with_suffix(".part").replace(target)
    print(k, "DONE", len(ids), valid.sum(), var.sum(), target.stat().st_size, flush=True)

def arr(gr, key, data):
    data = np.asarray(data)
    if data.dtype.kind in "OU":
        data = np.asarray([str(z).encode("utf-8") for z in data], dtype="S")
    return gr.create_dataset(
        key, data=data, compression="gzip", compression_opts=4, shuffle=True, fletcher32=True
    )

def out(x, name):
    x.to_csv(dst / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.9g")

def assemble(genes, use):
    catalogs = (
        genes[["idx", "id", "chrom", "start", "end", "strand"]]
        .rename(columns={"id": "gene_id", "idx": "gene_idx"})
        .copy()
    )
    known = pd.read_csv(art / "curated_known_genes.csv")
    catalogs.insert(2, "symbol", catalogs.gene_id.map(known.set_index("gene").symbol.str.split().str[0]))
    z = np.load(art / "m1/pi_hcaf.npy")
    assert z.shape == (52872, 5)
    for i, l in enumerate(["bulk", "single_cell", "regulation", "chromatin", "protein"]):
        catalogs["weight_" + l] = z[:, i]
    with gzip.open(FUSION / "reference.json.gz") as f:
        ref = json.load(f)["a2_to_a4"]
    with gzip.open(GMHAPMAP / "haplotypes_by_gene.tsv.gz", "rt") as f:
        hap = Counter(ref.get(line.split("\t", 1)[0].strip()) for line in f if line.startswith("Glyma."))
    coverage = catalogs.gene_id.map(hap).fillna(0).astype(int)
    assert coverage.sum() == 239098 and (coverage > 0).sum() == 39598
    with h5py.File(dst / "soybean.h5.part", "w") as dest:
        dest.attrs.update(version="1.0", assembly="Wm82.a4.v1", index_base=0)
        arr(dest, "gene_id", genes.id.tolist())
        cols = dest.create_group("samples")
        dosage = dest.create_group("dosage")
        markers = dest.create_group("markers")
        for label, k in panels.items():
            gp = "SoyNAM" if label.startswith("SoyNAM") else ("GRIN" if k == "grin50k" else "GmHapMap")
            with h5py.File(d / (k + ".h5"), "r") as src:
                assert np.array_equal(src["gene_id"][:], dest["gene_id"][:])
                ids = src["sample_id"].asstr()[:].tolist()
                if gp not in cols:
                    arr(cols, gp, use.ril_id.tolist() if gp == "SoyNAM" else ids)
                tgt = cols[gp].asstr()[:].tolist()
                if ids == tgt:
                    src.copy("G", dosage, name=label)
                else:
                    assert label == "SoyNAM6K" and len(ids) == 5143
                    ix = pd.Index(tgt).get_indexer(ids)
                    assert ix.min() >= 0
                    mat = dosage.create_dataset(
                        label,
                        shape=(len(genes), len(tgt)),
                        dtype="f4",
                        chunks=(16, 2048),
                        compression="gzip",
                        compression_opts=3,
                        fletcher32=True,
                        fillvalue=np.nan,
                    )
                    for a in range(0, len(genes), 512):
                        x = src["G"][a : a + 512]
                        b = np.full((len(x), len(tgt)), np.nan, dtype="f4")
                        b[:, ix] = x
                        mat[a : a + 512] = b
                dosage[label].attrs.update(
                    rows="/gene_id", columns="/samples/" + gp, observed_samples=len(ids)
                )
                W = sparse.load_npz(anchor / (k + "_anchor_all.npz")).T.tocsr()
                W.sort_indices()
                assert W.shape == (52872, len(src["marker_sd"]))
                catalogs["n_" + label] = np.diff(W.indptr)
                if k == "grin50k":
                    meta = pd.read_csv(geno / "snps.tsv", sep="\t")[["idx", "id", "chrom", "pos"]]
                else:
                    raw = pd.read_csv(anchor / (k + "_lifted_a4.tsv.gz"), sep="\t")
                    meta = raw[raw.pos_a4 > 0].iloc[:, [0, 1, 2, -1]].copy()
                    meta.columns = ["idx", "id", "chrom", "pos"]
                assert len(meta) == W.shape[1] and np.all(np.diff(meta.idx) > 0)
                m = markers.create_group(label)
                for key in ["id", "chrom", "pos"]:
                    arr(m, key, meta[key])
                for key in ["indptr", "indices"]:
                    arr(m, key, getattr(W, key))
                arr(m, "weight", W.data)
                assert np.array_equal(np.diff(W.indptr) > 0, src["mapped"][:])
                print(label, W.shape, len(ids), flush=True)
        catalogs["haplotype_rows"] = coverage
        catalogs["covered"] = (
            catalogs[["n_" + p for p in panels] + ["haplotype_rows"]].sum(axis=1) > 0
        ).astype(int)
        assert catalogs.covered.sum() == 52556
        net = dest.create_group("network")
        for ctx in ("all", "seed", "flower", "shoot"):
            cg = net.create_group(ctx)
            A, B = [
                sparse.load_npz(g / (base + "__" + ctx + ".npz")).tocsr()
                for base in ("hcaf", "expression")
            ]
            for graph in [A, B]:
                graph.sort_indices()
                assert (
                    graph.shape == (52872, 52872)
                    and graph.diagonal().sum() == 0
                    and (graph != graph.T).nnz == 0
                )
                assert np.isfinite(graph.data).all() and graph.data.min() > 0
            for key in ("indptr", "indices"):
                assert np.array_equal(getattr(A, key), getattr(B, key))
                arr(cg, key, getattr(A, key))
            arr(cg, "functional", A.data)
            arr(cg, "expression", B.data)
            catalogs["degree_" + ctx] = np.diff(A.indptr)
            assert np.count_nonzero(np.diff(A.indptr)) == 52346
            print("network", ctx, A.nnz // 2, flush=True)
        out(catalogs, "genes")
        gr = pd.DataFrame({"sample_id": cols["GRIN"].asstr()[:]})
        for trait in (
            "FLOWERDATE",
            "MATDATE",
            "HEIGHT",
            "SEEDWEIGHT",
            "YIELD",
            "PROTEIN",
            "OIL",
            "OLEIC",
        ):
            t = pd.read_csv(art / ("pheno_mean_" + trait + ".csv.gz"))
            assert t.acc.is_unique and np.array_equal(
                gr.sample_id.iloc[t.gidx].to_numpy(), t.acc.to_numpy()
            )
            gr[trait] = gr.sample_id.map(t.set_index("acc").y)
        out(gr, "GRIN")
        so = pd.read_csv(nam / "soynam_env_pheno.csv.gz").rename(
            columns={"ril_id": "sample_id", "Env": "env", "fam_no": "family"}
        )
        assert set(so.sample_id) == set(cols["SoyNAM"].asstr()[:]) and len(so) == 61714
        so = so[["sample_id", "family", "env"] + list(gr.columns[1:-1])]
        assert not so.duplicated(["sample_id", "env"]).any()
        out(so, "SoyNAM")
        weather = pd.read_csv(nam / "env_weather.csv").rename(columns={"Env": "env", "Year": "year"})
        assert set(weather.env) == set(so.env) and len(weather) == 19
        out(
            weather[
                [
                    "env",
                    "year",
                    "site_code",
                    "lat",
                    "lon",
                    "plant_doy",
                    "gdd10_mjjas",
                    "tmean_mjjas",
                    "tmax_jul",
                    "tmean_aug",
                    "hotdays32",
                    "prcp_mjjas",
                    "prcp_aug",
                    "prcp_entropy",
                    "srad_mean",
                    "daylen_jja",
                    "daylen_solstice",
                ]
            ],
            "environment",
        )
        sets, _ = unique_gene_sets(load_gene_sets(genes))
        assert len(sets) == 875
        rows = [(key, genes.id.iloc[i]) for key, l in sets.items() for i in l]
        out(pd.DataFrame(rows, columns=["set_id", "gene_id"]), "modules")
    (dst / "soybean.h5.part").replace(dst / "soybean.h5")

    for file in ("sources.csv", "environment_daily.csv", "read.py"):
        shutil.copyfile(CODE / file, dst / file)
    print("数据集已写入", dst, flush=True)

def main():
    d.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)
    genes = gene_table()
    assert np.array_equal(genes.idx, np.arange(52872)) and genes.id.is_unique
    use = pd.read_csv(nam / "soynam_cv_splits.csv").sort_values("ril_idx")
    assert len(use) == 5171
    for key in panels.values():
        project(key, genes, use)
    assemble(genes, use)

if __name__ == "__main__":
    main()
