from pathlib import Path
import argparse, csv, os
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent

def query(gene, network="seed", limit=10, export=None, data_dir=None):
    base = Path(data_dir).expanduser().resolve() if data_dir else Path(os.environ.get("SOYBEAN_DATASET_DIR", HERE)).expanduser().resolve()
    with (base / "genes.csv").open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if gene in (r["gene_id"], r["symbol"]) and gene]
    if len(rows) != 1:
        raise ValueError("请输入 genes.csv 中的 gene_id 或 symbol")
    info = rows[0]
    i = int(info["gene_idx"])
    print(info["gene_id"], info["symbol"], info["chrom"], info["start"], info["end"])
    if export:
        export = Path(export)
        export.mkdir(exist_ok=True, parents=True)

    def write_csv(name, header, data):
        if export:
            with (export / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(header)
                w.writerows(data)

    with h5py.File(base / "soybean.h5", "r") as f:
        genes = f["gene_id"].asstr()[:]
        assert genes[i] == info["gene_id"]
        net = f["network"][network]
        lo, hi = net["indptr"][i:i + 2]
        n = net["indices"][lo:hi]
        w = net["functional"][lo:hi]
        e = net["expression"][lo:hi]
        edges = [(genes[n[j]], float(w[j]), float(e[j])) for j in np.argsort(-w)]
        print(network, len(edges), "个邻居，按功能网络权重排序")
        for other, weight, score in edges[:limit]:
            print(f"{other}\t{weight:.6g}\t{score:.6g}")
        write_csv("neighbors", ["gene_id", "functional", "expression"], edges)
        calls = []
        loci = []
        for panel, d in f["dosage"].items():
            s = f[d.attrs["columns"]].asstr()[:]
            x = d[i, :]
            m = f["markers"][panel]
            lo, hi = m["indptr"][i:i + 2]
            mi = m["indices"][lo:hi]
            weights = m["weight"][lo:hi]
            print(panel, len(mi), "个标记", int(np.isfinite(x).sum()), "个有效剂量")
            if export:
                calls.extend((panel, a, float(b) if np.isfinite(b) else "") for a, b in zip(s, x))
                for j, v in zip(mi, weights):
                    loci.append((panel, j, m["id"].asstr()[j], m["chrom"].asstr()[j], int(m["pos"][j]), float(v)))
        write_csv("dosage", ["panel", "sample_id", "dosage"], calls)
        write_csv("markers", ["panel", "marker_idx", "id", "chrom", "pos", "weight"], loci)
    return info, edges

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gene", nargs="?", default="GmST05")
    parser.add_argument("--network", choices=["all", "seed", "flower", "shoot"], default="seed")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--export", help="导出 CSV 的目录")
    parser.add_argument("--data-dir", help="包含 genes.csv 和 soybean.h5 的数据集目录")
    query(**vars(parser.parse_args()))
