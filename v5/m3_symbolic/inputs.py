from pathlib import Path
import numpy as np
import json, os, sys, hashlib
from concurrent.futures import ProcessPoolExecutor

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
sys.path.insert(0, str(CODE_ROOT))
from v4.m3_symbolic import fold_data as fd
from v4.m3_symbolic.m3_sym_gxe import cohort, TRAIT_CTX, GRIN_TRAITS, NAM_TRAITS, WEATHER_COLS, WEATHER_SHORT
from v4.common.graph import load_graph
from v4.common.config import ART
from v4.m3_symbolic.scan import fingerprint

CACHE = ROOT / "artifacts/cache"
fd.CACHE = CACHE
DEST = ROOT / "artifacts/inputs"
DEST.mkdir(parents=True, exist_ok=True)

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def dosage(raw, ix, specs):
    unique, inv = np.unique(ix, return_inverse=True)
    G = np.empty((len(unique), len(specs)))
    for i, d in enumerate(specs):
        z = d["markers"]
        col = [a["column"] for a in z]
        x = raw[np.ix_(unique, col)].astype("d")
        a = np.where(x < 0, np.array([r["impute"] for r in z]), x)
        b = np.where([r["flip"] for r in z], 2.0 - a, a)
        G[:, i] = b @ np.array([r["weight"] for r in z])
    assert np.isfinite(G).all() and G.max() <= 2.0000001 and G.min() >= -1e-8
    return G[inv]

def prepare(args):
    pop, tr = args
    nam = pop == "soynam"
    raw, ix, ids, y, env, fam, E, splits = cohort(pop, tr)
    stem = ART / f"m3/{pop}/{tr}"
    ctx = TRAIT_CTX[tr]
    A = load_graph("hcaf", ctx)
    rows = []
    for prot, split in {**splits, "full": np.zeros(len(y), int)}.items():
        full = prot == "full"
        for f in np.unique(split[split >= 0]):
            f = int(f)
            train = np.arange(len(y)) if full else np.flatnonzero(split != f)
            test = np.array([], dtype=int) if full else np.flatnonzero(split == f)
            src = stem.with_suffix(".json") if full else stem.parent / f"{tr}_folds/{prot}_{f}.json"
            rec = json.loads(src.read_text())
            spec = rec["eq"] if full else rec
            assert spec["fit_scope"] == ("full" if full else f"{prot}/fold-{f}")
            source = ART / spec["ranking_source"]
            u = np.unique(ix[train])
            with np.load(source) as scan:
                if not full:
                    assert spec["ranking_source"] == f"scans/{pop}/{tr}/{prot}_{f}.npz"
                    assert str(scan["hash_train"]) == fingerprint(train, y[train])
                    np.testing.assert_array_equal(u, scan["sample_idx"])
                else:
                    assert spec["ranking_source"] == f"gwas/{pop}/gwas_{tr}.npz"
                tested = scan["tested_snp"]
                z = scan["z_snp"]
            maps = spec["dosages"]
            assert len(maps) == 25
            for d in maps:
                for m in d["markers"]:
                    j = m["column"]
                    assert tested[j] and m["flip"] == (z[j] < 0)
                    g = raw[u, j]
                    assert abs(g[g >= 0].mean() - m["impute"]) < 1.0e-7
            if not full:
                if prot not in ["S3_UnseenYear"]:
                    assert not np.intersect1d(ix[test], ix[train]).size
                if prot == "S2_Family":
                    assert not np.intersect1d(fam[test], fam[train]).size
                if prot == "S3_UnseenYear":
                    assert not np.intersect1d(env[test], env[train]).size
            g = dosage(raw, ix, maps)
            np.testing.assert_allclose(g[train].mean(0), [d["mean"] for d in maps], atol=1.0e-9)
            names = [d["gene"] for d in maps] + ([WEATHER_SHORT[w] for w in WEATHER_COLS] if nam else [])
            gid = [d["gene_idx"] for d in maps]
            W = A[gid]
            direct = W[:, gid].toarray()
            deg = np.maximum(W.sum(1).A.ravel(), 1.0e-12)
            hop = (W @ W.T).toarray() / deg[:, None] / deg[None, :]
            np.fill_diagonal(hop, 0.0)
            support = 0.7 * direct / max(1e-9, direct.max()) + 0.3 * hop / max(1e-9, hop.max())
            X = np.column_stack([g, E]) if nam else g
            key = f"{pop}__{tr}__{prot}__{f}"
            if not nam:
                means, keep = fd.train_stats(raw, u, 0.9)
                K = fd.cached_grin(raw, means, keep, ids)
                adj = fd.train_pcs(K, u)[:, -5:]
                del K
            else:
                adj = np.empty((len(train), 0))
            _, ec = np.unique(env[train], return_inverse=True)
            np.savez(
                DEST / (key + ".npz"),
                X=X[train],
                y=y[train],
                idx=train,
                env=ec,
                fam=fam[train],
                id=ix[train],
                pcs=adj,
                support=support,
            )
            if not full:
                np.savez(DEST / (key + ".test.npz"), X=X[test], idx=test, env=env[test], id=ix[test])
            doc = dict(
                key=key,
                pop=pop,
                trait=tr,
                context=ctx,
                protocol=prot,
                fold=f,
                n_train=len(train),
                n_test=len(test),
                names=names,
                dosages=maps,
                ld_groups=spec["ld_groups"],
                weather_columns=WEATHER_COLS if nam else [],
                rank_source=spec["ranking_source"],
                rank_hash=digest(source),
                map_hash=digest(src),
                train_hash=fingerprint(train, y[train]),
            )
            (DEST / (key + ".json")).write_text(json.dumps(doc, allow_nan=False))
            rows.append(key)
    print(pop, tr, len(rows), "inputs verified", flush=True)
    return rows

if __name__ == "__main__":
    if "--cache" in sys.argv:
        fd.prepare_grin_cache()
        fd.prepare_soynam_cache()
    else:
        jobs = [(p, t) for p, ts in [("grin", GRIN_TRAITS), ("soynam", NAM_TRAITS)] for t in ts]
        with ProcessPoolExecutor(max_workers=int(os.getenv("INPUT_JOBS", "6"))) as pool:
            keys = sum(list(pool.map(prepare, jobs)), [])
        assert len(keys) == len(set(keys)) == 132
        (DEST / "index.json").write_text(json.dumps(sorted(keys)))
        print("132 folds and full fits ready")
