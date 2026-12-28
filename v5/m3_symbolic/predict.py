from pathlib import Path
import os, sys, time, json
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
sys.path.insert(0, str(CODE_ROOT))
from v5.m3_symbolic.inputs import fd, DEST
from v5.m3_symbolic.fit import OUT, predict
from v4.common.config import ART, GENO, EXP
from v4.m3_symbolic.m3_sym_gxe import fit_predict_gblup_and_rn as poly
from v4.m3_symbolic.calibration import shrinkage, env_centre

PRED = ROOT / "artifacts/predictions"
PRED.mkdir(exist_ok=True, parents=True)

def drop_one(C, D, y, env):
    H = env_centre(C, env)
    v = env_centre(y, env)
    R = np.empty(D.shape)
    for j in range(D.shape[1]):
        keep = np.arange(D.shape[1]) != j
        b = np.linalg.lstsq(H[:, keep], v, rcond=1.0e-9)[0]
        R[:, j] = D[:, keep] @ b

    return R

def compute(key):
    start = time.time()
    doc = json.loads((OUT / (key + "__0.json")).read_text())
    pop, tr, prot = doc["pop"], doc["trait"], doc["protocol"]
    nam = pop == "soynam"
    assert prot != "full"
    with np.load(DEST / (key + ".npz")) as train:
        X, y, r, fam, env = (train[x] for x in ["X", "y", "id", "fam", "env"])
    with np.load(DEST / (key + ".test.npz")) as test:
        assert set(test.files) == {"X", "id", "idx", "env"}
        Xte, t, idx = (test[x] for x in ["X", "id", "idx"])
    pred, _, C = predict(doc, X)
    sym, base, D = predict(doc, Xte)
    dropped = drop_one(C, D, y, env)
    u = np.unique(r)
    if nam:
        raw = np.load(ART / "soynam/geno_29k_lifted.npy", mmap_mode="r")
        means, keep = fd.train_stats(raw, u, 0.85)
        K, eigen = fd.soynam_kernel(raw, u, means, keep)
    else:
        ids = pd.read_csv(EXP / f"artifacts/pheno_mean_{tr}.csv.gz", usecols=["gidx"]).gidx.to_numpy(int)
        raw = np.load(GENO / "dosage.npy", mmap_mode="r")[:, ids].T
        means, keep = fd.train_stats(raw, u, 0.90)
        K = fd.cached_grin(raw, means, keep, ids)
        eigen = None
    del raw
    bg, _ = poly(K, r, None, env_centre(y, env) if nam else y, t, None, eigen=eigen)
    if nam:
        bg = bg + base
    cor, _ = poly(K, r, None, y - pred, t, None, eigen=eigen)
    groups = {"S2_Family": fam, "S3_UnseenYear": env}.get(prot, r)
    alpha, inner = shrinkage(K, r, groups, env, y, C, prot)
    combo = bg + alpha * (sym + cor - bg)
    arrays = dict(
        idx=idx,
        explicit=sym,
        combined=combo,
        alpha=alpha,
        background=bg,
        raw_hybrid=sym + cor,
        inner=np.array(inner),
        dropped=dropped,
    )
    assert all(np.isfinite(a).all() for a in arrays.values())
    tmp = PRED / (key + ".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(PRED / (key + ".npz"))
    return f"{key} predicted {time.time() - start:.1f}s"

if __name__ == "__main__":
    jobs = [k for k in json.loads((DEST / "index.json").read_text()) if "__full__" not in k]
    assert len(jobs) == 117
    if "--resume" in sys.argv:
        jobs = [k for k in jobs if not (PRED / (k + ".npz")).exists()]
    assert all((OUT / (k + "__0.json")).exists() for k in jobs)
    with ProcessPoolExecutor(max_workers=int(os.getenv("PRED_JOBS", "12"))) as pool:
        futures = [pool.submit(compute, k) for k in jobs]
        for j, f in enumerate(as_completed(futures), 1):
            print(time.strftime("%T"), j, "/", len(jobs), f.result(), flush=True)
