from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_CODE = Path(__file__).resolve().parents[1]
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from paths import ATLAS, DB_MAIN, DB_NET, DB_OMICS, EXTERNAL, FUSION, GENO, OMICS_DIR, SOYHUB, WORK

ROOT = WORK
EXP = WORK
QUICK = os.environ.get("PAPER_QUICK", "0") == "1"
_OUT = WORK / "quick" if QUICK else WORK
ART = _OUT / "artifacts"
RES = _OUT / "results"
EXT = EXTERNAL
LOGS = _OUT / "logs"
SOYHUB = SOYHUB
ATLAS = ATLAS
GENO = GENO
OMICS_DIR = OMICS_DIR
DB_MAIN = DB_MAIN
DB_OMICS = DB_OMICS
DB_NET = DB_NET
FUSION = FUSION

for d in (ART, RES, LOGS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 2026
THREADS = int(os.environ.get("PAPER_THREADS", "8"))

TRAITS = ["OIL", "PROTEIN", "OLEIC", "SEEDWEIGHT", "HEIGHT", "YIELD", "FLOWERDATE", "MATDATE"]
TRAIT_CONTEXT = {"OIL": "seed", "PROTEIN": "seed", "OLEIC": "seed", "SEEDWEIGHT": "seed",
                 "HEIGHT": "shoot", "YIELD": "shoot", "FLOWERDATE": "flower", "MATDATE": "flower"}
CONTEXTS = ["all", "seed", "flower", "shoot"]
CONTEXT_TISSUES = {
    "all": ["flower", "lateral_root", "leaf", "nodules", "root", "root_tip", "seed", "shoot_tip", "stem"],
    "seed": ["seed"],
    "flower": ["leaf", "shoot_tip", "flower"],
    "shoot": ["shoot_tip", "stem", "flower"],
}
SEED_ATAC = ["Cotyledon_stage_seeds", "Globular_stage_seeds", "Heart_stage_seeds",
             "Early_maturation_stage_seeds", "Middle_maturation_stage_seeds"]
CONTEXT_ATAC = {
    "all": SEED_ATAC + ["Early_nodule", "Hypocotyl", "Leaf", "Pod", "Root"],
    "seed": SEED_ATAC,
    "flower": ["Leaf", "Hypocotyl"],
    "shoot": ["Hypocotyl", "Leaf", "Pod"],
}
ATLAS_TRAIT = {"OIL": "oil_content", "PROTEIN": "protein_content", "OLEIC": "oleic_acid",
               "SEEDWEIGHT": "seed_weight_size", "HEIGHT": "pod_branch_architecture",
               "YIELD": "pod_branch_architecture", "FLOWERDATE": "flowering_maturity",
               "MATDATE": "flowering_maturity"}
SITES = ["IL", "MS", "MN", "KY"]
ENV_FEATURES = ["lat", "daylen_jja", "gdd10_mjjas", "tmean_mjjas", "tmax_jul", "hotdays32", "prcp_mjjas", "prcp_entropy"]
VIEWS = ["bulk", "sc", "dap", "acr", "ppi"]


def soy_stats():
    spec = importlib.util.spec_from_file_location("soy_stats", SOYHUB / "server/stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_np_default))
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
