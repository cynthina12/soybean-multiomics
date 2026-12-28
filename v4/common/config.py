from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_CODE = Path(__file__).resolve().parents[2]
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))
from paths import ATLAS, DB_CHROM, DB_MAIN, DB_NET, DB_OMICS, EXTERNAL, FUSION, GENO, GMHAPMAP, OMICS_DIR, SOYHUB, SOYNAM, WORK

ROOT = WORK
EXP = WORK
V4 = WORK / "v4"
ART = V4 / "artifacts"
RES = V4 / "results"
FIGS = V4 / "figures"
LOGS = V4 / "logs"

EXT = EXTERNAL
SOYNAM = SOYNAM
GMHAPMAP = GMHAPMAP

SOYHUB = SOYHUB
ATLAS = ATLAS
GENO = GENO
OMICS_DIR = OMICS_DIR
DB_MAIN = DB_MAIN
DB_OMICS = DB_OMICS
DB_NET = DB_NET
DB_CHROM = DB_CHROM
FUSION = FUSION

for d in (ART, RES, FIGS, LOGS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 2026
THREADS = int(os.environ.get("PAPER_THREADS", "16"))

CONTEXTS = ["all", "seed", "flower", "shoot"]

CONTEXT_TISSUES = {
    "all": ["flower", "lateral_root", "leaf", "nodules", "root", "root_tip", "seed", "shoot_tip", "stem"],
    "seed": ["seed"],
    "flower": ["flower", "leaf", "shoot_tip"],
    "shoot": ["shoot_tip", "stem", "leaf", "flower"],
}

SEED_ATAC_TISSUES = [
    "Globular_stage_seeds",
    "Heart_stage_seeds",
    "Cotyledon_stage_seeds",
    "Early_maturation_stage_seeds",
    "Middle_maturation_stage_seeds",
]
ALL_ATAC_TISSUES = SEED_ATAC_TISSUES + ["Early_nodule", "Hypocotyl", "Leaf", "Pod", "Root"]

CONTEXT_ATAC = {
    "all": ALL_ATAC_TISSUES,
    "seed": SEED_ATAC_TISSUES,
    "flower": ["Leaf", "Hypocotyl", "Pod"],
    "shoot": ["Hypocotyl", "Leaf", "Pod"],
}

CONTEXT_SCRNA_PREFIX = {
    "all": ("Globular_stage_seeds", "Heart_stage_seeds", "Cotyledon_stage_seeds",
            "Early_maturation_stage_seeds", "Early_nodule", "Hypocotyl", "Root"),
    "seed": ("Globular_stage_seeds", "Heart_stage_seeds", "Cotyledon_stage_seeds",
             "Early_maturation_stage_seeds"),
    "flower": ("Hypocotyl", "Cotyledon_stage_seeds", "Globular_stage_seeds"),
    "shoot": ("Hypocotyl", "Early_nodule", "Root"),
}

VIEWS = ["bulk", "sc", "dap", "epi", "ppi"]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def dump_json(path: Path | str, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_np_default))
    tmp.replace(path)


def load_json(path: Path | str):
    return json.loads(Path(path).read_text())


def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serializable: {type(o)}")
