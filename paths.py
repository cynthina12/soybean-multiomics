from __future__ import annotations

import os
from pathlib import Path

CODE = Path(__file__).resolve().parent


def _load_env_file():
    path = CODE / "config.env"
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _detect_data_root() -> Path:
    env = os.environ.get("SOYBEAN_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in (CODE.parents[1], CODE.parent, CODE):
        if (cand / "soyhub").exists() or (cand / "paper_exp").exists() or (cand / "soy-atlas").exists():
            return cand.resolve()
    return (CODE / "data").resolve()


def _path(name: str, default: Path) -> Path:
    env = os.environ.get(name)
    if env:
        return Path(env).expanduser().resolve()
    return Path(default).expanduser().resolve()


_load_env_file()
DATA = _detect_data_root()
WORK = _path("SOYBEAN_WORK", DATA / "paper_exp" if (DATA / "paper_exp").exists() else CODE / "work")
SOYHUB = _path("SOYHUB_ROOT", DATA / "soyhub")
ATLAS = _path("ATLAS_ROOT", DATA / "soy-atlas")
EXTERNAL = _path("EXTERNAL_ROOT", WORK / "external" if (WORK / "external").exists() else DATA / "external")
GENO = SOYHUB / "store/geno"
OMICS_DIR = SOYHUB / "store/omics"
DB_MAIN = SOYHUB / "store/soyhub.sqlite"
DB_OMICS = SOYHUB / "store/omics.sqlite"
DB_NET = ATLAS / "data/fusion/network.sqlite"
DB_CHROM = ATLAS / "data/epigenomics/chromatin.sqlite"
FUSION = ATLAS / "data/fusion"
SOYNAM = EXTERNAL / "soynam"
GMHAPMAP = EXTERNAL / "gmhapmap"
