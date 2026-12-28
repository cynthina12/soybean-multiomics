import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import ART, DB_MAIN, TRAITS, log, dump  # noqa: E402
from common import geno  # noqa: E402

def main():
    con = sqlite3.connect(f"file:{DB_MAIN}?mode=ro", uri=True)
    trials = pd.read_csv(ART / "trials_env.csv")
    acc = pd.read_sql("SELECT acc, geno_idx, mg, species FROM accession WHERE has_geno=1", con)
    gi = dict(zip(geno.samples(), range(len(geno.samples()))))
    acc["gidx"] = acc.acc.map(gi)
    acc = acc.dropna(subset=["gidx"])
    acc["gidx"] = acc.gidx.astype(int)
    summary = {}
    for t in TRAITS:
        obs = pd.read_sql("SELECT acc, study, num AS y FROM observation WHERE code=? AND num IS NOT NULL AND study LIKE 'SOYBEAN.EVALUATION.%'",
                          con, params=(t,))
        obs = obs.groupby(["acc", "study"], as_index=False).y.mean()
        rec = obs.merge(trials[["study", "code", "site"]], on="study").merge(acc[["acc", "gidx", "mg", "species"]], on="acc")
        rec = rec[rec.species.fillna("max") != "soja"].reset_index(drop=True)
        rec.to_csv(ART / f"pheno_{t}.csv.gz", index=False)
        means = pd.read_sql("SELECT acc, value AS y FROM trait_value WHERE code=? AND value IS NOT NULL", con, params=(t,))
        means = means.merge(acc[["acc", "gidx", "mg", "species"]], on="acc")
        means = means[means.species.fillna("max") != "soja"].reset_index(drop=True)
        means.to_csv(ART / f"pheno_mean_{t}.csv.gz", index=False)
        summary[t] = dict(records=len(rec), accessions=int(rec.acc.nunique()), trials=int(rec.study.nunique()),
                          by_site={s: dict(records=int((rec.site == s).sum()), trials=int(rec[rec.site == s].study.nunique()))
                                   for s in sorted(rec.site.unique())},
                          accession_means=len(means))
        log(t, summary[t])
    dump(ART / "pheno_summary.json", summary)

if __name__ == "__main__":
    main()
