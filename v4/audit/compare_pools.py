import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES, EXP

def genes(eq):
    return [d["gene_idx"] for d in eq["dosages"]]

def read(path):
    item = json.loads(path.read_text())
    return item.get("eq", item)

def main():
    rows = []
    for pop in ("grin", "soynam"):
        for t in sorted((ART / "m3" / pop).glob("*.json")):
            paths = [t, *sorted((t.parent / (t.stem + "_folds")).glob("*.json"))]
            for path in paths:
                rel = path.relative_to(ART / "m3")
                v3 = read(EXP / "v3/artifacts/m3" / rel)
                mined = read(EXP / "v4/trials/round3/m3" / rel)
                v4 = read(path)
                pool = genes(v4)
                direct = v4["direct_order"][:25]
                v3_order = genes(v3)
                assert len(pool) == len(set(pool)) == 25
                assert v4["ranking_source"] == mined["ranking_source"]
                assert v4["fit_scope"] == v3["fit_scope"] == mined["fit_scope"]
                assert [i for i, s in zip(pool, v4["candidate_sources"]) if s == "LD-TCR"][:8] == genes(
                    mined
                )[:8]
                assert [i for i, s in zip(pool, v4["candidate_sources"]) if s == "direct"] == sorted(
                    [i for i, s in zip(pool, v4["candidate_sources"]) if s == "direct"],
                    key=v4["direct_order"].index,
                )
                assert len(set(v4["ld_groups"])) >= 20
                assert pd.Series(v4["ld_groups"]).value_counts().max() <= 2
                seen = set()
                for a in v4["dosages"]:
                    sig = tuple(sorted((x["column"], float(np.round(x["weight"], 9))) for x in a["markers"]))
                    assert sig not in seen
                    seen.add(sig)
                rows.append(
                    dict(
                        population=pop,
                        trait=t.stem,
                        fit=v4["fit_scope"],
                        direct_exact=direct == v3_order,
                        direct_overlap=len(set(direct) & set(v3_order)),
                        shared_with_v3=len(set(pool) & set(v3_order)),
                        shared_with_mining=len(set(pool) & set(genes(mined))),
                        n_groups=len(set(v4["ld_groups"])),
                    )
                )
    df = pd.DataFrame(rows)
    assert len(df) == 132 and df.direct_overlap.min() >= 24
    df.to_csv(RES / "comparison/pool_checks.csv", index=False)
    print("Checked", len(df), "candidate pools, exact direct-screen replays", df.direct_exact.sum())
    print(df.groupby("population").mean(numeric_only=True).round(4).to_string())

if __name__ == "__main__":
    main()
