import json
from pathlib import Path
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v4.common.config import ART, RES

def key(term):
    pair = [term["gene_i"]["gene"]]
    if term["kind"] == "gxg":
        pair.append(term["gene_j"]["gene"])
    return term["kind"], tuple(sorted(pair)), term.get("env", "")

def main():
    refs = pd.read_csv(ART / "curated_known_genes.csv")
    matched = {(r.gene, tr): r.symbol for r in refs.itertuples() for tr in r.traits.split(";")}
    all_terms, overview = [], []
    for pop in ["soynam", "grin"]:
        equations = json.loads((RES / f"m3_{pop}_equations.json").read_text())
        protocols = {"S1_RIL": 5, "S2_Family": 5, "S3_UnseenYear": 1} if pop == "soynam" else {"G": 5}
        for trait, eq in equations.items():
            fold_counts = {}
            for proto, num in protocols.items():
                c = Counter()
                for fold in range(num):
                    path = ART / "m3" / pop / (trait + "_folds") / f"{proto}_{fold}.json"
                    train_eq = json.loads(path.read_text())
                    assert train_eq["fit_scope"] == f"{proto}/fold-{fold}"
                    c.update(set(map(key, train_eq["terms"])))
                fold_counts[proto] = c
            ids = set()
            kinds = Counter()
            for t in eq["terms"]:
                tag = key(t)
                kinds[t["kind"]] += 1
                ids.update(tag[1])
                row = dict(
                    population=pop,
                    trait=trait,
                    kind=t["kind"],
                    coefficient=t["coef"],
                    environment=t.get("env", ""),
                    expression=t["expr"],
                    selection_frequency=t["stab"],
                )
                for v in ("i", "j"):
                    if "gene_" + v not in t:
                        continue
                    annotation = t["gene_" + v]
                    g = annotation["gene"]
                    row.update(
                        {
                            f"gene_{v}": g,
                            f"label_{v}": annotation["label"],
                            f"trait_match_{v}": matched.get((g, trait), ""),
                            f"distance_kb_{v}": annotation["dist_kb"],
                        }
                    )
                for proto in protocols:
                    row[proto + "_folds_selected"] = fold_counts[proto][tag]
                all_terms.append(row)
            assert sum(kinds.values()) == eq["n_genetic_terms"]
            assert all(kinds[k] == eq["n_" + k] for k in ["main", "gxg", "gxe"])
            overview.append(
                dict(
                    population=pop,
                    trait=trait,
                    n_genes=len(ids),
                    n_environment=len(eq["environment"]),
                    n_main=kinds["main"],
                    n_gxg=kinds["gxg"],
                    n_gxe=kinds["gxe"],
                    n_genetic_terms=sum(kinds.values()),
                    exact_trait_matches="|".join(
                        sorted(matched[(g, trait)] for g in ids if (g, trait) in matched)
                    ),
                    exact_id_matches="|".join(eq["exact_gene_hits"]),
                )
            )
    pd.DataFrame(all_terms).to_csv(RES / "m3_equation_terms.csv", index=False)
    df = pd.DataFrame(overview)
    df.to_csv(RES / "m3_equation_overview.csv", index=False)
    print(df.to_string(index=False))
    print(f"{len(df)} full equations, {len(all_terms)} genetic terms")

if __name__ == "__main__":
    main()
