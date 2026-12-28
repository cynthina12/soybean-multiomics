from pathlib import Path
import sys, json
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common.graph import gene_table
from common.config import ART, RES

OUT = RES / "m3_sym"
M = ART / "m3_sym/models"
OUT.mkdir(parents=True, exist_ok=True)

def read(k, rep=0):
    return json.loads((M / f"{k}__{rep}.json").read_text())

def ld(doc, term):
    ids = dict(zip(doc["names"], doc["ld_groups"]))
    g = [ids[x] for x in term["genes"]]
    return len(g) == len(set(g))

def markers(doc, term):
    codes = {d["gene"]: sorted((m["column"], m["flip"]) for m in d["markers"]) for d in doc["dosages"]}
    return {g: codes.get(g) for g in term["genes"]}

def high(t):
    return t["arity"] == 3 and t["mixed"] > 1.0e-8 and t["remaining"] >= 0.05

def kind(t):
    if not t["n_ops"]:
        return "linear"
    if t["arity"] == 1:
        return "unary_nonlinear"
    if t["arity"] == 2:
        return "pair"
    if high(t):
        return "triple"
    return "three_lower_order"

def match(t, ref, doc, tag):
    indices = [i for i, k in enumerate(doc["terms"]) if k["tree"] == t["tree"]]
    assert len(indices) <= 1
    j = indices[0] if indices else -1
    m = doc["terms"][j] if j >= 0 else None
    signed = j >= 0 and t["coef"] * m["coef"] > 0.0
    codes = markers(doc, t) == markers(ref, t)
    return dict(
        term_id=tag,
        model=doc["key"],
        rep=doc["rep"],
        protocol=doc["protocol"],
        fold=doc["fold"],
        same_pool=set(t["variables"]).issubset(doc["names"]),
        same_variables=any(t["variables"] == k["variables"] for k in doc["terms"]),
        same_tree=bool(indices),
        signed=signed,
        marker_available=codes,
        coded=signed and codes,
        eligible=signed and codes and ld(doc, m) and (m["arity"] != 3 or high(m)),
        term_index=j,
        coefficient=m["coef"] if m else None,
    )

def collect():
    keys = json.loads((ART / "m3_sym/inputs/index.json").read_text())
    known = (
        pd.read_csv(ART / "curated_known_genes.csv")
        .groupby("gene")
        .symbol.agg(lambda x: "|".join(x.astype(str)))
        .to_dict()
    )
    genes = gene_table().set_index("id")
    annotations = []
    records = []
    checks = []
    equations = []
    for key in [k for k in keys if "__full__" in k]:
        ref = read(key)
        pop, tr = ref["pop"], ref["trait"]
        equations.append(ref)
        folds = [read(k) for k in keys if k.startswith(f"{pop}__{tr}__") and k != key]
        samples = [read(key, r) for r in range(1, 11)]
        schemes = ["G"] if pop == "grin" else ["S1_RIL", "S2_Family"]
        for i, t in enumerate(ref["terms"]):
            tag = f"{pop}_{tr}_{i + 1:02d}"
            level = kind(t)
            for g in t["genes"]:
                a = genes.loc[g]
                annotations.append(
                    dict(
                        term_id=tag,
                        population=pop,
                        trait=tr,
                        kind=level,
                        gene=g,
                        symbol=known.get(g, ""),
                        chrom=a.chrom,
                        start=a.start,
                        end=a.end,
                        at_hit=a.at_hit,
                        description=a.description,
                        ld_group=ref["ld_groups"][ref["names"].index(g)],
                        coding=json.dumps(markers(ref, t)[g]),
                    )
                )
            matches = [match(t, ref, d, tag) for d in samples + folds]
            checks.extend(matches)
            row = dict(
                term_id=tag,
                population=pop,
                trait=tr,
                kind=level,
                term_index=i,
                formula=t["formula"],
                coefficient=t["coef"],
                variables="|".join(t["variables"]),
                n_genes=len(t["genes"]),
                arity=t["arity"],
                n_ops=t["n_ops"],
                division=" / " in t["formula"],
                max_protected_fraction=t["max_protected_fraction"],
                hcaf=t["hcaf"],
                mixed=t["mixed"],
                remaining=t["remaining"],
                separate_ld=ld(ref, t),
                known_symbols="|".join(known[g] for g in t["genes"] if g in known),
            )
            for pr in ["full"] + schemes + (["S3_UnseenYear"] if pop == "soynam" else []):
                mm = [m for m in matches if m["protocol"] == pr]
                assert len(mm) == (10 if pr == "full" else 1 if pr == "S3_UnseenYear" else 5)
                prefix = "repeat" if pr == "full" else pr
                for col in [
                    "same_pool",
                    "same_variables",
                    "same_tree",
                    "signed",
                    "marker_available",
                    "coded",
                    "eligible",
                ]:
                    row[prefix + "_" + col] = sum(int(m[col]) for m in mm)
            for col in [
                "same_pool",
                "same_variables",
                "same_tree",
                "signed",
                "marker_available",
                "coded",
                "eligible",
            ]:
                row["min_fold_" + col] = min(row[p + "_" + col] for p in schemes)
            row["repeatable"] = row["repeat_signed"] >= 6
            row["matched_5fold"] = row["min_fold_coded"] >= 3
            row["strict_recurrence"] = bool(
                row["repeatable"]
                and row["matched_5fold"]
                and ld(ref, t)
                and (t["arity"] != 3 or high(t))
                and row["min_fold_eligible"] >= 3
            )
            row["strict_triple"] = row["strict_recurrence"] and high(t)
            records.append(row)
    (OUT / "equations.json").write_text(json.dumps(equations, indent=2, ensure_ascii=False, allow_nan=False))
    annotated = pd.DataFrame(annotations)
    annotated.to_csv(OUT / "gene_annotations.csv", index=False)

    hits = pd.read_csv(RES / "candidates/reference_evidence.csv")
    hits = hits.loc[hits.top20, ["population", "trait", "gene", "symbol", "rank"]].copy()
    hits["population"] = hits.population.str.lower()
    keys = ["population", "trait", "gene"]
    terms = annotated.groupby(keys).term_id.agg("|".join).rename("term_ids")
    hits = hits.join(terms, on=keys)
    hits["in_equation"] = hits.term_ids.notna()
    hits.to_csv(OUT / "reference_hits.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "fold_matches.csv", index=False)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "expressions.csv", index=False)
    df[df.arity == 3].to_csv(OUT / "higher_order.csv", index=False)
    df[df.repeatable].to_csv(OUT / "repeated_terms.csv", index=False)
    df[df.strict_recurrence].to_csv(OUT / "stable_terms.csv", index=False)
    summary = []
    for eq in equations:
        pop, tr = eq["pop"], eq["trait"]
        f = df[(df.population == pop) & (df.trait == tr)]
        summary.append(
            dict(
                population=pop,
                trait=tr,
                n=eq["fit_rows"],
                terms=len(f),
                linear=sum(f.kind == "linear"),
                unary=sum(f.kind == "unary_nonlinear"),
                pairs=sum(f.kind == "pair"),
                three_variables=sum(f.arity == 3),
                triple=sum(f.kind == "triple"),
                triple_ld=sum((f.kind == "triple") & f.separate_ld),
                repeated_triple=sum((f.kind == "triple") & f.repeatable),
                strict_triple=sum(f.strict_triple),
                repeated_nonlinear=sum((f.n_ops > 0) & f.repeatable),
                strict_nonlinear=sum((f.n_ops > 0) & f.strict_recurrence),
                with_division=sum(f.division),
            )
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(
        df.groupby("kind")[
            ["separate_ld", "repeatable", "matched_5fold", "strict_recurrence", "strict_triple"]
        ].sum()
    )
    print("Full equations", len(equations), "terms", len(records), "comparisons", len(checks))

if __name__ == "__main__":
        collect()
