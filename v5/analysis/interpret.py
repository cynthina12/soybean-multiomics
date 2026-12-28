from pathlib import Path
import json, sys, itertools
import pandas as pd
import numpy as np

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import CODE as CODE_ROOT, WORK
ROOT = WORK / "v5"
sys.path.insert(0, str(CODE_ROOT))
from v5.analysis.stability import OUT, read, high, markers
from v5.audit.replay import decode

def algebra(t):
    if isinstance(t, str):
        return ("leaf", t)
    op, l, r = t
    a, b = algebra(l), algebra(r)
    if op == "/":
        op = "*"
        b = ("protected_reciprocal", b)
    if op in ["*", "+"]:
        factors = []
        for k in [a, b]:
            factors.extend(k[1:] if k[0] == op else [k])
        return (op, *sorted(factors))
    return (op, a, b)

def describe(doc, ref, X):
    inp = dict(zip(doc["names"], ((X - doc["center"]) / doc["scale"]).T))
    vals = []
    groups = []
    divisions = []
    for j, t in enumerate(doc["terms"]):
        if not t["n_ops"]:
            continue
        name = ref[j]
        v = decode(t["tree"], inp) * t["coef"]
        vars = t["variables"]
        r = [abs(np.corrcoef(inp[u], inp[w])[0, 1]) for u, w in itertools.combinations(vars, 2)]
        row = dict(
            term_id=name,
            n=len(v),
            contribution_sd=v.std(),
            max_abs_variable_r=max(r, default=0.0),
            n_positive=sum(v > 0),
            n_negative=sum(v < 0),
        )
        for p in [0.05, 0.25, 0.50, 0.75, 0.95]:
            row[f"q{int(100 * p)}"] = np.quantile(v, p)
        vals.append(row)

        def visit(x, path="root"):
            if isinstance(x, str):
                return
            if x[0] == "/":
                z = decode(x[2], inp)
                divisions.append(
                    dict(
                        term_id=name,
                        node=path,
                        denominator=json.dumps(x[2]),
                        protected_fraction=float(np.mean(abs(z) < 0.5)),
                        zero_fraction=float(np.mean(z == 0.0)),
                    )
                )
            visit(x[1], path + ".L")
            visit(x[2], path + ".R")

        visit(t["tree"])
        if len(vars) < 2:
            continue
        for a, b in itertools.combinations(vars, 2):
            direction = np.sign(inp[a] * inp[b])
            for s, label in [(1, "same_side"), (-1, "opposite_side"), (0, "at_mean")]:
                mask = direction == s
                if mask.any():
                    groups.append(
                        dict(
                            term_id=name,
                            var1=a,
                            var2=b,
                            relative_to_training_means=label,
                            n=int(mask.sum()),
                            median_term_contribution=float(np.median(v[mask])),
                        )
                    )
    return vals, groups, divisions

def main():
    expr = pd.read_csv(OUT / "expressions.csv")
    refs = json.loads((OUT / "equations.json").read_text())
    keys = json.loads((ROOT / "artifacts/inputs/index.json").read_text())
    forms = []
    variants = []
    vals = []
    groups = []
    divisions = []
    for doc in refs:
        pop, tr = doc["pop"], doc["trait"]
        ids = expr[(expr.population == pop) & (expr.trait == tr)].set_index("term_index").term_id.to_dict()
        with np.load(ROOT / f"artifacts/inputs/{doc['key']}.npz") as f:
            v, g, d = describe(doc, ids, f["X"])
            vals += v
            groups += g
            divisions += d
        search = [read(doc["key"], i) for i in range(1, 11)]
        search += [read(k) for k in keys if k.startswith(f"{pop}__{tr}__") and "__full__" not in k]
        for j, t in enumerate(doc["terms"]):
            if t["arity"] < 2:
                continue
            for run in search:
                var = [x for x in run["terms"] if x["variables"] == t["variables"]]
                match = [
                    x for x in var if algebra(t["tree"]) == algebra(x["tree"]) and t["coef"] * x["coef"] > 0
                ]
                row = dict(
                    term_id=ids[j],
                    rep=run["rep"],
                    model=run["key"],
                    protocol=run["protocol"],
                    absent="|".join(sorted(set(t["variables"]) - set(run["names"]))),
                    same_set=bool(var),
                    same_tree_sign=any(x["tree"] == t["tree"] for x in match),
                    algebra_sign=bool(match),
                    same_coding=markers(doc, t) == markers(run, t),
                )
                forms.append(row)
                for x in var:
                    variants.append(
                        dict(
                            **row,
                            variant=x["formula"],
                            variant_coefficient=x["coef"],
                            high=high(x),
                            exact=x["tree"] == t["tree"],
                            algebra=algebra(t["tree"]) == algebra(x["tree"]),
                        )
                    )
    pd.DataFrame(vals).to_csv(OUT / "contribution_ranges.csv", index=False)
    pd.DataFrame(groups).to_csv(OUT / "sign_groups.csv", index=False)
    pd.DataFrame(divisions).to_csv(OUT / "division_usage.csv", index=False)
    pd.DataFrame(variants).to_csv(OUT / "alternative_forms.csv", index=False)
    f = pd.DataFrame(forms)
    f.to_csv(OUT / "variable_availability.csv", index=False)
    m = f.groupby(["term_id", "protocol"], as_index=False).agg(
        n=("model", "size"),
        same_set=("same_set", "sum"),
        same_tree_sign=("same_tree_sign", "sum"),
        algebra_sign=("algebra_sign", "sum"),
    )
    m = m.merge(expr[["term_id", "kind", "formula"]], on="term_id", validate="m:1")
    m.to_csv(OUT / "algebra_check.csv", index=False)
    z = m[(m.kind == "triple") & (m.protocol == "full")]
    print(
        "Largest ternary repeat count after handling equivalent product and protected-division order",
        z.algebra_sign.max(),
    )
    print(
        z.loc[z.same_set >= 6, ["term_id", "same_set", "same_tree_sign", "algebra_sign"]].to_string(
            index=False
        )
    )
    tri = expr[expr.kind == "triple"]
    print(
        "Ternary expressions and unique trait-specific sets",
        len(tri),
        len(tri.drop_duplicates(["population", "trait", "variables"])),
    )
    print("N with at least 3/5 in all applicable pools", int(sum(tri.min_fold_same_pool >= 3)))
    print(
        "N with at least 3/5 in all applicable models for variable set",
        int(sum(tri.min_fold_same_variables >= 3)),
    )
    print("N with 6/10 same tree and sign", int(sum(tri.repeatable)))
    print("N with strict triple", int(sum(tri.strict_triple)))
    data = pd.read_csv(OUT / "drop_one.csv")
    x = data[data.is_triple].copy()
    x["positive"] = x.delta_r2_within > 0
    print("All held-out ternary term instances", len(x), "positive", int(x.positive.sum()))
    print(
        x.groupby("protocol").agg(
            n=("formula", "size"),
            improved=("positive", "sum"),
            median=("delta_r2_within", "median"),
            mean=("delta_r2_within", "mean"),
        )
    )
    print("Repeated nonlinear terms", expr.loc[(expr.n_ops > 0) & expr.repeatable, "term_id"].tolist())

if __name__ == "__main__":
    assert (ROOT / "logs/sealed.sha256").exists()
    main()
