import numpy as np
import pandas as pd
from directions import Panel, ST, NAM, E2, O

def check(p, cols, left, right, gene):
    m = p.eq["names"].index(gene)
    code = p.sequences(cols)
    mod = np.where(p.X[:, m] < p.eq["center"][m], "below", "above_or_equal")
    delta = (p.component(cols, right) - p.component(cols, left)).sum(1)
    df = pd.DataFrame(dict(pattern=code, branch=mod, genotype=p.id, env=p.env, phenotype=p.y, delta=delta))
    with np.load(f"{O.parents[1]}/artifacts/inputs/{p.eq['key']}.npz") as inp:
        df["family"] = inp["fam"]
    rows = []
    for branch, g in df.groupby("branch"):
        m = g.groupby(["genotype", "pattern"])[["phenotype", "delta"]].mean().reset_index()
        l = m[m.pattern == left]
        r = m[m.pattern == right]
        summary = dict(
            population=p.pop,
            trait=p.trait,
            modifier=gene,
            modifier_relative_to_mean=branch,
            start=p.nuc(cols, left),
            end=p.nuc(cols, right),
            n_start=len(l),
            n_end=len(r),
            predicted_swap=m.delta.mean(),
            raw_group_difference=r.phenotype.mean() - l.phenotype.mean(),
        )
        if p.pop == "soynam":

            cell = (
                g[g.pattern.isin([left, right])]
                .groupby(["family", "env", "pattern"])
                .phenotype.agg(["mean", "size"])
                .unstack()
            )
            cell = cell.dropna()
            counts = cell["size"]
            w = (counts[left] * counts[right]) / (counts[left] + counts[right])
            summary["informative_families"] = cell.index.get_level_values(0).nunique()
            summary["informative_cells"] = len(cell)
            summary["matched_observed_diff"] = (
                np.average(cell["mean"][right] - cell["mean"][left], weights=w) if len(cell) else np.nan
            )
        rows.append(summary)
    return rows

if __name__ == "__main__":
    rows = []
    rows += check(Panel("grin", "OIL"), ST, "000", "222", "Glyma.14G156400")
    rows += check(Panel("grin", "PROTEIN"), ST, "000", "222", "Glyma.16G118400")
    rows += check(Panel("soynam", "PROTEIN"), NAM, "022", "000", "Glyma.07G085200")
    rows += check(Panel("grin", "MATDATE"), E2, "222", "000", "Glyma.10G225102")
    result = pd.DataFrame(rows)
    result.to_csv(O / "conditional_support.csv", index=False)
    print(result.round(4).to_string(index=False))
