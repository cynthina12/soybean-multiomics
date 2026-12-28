from directions import HERE, V, O, ST, Panel, mat, sweet, eqs
import pandas as pd
import numpy as np
import itertools, json

S = HERE / "sources"
powr = pd.read_csv(S / "powr1_calls.csv").set_index("acc")
dt = pd.read_csv(S / "dt1_calls.csv").set_index("acc")
genes = {
    "E1": "Glyma.06G207800",
    "E2": "Glyma.10G221500",
    "E3": "Glyma.19G224200",
    "Dt1": "Glyma.19G194300",
    "GmST05": "Glyma.05G244100",
    "GmSWEET39": "Glyma.15G049200",
    "POWR1": "Glyma.20G085100",
}

def data(tr):
    p = Panel("grin", tr)
    out = pd.DataFrame(dict(acc=p.acc, observed=p.y, fold=-1, explicit=np.nan))
    included = {g: 0 for g in genes}
    for i in range(5):
        key = f"grin__{tr}__G__{i}"
        d = json.loads((V / f"artifacts/models/{key}__0.json").read_text())
        for label, g in genes.items():
            included[label] += int(any(g in t["genes"] for t in d["terms"]))
        with (
            np.load(V / f"artifacts/predictions/{key}.npz") as f,
            np.load(V / f"artifacts/inputs/{key}.npz") as train,
        ):
            ix = f["idx"]
            assert (out.loc[ix, "fold"] == -1).all()
            assert not np.intersect1d(ix, train["idx"]).size
            assert np.array_equal(np.sort(np.r_[ix, train["idx"]]), np.arange(len(out)))
            out.loc[ix, "fold"] = i
            out.loc[ix, "explicit"] = f["explicit"]
    assert out.explicit.notna().all() and out.acc.is_unique
    if tr in ("OIL", "PROTEIN"):
        out["GmST05"] = p.sequences(ST).map({"000": "CGT", "222": "TAG"})

    def hits(k):
        return dict(
            full_formula=any(genes[k] in t["genes"] for t in eqs["grin", tr]["terms"]),
            fold_formulas=included[k],
        )

    return out.set_index("acc"), hits

def contrast(df, z, trait, g, a, b, kind, **meta):
    lhs = df.loc[z == a]
    rhs = df.loc[z == b]
    assert len(lhs) > 0 and len(rhs) > 0
    return dict(
        trait=trait,
        gene=g,
        comparison=kind,
        start=a,
        end=b,
        n_start=len(lhs),
        n_end=len(rhs),
        obs_start=lhs.observed.mean(),
        obs_end=rhs.observed.mean(),
        obs_diff=rhs.observed.mean() - lhs.observed.mean(),
        oof_start=lhs.explicit.mean(),
        oof_end=rhs.explicit.mean(),
        oof_diff=rhs.explicit.mean() - lhs.explicit.mean(),
        **meta,
    )

def main():
    results = []
    grid = []
    conditional = []
    named = []
    for tr in ["FLOWERDATE", "MATDATE", "HEIGHT", "OIL", "PROTEIN", "SEEDWEIGHT", "YIELD"]:
        x, hits = data(tr)
        if tr in ["FLOWERDATE", "MATDATE"]:
            e = x.join(mat[["E1", "E2", "E3"]], how="inner")
            named.append(e.assign(trait=tr))
            alleles = dict(E1=["e1-as", "E1"], E2=["e2", "E2"], E3=["e3-tr", "E3"])
            for label, (a, b) in alleles.items():
                results.append(contrast(e, e[label], tr, label, a, b, "published", **hits(label)))
            g = e[e.E1.isin(alleles["E1"])].copy()
            assert len(g.groupby(list(alleles))) == 8
            comb = g.E1 + " " + g.E2 + " " + g.E3
            for k, q in g.groupby(list(alleles)):
                grid.append(
                    dict(
                        trait=tr,
                        E1=k[0],
                        E2=k[1],
                        E3=k[2],
                        n=len(q),
                        observed=q.observed.mean(),
                        oof=q.explicit.mean(),
                    )
                )
            results.append(contrast(g, comb, tr, "E1/E2/E3", "e1-as e2 e3-tr", "E1 E2 E3", "combination"))
            for gene, (a, b) in alleles.items():
                others = [h for h in alleles if h != gene]
                for u, v in itertools.product(*(alleles[h] for h in others)):
                    strata = g[(g[others[0]] == u) & (g[others[1]] == v)]
                    conditional.append(
                        contrast(strata, strata[gene], tr, gene, a, b, "fixed two", background=u + " " + v)
                    )
        if tr == "HEIGHT":
            q = x.join(dt[["Dt1"]], how="inner").query("Dt1!='heterozygous_or_missing'")
            named.append(q.assign(trait=tr))
            for z in ("R166W", "P113L", "R130K", "R62S"):
                results.append(contrast(q, q.Dt1, tr, "Dt1", "ref4", z, "sequence", **hits("Dt1")))
        if tr in ("OIL", "PROTEIN", "SEEDWEIGHT"):
            q = x.join(sweet[["group", "haplotype"]], how="inner")
            results.append(
                contrast(
                    q, q.group, tr, "GmSWEET39", "H2-4_CCintact", "H1_CCdel", "published", **hits("GmSWEET39")
                )
            )
            if tr in ("OIL", "PROTEIN"):
                results.append(
                    contrast(x, x.GmST05, tr, "GmST05", "CGT", "TAG", "marker block", **hits("GmST05"))
                )
        if tr in ("OIL", "PROTEIN", "SEEDWEIGHT", "YIELD"):
            q = x.join(powr[["POWR1"]], how="inner")
            results.append(contrast(q, q.POWR1, tr, "POWR1", "-TE", "+TE", "published", **hits("POWR1")))
            named.append(x.join(powr[["POWR1"]]).join(sweet[["group", "haplotype"]]).assign(trait=tr))
    a = pd.DataFrame(results)
    c = pd.DataFrame(conditional)
    c["same_direction"] = c.oof_diff * c.obs_diff > 0
    a.to_csv(O / "star_genes.csv", index=False)
    c.to_csv(O / "E_matched_groups.csv", index=False)
    pd.DataFrame(grid).to_csv(O / "E_combinations.csv", index=False)
    pd.concat(named).reset_index().to_csv(
        O / "star_accessions.csv.gz", index=False, compression=dict(method="gzip", mtime=0)
    )
    print(
        a[
            [
                "trait",
                "gene",
                "start",
                "end",
                "n_start",
                "n_end",
                "obs_diff",
                "oof_diff",
                "full_formula",
                "fold_formulas",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(c.groupby("trait").same_direction.agg(["sum", "size"]))

if __name__ == "__main__":
    main()
