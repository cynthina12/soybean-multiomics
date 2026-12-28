from pathlib import Path
import gzip, json, sys
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import GENO, WORK

HERE = Path(__file__).resolve().parent
V = WORK / "v5"
EXP = WORK
G = GENO
N = WORK / "v4/artifacts/soynam"
O = WORK / "v5/allele_evidence/outputs"
O.mkdir(parents=True, exist_ok=True)
from v5.audit.replay import decode, replay

db = pd.read_csv(G / "snps.tsv", sep="\t").set_index("idx")
grin = np.load(G / "dosage.npy", mmap_mode="r").T
samples = np.asarray((G / "samples.txt").read_text().splitlines())
nam = np.load(N / "geno_29k_lifted.npy", mmap_mode="r")
nmap = pd.read_csv(N / "snps_29k_lifted.tsv.gz", sep="\t")
eqs = {(d["pop"], d["trait"]): d for d in json.loads((V / "results/equations.json").read_text())}
sweet = pd.read_csv(HERE / "sources/zhang_calls.csv").query("matched and group!='wild'").set_index("acc")
mat = pd.read_csv(HERE / "sources/langewisch_calls.csv").query("matched").copy()
assert (mat.groupby("acc")[["E2", "E3"]].nunique() == 1).all().all()
mat = mat.drop_duplicates("acc").set_index("acc")
assert sweet.index.is_unique and mat.index.is_unique
ST = (9644, 9645, 9646)
SW = (28733, 28734, 28735)
NAM = (18707, 18708, 18709)
E2 = (19843, 19846, 19848)
E3 = (39743, 39744, 39745)
summary = []
strata = []
singles = []
groups = []
compositions = []
checks = []
byterm = []

class Panel:
    def __init__(self, pop, trait):
        self.pop = pop
        self.trait = trait
        self.eq = d = eqs[pop, trait]
        with np.load(V / f"artifacts/inputs/{d['key']}.npz") as a:
            self.X, self.y, self.env, self.id = (a[k] for k in ["X", "y", "env", "id"])
        if pop == "grin":
            ph = pd.read_csv(EXP / f"artifacts/pheno_mean_{trait}.csv.gz")
            self.gidx = ph.gidx.to_numpy()
            self.acc = samples[self.gidx]
            np.testing.assert_array_equal(self.acc, ph.acc.to_numpy())
            np.testing.assert_allclose(self.y, ph.y)
            self.raw = grin
        else:
            self.raw = nam
            self.gidx = self.id
            self.acc = np.asarray((N / "ril_ids.txt").read_text().splitlines())[self.id]
        self.cols = sorted({m["column"] for dose in d["dosages"] for m in dose["markers"]})
        self.codes = {i: self.raw[self.gidx, i].astype(float) for i in self.cols}
        self.beta = np.array([t["coef"] for t in d["terms"]])
        self.used = {g for t in d["terms"] for g in t["genes"]}
        np.testing.assert_allclose(self.asX({}), self.X, rtol=0, atol=1.0e-12)
        self.base = replay(d, self.X)
        self.memo = {}

    def asX(self, updates):

        X = self.X.copy()
        for j, d in enumerate(self.eq["dosages"]):
            if updates and not any(m["column"] in updates for m in d["markers"]):
                continue
            X[:, j] = 0.0
            for m in d["markers"]:
                k = m["column"]
                a = updates.get(k, self.codes[k])
                x = np.where(a < 0, m["impute"], a)
                X[:, j] += m["weight"] * (2.0 - x if m["flip"] else x)
        return X

    def affected(self, cols):
        return [
            d["gene"]
            for d in self.eq["dosages"]
            if d["gene"] in self.used and any(m["column"] in cols for m in d["markers"])
        ]

    def component(self, cols, pattern):
        key = (tuple(cols), pattern)
        if key not in self.memo:
            X = self.asX(dict(zip(cols, map(int, pattern))))
            z = (X - self.eq["center"]) / self.eq["scale"]
            inp = dict(zip(self.eq["names"], z.T))
            res = np.zeros((len(X), len(self.beta)))
            genes = set(self.affected(cols))
            for j, t in enumerate(self.eq["terms"]):
                if genes.intersection(t["genes"]):
                    res[:, j] = self.beta[j] * decode(t["tree"], inp)
            self.memo[key] = res
        return self.memo[key]

    def sequences(self, cols):
        code = np.full(len(self.y), "", dtype="<U16")
        for k in cols:
            code = np.char.add(code, np.where(self.codes[k] < 0, "?", self.codes[k].astype(int).astype(str)))
        return pd.Series(code)

    def background(self, cols):
        return dict(
            population=self.pop,
            trait=self.trait,
            markers="|".join(db.loc[list(SW if cols == NAM else cols), "id"]),
            affected="|".join(self.affected(cols)),
        )

    def nuc(self, cols, pattern):
        return "".join(
            (db.loc[i, "ref"] if s == "0" else db.loc[i, "alt"] if s == "2" else "N")
            for i, s in zip(SW if cols == NAM else cols, pattern)
        )

    def quantity(self, vec, mask):

        return (
            pd.Series(vec[mask]).groupby(self.id[mask]).mean().to_numpy()
            if self.pop == "soynam"
            else vec[mask]
        )

    def pair(self, label, cols, lower, upper, masks=None):
        codes = self.sequences(cols)
        called = codes.str.fullmatch("[02]+").to_numpy()
        if masks is None:
            groupset = [(codes == i).to_numpy() for i in (lower, upper)]
            back = np.ones(len(codes), bool)
            scope = "all_backgrounds"
        else:
            groupset = [m & called for m in masks]
            back = groupset[0] | groupset[1]
            scope = "publication_matched"
        factors = []
        classes = []
        for name, mask in zip([lower, upper], groupset):
            count = codes[mask].value_counts()
            assert count.sum()
            mixture = 0.0
            for pattern, n in count.items():
                mixture = mixture + self.component(cols, pattern) * (n / count.sum())
                compositions.append(
                    dict(
                        comparison=label,
                        population=self.pop,
                        trait=self.trait,
                        group=name,
                        coding=pattern,
                        bases=self.nuc(cols, pattern),
                        n_rows=n,
                        n_samples=len(np.unique(self.id[mask & (codes == pattern).to_numpy()])),
                        weight=n / count.sum(),
                    )
                )
            factors.append(mixture)
            classes.append(
                (
                    len(np.unique(self.id[mask])),
                    np.mean(self.quantity(self.y, mask)),
                    np.mean(self.quantity(self.base, mask)),
                )
            )
        contributions = factors[1] - factors[0]
        delta = contributions.sum(1)
        vec = self.quantity(delta, back)
        head = dict(
            comparison=label,
            **self.background(cols),
            scope=scope,
            start=lower if masks is not None else self.nuc(cols, lower),
            end=upper if masks is not None else self.nuc(cols, upper),
        )
        summary.append(
            dict(
                **head,
                n_start=classes[0][0],
                n_end=classes[1][0],
                n_backgrounds=len(vec),
                observed_start=classes[0][1],
                observed_end=classes[1][1],
                observed_difference=classes[1][1] - classes[0][1],
                fitted_group_difference=classes[1][2] - classes[0][2],
                model_contrast=vec.mean(),
                median=np.median(vec),
                q05=np.quantile(vec, 0.05),
                q95=np.quantile(vec, 0.95),
                pos_frac=np.mean(vec > 1.0e-9),
                neg_frac=np.mean(vec < -1.0e-9),
            )
        )
        for j, t in enumerate(self.eq["terms"]):
            if np.any(contributions[:, j]):
                byterm.append(
                    dict(
                        **head,
                        formula=t["formula"],
                        order=j + 1,
                        contribution=np.mean(self.quantity(contributions[:, j], back)),
                    )
                )
        if masks is None:

            b = replay(self.eq, self.asX(dict(zip(cols, map(int, upper)))))
            a = replay(self.eq, self.asX(dict(zip(cols, map(int, lower)))))
            error = float(np.max(np.abs((b - a) - delta)))
            assert error < 1.0e-8
            checks.append(dict(comparison=label, population=self.pop, trait=self.trait, max_diff=error))
        return delta

    def labelled(self, label, cols, series, lower, upper):
        assignment = series.reindex(self.acc).astype(str).to_numpy()
        return self.pair(label, cols, lower, upper, [assignment == lower, assignment == upper])

    def single(self, cols):
        for k in cols:
            diff = (self.component((k,), "2") - self.component((k,), "0")).sum(1)
            v = self.quantity(diff, np.ones(len(diff), bool))
            singles.append(
                dict(
                    **self.background((k,)),
                    ref=db.loc[k, "ref"],
                    alt=db.loc[k, "alt"],
                    n_ref=int(sum(self.codes[k] == 0)),
                    n_alt=int(sum(self.codes[k] == 2)),
                    model_alt_hom_minus_ref_hom=v.mean(),
                    negative_fraction=np.mean(v < -1.0e-9),
                    positive_fraction=np.mean(v > 1.0e-9),
                )
            )

    def split(self, label, delta, gene):
        idx = self.eq["names"].index(gene)
        dosage = self.X[:, idx]
        for cmp, mask in [
            ("below", dosage < self.eq["center"][idx]),
            ("above_or_equal", dosage >= self.eq["center"][idx]),
        ]:
            vec = self.quantity(delta, mask)
            strata.append(
                dict(
                    comparison=label,
                    population=self.pop,
                    trait=self.trait,
                    modifier=gene,
                    position=cmp,
                    cutoff=self.eq["center"][idx],
                    n=len(vec),
                    contrast=vec.mean(),
                    median=np.median(vec),
                    positive=np.mean(vec > 1.0e-9),
                )
            )

def verify_nam():
    expected = list(db.loc[list(SW), "id"])
    assert list(nmap.iloc[list(NAM)].ssid) == expected
    ids = (N / "ril_ids.txt").read_text().splitlines()
    code = {"0/0": 0, "1/1": 2, "0/1": 1, "1/0": 1, "./.": -1}
    found = []
    with gzip.open(EXP / "external/soynam/imputed_5176RILs_29kSNPs_01.txt.gz", "rt") as f:
        header = f.readline().strip().split("\t")
        assert ids == header[9:]
        for i, l in enumerate(f):
            if i not in set(nmap.iloc[list(NAM)].idx):
                continue
            col = l.rstrip().split("\t")
            j = expected.index(col[4])
            assert col[5:7] == [db.loc[SW[j], "ref"], db.loc[SW[j], "alt"]]
            np.testing.assert_array_equal([code[t] for t in col[9:]], nam[:, NAM[j]])
            found.append(col[4])
            if len(found) == 3:
                break
    assert expected == found
    print("Confirmed SoyNAM and GRIN allele orientation", found)

def main():
    verify_nam()
    assert (samples == "PI518671").sum() == 1
    np.testing.assert_array_equal(grin[np.where(samples == "PI518671")[0][0], list(ST + SW)], np.zeros(6))
    for trait in ("OIL", "PROTEIN"):
        p = Panel("grin", trait)
        p.single(ST)
        d = p.pair("ST05_ref_to_alt", ST, "000", "222")
        if trait == "OIL":
            p.split("ST05_ref_to_alt", d, "Glyma.14G156400")
        else:
            p.split("ST05_ref_to_alt", d, "Glyma.16G118400")

        for k in (28732, *SW):
            p.codes.setdefault(k, p.raw[p.gidx, k].astype(float))
        for loci, nm in [(SW, "3"), ((28732, *SW), "4")]:
            p.labelled("SWEET_CCdel_minus_intact_" + nm, loci, sweet.group, "H2-4_CCintact", "H1_CCdel")
        p.pair("SWEET_AAC_to_ACT", SW, "022", "000")
        p.pair("SWEET_AAC_to_GAC", SW, "022", "222")
        p.pair("SWEET_GAAC_to_AACT", (28732, *SW), "2022", "0000")
        p.pair("SWEET_GAAC_to_AGAC", (28732, *SW), "2022", "0222")
        p = Panel("soynam", trait)

        d = p.pair("SWEET_AAC_to_ACT", NAM, "022", "000")
        if trait == "PROTEIN":
            p.split("SWEET_AAC_to_ACT", d, "Glyma.07G085200")
        p.pair("SWEET_AAC_to_GAC", NAM, "022", "222")
    p = Panel("grin", "MATDATE")
    p.labelled("E2_minus_e2", E2, mat.E2, "e2", "E2")
    p.labelled("E3_minus_e3tr", E3, mat.E3, "e3-tr", "E3")
    d = p.pair("E2_alt_to_ref", E2, "222", "000")
    for g in ["Glyma.10G225102", "Glyma.06G206800", "Glyma.10G223450", "Glyma.10G218000"]:
        p.split("E2_alt_to_ref", d, g)
    p.pair("E3_CAG_to_AAG", E3, "200", "000")
    p.pair("E3_CAG_to_CCA", E3, "200", "222")
    for cols, gene in ((E2, "E2"), (E3, "E3")):
        q = mat[gene].reindex(p.acc)
        q = q[q.notna()]
        for (e1, eother), k in mat.reindex(q.index).groupby(["E1", "E3" if gene == "E2" else "E2"]):
            z = pd.DataFrame({"acc": p.acc, "y": p.y}).set_index("acc").loc[k.index]
            a = z.groupby(k[gene]).y.agg(["size", "mean"])
            if len(a) == 2:
                groups.append(
                    dict(
                        locus=gene,
                        E1=e1,
                        other=eother,
                        n_functional=a["size"][gene],
                        n_variant=a["size"].iloc[1],
                        observed_functional_minus_variant=a["mean"][gene] - a["mean"].iloc[1],
                    )
                )
    for dest, rows in [
        ("contrasts", summary),
        ("marker_switches", singles),
        ("genotype_counts", compositions),
        ("formula_components", byterm),
        ("context", strata),
        ("maturity_observed_strata", groups),
        ("replay_checks", checks),
    ]:
        pd.DataFrame(rows).to_csv(O / f"{dest}.csv", index=False)
    lookup = db.loc[sorted(set(ST + SW + E2 + E3 + (28732,)))].copy()
    lookup.to_csv(O / "markers.csv")
    print(
        pd.DataFrame(summary)[
            [
                "comparison",
                "population",
                "trait",
                "n_start",
                "n_end",
                "observed_difference",
                "model_contrast",
                "pos_frac",
                "neg_frac",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(pd.DataFrame(strata).round(5).to_string(index=False))
    print(pd.DataFrame(singles).round(5).to_string(index=False))

if __name__ == "__main__":
    main()
