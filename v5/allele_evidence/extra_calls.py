from pathlib import Path
import gzip, re
import sys
import pandas as pd
import openpyxl

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))
from paths import GENO, WORK

ROOT = Path(__file__).resolve().parent
S = ROOT / "sources"
EXP = WORK
samples = set((GENO / "samples.txt").read_text().splitlines())

def accession(s):
    name = re.sub(r"[ _]", "", str(s).split(";")[0].strip().upper())
    m = re.fullmatch(r"(PI|FC)0*(\d+[A-Z]?(?:-\d+)?)", name)
    return "".join(m.groups()) if m else None

def powr1():
    f = next(S.glob("41467*MOESM4*"))
    q = list(openpyxl.load_workbook(f, read_only=True, data_only=True).active.values)
    calls = []
    for r in q[1:]:
        if r[2] != "Glycine max" or r[8] not in ("yes", "no"):
            continue
        a = accession(r[0])
        if a:
            calls.append(dict(acc=a, POWR1="+TE" if r[8] == "yes" else "-TE", matched=a in samples))
    d = pd.DataFrame(calls)
    assert d.acc.is_unique
    print("POWR1", d.groupby("POWR1").matched.agg(["size", "sum"]))
    d.to_csv(S / "powr1_calls.csv", index=False)

def dt1():

    loc = {
        45183701: ("T", "A", "R166W"),
        45183808: ("C", "T", "R130K"),
        45183859: ("G", "A", "P113L"),
        45184804: ("C", "A", "R62S"),
    }
    path = EXP / "external/gmhapmap"
    a = pd.read_csv(path / "AccessionTable.txt.gz", sep="\t", encoding="latin1")
    a = a.iloc[:, :4].copy()
    a.columns = ["gid", "name", "country", "depth"]
    a["depth"] = pd.to_numeric(a.depth.astype(str).str.extract(r"([0-9.]+)", expand=False), errors="coerce")
    a["acc"] = a.name.map(accession)
    a = (
        a[a.acc.isin(samples)]
        .sort_values(["acc", "depth", "gid"], ascending=[True, False, True])
        .drop_duplicates("acc")
    )
    genos = {}
    with gzip.open(path / "NonSynSNPs.vcf.gz", "rt") as f:
        for l in f:
            if l.startswith("#CHROM"):
                header = l.rstrip().split("\t")
                idx = [header.index(x) for x in a.gid]
            if not l.startswith("glyma.Wm82.gnm2.Gm19\t"):
                continue
            c = int(l.split("\t", 2)[1])
            if c not in loc:
                continue
            z = l.rstrip().split("\t")
            assert tuple(z[3:5]) == loc[c][:2] and z[8] == "GT"
            genos[loc[c][2]] = [z[j].replace("|", "/") for j in idx]
            if len(genos) == 4:
                break
    assert len(genos) == 4
    for key in genos:
        a[key] = genos[key]

    def classify(r):
        if not all(r[k] in ("0/0", "1/1") for k in genos):
            return "heterozygous_or_missing"
        v = [k for k in genos if r[k] == "1/1"]
        return "+".join(v) if v else "ref4"

    a["Dt1"] = a.apply(classify, axis=1)
    print("Dt1", len(a), a.Dt1.value_counts())
    a[["acc", "gid", "depth", *genos, "Dt1"]].to_csv(S / "dt1_calls.csv", index=False)

if __name__ == "__main__":
    powr1()
    dt1()
