from pathlib import Path
import pandas as pd
import re
import zipfile
from xml.etree import ElementTree as ET
import pymupdf

CODE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(CODE))
from paths import GENO, WORK
R = Path(__file__).resolve().parent
S = R / "sources"
G = GENO
samples = set((G / "samples.txt").read_text().splitlines())

def sweet():

    rows = []
    with pymupdf.open(S / "zhang_s005.pdf") as doc:
        for p in doc:
            words = p.get_text("words")
            for x, y, _, _, h, *_ in words:
                if x > 475 and re.fullmatch(r"H[0-9]+", h):
                    ids = [k[4] for k in words if k[0] < 95 and abs(k[1] - y) < 2]
                    assert len(ids) == 1
                    a = ids[0]
                    group = (
                        "H1_CCdel" if h == "H1" else ("H2-4_CCintact" if h in ("H2", "H3", "H4") else "wild")
                    )
                    rows.append(
                        dict(
                            acc=a,
                            source="S3",
                            page=p.number + 1,
                            haplotype=h,
                            group=group,
                            matched=a in samples,
                        )
                    )
    tab = pd.DataFrame(rows)
    assert (
        len(tab) == tab.acc.nunique() == 474
        and sum(tab.haplotype == "H1") == 335
        and sum(tab.haplotype == "H3") == 73
    )
    tab.to_csv(S / "zhang_calls.csv", index=False)
    print("SWEET39", tab.groupby("group").matched.agg(["size", "sum"]))

def maturity():
    doc = ET.fromstring(zipfile.ZipFile(S / "12870_2017_1040_MOESM1_ESM.docx").read("word/document.xml"))
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    data = []
    for i, tb in enumerate(doc.iter(w + "tbl"), 1):
        if i not in (1, 3, 4):
            continue
        for j, r in enumerate(tb.iter(w + "tr")):
            if j == 0:
                continue
            z = ["".join(t.text or "" for t in c.iter(w + "t")).strip() for c in r.iter(w + "tc")]
            assert z[-2] in ("E2", "e2") and z[-1] in ("E3", "E3-Ha", "E3-Mi", "e3-tr")
            acc = re.sub(r"[\s*†,]", "", z[0]).upper()
            data.append(
                dict(
                    acc=acc,
                    original=z[0],
                    source=f"S{i}",
                    method="resequencing" if "*" in z[0] else "genotyping",
                    E1=z[-3].strip(),
                    E2=z[-2],
                    E3_subtype=z[-1],
                    E3="E3" if z[-1].startswith("E3") else "e3-tr",
                    matched=acc in samples,
                )
            )
    body = ET.parse(S / "lang.xml").find(".//table-wrap")
    for r in list(body.iter("tr"))[1:]:
        a, _, _, e1, e2, e3, _ = ["".join(x.itertext()).strip() for x in r]
        acc = a.replace(" ", "")
        data.append(
            dict(
                acc=acc,
                original=a,
                source="Table1",
                method="genotyping",
                E1=e1,
                E2=e2,
                E3_subtype=e3,
                E3="E3" if e3.startswith("E3") else "e3-tr",
                matched=acc in samples,
            )
        )
    tab = pd.DataFrame(data)
    assert len(tab) == 841
    tab.to_csv(S / "langewisch_calls.csv", index=False)
    print("E genes", tab.groupby("source").matched.agg(["size", "sum"]))
    print("Unmatched IDs", tab.loc[~tab.matched, "original"].to_list()[:12])
    print("Duplicates", tab[tab.acc.duplicated(False)].head(15).to_string(index=False))

if __name__ == "__main__":
    sweet()
    maturity()
