from pathlib import Path
import re
import openpyxl
import pandas as pd

here = Path(__file__).resolve().parent
wb = openpyxl.load_workbook(here / "sources/122_2019_3304_MOESM1_ESM.xlsx", data_only=True, read_only=True)
rows = list(wb["S4"].values)
assert rows[3][16:18] == ("Protein", "Oil")
data = []
for row in rows[4:]:
    if row[0] == "Average":
        continue
    key = re.sub(r"^(PI|FC)0+", r"\1", row[0].strip().upper())
    r = dict(raw=row[0], acc=key)
    for i, k in enumerate(["OHW14", "OHW15", "OHC15", "IL15", "NC15", "ALL"]):
        for j, tr in enumerate(["PROTEIN", "OIL"]):
            r[f"{tr}_{k}"] = pd.to_numeric(row[1 + 3 * i + j], errors="coerce") / 10.0
    data.append(r)
a = pd.DataFrame(data)
assert len(a) == a.acc.nunique() == 621
a.to_csv(here / "sources/lee_scaled_blups_pct.csv", index=False)
