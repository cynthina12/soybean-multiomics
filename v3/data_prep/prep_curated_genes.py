from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v3.common.config import ART, RES, dump_json  # noqa: E402
from v3.common.graph import gene_table  # noqa: E402

REFERENCE_GENES = [
    ("Glyma.04G050200", "J (GmELF3)", ["FLOWERDATE", "MATDATE"], "Lu_2017_NatGenet"),
    ("Glyma.04G143300", "E1Lb", ["FLOWERDATE", "MATDATE"], "Xu_2015_PlantPhysiol"),
    ("Glyma.04G156400", "E1La", ["FLOWERDATE", "MATDATE"], "Xu_2015_PlantPhysiol"),
    ("Glyma.05G244100", "GmST05 (GmMFT)", ["SEEDWEIGHT", "OIL", "PROTEIN"], "Duan_2022_PlantBiotechnolJ"),
    ("Glyma.06G207800", "E1", ["FLOWERDATE", "MATDATE", "HEIGHT", "YIELD"], "Xia_2012_PNAS"),
    ("Glyma.07G048500", "GmLHY1b", ["FLOWERDATE", "MATDATE"], "Dong_2021_NatCommun"),
    ("Glyma.08G183500", "GmSWEET10b", ["OIL", "PROTEIN", "SEEDWEIGHT"], "Wang_2020_NatSciRev"),
    ("Glyma.08G227700", "GmWRI1b", ["OIL", "YIELD"], "Guo_2020_PlantBiotechnolJ"),
    (
        "Glyma.10G221500",
        "E2 (GmGIa)",
        ["FLOWERDATE", "MATDATE", "HEIGHT", "YIELD"],
        "Watanabe_2011_Genetics|Yamada_2012_BreedSci",
    ),
    ("Glyma.10G278000", "GmFAD2-1A", ["OLEIC"], "Pham_2010_BMCPlantBiol"),
    ("Glyma.12G073900", "Tof12 (GmPRR3b)", ["FLOWERDATE", "MATDATE", "HEIGHT"], "Lu_2020_NatGenet"),
    ("Glyma.13G106100", "GmDGAT1A", ["OIL", "OLEIC"], "Torabi_2021"),
    ("Glyma.15G049200", "GmSWEET39 (GmSWEET10a)", ["OIL", "PROTEIN", "SEEDWEIGHT"], "Wang_2020_NatSciRev"),
    ("Glyma.15G221600", "GmWRI1a", ["OIL", "SEEDWEIGHT"], "Chen_2018_MolGenetGenomics"),
    ("Glyma.16G017400", "Tof16 (GmLHY1a)", ["FLOWERDATE", "MATDATE"], "Dong_2021_NatCommun"),
    ("Glyma.16G044100", "GmFT5a", ["FLOWERDATE", "MATDATE", "YIELD"], "Kong_2010_PlantPhysiol"),
    ("Glyma.16G091300", "GmAP1a", ["FLOWERDATE", "HEIGHT"], "Chen_2020_JIntegrPlantBiol"),
    ("Glyma.16G150700", "GmFT2a", ["FLOWERDATE", "MATDATE", "YIELD"], "Kong_2010_PlantPhysiol"),
    ("Glyma.16G151000", "GmFT2b", ["FLOWERDATE", "MATDATE"], "Chen_2020_PlantCellEnviron"),
    ("Glyma.17G053300", "GmDGAT1B", ["OIL"], "Torabi_2021"),
    ("Glyma.17G112800", "GmKIX8-1", ["SEEDWEIGHT"], "Nguyen_2021_NewPhytol"),
    ("Glyma.17G221100", "PP2C-1", ["SEEDWEIGHT"], "Lu_2017_MolPlant"),
    ("Glyma.17G248900", "GmBZR1", ["SEEDWEIGHT", "YIELD"], "Lu_2017_MolPlant"),
    ("Glyma.18G273600", "Dt2", ["HEIGHT", "YIELD"], "Ping_2014_PlantCell"),
    ("Glyma.19G108200", "GmFT5b", ["FLOWERDATE", "MATDATE"], "Su_2024_PlantCellEnviron"),
    ("Glyma.19G147400", "GmFAD2-2B", ["OLEIC"], "Lakhssassi_2021_Cells"),
    ("Glyma.19G194300", "Dt1 (GmTFL1b)", ["HEIGHT", "YIELD", "MATDATE"], "Tian_2010_PNAS"),
    ("Glyma.19G224200", "E3 (GmPhyA3)", ["FLOWERDATE", "MATDATE", "HEIGHT"], "Watanabe_2009_Genetics"),
    ("Glyma.20G085100", "POWR1", ["OIL", "PROTEIN", "SEEDWEIGHT"], "Goettel_2022_NatCommun"),
    ("Glyma.20G090000", "E4 (GmPhyA2)", ["FLOWERDATE", "MATDATE"], "Liu_2008_Genetics"),
    ("Glyma.20G111000", "GmFAD2-1B", ["OLEIC"], "Pham_2010_BMCPlantBiol"),
    ("Glyma.20G116200", "Ln (GmJAG1)", ["YIELD", "SEEDWEIGHT"], "Jeong_2012_PlantCell"),
    ("Glyma.20G196600", "GmOLEO1", ["OIL"], "Zhang_2019_PLoSGenet"),
]

def main():
    gt = gene_table().set_index("id")
    rows = {}
    for gid, sym, traits, src in REFERENCE_GENES:
        if gid not in gt.index or gid in rows:
            raise ValueError(f"Missing or duplicate Wm82.a4 gene {gid} ({sym})")
        rec = gt.loc[gid]
        rows[gid] = dict(
            gene=gid,
            gene_idx=int(rec["idx"]),
            symbol=sym,
            chrom=rec["chrom"],
            start=int(rec["start"]),
            end=int(rec["end"]),
            traits=";".join(sorted(set(traits))),
            source=src,
            at_hit=str(rec["at_hit"] or ""),
            description=str(rec["description"] or "")[:120],
        )
    df = pd.DataFrame(rows.values()).sort_values(["chrom", "start"]).reset_index(drop=True)
    df.to_csv(ART / "curated_known_genes.csv", index=False)
    print(f"Mapped reference genes on Wm82.a4: {len(df)}")
    print(df[["gene", "symbol", "chrom", "traits", "at_hit", "description"]].to_string(index=False))
    dump_json(
        RES / "curated_known_genes_summary.json",
        dict(
            total_genes=len(df),
            total_gene_trait_pairs=int(sum(len(t.split(";")) for t in df["traits"])),
        ),
    )

if __name__ == "__main__":
    main()
