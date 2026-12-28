import gzip
import numpy as np
import pandas as pd
from directions import HERE, O, G, ST, SW, E2, E3, db, grin, samples, Panel, mat
from paths import SOYHUB
from v5.m3_symbolic.fit import predict

def audit_sources():
    wanted = list(ST + E2 + E3 + (28732,) + SW)
    targets = {db.loc[i, "id"].encode(): i for i in wanted}
    rows = {}
    with gzip.open(next((SOYHUB / "data/diversity").glob("*.vcf.gz")), "rb") as f:
        for line in f:
            if line.startswith(b"##"):
                continue
            if line.startswith(b"#CHROM"):
                assert line.decode().rstrip().split("\t")[9:] == samples.tolist()
                continue
            if line.split(b"\t", 3)[2] not in targets:
                continue
            chrom, pos, id_, ref, alt, _, _, _, fmt, *z = line.decode().rstrip().split("\t")
            i = targets[id_.encode()]
            assert (chrom.split(".")[-1], int(pos), ref, alt, fmt) == (
                db.loc[i, "chrom"],
                db.loc[i, "pos"],
                db.loc[i, "ref"],
                db.loc[i, "alt"],
                "GT",
            )
            mapping = {"0/0": 0, "1/1": 2, "1/0": 1, "0/1": 1, "./.": -1}
            np.testing.assert_array_equal([mapping[a] for a in z], grin[:, i])
            rows[i] = len(z)
            if len(rows) == len(wanted):
                break
    assert len(rows) == len(wanted)
    print("Variant identity and ALT coding verified in raw VCF", len(rows), len(samples))
    ann = next((SOYHUB / "data/annotation_a4").glob("*.gene_models_main.gff3.gz"))
    with gzip.open(ann, "rt") as f:
        cds = next(l.split("\t") for l in f if ".Glyma.05G244100.1.CDS.1;" in l)
    assert cds[2] == "CDS" and cds[6] == "-" and int(cds[4]) == 41894659
    end = int(cds[4])
    seq = next((SOYHUB / "data/genome").glob("*.genome_main.fna.gz"))
    with gzip.open(seq, "rt") as f:
        for l in f:
            if l.startswith(">") and l.split()[0].endswith(".Gm05"):
                break
        chunk = []
        for l in f:
            if l.startswith(">"):
                break
            chunk.append(l.strip())
    genome = "".join(chunk).upper()
    trans = str.maketrans("ATCG", "TAGC")
    assert genome[end - 3 : end].translate(trans)[::-1] == "ATG"
    for i in ST:
        assert genome[int(db.loc[i, "pos"]) - 1] == db.loc[i, "ref"]
    print("GmST05 CDS start and strand", end, "-", "Wm82 CDS starts with ATG")
    print(
        "ss715591641 GmST05 coordinate and alleles",
        end - db.loc[9646, "pos"],
        db.loc[9646, "ref"].translate(trans),
        db.loc[9646, "alt"].translate(trans),
    )
    assert end - db.loc[9646, "pos"] == -312

    published = {
        9644: ("G", "A", "-", "near zero"),
        9645: ("C", "T", "-", "near zero"),
        9646: ("A", "C", "-", "near zero"),
        28732: ("A", "G", "-", "+"),
    }
    strand = []
    for i, (a, b, oil, prot) in published.items():
        ref, alt = db.loc[i, ["ref", "alt"]]
        assert (a, b) == ((ref.translate(trans), alt.translate(trans)) if i in ST else (ref, alt))
        strand.append(
            dict(
                marker=db.loc[i, "id"],
                chrom=db.loc[i, "chrom"],
                pos4=db.loc[i, "pos"],
                REF=ref,
                ALT=alt,
                Lee_W82=a,
                Lee_alt=b,
                complementary=i in ST,
                Lee_oil=oil,
                Lee_protein=prot,
                GmST05_relative_coordinate=end - int(db.loc[i, "pos"]) if i == 9646 else None,
            )
        )
    pd.DataFrame(strand).to_csv(O / "reference_strands.csv", index=False)

def raw_lee():
    q = pd.read_csv(HERE / "sources/lee_scaled_blups_pct.csv")
    a = q.merge(pd.DataFrame({"acc": samples, "gidx": np.arange(len(samples))}), on="acc", validate="1:1")
    assert len(a) == 621
    for trait in ["OIL", "PROTEIN"]:
        assert a[f"{trait}_OHW14"].equals(a[f"{trait}_NC15"])
    print("Table S4 OHW14 and NC15 are duplicates for both traits")
    rows = []
    for tr in ("OIL", "PROTEIN"):
        p = Panel("grin", tr)
        print("Lee overlap with v5", tr, sum(a.acc.isin(p.acc)))
        for c in [(i,) for i in ST] + [ST, (28732,)]:
            base = "0" * len(c)
            end = "2" * len(c)
            ref = np.all(grin[np.ix_(a.gidx, c)] == 0, axis=1)
            alt = np.all(grin[np.ix_(a.gidx, c)] == 2, axis=1)
            diff = (p.component(c, end) - p.component(c, base)).sum(1)
            ctrl = predict(p.eq, p.asX(dict.fromkeys(c, 2)))[0] - predict(p.eq, p.asX(dict.fromkeys(c, 0)))[0]
            np.testing.assert_allclose(diff, ctrl, atol=1e-9)
            on_lee = np.isin(p.acc, a.acc)
            for env in ["ALL", "OHW14", "OHW15", "OHC15", "IL15", "NC15"]:
                y = a[f"{tr}_{env}"]
                rows.append(
                    dict(
                        trait=tr,
                        markers="|".join(db.loc[list(c), "id"]),
                        start=p.nuc(c, base),
                        end=p.nuc(c, end),
                        env=env,
                        n_ref=y[ref].count(),
                        n_alt=y[alt].count(),
                        ref_pct=y[ref].mean(),
                        alt_pct=y[alt].mean(),
                        Lee_group_pp=y[alt].mean() - y[ref].mean(),
                        v5_all_pp=diff.mean(),
                        v5_overlap_pp=diff[on_lee].mean(),
                        n_overlap=on_lee.sum(),
                        negative_fraction=np.mean(diff < 0),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(O / "lee621.csv", index=False)
    print(out[out.env == "ALL"].round(5).to_string(index=False))
    print(out[(out.start == "CGT") & (out.trait == "OIL")][["env", "n_ref", "n_alt", "Lee_group_pp"]])

def independent_replay():
    contrasts = pd.read_csv(O / "contrasts.csv")
    counts = pd.read_csv(O / "genotype_counts.csv")
    errors = []
    for row in contrasts.query("scope=='publication_matched'").itertuples():
        p = Panel(row.population, row.trait)
        k = counts[(counts.comparison == row.comparison) & (counts.trait == row.trait)]
        lookup = dict(zip(db.id, db.index))
        cols = [lookup[m] for m in row.markers.split("|")]
        from directions import sweet

        ids = mat.index if row.trait == "MATDATE" else sweet.index
        sel = np.isin(p.acc, ids)
        assert sel.sum() == row.n_backgrounds
        means = {}
        for lab in (row.start, row.end):
            values = 0.0
            for m in k[k.group == lab].itertuples():
                updates = dict(zip(cols, map(int, str(m.coding).zfill(len(cols)))))
                values += m.weight * predict(p.eq, p.asX(updates))[0][sel]
            means[lab] = values
        err = abs((means[row.end] - means[row.start]).mean() - row.model_contrast)
        assert err < 1.0e-9
        errors.append(err)
    print("Named-allele mixture replay max discrepancy", max(errors))

if __name__ == "__main__":
    audit_sources()
    raw_lee()
    independent_replay()
