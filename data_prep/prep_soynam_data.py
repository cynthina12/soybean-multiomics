from __future__ import annotations

import gzip
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import ART, RES, SEED, SOYNAM, dump_json, log

OUT = ART / "soynam"
OUT.mkdir(parents=True, exist_ok=True)

FIELDS = {
    "2011_IL": (40.061834, -88.235527, "Urbana_IL"),
    "2012_IL": (40.054879, -88.221499, "Urbana_IL"),
    "2013_IL": (40.056209, -88.233188, "Urbana_IL"),
    **{f"{y}_NE": (40.575256, -98.137824, "Harvard_NE") for y in (2011, 2012, 2013)},
    **{f"{y}_IA": (42.015252, -93.734651, "Boone_IA") for y in (2012, 2013)},
    **{f"{y}_IN": (40.471148, -86.992231, "WestLafayette_IN") for y in (2012, 2013)},
    "2012_KS": (39.132953, -96.618067, "Manhattan_KS"),
    "2013_KS": (39.139503, -96.629647, "Manhattan_KS"),
    "2012_OHmc": (39.857559, -83.664630, "SouthCharleston_OH"),
    "2013_OHmc": (39.861926, -83.680614, "SouthCharleston_OH"),
    **{f"{y}_OHmian": (40.766598, -81.898679, "Wooster_OH") for y in (2012, 2013)},
    "2012_MI": (41.922000, -83.806000, "Wang_MI"),
    **{f"{y}_MO": (36.395972, -89.614473, "Portageville_MO") for y in (2012, 2013)},
}
TIME_ZONES = {
    "MI": "America/Detroit", "IN": "America/Indiana/Indianapolis",
    "OHmc": "America/New_York", "OHmian": "America/New_York",
}
DAILY = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
         "precipitation_sum", "shortwave_radiation_sum"]

def daily_weather(env: str):
    lat, lon, _ = FIELDS[env]
    year, site = env.split("_")
    tz = TIME_ZONES.get(site, "America/Chicago")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lat:.6f}&longitude={lon:.6f}"
        f"&start_date={year}-05-01&end_date={year}-09-30&daily={','.join(DAILY)}"
        f"&timezone={urllib.parse.quote(tz, safe='')}&models=era5"
    )
    path = OUT / "daily_era5" / f"{env}.json"
    packaged = Path(__file__).resolve().parents[1] / "environment_daily.csv"
    path.parent.mkdir(exist_ok=True)
    cached = json.loads(path.read_text()) if path.exists() else {}
    if packaged.exists():

        rows = pd.read_csv(packaged)
        rows = rows.loc[rows.env == env].sort_values("date")
        daily = {k: rows[col].tolist() for k, col in zip(DAILY, ["tmean", "tmax", "tmin", "prcp", "srad"])}
        daily["time"] = rows.date.tolist()
        meta = cached.get("response", {}) if cached.get("url") == url else {}
        response = dict(timezone=tz, daily=daily, latitude=meta.get("latitude"), longitude=meta.get("longitude"))
    elif cached.get("url") == url:
        response = cached["response"]
    else:
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    response = json.load(resp)
                break
            except (OSError, ValueError) as err:
                if attempt == 3:
                    raise
                log(f"{env} retrying {err}")
                time.sleep(2 ** attempt)
    if response.get("timezone") != tz:
        raise ValueError(f"Timezone mismatch for {env}")
    daily = response["daily"]
    expected = pd.date_range(f"{year}-05-01", f"{year}-09-30").strftime("%Y-%m-%d").tolist()
    if daily["time"] != expected or any(
        len(daily[k]) != len(expected) or not np.isfinite(np.asarray(daily[k], dtype=float)).all() for k in DAILY
    ):
        raise ValueError(f"Incomplete ERA5 data for {env}")
    if not packaged.exists() and cached.get("url") != url:
        dst = path.with_suffix(".json.tmp")
        dst.write_text(json.dumps(dict(url=url, response=response), ensure_ascii=False, indent=1))
        dst.replace(path)
        log(f"ERA5 cache {env} from {url}")
    return response, tz

TRAIT_MAP = {
    "Yld (kg/ha)": "YIELD",
    "Oil": "OIL",
    "Protein": "PROTEIN",
    "100 sdwt (g)": "SEEDWEIGHT",
    "Ht (cm)": "HEIGHT",
    "R1": "FLOWERDATE",
    "Days to Mat": "MATDATE",
}

def daylen_hours(lat_deg: float, doy: int) -> float:
    lat = math.radians(lat_deg)
    decl = math.radians(23.44) * math.sin(2.0 * math.pi * (284 + doy) / 365.0)
    cos_h = max(-1.0, min(1.0, -math.tan(lat) * math.tan(decl)))
    return 24.0 / math.pi * math.acos(cos_h)

def fetch_env_weather(env_df: pd.DataFrame) -> pd.DataFrame:
    if len(env_df) != len(FIELDS) or set(env_df["Env"]) != set(FIELDS):
        raise ValueError("Unexpected site-year set")
    rows = []
    for r in env_df.itertuples(index=False):
        lat, lon, site_code = FIELDS[r.Env]
        yr = int(r.Year)
        if int(r.Env.split("_")[0]) != yr:
            raise ValueError(f"Year mismatch: {r.Env}")
        resp, zone = daily_weather(r.Env)
        data = resp["daily"]
        tmean, tmax, tmin, prcp, srad = [np.asarray(data[k], dtype=float) for k in DAILY]
        dates = pd.to_datetime(data["time"])
        jul, aug = dates.month == 7, dates.month == 8
        gdd10 = float(np.sum((np.clip(tmax, 10, 30) + np.clip(tmin, 10, 30)) / 2 - 10.0))
        weights = prcp[prcp > 0] / max(prcp.sum(), 1e-6)
        rows.append(dict(
            Env=r.Env, Loc=r.Loc, site_code=site_code, Year=yr, lat=lat, lon=lon,
            plant_doy=r.plant_doy, daylen_jja=np.mean([daylen_hours(lat, d)
                for d in dates[(dates.month >= 6) & (dates.month <= 8)].day_of_year]),
            daylen_solstice=daylen_hours(lat, pd.Timestamp(yr, 6, 21).day_of_year),
            gdd10_mjjas=gdd10, tmean_mjjas=tmean.mean(), tmax_jul=tmax[jul].mean(),
            tmean_aug=tmean[aug].mean(), hotdays32=int((tmax >= 32.0).sum()),
            prcp_mjjas=prcp.sum(), prcp_aug=prcp[aug].sum(),
            prcp_entropy=float(-np.sum(weights * np.log(weights))), srad_mean=srad.mean(),
            source="open_meteo_archive_era5", timezone=zone,
            grid_lat=resp["latitude"], grid_lon=resp["longitude"],
        ))
    weather = pd.DataFrame(rows)
    weather.to_csv(OUT / "env_weather.csv", index=False)
    return weather

def build_soynam_geno_binary():
    lifted = pd.read_csv(ART / "m1/anchor/soynam29k_lifted_a4.tsv.gz", sep="\t")
    ok = lifted["pos_a4"].to_numpy() > 0
    meta = list(lifted.itertuples(index=False))

    with gzip.open(SOYNAM / "imputed_5176RILs_29kSNPs_01.txt.gz", "rb") as f:
        ids = f.readline().decode().rstrip("\r\n").split("\t")[9:]
        if ids[0] != "IA3023" or len(ids) != len(set(ids)):
            raise ValueError("Invalid SoyNAM genotype header")
        G = np.empty((int(ok.sum()), len(ids)), dtype=np.int8)
        dst = 0
        for i, (line, row) in enumerate(zip(f, meta, strict=True)):
            if not ok[i]:
                continue
            p = line.rstrip(b"\r\n").split(b"\t", 9)
            if (int(row.idx) != i or p[0].decode().split(".")[-1] != row.chrom_a2 or
                    int(p[1]) != row.pos_a2 or p[4].decode() != row.ssid):
                raise ValueError(f"Lifted 29K marker mismatch at {i}")
            calls = (p[-1] + b"\t").replace(b"0/0\t", b"\x00").replace(b"0/1\t", b"\x01")
            calls = calls.replace(b"1/0\t", b"\x01").replace(b"1/1\t", b"\x02").replace(b"./.\t", b"\xff")
            if len(calls) != len(ids):
                raise ValueError(f"Unexpected dosage format at {i}")
            G[dst] = np.frombuffer(calls, dtype=np.int8)
            dst += 1

    Gt = np.ascontiguousarray(G.T)
    np.save(OUT / "geno_29k_lifted.npy", Gt)
    (OUT / "ril_ids.txt").write_text("\n".join(ids) + "\n")
    lifted[ok].to_csv(OUT / "snps_29k_lifted.tsv.gz", sep="\t", index=False, compression="gzip")
    log(f"Genotype rows x lifted markers: {Gt.shape}, ./. calls: {np.count_nonzero(Gt < 0)}")
    return ids, Gt

def code_doy(code, year, base_month):
    base = pd.to_datetime(dict(year=year, month=base_month, day=1)).dt.day_of_year
    return base + pd.to_numeric(code, errors="coerce") - (base_month * 100 + 1)

def main():
    ril_ids, Gt = build_soynam_geno_binary()
    ril_to_idx = {r: i for i, r in enumerate(ril_ids)}
    phen = pd.read_csv(SOYNAM / "SoyNAM_all_familes_phenotype_data.tsv.gz", sep="\t", low_memory=False)
    phen = phen.dropna(subset=["Env", "Corrected Strain"]).copy()
    phen["ril_id"] = phen["Corrected Strain"].str.strip().str.replace(r"^(DS\d{2})-", r"\1N", regex=True)
    parent_rows = int((phen["ril_id"] == "IA3023").sum())
    is_line = phen["ril_id"].str.fullmatch(r"DS\d{2}N\d{5}")
    nonmatched = phen[is_line & ~phen["ril_id"].isin(ril_to_idx)]
    phen = phen[is_line & phen["ril_id"].isin(ril_to_idx)].copy()
    phen["ril_idx"] = phen["ril_id"].map(ril_to_idx).astype(int)
    phen["fam_no"] = pd.to_numeric(phen["FamNo"], errors="raise").astype(int)
    if (phen.ril_id.str[5:7].astype(int) != phen.fam_no).any() or phen.groupby("ril_id").fam_no.nunique().max() != 1:
        raise ValueError("Inconsistent RIL-family map")
    phen["Year"] = phen["Year"].astype(int)
    for source, target in TRAIT_MAP.items():
        phen[target] = pd.to_numeric(phen[source], errors="coerce")
    phen["plant_doy"] = code_doy(phen["Plant date"], phen.Year, 5)
    mat_days = code_doy(phen["Mat"], phen.Year, 9) - phen.plant_doy
    matched = mat_days.notna() & phen.MATDATE.notna()
    if not matched.any() or not (mat_days[matched] == phen.MATDATE[matched]).all():
        raise ValueError("Inconsistent date offsets vs published maturity intervals")
    phen["FLOWERDATE"] = code_doy(phen["R1"], phen.Year, 7) - phen.plant_doy

    suspect = (phen.Env == "2012_KS") & (phen.FLOWERDATE == 7) & (phen["R1"].astype(str) == "661")
    phen.loc[suspect, ["Env", "ril_id", "Plot", "Plant date", "R1", "FLOWERDATE"]].to_csv(
        OUT / "flagged_flowering.csv", index=False)
    phen.loc[suspect, "FLOWERDATE"] = np.nan
    traits = list(TRAIT_MAP.values())
    agg = {c: "first" for c in ["Loc", "Year", "ril_idx", "Family", "fam_no"]}

    agg["Plant date"] = "mean"
    phen["Plant date"] = pd.to_numeric(phen["Plant date"], errors="coerce")
    agg.update({c: "mean" for c in traits})
    all_cells = phen.groupby(["Env", "ril_id"], as_index=False).agg(agg)
    env_phen = all_cells.dropna(subset=traits, how="all").copy()
    env_phen.to_csv(OUT / "soynam_env_pheno.csv.gz", index=False, compression="gzip")
    log(f"SoyNAM: {len(env_phen)} observed line-environment pairs, {env_phen.ril_id.nunique()} RILs, "
        f"{env_phen.fam_no.nunique()} families, {env_phen.Env.nunique()} environments")
    env_meta = phen.groupby(["Env", "Loc", "Year"], as_index=False).agg(
        plant_doy=("plant_doy", lambda x: x.mode().iloc[0] if x.notna().any() else np.nan))
    wdf = fetch_env_weather(env_meta)

    ril_fam = env_phen.groupby("ril_id", as_index=False).agg(ril_idx=("ril_idx", "first"), fam_no=("fam_no", "first"), Family=("Family", "first"))
    trait_stats = {}
    for tr in TRAIT_MAP.values():
        sub = env_phen[["Env", "ril_id", "ril_idx", "fam_no", tr]].dropna(subset=[tr]).copy()

        env_mu = sub.groupby("Env")[tr].transform("mean")
        sub["adj"] = sub[tr] - env_mu
        gmean = sub.groupby("ril_id", as_index=False).agg(
            ril_idx=("ril_idx", "first"),
            fam_no=("fam_no", "first"),
            y_adj=("adj", "mean"),
            y_raw=(tr, "mean"),
            n_env=("Env", "nunique"),
        )
        gmean["y_raw_mean"] = gmean["y_raw"]
        gmean.to_csv(OUT / f"soynam_mean_{tr}.csv.gz", index=False, compression="gzip")
        trait_stats[tr] = dict(
            n_obs=int(len(sub)),
            n_rils=int(len(gmean)),
            n_envs=int(sub["Env"].nunique()),
            mean=float(sub[tr].mean()),
            sd=float(sub[tr].std()),
        )
        log(f"  SoyNAM trait {tr}: obs={len(sub)}, RILs={len(gmean)}, envs={sub['Env'].nunique()}")

    rng = np.random.default_rng(SEED)
    all_rils = ril_fam.sort_values("ril_idx").reset_index(drop=True)

    s1_fold = np.zeros(len(all_rils), dtype=int)
    for fam, grp in all_rils.groupby("fam_no"):
        idx = grp.index.values.copy()
        rng.shuffle(idx)
        for k, ii in enumerate(idx):
            s1_fold[ii] = k % 5
    all_rils["fold_s1_ril"] = s1_fold

    fams = sorted(all_rils["fam_no"].unique())
    rng_f = np.random.default_rng(SEED + 10)
    fams_shuf = np.array(fams)
    rng_f.shuffle(fams_shuf)
    fam_to_fold = {int(f): i % 5 for i, f in enumerate(fams_shuf)}
    all_rils["fold_s2_fam"] = all_rils["fam_no"].map(fam_to_fold)
    if (all_rils.ril_idx.duplicated().any() or all_rils.groupby("fam_no").fold_s2_fam.nunique().max() != 1
            or all_rils.groupby("fam_no").fold_s1_ril.nunique().min() != 5):
        raise ValueError("Invalid RIL or family split")
    all_rils.to_csv(OUT / "soynam_cv_splits.csv", index=False)

    dump_json(RES / "soynam_prep_summary.json", dict(
        n_rils_geno=len(ril_ids) - 1, n_genotype_rows=len(ril_ids), n_rils_phenotyped=len(all_rils),
        n_families=len(fams), n_ril_env=len(env_phen), n_plots=len(phen),
        n_parent_excluded=parent_rows, n_unmatched_ril_plots=len(nonmatched),
        n_dates_validated=int(matched.sum()), n_flagged_flowering=int(suspect.sum()),
        n_genotype_missing=int(np.count_nonzero(Gt < 0)), n_no_trait_cells=int(len(all_cells) - len(env_phen)),
        flowerdate_unit="days after sowing", source_coords="https://legacy.soybase.org/SoyNAM/SoyNAMfields.php",
        n_snps_29k_lifted=int(Gt.shape[1]),
        n_envs=int(len(wdf)),
        traits=trait_stats,
        weather_cols=list(wdf.columns),
    ))
    log("SoyNAM preparation completed successfully.")

if __name__ == "__main__":
    main()
