import io
import math
import os
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import ART, DB_MAIN, EXT, ENV_FEATURES, log, dump  # noqa: E402

SITES = {
    "IL": ("Urbana, IL", 40.08, -88.24),
    "MS": ("Stoneville, MS", 33.42, -90.92),
    "MN": ("Rosemount, MN", 44.72, -93.10),
    "KY": ("Lexington, KY", 38.04, -84.50),
}
AWS = "https://noaa-ghcn-pds.s3.amazonaws.com"
NCEI = "https://www.ncei.noaa.gov/pub/data/ghcn/daily"

def parse_years(code):
    def yy(s):
        v = int(s)
        return 1900 + v if v >= 50 else 2000 + v
    m = re.fullmatch(r"(\d)?([A-Z]{2})(\d{2})(\.\d)?", code)
    if m:
        return m.group(2), [yy(m.group(3))]
    m = re.fullmatch(r"([A-Z]{2})(\d{4})((?:_\d{2})+)", code)
    if m:
        start = int(m.group(2)); ends = [int(x) for x in m.group(3).strip("_").split("_")]
        end = (start // 100) * 100 + ends[-1]
        end = end if end >= start else end + 100
        return m.group(1), list(range(start, end + 1))
    m = re.fullmatch(r"([A-Z]{2})(\d{2})(\d{2})", code)
    if m:
        a, b = yy(m.group(2)), yy(m.group(3))
        return m.group(1), list(range(a, b + 1))
    m = re.fullmatch(r"([A-Z]{2})(\d{2})(\d)", code)
    if m:
        a = yy(m.group(2)); b = (a // 10) * 10 + int(m.group(3))
        b = b if b >= a else b + 10
        return m.group(1), list(range(a, b + 1))
    return None, []

def fetch(url, path, tries=4):
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            path.write_bytes(data)
            return path
        except Exception as e:  # noqa: BLE001
            log("download retry", k, url, e)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"download failed: {url}")

def haversine(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = math.sin((lat2 - lat1) * p / 2) ** 2 + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * math.asin(math.sqrt(a))

def daylength(lat, doy):
    theta = 0.2163108 + 2 * np.arctan(0.9671396 * np.tan(0.00860 * (doy - 186)))
    phi = np.arcsin(0.39795 * np.cos(theta))
    p = 0.8333
    v = (np.sin(p * np.pi / 180) + np.sin(lat * np.pi / 180) * np.sin(phi)) / (np.cos(lat * np.pi / 180) * np.cos(phi))
    return 24 - 24 / np.pi * np.arccos(np.clip(v, -1, 1))

def season_features(df, lat):
    s = df[(df.date.dt.month >= 5) & (df.date.dt.month <= 9)]
    ok = s.tmax.notna() & s.tmin.notna()
    if ok.mean() < 0.8 or s.prcp.notna().mean() < 0.8:
        return None
    t = s[ok]
    tx = t.tmax.clip(upper=30); tn = t.tmin.clip(lower=10)
    gdd = ((tx + tn) / 2 - 10).clip(lower=0).sum() / ok.mean()
    monthly = s.groupby(s.date.dt.month).prcp.sum()
    frac = (monthly / max(monthly.sum(), 1e-9)).values
    ent = float(-(frac[frac > 0] * np.log(frac[frac > 0])).sum())
    jul = t[t.date.dt.month == 7]
    doys = np.arange(152, 244)
    return dict(lat=lat, daylen_jja=float(daylength(lat, doys).mean()), gdd10_mjjas=float(gdd),
                tmean_mjjas=float(((t.tmax + t.tmin) / 2).mean()), tmax_jul=float(jul.tmax.mean()),
                hotdays32=float((t.tmax > 32).sum() / ok.mean()), prcp_mjjas=float(s.prcp.sum() / s.prcp.notna().mean()),
                prcp_entropy=ent)

def ghcn_station_daily(sid):
    try:
        path = fetch(f"{NCEI}/by_station/{sid}.csv.gz", EXT / f"ghcn_{sid}.csv.gz", tries=2)
        d = pd.read_csv(path, header=None, usecols=[1, 2, 3, 5], names=["DATE", "ELEMENT", "DATA_VALUE", "Q_FLAG"],
                        dtype={"DATE": str, "Q_FLAG": str})
    except Exception:  # noqa: BLE001
        path = fetch(f"{AWS}/csv/by_station/{sid}.csv", EXT / f"ghcn_{sid}.csv", tries=2)
        d = pd.read_csv(path, usecols=["DATE", "ELEMENT", "DATA_VALUE", "Q_FLAG"], dtype={"DATE": str, "Q_FLAG": str})
    d = d[d.ELEMENT.isin(["TMAX", "TMIN", "PRCP"]) & d.Q_FLAG.isna()]
    w = d.pivot_table(index="DATE", columns="ELEMENT", values="DATA_VALUE", aggfunc="first")
    w.index = pd.to_datetime(w.index, format="%Y%m%d")
    out = pd.DataFrame({"date": w.index,
                        "tmax": w.get("TMAX", pd.Series(index=w.index, dtype=float)).values / 10,
                        "tmin": w.get("TMIN", pd.Series(index=w.index, dtype=float)).values / 10,
                        "prcp": w.get("PRCP", pd.Series(index=w.index, dtype=float)).values / 10})
    return out

def era5_year(lat, lon, year):
    path = EXT / f"era5_{lat:.2f}_{lon:.2f}_{year}.csv"
    if not path.exists():
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%.4f&longitude=%.4f&start_date=%d-01-01&end_date=%d-12-31"
               "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=GMT&format=csv") % (lat, lon, year, year)
        fetch(url, path)
    raw = path.read_text().splitlines()
    k = next(i for i, l in enumerate(raw) if l.startswith("time"))
    d = pd.read_csv(io.StringIO("\n".join(raw[k:])))
    d.columns = ["date", "tmax", "tmin", "prcp"]
    d["date"] = pd.to_datetime(d.date)
    return d

def main():
    con = sqlite3.connect(f"file:{DB_MAIN}?mode=ro", uri=True)
    studies = [r[0] for r in con.execute("SELECT DISTINCT study FROM observation WHERE study LIKE 'SOYBEAN.EVALUATION.%'")]
    rows = []
    for st in sorted(studies):
        code = st.split(".", 2)[2]
        site, years = parse_years(code)
        if site not in SITES or not years:
            log("skip unparsed study", st)
            continue
        rows.append(dict(study=st, code=code, site=site, location=SITES[site][0], lat=SITES[site][1], lon=SITES[site][2],
                         years=years, year_source="parsed from GRIN study code; confirm with evaluation report",
                         site_source="assumed USDA evaluation location for the state code"))
    log("trials parsed:", len(rows))
    site_station = {s: [] for s in SITES}
    if os.environ.get("PAPER_GHCN", "0") == "1":
        site_station = ghcn_stations(rows)

    daily_cache = {}
    feats = []
    for r in rows:
        per_year, src = [], []
        for y in r["years"]:
            f = None
            for stn in site_station[r["site"]]:
                if stn["year_cover"] == 0:
                    continue
                if stn["id"] not in daily_cache:
                    try:
                        daily_cache[stn["id"]] = ghcn_station_daily(stn["id"])
                    except Exception as e:  # noqa: BLE001
                        log("station failed", stn["id"], e); daily_cache[stn["id"]] = None
                d = daily_cache[stn["id"]]
                if d is None:
                    continue
                f = season_features(d[d.date.dt.year == y], r["lat"])
                if f:
                    src.append(f"GHCN:{stn['id']}:{y}"); break
            if f is None:
                f = season_features(era5_year(r["lat"], r["lon"], y), r["lat"])
                if f:
                    src.append(f"ERA5-OpenMeteo:{y}")
            if f:
                per_year.append(f)
        if not per_year:
            log("no weather for", r["study"]); continue
        mean = {k: float(np.mean([p[k] for p in per_year])) for k in ENV_FEATURES}
        feats.append(dict(r, years=";".join(map(str, r["years"])), weather_source=";".join(src), **mean))
    df = pd.DataFrame(feats)
    df.to_csv(ART / "trials_env.csv", index=False)
    dump(ART / "trials_env_meta.json", dict(sites={k: v for k, v in SITES.items()}, stations=site_station,
                                             features=ENV_FEATURES, n_trials=len(df)))
    log("wrote", ART / "trials_env.csv", len(df), "trials")
    print(df[["code", "site", "years", "gdd10_mjjas", "prcp_mjjas", "daylen_jja", "weather_source"]].to_string())

def ghcn_stations(rows):
    stations = fetch(f"{NCEI}/ghcnd-stations.txt", EXT / "ghcnd-stations.txt").read_text().splitlines()
    inv = pd.read_fwf(fetch(f"{NCEI}/ghcnd-inventory.txt", EXT / "ghcnd-inventory.txt"), header=None,
                      names=["id", "lat", "lon", "el", "first", "last"], widths=[11, 9, 10, 5, 5, 5])
    inv = inv[inv.el.isin(["TMAX", "TMIN", "PRCP"])]
    span = inv.groupby("id").agg(first=("first", "max"), last=("last", "min"), n=("el", "nunique"))
    span = span[span.n == 3]
    st_coord = {}
    for line in stations:
        sid = line[:11]
        if sid in span.index and sid.startswith("US"):
            st_coord[sid] = (float(line[12:20]), float(line[21:30]), line[41:71].strip())

    site_station = {}
    for site, (name, lat, lon) in SITES.items():
        yrs = sorted({y for r in rows if r["site"] == site for y in r["years"]})
        cands = []
        for sid, (a, b, nm) in st_coord.items():
            dkm = haversine(lat, lon, a, b)
            if dkm > 60:
                continue
            cover = sum(span.loc[sid, "first"] <= y <= span.loc[sid, "last"] for y in yrs) / max(len(yrs), 1)
            cands.append((cover, -dkm, sid, nm, dkm))
        cands.sort(reverse=True)
        site_station[site] = [dict(id=c[2], name=c[3], km=round(c[4], 1), year_cover=round(c[0], 2)) for c in cands[:3]]
        log(site, "stations:", site_station[site])
    return site_station

if __name__ == "__main__":
    main()
