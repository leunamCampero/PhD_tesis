"""Mexico: commuting OD from the INEGI Census 2020 extended questionnaire, EOD 2017, OSM boundaries.

Census 2020, *cuestionario ampliado* (sample of ~4 million households, expansion factor FACTOR):
each employed person reports the municipality where he or she works (ENT_PAIS_TRAB, MUN_TRAB).
Summing FACTOR by (residence municipality, work municipality) gives a municipal commuting OD
matrix for every Mexican metro - the same quantity as the INSEE flows used in France.
"""
import re
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import unicodedata

from . import config as C

USE = ["ENT", "MUN", "FACTOR", "EDAD", "CONACT", "ENT_PAIS_TRAB", "MUN_TRAB"]
CENSUS_OD = C.MEXICO / "census2020_commuting_od_municipal.csv"
CENSUS_MUN = C.MEXICO / "census2020_municipal_totals.csv"
EOD_OD = C.MEXICO / "eod2017_home_work_od_municipal.csv"
ZONES = C.MEXICO / "zones_mexico.gpkg"
FLOWS = C.MEXICO / "flows_mexico_census2020.csv"


CENSUS_OD_ALL = C.MEXICO / "census2020_commuting_od_municipal_all.csv"
CENSUS_MUN_ALL = C.MEXICO / "census2020_municipal_totals_all.csv"
ZONES_EXT = C.MEXICO / "zones_mexico_ext.gpkg"
FLOWS_EXT = C.MEXICO / "flows_mexico_census2020_ext.csv"


def _state_zip(ent):
    ab = C.MX_ALL_STATES[ent]
    return C.RAW_INEGI / f"Censo2020_CA_{ab}_csv.zip"


def census_tables(all_states=False):
    """Municipal totals (population, employed residents) and the commuting OD (persons, expanded)."""
    tots, ods = [], []
    for ent in (C.MX_ALL_STATES if all_states else C.MX_STATES):
        with zipfile.ZipFile(_state_zip(ent)) as zf:
            name = [n for n in zf.namelist() if n.lower().startswith("personas")][0]
            with zf.open(name) as fh:
                p = pd.read_csv(fh, usecols=USE, dtype=str, encoding="latin-1")
        p["FACTOR"] = p.FACTOR.astype(float)
        p["o"] = p.ENT.str.zfill(2) + p.MUN.str.zfill(3)
        con = pd.to_numeric(p.CONACT, errors="coerce")
        emp = con.between(10, 19)                       # 10-19: employed (worked or had a job)
        t = pd.DataFrame({"population": p.groupby("o").FACTOR.sum(),
                          "employed": p[emp].groupby("o").FACTOR.sum()})
        w = p[emp & p.MUN_TRAB.notna() & p.ENT_PAIS_TRAB.notna()].copy()
        ent_w = pd.to_numeric(w.ENT_PAIS_TRAB, errors="coerce")
        mun_w = pd.to_numeric(w.MUN_TRAB, errors="coerce")
        w = w[(ent_w <= 32) & (mun_w < 999)]
        w["d"] = ent_w[w.index].astype(int).map("{:02d}".format) + mun_w[w.index].astype(int).map("{:03d}".format)
        t["employed_known_place"] = w.groupby("o").FACTOR.sum()
        tots.append(t)
        ods.append(w.groupby(["o", "d"]).FACTOR.sum().rename("flow").reset_index())
        print(ent, len(p), f"{t.population.sum():,.0f} inhabitants")
    tot = pd.concat(tots).fillna(0)
    tot.index.name = "code"
    tot.to_csv(CENSUS_MUN_ALL if all_states else CENSUS_MUN)
    od = pd.concat(ods)
    od.to_csv(CENSUS_OD_ALL if all_states else CENSUS_OD, index=False)
    return tot, od


def study_area(od, core, threshold=C.THRESHOLD, states=None):
    tot = od.groupby("o").flow.sum()
    if states:
        tot = tot[tot.index.str[:2].isin(states)]
    to_core = od[od.d.isin(core)].groupby("o").flow.sum().reindex(tot.index).fillna(0)
    share = to_core / tot
    return sorted(set(share[share >= threshold].index) | set(core))


def eod_home_work():
    """EOD 2017 (ZMVM), weekday trips from home to work, expanded, by municipality of origin/destination."""
    with zipfile.ZipFile(C.RAW_INEGI / "eod_2017_csv.zip") as zf:
        with zf.open("tviaje_eod2017/conjunto_de_datos/tviaje.csv") as fh:
            v = pd.read_csv(fh, dtype=str, usecols=["p5_3", "p5_6", "p5_7_6", "p5_7_7", "p5_12_6", "p5_12_7",
                                                    "p5_13", "factor"])
    v = v[(v.p5_3 == "1") & (v.p5_6 == "01") & (v.p5_13 == "02")]
    v = v[(v.p5_7_7 != "99") & (v.p5_12_7 != "99") & (v.p5_7_6 != "999") & (v.p5_12_6 != "999")]
    v["o"] = v.p5_7_7.str.zfill(2) + v.p5_7_6.str.zfill(3)
    v["d"] = v.p5_12_7.str.zfill(2) + v.p5_12_6.str.zfill(3)
    od = v.assign(flow=v.factor.astype(float)).groupby(["o", "d"]).flow.sum().reset_index()
    od.to_csv(EOD_OD, index=False)
    return od


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(municipio de|municipio|de|del|la|las|los|el)\b", " ", s)
    return re.sub(r"[^a-z]", "", s)


def municipal_boundaries(names, all_mexico=False):
    """Match OSM admin_level=6 polygons to INEGI municipality codes (INEGI tag if present, else name)."""
    g = gpd.read_file(C.MEXICO / ("osm_admin_4_6_all_mexico.gpkg" if all_mexico else
                                  "osm_admin_4_6_central_mexico.gpkg"))
    states = g[g.admin_level == "4"]
    mun = g[g.admin_level == "6"].copy()
    tag = mun.other_tags.fillna("").str.extract(r'"(?:INEGI:MUNID|ref:INEGI)"=>"(\d+)"')[0]
    mun["code"] = tag.where(tag.str.len() == 5)
    # state of each municipality (for name matching when the INEGI tag is missing)
    st_tag = states.other_tags.fillna("").str.extract(r'"(?:INEGI:ENTID|ref:INEGI)"=>"(\d+)"')[0]
    states = states.assign(ent=st_tag.str.zfill(2))
    rp = mun.copy()
    rp["geometry"] = mun.geometry.representative_point()
    j = gpd.sjoin(rp, states[["ent", "geometry"]], predicate="within", how="left")
    mun["ent"] = j[~j.index.duplicated()].ent
    mun["key"] = mun["ent"].fillna("") + "_" + mun.name.map(_norm)
    names = names.assign(key=names.code.str[:2] + "_" + names.name.map(_norm))
    by_name = names.drop_duplicates("key", keep=False).set_index("key").code
    by_name_only = names.assign(n=names.name.map(_norm)).drop_duplicates("n", keep=False).set_index("n").code
    mun["code"] = mun.code.fillna(mun.key.map(by_name)).fillna(mun.name.map(_norm).map(by_name_only))
    mun = mun.dropna(subset=["code"]).dissolve(by="code", as_index=False)[["code", "geometry"]]
    extra = C.MEXICO / "overpass_missing_municipalities.gpkg"      # tools/fetch_missing_boundaries.py
    if extra.exists():
        e = gpd.read_file(extra)[["code", "geometry"]]
        mun = pd.concat([mun[~mun.code.isin(e.code)], e.to_crs(mun.crs)], ignore_index=True)
    return gpd.GeoDataFrame(mun, geometry="geometry", crs=g.crs)


def build_areas(threshold=C.THRESHOLD):
    """Zones + flows of the five metros (census 2020) with OSM boundaries."""
    tot = pd.read_csv(CENSUS_MUN, dtype={"code": str}).set_index("code")
    od = pd.read_csv(CENSUS_OD, dtype={"o": str, "d": str})
    names = mun_names()
    rows, zones = [], []
    from .mx_metros import METROS
    key = names.assign(k=names.code.str[:2] + "_" + names.name.map(_norm)).drop_duplicates("k").set_index("k").code
    for city, core in C.MX_CORES.items():
        z, missing = [], []
        for ent, lst in METROS[city].items():
            for nm in lst:
                k = ent + "_" + _norm(nm)
                (z.append(key[k]) if k in key.index else missing.append(nm))
        if missing:
            print(city, "names not found in the INEGI catalogue:", missing)
        sub = od[od.o.isin(z) & od.d.isin(z)].assign(city=city)
        rows.append(sub)
        zones.append(pd.DataFrame({"city": city, "code": z, "core": [c in core for c in z],
                                   "population": tot.population.reindex(z).values,
                                   "workers": tot.employed_known_place.reindex(z).values}))
    zs = pd.concat(zones).merge(names, on="code", how="left")
    fl = pd.concat(rows)
    fl.to_csv(FLOWS, index=False)
    b = municipal_boundaries(names)
    g = gpd.GeoDataFrame(zs.merge(b, on="code", how="left"), geometry="geometry", crs=4326)
    miss = g[g.geometry.isna()]
    if len(miss):
        print("no OSM boundary for:", miss[["city", "code", "name"]].values.tolist())
    g = g.dropna(subset=["geometry"])
    g.to_file(ZONES, driver="GPKG")
    return g, fl


def mun_names():
    """INEGI municipality names (national catalogue shipped with EOD 2017)."""
    with zipfile.ZipFile(C.RAW_INEGI / "eod_2017_csv.zip") as zf:
        with zf.open("thogar_eod2017/catalogos/mun.csv") as fh:
            m = pd.read_csv(fh, dtype=str, encoding="utf-8-sig")
    return pd.DataFrame({"code": m.ent.str.zfill(2) + m.mun.str.zfill(3), "name": m.descrip})


def load(ext=False):
    z = gpd.read_file(ZONES_EXT if ext else ZONES).to_crs(C.CRS_MX)
    f = pd.read_csv(FLOWS_EXT if ext else FLOWS, dtype={"o": str, "d": str})
    return z, f
