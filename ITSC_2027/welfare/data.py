"""Loading and preparing every input (all files under ``data/``; see data/README.md)."""
from __future__ import annotations

import json
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

GRENOBLE = "38185"


# ---------------------------------------------------------------------------------------------
# Prices and demography (Eurostat)
# ---------------------------------------------------------------------------------------------
def _jsonstat(path):
    """Eurostat JSON-stat 2.0 -> long DataFrame (one column per dimension + value)."""
    js = json.loads(path.read_text(encoding="utf-8"))
    dims = js["id"]
    sizes = js["size"]
    cats = []
    for d in dims:
        idx = js["dimension"][d]["category"]["index"]
        cats.append(sorted(idx, key=idx.get))
    rows = []
    for flat, v in js["value"].items():
        flat = int(flat)
        pos = []
        for s in reversed(sizes):
            pos.append(flat % s)
            flat //= s
        pos = pos[::-1]
        rows.append({d: cats[i][p] for i, (d, p) in enumerate(zip(dims, pos))} | {"value": v})
    return pd.DataFrame(rows)


@lru_cache
def hicp():
    """French HICP, annual average index (2015 = 100), Eurostat prc_hicp_aind."""
    df = _jsonstat(C.DATA / "French_economic_values" / "eurostat_hicp_FR_annual_index_2015eq100.json")
    return df.set_index(df["time"].astype(int))["value"].sort_index()


def eur2015_to_price_year(year=C.PRICE_YEAR):
    """Factor converting EUR2015 into EUR of ``year`` (HICP France)."""
    h = hicp()
    return float(h.loc[year] / h.loc[2015])


@lru_cache
def mortality_20_64(year=2023):
    """All-cause mortality rate of the 20-64 population, France (Eurostat demo_magec / demo_pjan)."""
    d = _jsonstat(C.DATA / "INSEE" / "eurostat_deaths_by_age_FR.json")
    p = _jsonstat(C.DATA / "INSEE" / "eurostat_population_by_age_FR.json")
    ages = [f"Y{a}" for a in range(20, 65)]
    deaths = d[(d["age"].isin(ages)) & (d["time"] == str(year))]["value"].sum()
    pop = p[(p["age"].isin(ages)) & (p["time"] == str(year))]["value"].sum()
    return float(deaths / pop), float(deaths), float(pop)


@lru_cache
def grenoble_population():
    """INSEE 2022 census, IRIS of Grenoble summed: total, 20-64."""
    df = pd.read_csv(C.DATA / "INSEE" / "insee_base_ic_evol_struct_pop_2022_grenoble_iris.csv", sep=";",
                     dtype={"IRIS": str, "COM": str})
    return dict(population=float(df["P22_POP"].sum()), pop_20_64=float(df["P22_POP2064"].sum()),
                n_iris=len(df))


# ---------------------------------------------------------------------------------------------
# Mobility (EMC2 2020)
# ---------------------------------------------------------------------------------------------
MODES = {  # atlas column -> (label, key); trip shares in % of all trips of residents aged 5+
    "car_driver_trip_share_pct": ("car driver", "car_driver"),
    "car_passenger_trip_share_pct": ("car passenger", "car_passenger"),
    "urban_transit_trip_share_pct": ("urban transit", "transit"),
    "04_Autre TC": ("other transit", "other_transit"),
    "motorbike_trip_share_pct": ("motorbike", "motorbike"),
    "bike_trip_share_pct": ("bicycle", "bike"),
    "walk_trip_share_pct": ("walking", "walk"),
    "08_Autre": ("other", "other"),
}


@lru_cache
def emc2_grenoble():
    """Cerema EMC2 atlas, central commune of Grenoble (survey 2020): trips, shares, distances."""
    df = pd.read_csv(C.DATA / "EMC2" / "emc2_atlas_ville_centre_2015_2024.csv")
    r = df[df["insee"].astype(str) == GRENOBLE].iloc[0]
    shares = {key: float(r[col]) / 100 for col, (_, key) in MODES.items()}
    return dict(
        survey_year=int(r["survey_year"]), population=float(r["population"]),
        population_5plus=float(r["population_5plus"]), respondents=int(r["respondents"]),
        trips_per_day=float(r["nb_deplacement"]), trips_per_person=float(r["trips_per_person_per_day"]),
        shares=shares, bike_share=shares["bike"], bike_km_share=float(r["bike_km_share_pct"]) / 100,
        bike_trip_km=float(r["bike_mean_trip_km"]), car_driver_trip_km=float(r["distmoy_01_VP cond"]),
        walk_trip_km=float(r["distmoy_07_Marche"]),
    )


def _emc2_table(name):
    import glob
    p = glob.glob(str(C.DATA / "EMC2" / "raw_emc2_2019_2020" / "**" / name), recursive=True)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_excel(p, header=None, engine="xlrd")


@lru_cache
def emc2_times_and_lengths():
    """Mean door-to-door time (min, cd29) and travelled length (m, cd29b) by mode, whole survey area."""
    out = {}
    for name, key in [("cd29.XLS", "time_min"), ("cd29b.XLS", "length_m")]:
        t = _emc2_table(name)
        hdr = t.iloc[12, 1:9].tolist()
        row = t[t[0].astype(str).str.strip() == "Ensemble"].iloc[-1, 1:9].astype(float).tolist()
        out[key] = dict(zip(["car", "transit", "other_transit", "bike", "motorbike", "other", "walk", "all"], row))
        out[key + "_header"] = hdr
    return out


@lru_cache
def emc2_bike_trips_by_age():
    """Bike and walking trips by age class (table cd7, whole survey area)."""
    t = _emc2_table("cd7.XLS")
    t = t.fillna("").astype(str)   # pandas 3 keeps NaN after astype(str)
    hdr_row = t.index[t.apply(lambda r: r.str.contains("Vélo").any(), axis=1)][0]
    hdr = t.iloc[hdr_row].tolist()
    cols = {k: [i for i, h in enumerate(hdr) if k in h][0] for k in ["Vélo", "Marche"]}
    rows = []
    for i in range(len(t)):
        lab = t.iloc[i, 0]
        if "ans" in lab and "Déplacements" in t.iloc[i, 1]:
            rows.append(dict(age=lab.strip(), bike=float(t.iloc[i, cols["Vélo"]]), walk=float(t.iloc[i, cols["Marche"]])))
    return pd.DataFrame(rows)


def adult_share(mode="bike"):
    """Share of the trips of ``mode`` made by people aged 18-64 (EMC2 classes; HEAT uses 20-64)."""
    df = emc2_bike_trips_by_age()
    adult = df["age"].str.contains("18 à 24|25 à 34|35 à 49|50 à 64")
    return float(df.loc[adult, mode].sum() / df[mode].sum())


# ---------------------------------------------------------------------------------------------
# Road safety (BAAC 2019-2024)
# ---------------------------------------------------------------------------------------------
BAAC_RAW = C.DATA / "Road_safety_and_car_accidents" / "raw_baac_national"
BAAC_GRENOBLE = C.DATA / "Road_safety_and_car_accidents" / "baac_grenoble_users_2019_2024.csv"
BIKE_CATV = {1, 80}   # bicyclette, VAE (e-bike)
CAR_CATV = {7}        # VL seul


def _read_baac(kind, year):
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(BAAC_RAW / f"{kind}-{year}.csv", sep=";", dtype=str, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue


def build_baac_grenoble(years=range(2019, 2025)):
    """Extract every road user of every injury crash in Grenoble from the national BAAC files."""
    out = []
    for y in years:
        c = _read_baac("caract", y)
        c = c.rename(columns={"Accident_Id": "Num_Acc"})
        acc = c.loc[c["com"].str.strip() == GRENOBLE, ["Num_Acc", "lat", "long", "agg", "int"]]
        u = _read_baac("usagers", y)
        v = _read_baac("vehicules", y)
        u = u[u["Num_Acc"].isin(acc["Num_Acc"])]
        v = v[v["Num_Acc"].isin(acc["Num_Acc"])]
        key = ["Num_Acc", "id_vehicule"] if "id_vehicule" in u.columns else ["Num_Acc", "num_veh"]
        uv = u.merge(v[key + ["catv"]], on=key, how="left")
        car_acc = set(v.loc[v["catv"].astype(float).isin(CAR_CATV), "Num_Acc"])
        uv["year"] = y
        uv["catv"] = uv["catv"].astype(float)
        uv["grav"] = uv["grav"].astype(int)
        uv["is_cyclist"] = uv["catv"].isin(BIKE_CATV) & uv["catu"].astype(int).isin([1, 2])
        uv["car_involved"] = uv["Num_Acc"].isin(car_acc)
        out.append(uv[["year", "Num_Acc", "catu", "catv", "grav", "is_cyclist", "car_involved"]])
    df = pd.concat(out, ignore_index=True)
    df.to_csv(BAAC_GRENOBLE, index=False)
    return df


@lru_cache
def baac_grenoble():
    if not BAAC_GRENOBLE.exists():
        return build_baac_grenoble()
    return pd.read_csv(BAAC_GRENOBLE)


SEVERITY = {2: "killed", 3: "hospitalised", 4: "slightly injured"}   # BAAC grav codes (2019+)


def casualties_by_year():
    """Casualties per year in Grenoble: cyclists, and other users of crashes involving a car."""
    df = baac_grenoble()
    df = df[df["grav"].isin(SEVERITY)]
    cyc = df[df["is_cyclist"]].groupby(["year", "grav"]).size().unstack(fill_value=0)
    oth = df[(~df["is_cyclist"]) & df["car_involved"]].groupby(["year", "grav"]).size().unstack(fill_value=0)
    return cyc.rename(columns=SEVERITY), oth.rename(columns=SEVERITY)


# ---------------------------------------------------------------------------------------------
# Demand model of the Backup repository
# ---------------------------------------------------------------------------------------------
@lru_cache
def budget_share_table():
    """Cumulative budget (MEUR) -> all-trip bike share (%) of every Backup model, Grenoble from 2026."""
    return pd.read_csv(C.BACKUP_MODEL / "budget_to_share_long_run.csv")


@lru_cache
def backup_constants():
    s = pd.read_csv(C.BACKUP_MODEL / "long_run_constants.csv", index_col=0)["value"]
    return s.to_dict()


@lru_cache
def route_a_parameters():
    """Route A: P = kappa (v p)^gamma with p = 0.5 sigma(a + b I) (Backup notebooks 03, 02b)."""
    df = pd.read_csv(C.BACKUP_MODEL / "model_parameters_all_purposes.csv")
    note = df.loc[df["column"] == "lts_mlcc_A_readjusted", "note"].iloc[0]
    # "step-3 logit x conversion all = 0.5946*(v*P2w)^1.0111, v = 0.9670"
    kappa = float(note.split("=")[1].split("*")[0])
    gamma = float(note.split("^")[1].split(",")[0])
    v = float(note.split("v =")[1])
    return dict(kappa=kappa, gamma=gamma, v=v, ceiling=kappa * (v * 0.5) ** gamma)


def model_ceiling(model):
    """Upper bound of the all-trip share of each model (fraction)."""
    if model == "ours_A":
        return route_a_parameters()["ceiling"]
    return 0.5


@lru_cache
def mlcc_km_by_budget():
    """Cumulative km of streets upgraded to LTS 1 by MLCC, against the cumulative budget (MEUR)."""
    log = pd.read_csv(C.BACKUP_MODEL / "mlcc_upgrade_log.csv")
    ext = pd.read_csv(C.BACKUP_MODEL / "grenoble_mlcc_lookup_extension_to_full.csv")
    return log.assign(budget_meur=log["cost_eur"].cumsum() / 1e6, km_cum=log["km"].cumsum()), ext


def backcasting_plan(scenario=None):
    df = pd.read_csv(C.BACKUP_MODEL / "grenoble_annual_backcasting_35pct.csv")
    return df if scenario is None else df[df["scenario"] == scenario]
