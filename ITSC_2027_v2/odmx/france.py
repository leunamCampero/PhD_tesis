"""France: INSEE commune-to-commune commuting flows (2023) and commune boundaries (geo.api.gouv.fr)."""
import json
import time

import geopandas as gpd
import pandas as pd
import requests

from . import config as C

FLOWS = C.FRANCE / "insee_flows_2023_study_areas.csv"     # o, d, flow for the 11 areas (+ out-of-area totals)
ZONES = C.FRANCE / "zones_france.gpkg"


def _read_raw():
    d = pd.read_csv(C.INSEE_FLOWS_RAW, sep=";", dtype={"CODGEO": str, "DCLT": str})
    d.columns = ["o", "o_name", "d", "d_name", "flow"]
    return d


def study_area(d, core, threshold=C.THRESHOLD):
    """Core + communes sending >= threshold of their employed residents to the core."""
    tot = d.groupby("o").flow.sum()
    to_core = d[d.d.isin(core)].groupby("o").flow.sum()
    share = (to_core / tot).fillna(0)
    return sorted(set(share[share >= threshold].index) | set(core))


def _paths(ext):
    """(flows, zones gpkg, attributes csv) of the original 11 areas (ext=False) or the extended set."""
    if ext:
        return C.FRANCE / "insee_flows_2023_ext.csv", C.FRANCE / "zones_france_ext.gpkg",             C.FRANCE / "zones_france_ext_attributes.csv"
    return FLOWS, ZONES, C.FRANCE / "zones_france_attributes.csv"


def build_flows(ext=False):
    """Writes the flows inside each study area and, per origin, the total number of employed residents."""
    d = _read_raw()
    flows_p, _, attr_p = _paths(ext)
    rows, zones = [], []
    tot = d.groupby("o").flow.sum()
    names = d.drop_duplicates("o").set_index("o").o_name
    cores = C.FR_EXT_CORES if ext else C.FR_CORES
    for city, core in cores.items():
        z = study_area(d, core)
        sub = d[d.o.isin(z) & d.d.isin(z)][["o", "d", "flow"]].assign(city=city)
        rows.append(sub)
        zones.append(pd.DataFrame({"city": city, "code": z, "name": names.reindex(z).values,
                                   "workers": tot.reindex(z).values, "core": [c in core for c in z]}))
    pd.concat(rows).to_csv(flows_p, index=False)
    zs = pd.concat(zones)
    zs.to_csv(attr_p, index=False)
    return zs


def _get(url, **params):
    for k in range(5):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception:
            time.sleep(5 * (k + 1))
    raise RuntimeError(url)


def fetch_geometries(ext=False):
    """Commune (and Paris / Lyon / Marseille arrondissement) contours and legal population (geo.api.gouv.fr)."""
    _, zones_p, attr_p = _paths(ext)
    zs = pd.read_csv(attr_p, dtype={"code": str})
    feats = []
    for dep in sorted({c[:2] for c in zs.code}):
        js = _get(f"https://geo.api.gouv.fr/departements/{dep}/communes",
                  fields="code,nom,population,surface,contour", format="geojson", geometry="contour")
        feats += js["features"]
    js = _get("https://geo.api.gouv.fr/communes", type="arrondissement-municipal",
              fields="code,nom,population,surface,contour", format="geojson", geometry="contour")
    feats += js["features"]
    g = gpd.GeoDataFrame.from_features(feats, crs=4326)
    raw = C.FRANCE / ("geoapi_communes_raw_ext.geojson" if ext else "geoapi_communes_raw.geojson")
    raw.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    g = g.drop_duplicates("code").set_index("code")
    zs = zs.join(g[["population", "surface", "geometry"]], on="code")
    missing = zs[zs.geometry.isna()]
    if len(missing):
        print("missing geometry:", missing.code.tolist())
    out = gpd.GeoDataFrame(zs.dropna(subset=["geometry"]), geometry="geometry", crs=4326)
    out.to_file(zones_p, driver="GPKG")
    return out


REGION_DEPS = {   # Geofabrik extract (former regions) -> departments
    "alsace": "67 68", "aquitaine": "24 33 40 47 64", "auvergne": "03 15 43 63",
    "basse-normandie": "14 50 61", "bourgogne": "21 58 71 89", "bretagne": "22 29 35 56",
    "centre": "18 28 36 37 41 45", "champagne-ardenne": "08 10 51 52", "franche-comte": "25 39 70 90",
    "haute-normandie": "27 76", "ile-de-france": "75 77 78 91 92 93 94 95",
    "languedoc-roussillon": "11 30 34 48 66", "limousin": "19 23 87", "lorraine": "54 55 57 88",
    "midi-pyrenees": "09 12 31 32 46 65 81 82", "nord-pas-de-calais": "59 62",
    "pays-de-la-loire": "44 49 53 72 85", "picardie": "02 60 80", "poitou-charentes": "16 17 79 86",
    "provence-alpes-cote-d-azur": "04 05 06 13 83 84", "rhone-alpes": "01 07 26 38 42 69 73 74"}


def prune_zones(ext=False):
    """Keep, for each area, the communes of the Geofabrik region that form one contiguous block with the
    core (like INSEE's contiguity rule).  Removes isolated communes admitted by sampling noise."""
    _, zones_p, _ = _paths(ext)
    g = gpd.read_file(zones_p)
    g.to_file(str(zones_p).replace(".gpkg", "_unpruned.gpkg"), driver="GPKG")
    region = C.FR_EXT_REGION if ext else C.FR_REGION_PBF
    keep = []
    for city, z in g.groupby("city"):
        deps = REGION_DEPS[region[city]].split()
        z = z[z.code.str[:2].isin(deps)].to_crs(C.CRS_FR).reset_index(drop=True)
        geom = z.geometry.buffer(50)                      # touching within 50 m
        inside = set(z.index[z.core])
        frontier = set(inside)
        while frontier:
            u = geom.loc[list(frontier)].union_all()
            new = set(z.index[geom.intersects(u)]) - inside
            inside |= new
            frontier = new
        keep.append(z.loc[sorted(inside)].to_crs(4326))
        print(city, len(z), "->", len(inside))
    out = gpd.GeoDataFrame(pd.concat(keep), crs=4326)
    out.to_file(zones_p, driver="GPKG")
    return out


def load(ext=False):
    """zones (GeoDataFrame, Lambert-93) and flows (DataFrame)."""
    flows_p, zones_p, _ = _paths(ext)
    z = gpd.read_file(zones_p).to_crs(C.CRS_FR)
    f = pd.read_csv(flows_p, dtype={"o": str, "d": str})
    return z, f
