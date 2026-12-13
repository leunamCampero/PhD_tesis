"""OSM features of the extended areas.  Usage: python tools/step_osm_ext.py FR|MX [area ...]
Areas already extracted in the first study are reused (same zones), so only new areas are read."""
import sys, time
sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import geopandas as gpd, pandas as pd
from odmx import config as C, osm_features as O

country = sys.argv[1]
if country == "FR":
    zones = gpd.read_file(C.FRANCE / "zones_france_ext.gpkg"); crs = C.CRS_FR
    pbf_of = lambda city: C.RAW_OSM / f"{C.FR_EXT_REGION[city]}-latest.osm.pbf"
    allc = list(C.FR_EXT_CORES)
else:
    zones = gpd.read_file(C.MEXICO / "zones_mexico_ext.gpkg"); crs = C.CRS_MX
    pbf_of = lambda city: C.RAW_OSM / "mexico-latest.osm.pbf"
    allc = list(C.MX_EXT_CORES)
for city in sys.argv[2:] or allc:
    feat_p = C.OSM / f"zone_features_{city}.csv"
    z = zones[zones.city == city]
    if feat_p.exists() and set(pd.read_csv(feat_p, dtype={"code": str}).code) == set(z.code):
        print(city, "reused", flush=True); continue
    out = C.OSM / f"objects_{city}.csv.gz"
    t = time.time()
    if not out.exists():
        O.extract(str(pbf_of(city)), tuple(z.total_bounds), crs, out)
    obj = pd.read_csv(out)
    obj = O.classify_untyped(obj, str(out).replace(".csv.gz", "_landuse.gpkg"))
    feat = O.aggregate(obj, z.to_crs(crs))
    feat.insert(0, "city", city)
    feat.to_csv(feat_p, index=False)
    print(city, len(obj), f"{time.time()-t:.0f}s", flush=True)
