"""Extract OSM features for the French study areas (one area per call, or all)."""
import sys, time
sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import geopandas as gpd
from odmx import config as C, osm_features as O

zones = gpd.read_file(C.FRANCE / "zones_france.gpkg")
cities = sys.argv[1:] or C.FR_CITIES
for city in cities:
    out = C.OSM / f"objects_{city}.csv.gz"
    z = zones[zones.city == city]
    t = time.time()
    if not out.exists():
        pbf = C.RAW_OSM / f"{C.FR_REGION_PBF[city]}-latest.osm.pbf"
        O.extract(str(pbf), tuple(z.total_bounds), C.CRS_FR, out)
    import pandas as pd
    obj = pd.read_csv(out)
    obj = O.classify_untyped(obj, str(out).replace(".csv.gz", "_landuse.gpkg"))
    feat = O.aggregate(obj, z.to_crs(C.CRS_FR))
    feat.insert(0, "city", city)
    feat.to_csv(C.OSM / f"zone_features_{city}.csv", index=False)
    print(city, len(obj), obj.kind.value_counts().to_dict(), f"{time.time()-t:.0f}s", flush=True)
