"""Extract OSM features for the Mexican metros (same tag groups as France)."""
import sys, time
sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import geopandas as gpd, pandas as pd
from odmx import config as C, osm_features as O

zones = gpd.read_file(C.MEXICO / "zones_mexico.gpkg")
for city in sys.argv[1:] or C.MX_CITIES:
    out = C.OSM / f"objects_{city}.csv.gz"
    z = zones[zones.city == city]
    t = time.time()
    if not out.exists():
        O.extract(str(C.RAW_OSM / "mexico-latest.osm.pbf"), tuple(z.total_bounds), C.CRS_MX, out)
    obj = pd.read_csv(out)
    obj = O.classify_untyped(obj, str(out).replace(".csv.gz", "_landuse.gpkg"))
    feat = O.aggregate(obj, z.to_crs(C.CRS_MX))
    feat.insert(0, "city", city)
    feat.to_csv(C.OSM / f"zone_features_{city}.csv", index=False)
    print(city, len(obj), obj.kind.value_counts().to_dict(), f"{time.time()-t:.0f}s", flush=True)
