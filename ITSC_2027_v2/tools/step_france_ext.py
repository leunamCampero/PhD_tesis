"""Extended French study: flows, geometries and contiguity pruning of the 60 areas (areas_ext.json)."""
import sys; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
from odmx import france
zs = france.build_flows(ext=True); print(zs.groupby("city").size().sum(), "communes")
france.fetch_geometries(ext=True)
out = france.prune_zones(ext=True); print(len(out), "communes after pruning")
# areas that keep fewer than 8 communes after pruning are dropped (rule of select_france_areas.py)
import json, geopandas as gpd
from odmx import config as C
g = gpd.read_file(C.FRANCE / "zones_france_ext.gpkg")
n = g.groupby("city").size()
small = n[n < 8].index.tolist()
print("dropped after pruning:", small)
g[~g.city.isin(small)].to_file(C.FRANCE / "zones_france_ext.gpkg", driver="GPKG")
p = C.FRANCE / "areas_ext.json"
a = json.loads(p.read_text(encoding="utf-8"))
p.write_text(json.dumps({k: v for k, v in a.items() if k not in small}, indent=1, ensure_ascii=False), encoding="utf-8")
