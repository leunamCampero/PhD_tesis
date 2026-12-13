"""Select every Mexican metro that satisfies the French area rule (fixed before any model is run).

* The 5 original metros keep their official SEDATU-CONAPO-INEGI 2020 municipality lists.
* Other candidate cores = municipalities ranked by the jobs they receive (Census 2020, expanded).  Going
  down the ranking, a core is accepted when it is not inside an accepted metro, has >= 10,000 employed
  residents, and its area = core + municipalities sending >= 15 % of their workers to it (any state),
  kept contiguous with the core (OSM boundaries, 50 m tolerance), has >= 4 municipalities and shares
  < 10 % of them with accepted metros.
Output: data/Mexico/metros_ext.json and zones_mexico_ext.gpkg / flows_mexico_census2020_ext.csv
"""
import json
import sys
import unicodedata

sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import geopandas as gpd
import pandas as pd

from odmx import config as C, mexico

MIN_ZONES = 4
MAX_OVERLAP = 0.10
MIN_CORE_WORKERS = 10_000

od = pd.read_csv(mexico.CENSUS_OD_ALL, dtype={"o": str, "d": str})
tot = pd.read_csv(mexico.CENSUS_MUN_ALL, dtype={"code": str}).set_index("code")
names = mexico.mun_names().set_index("code").name
bnd = mexico.municipal_boundaries(mexico.mun_names(), all_mexico=True).to_crs(C.CRS_MX).set_index("code")
print(len(bnd), "municipal boundaries")
buf = bnd.geometry.buffer(50)

jobs = od.groupby("d").flow.sum().sort_values(ascending=False)
share_tot = od.groupby("o").flow.sum()


def contiguous(z, core):
    z = [c for c in z if c in buf.index]
    inside = {c for c in core if c in buf.index}
    frontier = set(inside)
    g = buf.loc[z]
    while frontier:
        u = buf.loc[list(frontier)].union_all()
        new = set(g.index[g.intersects(u)]) - inside
        inside |= new
        frontier = new
    return sorted(inside)


metros, used = {}, set()
old = gpd.read_file(mexico.ZONES)
for city in C.MX_CORES:
    z = sorted(old[old.city == city].code)
    metros[city] = dict(core=C.MX_CORES[city], members=z, original=True, display=city.replace("Mexico", "México"))
    used |= set(z)

for cand, j in jobs.items():
    if cand in used or tot.employed.get(cand, 0) < MIN_CORE_WORKERS:
        continue
    to_core = od[od.d == cand].groupby("o").flow.sum()
    share = (to_core / share_tot.reindex(to_core.index)).fillna(0)
    z = contiguous(sorted(set(share[share >= C.THRESHOLD].index) | {cand}), [cand])
    if len(z) < MIN_ZONES or len(set(z) & used) / len(z) >= MAX_OVERLAP:
        continue
    z = [c for c in z if c not in used]
    if len(z) < MIN_ZONES:
        continue
    display = str(names.get(cand, cand))
    key = unicodedata.normalize("NFKD", display).encode("ascii", "ignore").decode()
    if key in metros:
        key = f"{key} ({cand[:2]})"
    metros[key] = dict(core=[cand], members=z, original=False, display=display, jobs=float(j))
    used |= set(z)

(C.MEXICO / "metros_ext.json").write_text(json.dumps(metros, indent=1, ensure_ascii=False), encoding="utf-8")

# zones and flows of all metros
rows, zones = [], []
for city, m in metros.items():
    z = m["members"]
    rows.append(od[od.o.isin(z) & od.d.isin(z)].assign(city=city))
    zones.append(pd.DataFrame({"city": city, "code": z, "core": [c in m["core"] for c in z],
                               "population": tot.population.reindex(z).values,
                               "workers": tot.employed_known_place.reindex(z).values,
                               "name": names.reindex(z).values}))
zs = pd.concat(zones)
pd.concat(rows).to_csv(mexico.FLOWS_EXT, index=False)
old_geo = old.set_index("code").geometry.to_crs(C.CRS_MX)
geo = bnd.geometry.copy()
geo = pd.concat([geo[~geo.index.isin(old_geo.index)], old_geo])     # the 5 original metros: same polygons
g = gpd.GeoDataFrame(zs.join(geo.rename("geometry"), on="code"), geometry="geometry", crs=C.CRS_MX)
miss = g[g.geometry.isna()]
if len(miss):
    print("no boundary:", miss[["city", "code", "name"]].values.tolist())
g = g.dropna(subset=["geometry"]).to_crs(4326)
g.to_file(mexico.ZONES_EXT, driver="GPKG")
print(len(metros), "metros,", len(g), "municipalities")
for k, m in metros.items():
    print(f"{k:32s} {len(m['members']):3d} {'orig' if m['original'] else ''}")
