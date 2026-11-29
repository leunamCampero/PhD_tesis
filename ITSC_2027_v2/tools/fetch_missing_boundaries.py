"""Five ZMVM municipalities whose OSM relation is not closed in the Geofabrik extract (GDAL drops them):
download the relations from Overpass and polygonize their outer ways (gaps < 200 m are snapped)."""
import sys, json; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import requests, geopandas as gpd
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union, linemerge
from odmx import config as C
MISSING = ["15044", "15065", "15075", "15104", "15109"]
q = '[out:json][timeout:120];rel["INEGI:MUNID"~"^(' + "|".join(MISSING) + ')$"];out geom;'
js = requests.post("https://maps.mail.ru/osm/tools/overpass/api/interpreter", data={"data": q},
                   headers={"User-Agent": "od-research-script/0.1"}, timeout=300).json()
rows = []
for el in js["elements"]:
    code = el["tags"]["INEGI:MUNID"]
    lines = [LineString([(p["lon"], p["lat"]) for p in m["geometry"]]) for m in el["members"]
             if m["type"] == "way" and m.get("role") in ("outer", "") and len(m.get("geometry", [])) > 1]
    merged = unary_union(lines)
    polys = list(polygonize(merged))
    if not polys:   # close small gaps
        polys = [unary_union(lines).buffer(0.002).buffer(-0.002)]
        polys = [p for p in polys if p.area > 0]
    g = unary_union(polys)
    print(code, el["tags"].get("name"), len(lines), g.geom_type, round(g.area * 1e4, 1))
    rows.append({"code": code, "name": el["tags"].get("name"), "geometry": g})
gpd.GeoDataFrame(rows, crs=4326).to_file(C.MEXICO / "overpass_missing_municipalities.gpkg", driver="GPKG")
