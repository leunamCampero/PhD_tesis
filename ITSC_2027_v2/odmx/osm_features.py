"""OpenStreetMap features per zone, extracted from Geofabrik .osm.pbf files with GDAL.

The same tag groups are used in France and in Mexico.  For each study area we read the points,
polygons and roads inside its bounding box, classify them into a few groups (POIs, buildings,
land use, roads) and sum them per zone.  Buildings tagged only ``building=yes`` take the class of
the land-use polygon that contains them (residential / non-residential), because the type tag is
missing for most buildings in both countries.
"""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

from . import config as C

OSMCONF = C.DATA / "osmconf_odmx.ini"
_ATTR = {
    "points": "name,amenity,shop,office,tourism,leisure,healthcare,craft,public_transport,railway,highway",
    "lines": "highway",
    "multipolygons": "type,amenity,building,landuse,leisure,office,shop,tourism,healthcare,craft",
}


def write_osmconf():
    """GDAL OSM-driver configuration: the default one with the tags we need as columns."""
    src = (C.DATA / "osmconf_odmx.ini")
    sections = []
    for layer in ["points", "lines", "multipolygons", "multilinestrings", "other_relations"]:
        attrs = _ATTR.get(layer, "name,type")
        sections.append(f"[{layer}]\nosm_id=yes\nosm_version=no\nosm_timestamp=no\nosm_uid=no\nosm_user=no\n"
                        f"osm_changeset=no\nattributes={attrs}\n"
                        "ignore=created_by,converted_by,source,time,ele,note,todo,openGeoDB:,fixme,FIXME\n")
    head = ("[general]\nclosed_ways_are_polygons=aeroway,amenity,boundary,building,craft,geological,historic,"
            "landuse,leisure,military,natural,office,place,shop,sport,tourism,healthcare\n")
    src.write_text(head + "\n".join(sections))
    os.environ["OSM_CONFIG_FILE"] = str(src)
    os.environ.setdefault("OSM_MAX_TMPFILE_SIZE", "4000")
    return src


RES_BUILDINGS = {"house", "residential", "apartments", "detached", "semidetached_house", "terrace",
                 "bungalow", "dormitory", "farm", "cabin", "static_caravan", "hut"}
NONRES_BUILDINGS = {"commercial", "industrial", "office", "retail", "warehouse", "school", "university",
                    "college", "hospital", "public", "civic", "government", "supermarket", "kindergarten",
                    "manufacture", "factory", "hotel", "train_station", "transportation", "sports_hall",
                    "church", "cathedral", "mosque", "temple", "chapel", "service", "kiosk", "stadium",
                    "barn", "farm_auxiliary", "hangar", "fire_station", "clinic", "museum", "parking"}
EDU = {"school", "university", "college", "kindergarten", "childcare", "language_school", "driving_school"}
HEALTH = {"hospital", "clinic", "doctors", "dentist", "pharmacy", "veterinary", "nursing_home"}
FOOD = {"restaurant", "cafe", "fast_food", "bar", "pub", "food_court", "ice_cream", "biergarten"}
CIVIC = {"townhall", "post_office", "police", "courthouse", "library", "community_centre", "public_building",
         "social_facility", "bank", "marketplace", "fire_station", "place_of_worship", "theatre", "cinema",
         "arts_centre", "bus_station"}
MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link",
         "primary_link", "secondary_link", "tertiary_link"}
MINOR = {"residential", "unclassified", "living_street"}

POI_GROUPS = ["poi_edu", "poi_health", "poi_food", "poi_civic", "poi_amenity_other", "poi_shop",
              "poi_office", "poi_leisure", "poi_transit"]
FEATURES = POI_GROUPS + ["bld_n", "bld_res_area", "bld_nonres_area", "bld_unk_area",
                         "lu_res_area", "lu_com_area", "lu_ind_area", "road_major_km", "road_minor_km"]


def _poi_group(df):
    def col(name):
        return df[name] if name in df else pd.Series(pd.NA, index=df.index, dtype="object")
    a = col("amenity")
    g = pd.Series(pd.NA, index=df.index, dtype="object")
    tr = (col("public_transport").isin(["station", "stop_position", "platform"])
          | (col("railway") == "station").fillna(False) | (col("highway") == "bus_stop").fillna(False))
    g[tr] = "poi_transit"
    g[col("leisure").notna() | col("tourism").notna()] = "poi_leisure"
    g[col("office").notna() | col("craft").notna()] = "poi_office"
    g[col("shop").notna()] = "poi_shop"
    g[a.notna()] = "poi_amenity_other"
    g[a.isin(CIVIC)] = "poi_civic"
    g[a.isin(FOOD)] = "poi_food"
    g[a.isin(HEALTH) | col("healthcare").notna()] = "poi_health"
    g[a.isin(EDU)] = "poi_edu"
    return g


def extract(pbf, bbox, crs, out):
    """Read the OSM objects inside bbox (lon/lat) and write one row per object: kind, x, y, size."""
    write_osmconf()
    rows = []
    pts = pyogrio.read_dataframe(pbf, layer="points", bbox=bbox,
                                 columns=_ATTR["points"].split(","))
    pts = pts[pts.drop(columns=["geometry", "name"]).notna().any(axis=1)]
    pts["kind"] = _poi_group(pts)
    pts = pts.dropna(subset=["kind"]).to_crs(crs)
    rows.append(pd.DataFrame({"kind": pts.kind, "x": pts.geometry.x, "y": pts.geometry.y, "size": 1.0}))

    pol = pyogrio.read_dataframe(pbf, layer="multipolygons", bbox=bbox,
                                 columns=_ATTR["multipolygons"].split(","))
    pol = pol.to_crs(crs)
    pol = pol[pol.geometry.notna()]
    area = pol.geometry.area.values
    cen = pol.geometry.representative_point()
    pol["x"], pol["y"], pol["area"] = cen.x.values, cen.y.values, area
    b = pol[pol.building.notna()]
    bk = np.where(b.building.isin(RES_BUILDINGS), "bld_res",
                  np.where(b.building.isin(NONRES_BUILDINGS), "bld_nonres", "bld_unk"))
    rows.append(pd.DataFrame({"kind": bk, "x": b.x, "y": b.y, "size": b.area}))
    lu = pol[pol.building.isna() & pol.landuse.isin(["residential", "commercial", "retail", "industrial"])]
    lk = lu.landuse.map({"residential": "lu_res", "commercial": "lu_com", "retail": "lu_com",
                         "industrial": "lu_ind"})
    rows.append(pd.DataFrame({"kind": lk, "x": lu.x, "y": lu.y, "size": lu.area}))
    poi = pol[pol.building.isna() | pol.amenity.notna() | pol.shop.notna()].copy()
    poi["kind"] = _poi_group(poi)
    poi = poi.dropna(subset=["kind"])
    rows.append(pd.DataFrame({"kind": poi.kind, "x": poi.x, "y": poi.y, "size": 1.0}))
    # land-use polygons kept with geometry to classify untyped buildings
    lu[["landuse", "geometry"]].to_file(str(out).replace(".csv.gz", "_landuse.gpkg"), driver="GPKG")

    lin = pyogrio.read_dataframe(pbf, layer="lines", bbox=bbox, columns=["highway"],
                                 where="highway IS NOT NULL")
    lin = lin[lin.highway.isin(MAJOR | MINOR)].to_crs(crs)
    mid = lin.geometry.interpolate(0.5, normalized=True)
    rows.append(pd.DataFrame({"kind": np.where(lin.highway.isin(MAJOR), "road_major", "road_minor"),
                              "x": mid.x.values, "y": mid.y.values, "size": lin.geometry.length.values}))
    obj = pd.concat(rows, ignore_index=True)
    obj.to_csv(out, index=False)
    return obj


def classify_untyped(obj, landuse_path):
    """Untyped buildings inside residential land use -> residential, inside commercial/industrial -> non-res."""
    lu = gpd.read_file(landuse_path)
    unk = obj.kind == "bld_unk"
    if unk.sum() == 0 or len(lu) == 0:
        return obj
    pts = gpd.GeoDataFrame(obj.loc[unk, []], geometry=gpd.points_from_xy(obj.x[unk], obj.y[unk]), crs=lu.crs)
    j = gpd.sjoin(pts, lu, predicate="within", how="left")
    j = j[~j.index.duplicated()]
    lab = j.landuse.map({"residential": "bld_res", "commercial": "bld_nonres", "retail": "bld_nonres",
                         "industrial": "bld_nonres"})
    obj = obj.copy()
    obj.loc[lab.dropna().index, "kind"] = lab.dropna()
    return obj


def aggregate(obj, zones, key="code"):
    """Sum objects per zone (zones: GeoDataFrame in the same metric CRS)."""
    pts = gpd.GeoDataFrame(obj, geometry=gpd.points_from_xy(obj.x, obj.y), crs=zones.crs)
    j = gpd.sjoin(pts, zones[[key, "geometry"]], predicate="within", how="inner")
    j = j[~j.index.duplicated()]
    out = pd.DataFrame(index=zones[key])
    for kind, g in j.groupby("kind"):
        s = g.groupby(key)["size"]
        if kind.startswith("poi"):
            out[kind] = s.size()
        elif kind.startswith("bld"):
            out[kind + "_area"] = s.sum()
        elif kind.startswith("lu"):
            out[kind + "_area"] = s.sum()
        else:
            out[kind + "_km"] = s.sum() / 1000
    out["bld_n"] = j[j.kind.str.startswith("bld")].groupby(key).size()
    # building-weighted centroid of each zone (where people live / work), fallback: polygon centroid
    b = j[j.kind.str.startswith("bld")]
    w = b.groupby(key).apply(lambda g: pd.Series({"cx": np.average(g.x, weights=g["size"] + 1),
                                                  "cy": np.average(g.y, weights=g["size"] + 1)}))
    out = out.join(w)
    for f in FEATURES:
        if f not in out:
            out[f] = 0.0
    out[FEATURES] = out[FEATURES].fillna(0.0)
    cen = zones.set_index(key).geometry.representative_point()
    out["cx"] = out.cx.fillna(cen.x)
    out["cy"] = out.cy.fillna(cen.y)
    return out.reset_index().rename(columns={"index": key})
