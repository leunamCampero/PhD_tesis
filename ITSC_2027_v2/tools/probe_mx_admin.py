import sys, os; sys.path.insert(0, __file__.rsplit("tools", 1)[0])
os.environ["OSM_CONFIG_FILE"] = ""
import pyogrio
from odmx import config as C
df = pyogrio.read_dataframe(str(C.RAW_OSM / "mexico-latest.osm.pbf"), layer="multipolygons",
      bbox=(-104.6, 18.3, -97.4, 26.3), where="boundary = 'administrative' AND admin_level IN ('4','6')",
      columns=["name", "admin_level", "boundary", "other_tags"])
df.to_file(C.MEXICO / "osm_admin_4_6_central_mexico.gpkg", driver="GPKG")
print(len(df), df.admin_level.value_counts().to_dict())
print(df[df.admin_level == "6"].head(5).other_tags.tolist())
