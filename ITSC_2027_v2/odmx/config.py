"""Paths, study areas and settings of the OD-prediction study (France -> Mexico)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                 # ITSC_2027_v2/
DATA = ROOT / "data"
RAW_OSM = DATA / "raw_osm_pbf"                             # Geofabrik extracts (not in git)
RAW_INEGI = DATA / "raw_inegi"                             # INEGI zips (not in git)
FRANCE = DATA / "France"
MEXICO = DATA / "Mexico"
OSM = DATA / "osm_features"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _p in (FRANCE, MEXICO, OSM, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# INSEE home-work flows 2023 (commune -> commune, employed residents 15+), kept outside the package
INSEE_FLOWS_RAW = ROOT.parents[1] / "base-flux-mobilite-domicile-lieu-travail-2023.csv"

# A study area = the core commune(s) + every commune that sends >= THRESHOLD of its employed
# residents to the core.  Same rule in both countries (it mirrors INSEE's "aire d'attraction" rule).
THRESHOLD = 0.15

FR_CORES = {
    "Angers": ["49007"], "Annecy": ["74010"], "Bordeaux": ["33063"], "Chambery": ["73065"],
    "Grenoble": ["38185"], "Lyon": [f"6938{i}" for i in range(1, 10)], "Nantes": ["44109"],
    "Paris": [f"751{i:02d}" for i in range(1, 21)], "Rennes": ["35238"],
    "Strasbourg": ["67482"], "Tours": ["37261"],
}
FR_REGION_PBF = {   # Geofabrik extract that contains each area
    "Angers": "pays-de-la-loire", "Nantes": "pays-de-la-loire", "Annecy": "rhone-alpes",
    "Chambery": "rhone-alpes", "Grenoble": "rhone-alpes", "Lyon": "rhone-alpes",
    "Bordeaux": "aquitaine", "Paris": "ile-de-france", "Rennes": "bretagne",
    "Strasbourg": "alsace", "Tours": "centre",
}

# Mexican metros: core municipality(ies) as 5-digit INEGI codes (state 2 + municipality 3)
MX_CORES = {
    "Valle de Mexico": [f"09{m:03d}" for m in range(2, 18)],   # the 16 alcaldias of CDMX
    "Guadalajara": ["14039"], "Monterrey": ["19039"], "Puebla": ["21114"], "Toluca": ["15106"],
}
MX_STATES = {"09": "cdmx", "13": "hgo", "14": "jal", "15": "mex", "19": "nl", "21": "pue", "29": "tlax"}
MX_METRO_STATES = {"Valle de Mexico": ["09", "15", "13"], "Guadalajara": ["14"], "Monterrey": ["19"],
                   "Puebla": ["21", "29"], "Toluca": ["15"]}

FR_CITIES = list(FR_CORES)
MX_CITIES = list(MX_CORES)
CRS_FR = 2154        # Lambert-93 (metres)
CRS_MX = 6372        # Mexico ITRF2008 / LCC (metres)
SEED = 0
