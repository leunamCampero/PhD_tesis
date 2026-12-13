"""Select the extended set of French study areas (rule fixed before any model is run).

Candidate cores = communes ranked by the number of jobs they receive (INSEE 2023 flows; Paris, Lyon and
Marseille as their arrondissements).  Going down the ranking, a core is accepted when
  * it is not already inside an accepted area (e.g. a Paris suburb),
  * its 15 % area (same rule as the 11 original areas) shares < 10 % of its communes with accepted areas,
  * the area has at least 8 communes, all in mainland France (no Corsica / overseas),
  * the core has at least 10,000 employed residents (excludes job-only poles such as Roissy airport).
The 11 original areas are accepted first, with their original cores.  Output: data/France/areas_ext.json
"""
import json
import sys
import unicodedata

sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import pandas as pd

from odmx import config as C, france

N_AREAS = 60
MIN_ZONES = 8
MAX_OVERLAP = 0.10
MIN_CORE_WORKERS = 10_000

DEP_REGION = {}
for reg, deps in {
    "alsace": "67 68", "aquitaine": "24 33 40 47 64", "auvergne": "03 15 43 63",
    "basse-normandie": "14 50 61", "bourgogne": "21 58 71 89", "bretagne": "22 29 35 56",
    "centre": "18 28 36 37 41 45", "champagne-ardenne": "08 10 51 52", "franche-comte": "25 39 70 90",
    "haute-normandie": "27 76", "ile-de-france": "75 77 78 91 92 93 94 95",
    "languedoc-roussillon": "11 30 34 48 66", "limousin": "19 23 87", "lorraine": "54 55 57 88",
    "midi-pyrenees": "09 12 31 32 46 65 81 82", "nord-pas-de-calais": "59 62",
    "pays-de-la-loire": "44 49 53 72 85", "picardie": "02 60 80", "poitou-charentes": "16 17 79 86",
    "provence-alpes-cote-d-azur": "04 05 06 13 83 84", "rhone-alpes": "01 07 26 38 42 69 73 74"}.items():
    for d in deps.split():
        DEP_REGION[d] = reg

MULTI = {"75056": [f"751{i:02d}" for i in range(1, 21)], "69123": [f"6938{i}" for i in range(1, 10)],
         "13055": [f"132{i:02d}" for i in range(1, 17)]}
NAMES = {"13055": "Marseille"}

d = france._read_raw()
d = d[d.o.str[:2].isin(DEP_REGION) & d.d.str[:2].isin(DEP_REGION)]
jobs = d.groupby("d").flow.sum()
residents = d.groupby("o").flow.sum()
names = d.drop_duplicates("d").set_index("d").d_name

# arrondissements -> one candidate per city
arr = {c: k for k, v in MULTI.items() for c in v}
jobs_c = jobs.groupby(lambda c: arr.get(c, c)).sum().sort_values(ascending=False)

areas, used = {}, set()
for city, core in C.FR_CORES.items():
    z = france.study_area(d, core)
    areas[city] = dict(core=core, region=DEP_REGION[core[0][:2]], n=len(z), original=True)
    used |= set(z)

for cand, j in jobs_c.items():
    if len(areas) >= N_AREAS:
        break
    core = MULTI.get(cand, [cand])
    if set(core) & used:
        continue
    if residents.reindex(core).sum() < MIN_CORE_WORKERS:
        continue
    z = france.study_area(d, core)
    if len(z) < MIN_ZONES:
        continue
    if len(set(z) & used) / len(z) >= MAX_OVERLAP:
        continue
    display = NAMES.get(cand, names.get(cand, cand))
    key = unicodedata.normalize("NFKD", display).encode("ascii", "ignore").decode()
    areas[key] = dict(core=core, region=DEP_REGION[core[0][:2]], n=len(z), original=False, jobs=float(j),
                      display=display)
    used |= set(z)

out = C.FRANCE / "areas_ext.json"
out.write_text(json.dumps(areas, indent=1, ensure_ascii=False), encoding="utf-8")
print(len(areas), "areas")
for k, v in areas.items():
    print(f"{k:28s} {v['region']:28s} {v['n']:4d} {'orig' if v['original'] else ''}")
