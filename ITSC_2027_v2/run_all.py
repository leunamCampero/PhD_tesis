"""Run the whole study.   python run_all.py [--list] [--from STEP]

Steps (each one only needs the outputs of the previous ones):
  download  OSM extracts + INEGI microdata (3.5 GB)              tools/download_raw.sh
  france    INSEE flows -> study areas, geo.api contours, pruning   tools/step_france.py, step_france_prune.py
  mexico    census + EOD OD tables, metros, boundaries             tools/step_mexico_census.py, fetch_missing_boundaries.py, step_mexico_areas.py
  osm       OSM features per zone (both countries, ~2 h)           tools/step_osm_france.py, step_osm_mexico.py
  models    every experiment (~3 h with 6 parallel processes)      tools/run_experiments.py
  notebooks execute notebooks 01-04 (figures, tables, values.tex)   tools/execute_notebooks.py
  latex     paper and slides PDFs                                   pdflatex
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STEPS = {
    "download": [["bash", "tools/download_raw.sh"]],
    "france": [[PY, "tools/step_france.py"], [PY, "tools/step_france_prune.py"]],
    "mexico": [[PY, "tools/step_mexico_census.py"], [PY, "tools/probe_mx_admin.py"],
               [PY, "tools/fetch_missing_boundaries.py"], [PY, "tools/step_mexico_areas.py"]],
    "osm": [[PY, "tools/step_osm_france.py"], [PY, "tools/step_osm_mexico.py"]],
    "models": [  # one process per model group; run them in parallel by hand to save time
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "mx_lomo", "--models=gravity,radiation", "--tag=classic"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "mx_lomo", "--models=dg", "--tag=dg"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "mx_lomo", "--models=gbm", "--tag=gbm"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "--models=gat", "--tag=gat"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "mx_lomo", "--models=ours", "--tag=ours"],
        [PY, "tools/run_experiments.py", "mx_zero", "--models=ours_all", "--tag=oursall"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "--models=gbm_ms", "--tag=gbmms"],
        [PY, "tools/run_experiments.py", "fr_loco", "mx_zero", "mx_eod", "--models=dg_ms", "--tag=dgms"],
        [PY, "tools/run_experiments.py", "fr_ablation", "--tag=abl"],
    ] + [[PY, "tools/run_experiments.py", "fr_scale", f"--variants={v}", f"--tag=v{v}"] for v in range(7)],
    "notebooks": [[PY, "tools/execute_notebooks.py"]],
    "latex": [["pdflatex", "-interaction=nonstopmode", "od_mexico_methodology.tex"]] * 2
             + [["pdflatex", "-interaction=nonstopmode", "od_mexico_slides.tex"]] * 2,
}
CWD = {"latex": None}

if "--list" in sys.argv:
    print(__doc__)
    sys.exit()
start = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else "download"
names = list(STEPS)
for name in names[names.index(start):]:
    for cmd in STEPS[name]:
        cwd = ROOT
        if name == "latex":
            cwd = ROOT / ("paper" if "methodology" in cmd[-1] else "slides")
        print(">>", name, " ".join(map(str, cmd)), flush=True)
        subprocess.run(cmd, cwd=cwd, check=True)
