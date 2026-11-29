"""Run the whole project: MLCC phases (map), the five notebooks, then compile the paper and the slides.

    python run_all.py            # everything (~10 min)
    python run_all.py --list     # show the steps
    python run_all.py --from nb  # resume from a step
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("baac", ["python", "-c", "import sys; sys.path.insert(0, '.'); from welfare import data; data.build_baac_grenoble()"],
     "extract Grenoble crashes from the national BAAC files (only if data/.../raw_baac_national exists)", "~1 min"),
    ("mlcc", ["python", "tools/mlcc_phases.py"], "order and year of every street upgrade (needs ../../Backup)", "~5 min"),
    ("nb", ["python", "tools/execute_notebooks.py"], "notebooks 01-05: results/, figures/, paper/values.tex", "~4 min"),
    ("paper", ["pdflatex", "-interaction=nonstopmode", "welfare_cycling_itsc2027.tex"], "compile paper/ (twice)", "~20 s"),
    ("slides", ["pdflatex", "-interaction=nonstopmode", "welfare_cycling_slides.tex"], "compile slides/ (twice)", "~20 s"),
]


def main():
    args = sys.argv[1:]
    if "--list" in args:
        for sid, _, what, t in STEPS:
            print(f"{sid:>7}  {what}  ({t})")
        return
    start = args[args.index("--from") + 1] if "--from" in args else STEPS[0][0]
    todo = STEPS[[s[0] for s in STEPS].index(start):]
    for sid, cmd, what, t in todo:
        if sid == "baac" and not (HERE / "data" / "Road_safety_and_car_accidents" / "raw_baac_national").exists():
            print("=== baac: national files not present, using the shipped Grenoble extract")
            continue
        if sid in ("paper", "slides") and shutil.which("pdflatex") is None:
            print(f"=== {sid}: pdflatex not found, skipped")
            continue
        print(f"\n=== {sid}: {what}  (expected {t})", flush=True)
        t0 = time.time()
        cwd = HERE / sid if sid in ("paper", "slides") else HERE
        exe = [sys.executable if c == "python" else c for c in cmd]
        for _ in range(2 if sid in ("paper", "slides") else 1):
            r = subprocess.run(exe, cwd=cwd, stdout=subprocess.DEVNULL if sid in ("paper", "slides") else None)
        if r.returncode != 0:
            sys.exit(f"step {sid} failed (exit code {r.returncode}); fix it and resume with --from {sid}")
        print(f"=== {sid} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
