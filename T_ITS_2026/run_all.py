"""Run every step of this project, in order.

    python run_all.py                 # all steps
    python run_all.py --list          # show the steps and their run times
    python run_all.py --from 3        # start at step 3 (outputs of the earlier steps must exist)
    python run_all.py --only 4        # run a single step
    python run_all.py --skip 5 tests  # skip some steps

Run it from the activated conda environment (cycling-ecc). It stops at the first step that fails.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (step id, command, what it does, approximate run time)
STEPS = [
    ('1', ['python', '01_prepare_networks.py'],
     "networks, demand, today's exposure (Fig. 1)", '~30 s'),
    ('2', ['python', '02_toy_example.py'],
     'toy example (Fig. 2)', '~5 s'),
    ('3', ['python', '03_clustering.py'],
     'k-means vs CC-Algorithm (Figs. 4-5)', '~10 min'),
    ('4', ['python', '04_compare_networks.py'],
     'GW and kernel distances to Grenoble', '~20 min'),
    ('5', ['python', '05_optimisation.py'],
     'GA / GA-Cluster runs (Problems 1-2)', '~35 min on 7 cores'),
    ('5r', ['python', '05_optimisation.py', '--random-init'],
     'GA from a random population (Fig. 7)', '~25 min'),
    ('6', ['python', '06_transfer.py'],
     'GW transfer of the Grenoble strategy (Problem 3)', '~30 s'),
    ('7', ['python', '07_figures.py'],
     'all figures and summary table', '~2 min'),
    ('8', ['python', '08_gw_seeded_ga.py'],
     'GA initialised with the GW-transferred design (Fig. 11)', '~30 min on 7 cores'),
    ('9', ['python', '09_ranking_fidelity.py'],
     'ranking fidelity of the clustered model, CC vs k-means (Fig. 10)', '~10 min'),
    ('10', ['python', '10_extra_figures.py'],
     'Figs. 10-11', '~30 s'),
    ('tests', ['python', 'tests/run_tests.py'],
     'unit tests', '~3 min'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="only list the steps")
    ap.add_argument("--from", dest="start", help="first step to run")
    ap.add_argument("--only", help="run only this step")
    ap.add_argument("--skip", nargs="*", default=[], help="steps to skip")
    a = ap.parse_args()
    ids = [s[0] for s in STEPS]
    for x in [a.start, a.only, *a.skip]:
        if x is not None and x not in ids:
            ap.error(f"unknown step {x!r}; steps are {ids}")
    todo = STEPS
    if a.start:
        todo = todo[ids.index(a.start):]
    if a.only:
        todo = [s for s in STEPS if s[0] == a.only]
    todo = [s for s in todo if s[0] not in a.skip]
    if a.list:
        for sid, cmd, what, rt in STEPS:
            print(f"{sid:>6}  {' '.join(cmd[-1:] if 'nbconvert' in cmd else cmd):45s} {what}  ({rt})")
        return
    t_all = time.time()
    for sid, cmd, what, rt in todo:
        print(f"\n=== step {sid}: {what}  (expected {rt})", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable if c == "python" else c for c in cmd], cwd=HERE)
        if r.returncode != 0:
            sys.exit(f"step {sid} failed (exit code {r.returncode}); fix it and resume with --from {sid}")
        print(f"=== step {sid} done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nall steps done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
