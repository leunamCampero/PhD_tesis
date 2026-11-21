"""
Step 8 - GW transfer as initialisation of the GA (Problem 1 on the original target network).

For Lyon and Strasbourg and every budget fraction beta, the GA of Problem 1 is run with its initial
population built around the GW-transferred design of step 6 ("Transfer", CC clustering): the transferred
individual and noisy copies of it, exactly as the greedy-seeded GA of step 5 is built around the greedy
individual. No other setting changes (same seed, population, generations, operators).
It is compared with the two GAs already run in step 5 (their histories are read, not re-run):
  random init   paper-like GA from a random population   (results/05_runs_random_init/)
  greedy init   population around the target-only greedy  (results/05_runs/)

Outputs  results/08_runs/<city>_GA_GW_<beta>.npz     design, convergence, run time
         results/08_gw_seeded.csv                    one line per (city, beta, initialisation)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cyclenet import config as C  # noqa: E402
from cyclenet.utils import log  # noqa: E402

OUT = C.RESULTS / "08_runs"
TOL = 0.005          # "reaches the quality": within 0.5 % (relative) of the best final value of the three GAs;
                     # also reported: time to reach the final value of the random-population GA


def run_job(city, beta, pop, generations):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from cyclenet import ga
    from cyclenet.network import Network

    net = Network(city)
    prob = ga.original_problem(net, beta * net.B_max)
    dos_tr = np.load(C.RESULTS / "06_runs" / f"{city}_Transfer_{beta:g}.npz")["dos"]
    base = prob.genes_from_levels(dos_tr, np.random.default_rng(C.SEED))
    res = ga.run_ga(prob, pop=pop, generations=generations, base=base)
    np.savez_compressed(OUT / f"{city}_GA_GW_{beta:g}.npz", dos=res["best_levels"], history=res["history"],
                        times=res["times"])
    return city, beta


def summarise():
    rows = []
    for city in C.TARGETS:
        E0 = None
        for beta in C.BUDGET_FRACTIONS:
            runs = {"Random init": C.RESULTS / "05_runs_random_init" / f"{city}_GA_{beta:g}.npz",
                    "Greedy init": C.RESULTS / "05_runs" / f"{city}_GA_{beta:g}.npz",
                    "GW-transfer init": OUT / f"{city}_GA_GW_{beta:g}.npz"}
            d = {k: np.load(v) for k, v in runs.items()}
            if E0 is None:
                from cyclenet.network import Network
                E0 = Network(city).base.exposure
            best = min(float(x["history"][-1]) for x in d.values()) / E0
            rnd = float(d["Random init"]["history"][-1]) / E0     # quality of the paper-like GA after 60 gens
            for k, x in d.items():
                h, t = x["history"] / E0, x["times"]
                hit = np.flatnonzero(h <= best * (1 + TOL))
                hr = np.flatnonzero(h <= rnd)
                rows.append(dict(city=city, beta=beta, init=k, E_gen0=h[0], E_final=h[-1], best_of_three=best,
                                 gen_to_target=int(hit[0]) if len(hit) else np.nan,
                                 time_to_target=float(t[hit[0]]) if len(hit) else np.nan,
                                 random_final=rnd, gen_to_random_final=int(hr[0]) if len(hr) else np.nan,
                                 time_to_random_final=float(t[hr[0]]) if len(hr) else np.nan,
                                 seconds=float(t[-1])))
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "08_gw_seeded.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=C.GA_POP)
    ap.add_argument("--generations", type=int, default=C.GA_GENERATIONS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary_only:
        jobs = [(c, b) for c in C.TARGETS for b in C.BUDGET_FRACTIONS]
        with ProcessPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(run_job, c, b, a.pop, a.generations) for c, b in jobs]):
                c, b = f.result()
                log(f"{c:10s} beta {b:.4f} GW-seeded GA done")
    df = summarise()
    log("\n" + df.round(4).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
