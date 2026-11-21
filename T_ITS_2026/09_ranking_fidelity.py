"""
Step 9 - Does the clustered model rank intervention strategies like the original network?

Matching the baseline exposure (Fig. 4) does not show that the clustered model orders designs correctly.
For Lyon and Strasbourg, both clusterings (CC, k-means) and every budget fraction beta, N_DESIGNS
budget-feasible designs are drawn on the clustered objects (decoded GA individuals: the greedy individual
with key noise of increasing amplitude, from small perturbations to random keys; the same individuals for
CC and k-means up to the candidate set). Each design is evaluated
  - on the clustered model:            E^clust(w~) / E^clust(w~0)       (what the GA-Cluster optimises)
  - on the original network, lifted:   E^orig(lift(w~)) / E^orig(w0)    (the truth)
and the two are compared by Kendall's tau within each budget (the ranking the GA relies on), the share of
correctly ordered pairs, and the mean absolute prediction error.

Outputs  results/09_designs.csv   one line per design;   results/09_ranking.csv   summary
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cyclenet import config as C  # noqa: E402
from cyclenet.utils import log  # noqa: E402

N_DESIGNS = 40


def job(city, method):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from cyclenet import ga
    from cyclenet.clustered import ClusteredNetwork
    from cyclenet.network import Network

    net = Network(city)
    cn = ClusteredNetwork(net, np.load(C.RESULTS / f"03_labels_{city}_{method}.npy"))
    rows = []
    for beta in C.BUDGET_FRACTIONS:
        prob = ga.clustered_problem(cn, beta * net.B_max)
        rng = np.random.default_rng(C.SEED)
        sig = np.geomspace(0.002, 1.0, N_DESIGNS)
        for j, s in enumerate(sig):
            g = prob.greedy_genes(rng, noise=s)
            flip = rng.random(prob.n) < min(0.5, s)
            g[prob.n:][flip] = 1.0 - g[prob.n:][flip]
            lv, _ = prob.decode(g)
            pred = cn.evaluate(lv)["exposure"] / cn.base["exposure"]
            real = net.evaluate(cn.lift(lv)).exposure / net.base.exposure
            rows.append(dict(city=city, method=method, beta=beta, design=j, noise=s, predicted=pred, real=real))
    return rows


def main():
    jobs = [(c, m) for c in C.TARGETS for m in ("CC", "kmeans")]
    with ProcessPoolExecutor(len(jobs)) as ex:
        rows = sum(ex.map(job, *zip(*jobs)), [])
    d = pd.DataFrame(rows)
    d.to_csv(C.RESULTS / "09_designs.csv", index=False)
    out = []
    for (c, m), g in d.groupby(["city", "method"]):
        taus, pairs = [], []
        for _, gb in g.groupby("beta"):
            taus.append(kendalltau(gb.predicted, gb.real)[0])
            p, r = gb.predicted.values, gb.real.values
            i, j = np.triu_indices(len(p), 1)
            pairs.append(np.mean(np.sign(p[i] - p[j]) == np.sign(r[i] - r[j])))
        out.append(dict(city=c, method=m, kendall_tau_within_beta=np.mean(taus), min_tau=np.min(taus),
                        pairs_correct=np.mean(pairs), spearman_all=spearmanr(g.predicted, g.real)[0],
                        mae=np.mean(np.abs(g.predicted - g.real)), max_err=np.max(np.abs(g.predicted - g.real))))
    s = pd.DataFrame(out)
    s.to_csv(C.RESULTS / "09_ranking.csv", index=False)
    log("\n" + s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
