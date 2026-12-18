"""Shared helpers: loading step-1 outputs, baseline designs, scoring."""
import json

import numpy as np

from . import config as C
from .evaluator import load_projects


def load_json(name):
    return json.loads((C.RESULTS / name).read_text())


def save_json(obj, name):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    (C.RESULTS / name).write_text(json.dumps(obj, indent=1, default=conv))


def context():
    """Projects, twin summary, feature scales, random reference designs."""
    projects = load_projects()
    twin = load_json("01_twin.json")
    scales = load_json("01_scales.json")
    rnd = np.load(C.RESULTS / "01_random_designs.npz")
    return projects, twin, scales, rnd["designs"]


def knapsack_by_score(cost, score, budget):
    """Fund projects by decreasing score / cost while the budget allows (heuristic design)."""
    sel, left = np.zeros(len(cost), bool), budget
    for j in np.argsort(-np.asarray(score) / cost, kind="stable"):
        if cost[j] <= left:
            sel[j] = True
            left -= cost[j]
    return sel


def greedy_oracle(evaluator, utility, cost, budget, verbose=False):
    """Myopic oracle: add, one at a time, the project with the largest gain in TRUE utility.

    Needs the stakeholder's utility function (not available in practice): a strong reference.
    """
    sel, left = np.zeros(len(cost), bool), budget
    u_now = float(utility(evaluator([sel]))[0])
    while True:
        cand = np.flatnonzero(~sel & (cost <= left))
        if cand.size == 0:
            return sel
        trial = []
        for j in cand:
            s = sel.copy()
            s[j] = True
            trial.append(s)
        u = utility(evaluator(trial))
        j = cand[int(np.argmax(u))]
        sel[j] = True
        left -= cost[j]
        if verbose:
            print(f"    + project {j:2d}  U {u.max():+.3f} (was {u_now:+.3f})", flush=True)
        u_now = float(u.max())


def best_known(evaluator, utility):
    """Best design for ``utility`` among ALL designs simulated so far (cache), and its utility."""
    keys = list(evaluator.cache)
    u = utility([evaluator.cache[k] for k in keys])
    i = int(np.argmax(u))
    return np.frombuffer(keys[i], dtype=bool).copy(), float(u[i])


def reference_levels(scales, random_designs=None):
    """Per stakeholder: mean true utility of random designs and best design simulated so far.

    Used to report utilities as "% of the best known design" (0 % = average random design).
    Reads the outcome cache directly (no simulation).
    """
    import pickle
    from .stakeholders import PERSONAS, Stakeholder
    cache = pickle.loads((C.RESULTS / "outcome_cache.pkl").read_bytes())
    if random_designs is None:
        random_designs = np.load(C.RESULTS / "01_random_designs.npz")["designs"]
    rnd = [cache[np.asarray(d, bool).tobytes()] for d in random_designs]
    allo = list(cache.values())
    out = {}
    for n in PERSONAS:
        sh = Stakeholder(n, scales)
        out[n] = dict(random=float(sh.utility(rnd).mean()), best=float(sh.utility(allo).max()))
    return out


def pct_of_best(u, ref):
    return 100 * (np.asarray(u) - ref["random"]) / (ref["best"] - ref["random"])
