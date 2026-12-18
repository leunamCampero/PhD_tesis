"""Step 1 - digital twin, design space and reference designs.

* builds the Grenoble twin (CDC 2025 model, 210 trip ends, 43k OD pairs) and its indicators today;
* builds the corridor projects and the programme budget;
* evaluates 300 random feasible designs: they set the scale of every outcome feature (the
  stakeholders' utilities and the reward models work on standardised features).

Outputs: results/01_projects.json, results/01_twin.json, results/01_scales.json,
         results/01_random_designs.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rlhf_design import config as C                          # noqa: E402
from rlhf_design.evaluator import Evaluator, feature_matrix  # noqa: E402
from rlhf_design.projects import build_projects              # noqa: E402
from rlhf_design.stakeholders import PERSONAS, Stakeholder   # noqa: E402
from rlhf_design.twin import FEATURES, Twin                  # noqa: E402


def random_designs(cost, budget, n, rng):
    out = []
    for _ in range(n):
        sel, left = np.zeros(len(cost), bool), budget
        for j in rng.permutation(len(cost)):
            if cost[j] <= left:
                sel[j] = True
                left -= cost[j]
        out.append(sel)
    return np.array(out)


def main():
    C.RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    tw = Twin()
    projects = build_projects(tw)
    zpos = {z: i for i, z in enumerate(tw.suf.zones)}
    for p in projects:
        p["base_insufficiency"] = float(np.mean([tw.base["I_r"][zpos[z]] for z in p["zones"]]))
    (C.RESULTS / "01_projects.json").write_text(json.dumps(projects, indent=1))
    budget = C.BUDGET_FRACTION * tw.B_max
    cost = np.array([p["cost"] for p in projects])
    info = dict(nodes=tw.net.N, arcs=tw.net.E, origins=tw.S, od_pairs=int(tw.mask.sum()),
                trips_per_day=float(tw.Qsum), B_max=tw.B_max, budget=budget,
                budget_fraction=C.BUDGET_FRACTION, n_projects=len(projects),
                project_cost_mean=float(cost.mean()), project_km_total=float(sum(p["km"] for p in projects)),
                J_E=tw.base["J_E"], J_I=tw.base["J_I"], below=tw.base["below"], worst=tw.base["worst"],
                threshold=tw.thr, lam=tw.lam, worst_zones=tw.suf.zones[tw.worst_zones].tolist(),
                I_r=tw.base["I_r"].tolist(), zones=tw.suf.zones.tolist())
    (C.RESULTS / "01_twin.json").write_text(json.dumps(info, indent=1))
    print(f"twin: {tw.net.N} nodes, {tw.net.E} arcs, {tw.S} origins, {info['od_pairs']} OD pairs, "
          f"{tw.Qsum:.0f} trips/day; J_E {tw.base['J_E']:.3f}, J_I {tw.base['J_I']:.3f}")
    print(f"{len(projects)} projects ({info['project_km_total']:.1f} km, mean cost {cost.mean() / 1e3:.0f} kEUR), "
          f"budget {budget / 1e6:.2f} MEUR = {C.BUDGET_FRACTION:.0%} of B_max")

    rng = np.random.default_rng(C.SEED)
    designs = random_designs(cost, budget, 300, rng)
    with Evaluator() as ev:
        outs = ev(list(designs))
    F = feature_matrix(outs)
    # std floored at 1 % of the mean: the budget is (almost) always fully spent, so its spread is ~0
    scales = {k: (float(F[:, i].mean()), float(max(F[:, i].std(), 0.01 * abs(F[:, i].mean()), 1e-6)))
              for i, k in enumerate(FEATURES)}
    scales["_utility_std"] = {}
    for name in PERSONAS:
        u = Stakeholder(name, scales).utility(outs)
        scales["_utility_std"][name] = float(u.std())
    (C.RESULTS / "01_scales.json").write_text(json.dumps(scales, indent=1))
    np.savez_compressed(C.RESULTS / "01_random_designs.npz", designs=designs, features=F)
    print("feature scales (mean, std over random designs):")
    for k in FEATURES:
        print(f"  {k:26s} {scales[k][0]:8.4f} {scales[k][1]:8.4f}")
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
