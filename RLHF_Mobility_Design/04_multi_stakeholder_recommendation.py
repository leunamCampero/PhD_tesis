"""Step 4 - recommendation for several stakeholders: consensus, robustness, explanation.

* Consensus: PPO on an aggregate of the three LEARNED reward models (step 3, 60 answers each),
  each standardised on random designs:
      egalitarian  min over stakeholders (soft-min)  - nobody is left far behind
      utilitarian  mean over stakeholders
* Satisfaction matrix: true utility of every candidate recommendation for every stakeholder,
  as % of the best design known for that stakeholder (0 % = average random design).
* Robustness: the candidates re-evaluated on perturbed twins (OD demand x log-normal noise,
  sigma 0.3 and 0.6, and a finer twin with 10 trip ends per IRIS instead of 3).
* Explanation: leave-one-out contribution of every funded project to every outcome, and the
  sensitivity of each learned reward model to the outcome features at its recommendation.

Outputs: results/04_recommendation.json, results/04_designs.npz
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rlhf_design import config as C                                    # noqa: E402
from rlhf_design.common import best_known, context, load_json, save_json  # noqa: E402
from rlhf_design.evaluator import Evaluator, load_projects             # noqa: E402
from rlhf_design.reward_model import load_reward_model                # noqa: E402
from rlhf_design.rl import DesignEnv, train                            # noqa: E402
from rlhf_design.stakeholders import PERSONAS, Stakeholder, softmin    # noqa: E402
from rlhf_design.twin import FEATURES                                  # noqa: E402

SCENARIOS = ([dict(demand_noise=0.3, seed=s) for s in range(1, 9)]
             + [dict(demand_noise=0.6, seed=s) for s in range(1, 5)]
             + [dict(nodes_per_iris=10)])


def _scenario(args):
    kwargs, designs = args
    from rlhf_design.projects import design_dos
    from rlhf_design.twin import Twin
    tw = Twin(**kwargs)
    projects = load_projects()
    outs = []
    for sel in designs:
        o = tw.outcome(design_dos(tw, projects, sel))
        o.pop("flows")
        outs.append(o)
    return outs


def main():
    t0 = time.time()
    projects, twin, scales, random_designs = context()
    env = DesignEnv(twin["budget"], projects)
    names = list(PERSONAS)
    shs = {n: Stakeholder(n, scales) for n in names}
    models = {n: load_reward_model(PERSONAS[n]["short"], scales) for n in names}
    d2 = dict(np.load(C.RESULTS / "02_designs.npz"))
    d3 = dict(np.load(C.RESULTS / "03_designs.npz"))
    out = {}
    with Evaluator() as ev:
        rnd_out = ev(list(random_designs))
        norm = {n: (float(models[n](rnd_out).mean()), float(models[n](rnd_out).std())) for n in names}

        def learned_z(outs):
            return np.stack([(models[n](outs) - norm[n][0]) / norm[n][1] for n in names])

        aggregates = {"egalitarian": lambda Z: softmin(softmin(Z[0], Z[1], 2.0), Z[2], 2.0),
                      "utilitarian": lambda Z: Z.mean(0)}
        cands = {}
        for n in names:
            s = PERSONAS[n]["short"]
            cands[f"RLHF: {n}"] = d3[f"{s}_disagreement_60_seed0"]
        consensus_logs = {}
        for agg, f in aggregates.items():
            print(f"\n=== consensus PPO ({agg}) on the three learned reward models", flush=True)
            agent, log = train(env, ev, lambda o, d, f=f: f(learned_z(o)), seed=0)
            _, g = agent.rollout(1, greedy=True)
            _, smp = agent.rollout(64)
            pool = np.vstack([g, smp])
            score = f(learned_z(ev(list(pool))))
            cands[f"Consensus ({agg})"] = pool[int(np.argmax(score))]
            consensus_logs[agg] = [r["reward"] for r in log]
        cands["CDC utilitarian priority"] = d2["CDC_utilitarian_priority"]
        cands["CDC sufficientarian priority"] = d2["CDC_sufficientarian_priority"]

        # ---- satisfaction matrix (nominal twin) -------------------------------------------
        best = {n: best_known(ev, shs[n].utility) for n in names}
        rmean = {n: float(shs[n].utility(rnd_out).mean()) for n in names}
        cand_out = {k: ev([d])[0] for k, d in cands.items()}

        def pct(n, o):
            return 100 * (float(shs[n].utility([o])[0]) - rmean[n]) / (best[n][1] - rmean[n])

        out["satisfaction"] = {k: {n: pct(n, o) for n in names} for k, o in cand_out.items()}
        out["outcomes"] = {k: dict(features=o["features"], J_E=o["J_E"], J_I=o["J_I"], below=o["below"],
                                   worst=o["worst"]) for k, o in cand_out.items()}
        out["best_known"] = {n: best[n][1] for n in names}
        out["random_mean"] = rmean
        out["consensus_curves"] = consensus_logs
        # Pareto cloud of everything simulated
        allo = list(ev.cache.values())
        out["cloud"] = dict(exposure=[o["features"]["exposure_reduction"] for o in allo],
                            insufficiency=[o["features"]["insufficiency_reduction"] for o in allo],
                            worst=[o["features"]["worst_regions_reduction"] for o in allo],
                            connected=[o["features"]["connected_km"] for o in allo])

        # ---- explanation -------------------------------------------------------------------
        expl = {}
        for k in [f"RLHF: {n}" for n in names] + ["Consensus (egalitarian)"]:
            sel = cands[k]
            base = cand_out[k]
            funded = np.flatnonzero(sel)
            loo = []
            for j in funded:
                s2 = sel.copy()
                s2[j] = False
                loo.append(s2)
            lo = ev(loo)
            expl[k] = dict(projects=funded.tolist(),
                           contribution={f: [base["features"][f] - o["features"][f] for o in lo] for f in FEATURES},
                           utility_drop={n: (shs[n].utility([base]) - shs[n].utility(lo)).tolist() for n in names})
        sens = {}
        for n in names:
            o = cand_out[f"RLHF: {n}"]
            g_learned = models[n].gradient(o)
            # true sensitivity (finite differences of the hidden utility, in standardised units)
            g_true = []
            for i, f in enumerate(FEATURES):
                o2 = dict(features=dict(o["features"]))
                o2["features"][f] += 0.01 * scales[f][1]
                g_true.append((shs[n].utility([o2])[0] - shs[n].utility([o])[0]) / 0.01)
            sens[n] = dict(learned=g_learned.tolist(), true=g_true,
                           spread=float(models[n].predict_all([o]).std()))
        out["explanation"] = expl
        out["sensitivity"] = sens

    # ---- robustness on perturbed twins ------------------------------------------------------
    keys = list(cands)
    print(f"\n=== robustness: {len(SCENARIOS)} perturbed twins x {len(keys)} designs", flush=True)
    with ProcessPoolExecutor(max(1, min(len(SCENARIOS), (os.cpu_count() or 2) - 1))) as pool:
        res = list(pool.map(_scenario, [(kw, [cands[k] for k in keys]) for kw in SCENARIOS]))
    rob = []
    for kw, outs in zip(SCENARIOS, res):
        rob.append(dict(scenario=kw, utility={n: {k: float(shs[n].utility([o])[0]) for k, o in zip(keys, outs)}
                                              for n in names},
                        features={k: o["features"] for k, o in zip(keys, outs)}))
    out["robustness"] = rob
    save_json(out, "04_recommendation.json")
    np.savez_compressed(C.RESULTS / "04_designs.npz", **{k.replace(" ", "_").replace(":", "").replace("(", "")
                                                         .replace(")", ""): v for k, v in cands.items()})
    print("\nsatisfaction (% of the best known design for each stakeholder)")
    for k, row in out["satisfaction"].items():
        print(f"  {k:35s} " + "  ".join(f"{v:6.1f}" for v in row.values()))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
