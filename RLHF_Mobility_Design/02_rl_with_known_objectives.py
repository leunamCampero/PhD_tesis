"""Step 2 - reference results: RL when the stakeholder's objective IS known.

For every stakeholder:
* PPO trained on the TRUE (hidden) utility, 2 seeds - the upper reference for RLHF;
* the myopic greedy oracle on the true utility (adds the best project one at a time);
* the two heuristics of the CDC 2025 paper applied to projects (utilitarian / sufficientarian
  priority per euro) and the mean of 300 random feasible designs.

Outputs: results/02_known_objectives.json (designs, utilities, learning curves),
         results/02_designs.npz
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rlhf_design import config as C                                       # noqa: E402
from rlhf_design.common import context, greedy_oracle, knapsack_by_score, save_json  # noqa: E402
from rlhf_design.evaluator import Evaluator                               # noqa: E402
from rlhf_design.rl import DesignEnv, train                               # noqa: E402
from rlhf_design.stakeholders import PERSONAS, Stakeholder                # noqa: E402

SEEDS = (0, 1)


def main():
    t0 = time.time()
    projects, twin, scales, random_designs = context()
    cost = np.array([p["cost"] for p in projects])
    budget = twin["budget"]
    env = DesignEnv(budget, projects)
    out, designs = {}, {}
    with Evaluator() as ev:
        heur = {"CDC utilitarian priority": knapsack_by_score(cost, [p["util_score"] for p in projects], budget),
                "CDC sufficientarian priority": knapsack_by_score(cost, [p["suf_score"] for p in projects], budget)}
        rnd_out = ev(list(random_designs))
        heur_out = {k: ev([d])[0] for k, d in heur.items()}
        for name in PERSONAS:
            sh = Stakeholder(name, scales)
            res = dict(random_mean=float(sh.utility(rnd_out).mean()),
                       random_p90=float(np.percentile(sh.utility(rnd_out), 90)),
                       heuristics={k: float(sh.utility([o])[0]) for k, o in heur_out.items()})
            print(f"\n=== {name}: greedy oracle", flush=True)
            g = greedy_oracle(ev, sh.utility, cost, budget)
            res["greedy_oracle"] = float(sh.utility(ev([g]))[0])
            designs[f"{PERSONAS[name]['short']}_greedy"] = g
            res["ppo"] = []
            for seed in SEEDS:
                print(f"=== {name}: PPO on the true utility, seed {seed}", flush=True)
                agent, log = train(env, ev, lambda o, d: sh.utility(o), seed=seed)
                _, greedy = agent.rollout(1, greedy=True)
                _, samples = agent.rollout(64)
                cands = np.vstack([greedy, samples])
                u = sh.utility(ev(list(cands)))
                best = cands[int(np.argmax(u))]
                designs[f"{PERSONAS[name]['short']}_ppo_seed{seed}"] = best
                res["ppo"].append(dict(seed=seed, utility=float(u.max()), greedy_utility=float(u[0]),
                                       curve=[r["reward"] for r in log], simulations=len(log) * C.PPO["episodes_per_iter"],
                                       time_s=log[-1]["time_s"]))
                print(f"    recommended design U = {u.max():+.3f} (greedy rollout {u[0]:+.3f})", flush=True)
            out[name] = res
            ev.save()
        for k, d in heur.items():
            designs[k.replace(" ", "_")] = d
        out["_simulated_designs"] = len(ev.cache)
    save_json(out, "02_known_objectives.json")
    np.savez_compressed(C.RESULTS / "02_designs.npz", **designs)
    for name in PERSONAS:
        r = out[name]
        print(f"{name:25s} random {r['random_mean']:+.2f}  heuristics "
              + " / ".join(f"{v:+.2f}" for v in r["heuristics"].values())
              + f"  greedy {r['greedy_oracle']:+.2f}  PPO " + " / ".join(f"{p['utility']:+.2f}" for p in r["ppo"]))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
