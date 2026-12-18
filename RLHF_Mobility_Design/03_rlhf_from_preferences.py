"""Step 3 - RLHF: the agent only sees pairwise answers ("design A or design B?").

Grid: 3 stakeholders x 2 query strategies (random / ensemble disagreement) x 2 query budgets
(20 / 60 answers) x 2 seeds = 24 PPO runs. For every run:

* learning curve of the TRUE utility of the proposed designs (never shown to the agent);
* accuracy of the reward model on 500 held-out design pairs (true preference, no noise);
* the recommendation = the design with the highest LEARNED reward among the greedy rollout and
  64 sampled designs, and its true utility.

The reward models of the runs with 60 answers / disagreement / seed 0 are saved for step 4.
Runs already in results/03_rlhf.json are skipped (resume after an interruption).

Outputs: results/03_rlhf.json, results/03_designs.npz, results/03_reward_models/*.pt
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from rlhf_design import config as C                                  # noqa: E402
from rlhf_design.common import context, load_json, save_json         # noqa: E402
from rlhf_design.evaluator import Evaluator                          # noqa: E402
from rlhf_design.rl import DesignEnv                                 # noqa: E402
from rlhf_design.rlhf import RLHFRun, test_pairs                     # noqa: E402
from rlhf_design.stakeholders import PERSONAS, Stakeholder           # noqa: E402

SAVE_MODEL = dict(budget=60, strategy="disagreement", seed=0)


def run_name(name, strategy, budget, seed):
    return f"{PERSONAS[name]['short']}_{strategy}_{budget}_seed{seed}"


def main():
    t0 = time.time()
    projects, twin, scales, random_designs = context()
    env = DesignEnv(twin["budget"], projects)
    path = C.RESULTS / "03_rlhf.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    dpath = C.RESULTS / "03_designs.npz"
    designs = dict(np.load(dpath)) if dpath.exists() else {}
    (C.RESULTS / "03_reward_models").mkdir(exist_ok=True)
    order = [(n, s, b, seed) for seed in C.RLHF_SEEDS for b in sorted(C.QUERY_BUDGETS, reverse=True)
             for n in PERSONAS for s in C.QUERY_STRATEGIES]
    with Evaluator() as ev:
        # held-out test pairs: random designs + designs found in step 2 (good and bad ones)
        test_pool = ev(list(random_designs)) + list(ev.cache.values())[:600]
        for k, (name, strategy, budget, seed) in enumerate(order):
            key = run_name(name, strategy, budget, seed)
            if key in done:
                continue
            print(f"\n=== [{k + 1}/{len(order)}] {key}", flush=True)
            sh = Stakeholder(name, scales, seed=seed)
            run = RLHFRun(sh, scales, budget, strategy, seed=seed, test_pairs=test_pairs(sh, test_pool))
            agent, log = run.run(env, ev, seed=seed, verbose=True)
            _, greedy = agent.rollout(1, greedy=True)
            _, samples = agent.rollout(64)
            cands = np.vstack([greedy, samples])
            outs = ev(list(cands))
            learned = run.model(outs)
            i = int(np.argmax(learned))
            u_true = sh.utility(outs)
            spread = run.model.predict_all([outs[i]]).std()
            done[key] = dict(stakeholder=name, strategy=strategy, budget=budget, seed=seed,
                             utility=float(u_true[i]), best_sampled_true=float(u_true.max()),
                             learned_reward=float(learned[i]), reward_spread=float(spread),
                             accuracy=run._accuracy(), queries=run.history, answers=sh.n_queries,
                             curve=[r["true_utility"] for r in log], time_s=log[-1]["time_s"])
            designs[key] = cands[i]
            print(f"    recommendation: true U {u_true[i]:+.3f} (best sampled {u_true.max():+.3f}), "
                  f"test accuracy {done[key]['accuracy']:.3f}, {sh.n_queries} answers", flush=True)
            if dict(budget=budget, strategy=strategy, seed=seed) == SAVE_MODEL:
                torch.save(dict(states=[m.state_dict() for m in run.model.members],
                                A=run.model.A, B=run.model.B, y=run.model.y),
                           C.RESULTS / "03_reward_models" / f"{PERSONAS[name]['short']}.pt")
            save_json(done, "03_rlhf.json")
            np.savez_compressed(dpath, **designs)
            ev.save()
    ref = load_json("02_known_objectives.json")
    print("\nsummary (true utility of the recommendation; PPO on the true utility in brackets)")
    for name in PERSONAS:
        best = np.mean([p["utility"] for p in ref[name]["ppo"]])
        for strategy in C.QUERY_STRATEGIES:
            for budget in C.QUERY_BUDGETS:
                u = [done[run_name(name, strategy, budget, s)]["utility"] for s in C.RLHF_SEEDS]
                print(f"  {name:25s} {strategy:12s} {budget:3d} answers: {np.mean(u):+.2f}  [{best:+.2f}]")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
