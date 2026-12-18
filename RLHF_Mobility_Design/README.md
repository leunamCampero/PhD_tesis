# RLHF for cycling-network design: a stakeholder-aware design recommender

A small research project that applies **reinforcement learning from human feedback (RLHF)** to
**mobility system design**. It reuses the models of my PhD (Grenoble's cycling network, cyclist
routing, utilitarian vs. sufficientarian safety objectives).

> A city funds new separated bike lanes. A traffic-safety engineer, an equity advocate and a cycling
> association rank the possible programmes differently, and none of them can write their objective
> as a formula. They *can* say which of two designs they prefer. The recommender learns each
> stakeholder's preferences from such pairwise answers, searches the design space with PPO on a
> digital twin, and proposes designs that are good for one stakeholder or for all of them. It shows
> how robust the designs are and why it recommends them.

## What it shows

| Topic | Where |
|---|---|
| RL for combinatorial design: MDP with action masking, permutation-equivariant policy, PPO + GAE | `src/rlhf_design/rl.py`, notebook 02 |
| RLHF: Bradley–Terry reward-model ensemble, query rounds during training, random vs. active (disagreement) queries | `reward_model.py`, `rlhf.py`, notebook 03 |
| Multiple objectives and stakeholders: egalitarian / utilitarian aggregation of learned rewards, satisfaction matrix, trade-off | step 04, notebook 04 |
| Robustness: recommendations re-evaluated on 13 perturbed digital twins | step 04, notebook 04 |
| Transparency: leave-one-out value of every funded project, what each reward model learned vs. the truth | step 04, notebook 04 |
| Digital twin: exact all-or-nothing re-routing of 22,000 daily bike trips per design, vectorised (pointer jumping on the shortest-path forest), cached and parallel | `twin.py`, `evaluator.py` |

## From the PhD

* **Twin:** the bi-level model of *Optimal bike network design in line with principles of justice*
  (CDC 2025, `../CDC_2025`), imported directly. It covers the cyclist distance with slope and
  car-traffic factor (ECC 2025), the EMD 2020 IRIS × IRIS demand, the DoS levels and the Cerema costs.
* **Objectives:**
  * the utilitarian exposure J_E (ECC 2025);
  * the sufficientarian insufficiency J_I and its regional version I_r (CDC 2025);
  * a largest-connected-DoS-6-network measure, in the spirit of the l_G metric of the T-ITS 2025 paper.
* **Design space:** corridor projects seeded with the utilitarian and sufficientarian priorities of
  the CDC 2025 genetic algorithm.

## Quick start

```bash
conda env create -f environment.yml     # once (or reuse the cycling-ecc environment + pip install torch)
conda activate cycling-ecc

python run_all.py --list                # steps and run times
python run_all.py                       # everything (~2.5 h on 8 cores; results are already included)
jupyter lab notebooks/                  # read the notebooks 01 → 04
```

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `01_build_twin_and_projects.py` | twin, 60 corridor projects, budget, 300 random designs (feature scales) | 1 min |
| 2 | `02_rl_with_known_objectives.py` | PPO on each stakeholder's true utility (2 seeds), greedy oracle, CDC heuristics | 30 min |
| 3 | `03_rlhf_from_preferences.py` | RLHF grid: 3 stakeholders × {random, disagreement} queries × {20, 60} answers × 2 seeds | 1.5 h |
| 4 | `04_multi_stakeholder_recommendation.py` | consensus PPO on the learned rewards, satisfaction, robustness, explanations | 8 min |
| nb | `tools/execute_notebooks.py` | (re)generates and executes the four notebooks, writes `figures/` | 2 min |
| tests | `tests/run_tests.py` | the fast assignment equals the CDC code, budget feasibility, reward-model / stakeholder sanity | 1 min |

> **Windows.** Use an activated conda shell, or `powershell -ExecutionPolicy Bypass -File
> tools/run_in_env.ps1 python run_all.py`. The package sets `KMP_DUPLICATE_LIB_OK` because numpy
> (MKL) and torch ship two OpenMP runtimes.

Every simulated design is cached in `results/outcome_cache.pkl`, so re-running a step only simulates
designs that were never seen before.

## Folder layout

```
RLHF_Mobility_Design/
├── 01_ … 04_*.py, run_all.py       the steps
├── notebooks/                      01 twin & stakeholders · 02 RL (known objective) · 03 RLHF · 04 recommendation
├── src/rlhf_design/
│   ├── config.py                   all parameters
│   ├── twin.py                     digital twin (CDC 2025 model, fast exact assignment, outcome features)
│   ├── projects.py                 corridor projects (design space)
│   ├── evaluator.py                parallel + cached simulation of designs
│   ├── rl.py                       MDP, policy/value network, PPO
│   ├── stakeholders.py             simulated stakeholders (hidden utilities, Bradley–Terry answers)
│   ├── reward_model.py             reward-model ensemble from pairwise preferences
│   ├── rlhf.py                     RLHF loop (query rounds, random / active queries)
│   ├── common.py, plotting.py
├── results/                        JSON / NPZ results, reward models, outcome cache
├── figures/                        fig01 … fig13 (PNG + PDF)
├── tests/run_tests.py
└── tools/                          notebook generator / executor, Windows runner
```

## Method in brief

* **Design:** a set of corridor projects (60 candidates, €0.1–0.4 M each, about 20 km in total)
  within a programme budget of 3 % of the cost of making the whole network DoS 6 (€3.8 M). About 18
  projects fit, so there are about 10^15 designs.
* **MDP:** each step funds one affordable project; the episode ends when nothing else fits.
  The reward is terminal: the twin re-routes all trips and returns six outcome features. These are
  the relative reductions of J_E, of J_I and of the insufficiency of the 10 worst IRIS, the largest
  connected DoS-6 network, the share of IRIS reached, and the budget used.
* **Policy:** one MLP scores every project from its own features and the state (masked softmax);
  the value head pools the project embeddings. PPO: 60 iterations × 24 episodes, clip 0.2,
  GAE (λ = 0.95).
* **Stakeholders (simulated):** each has a hidden utility over the standardised features:
  * utilitarian engineer: linear;
  * Rawlsian equity advocate: soft-min of insufficiency and worst-IRIS reductions;
  * connectivity-focused cycling association: diminishing returns.

  Answers follow a Bradley–Terry model (β = 8 per standard deviation) with 5 % random flips.
* **RLHF:**
  * reward model: an ensemble of 5 MLPs on the outcome features, trained with a Bradley–Terry
    loss and bootstrap resampling;
  * query schedule: 40 % of the answers at the start, the rest over the first 40 % of training,
    on pairs of designs the policy recently proposed;
  * query selection: random, or the pairs with the largest ensemble disagreement;
  * recommendation: the design with the highest learned reward. The true utility is only used to
    evaluate it.

## Results

Utilities are reported as **% of the best known design** for each stakeholder:

* 0 % is the average random design;
* 100 % is the best design simulated in the whole project (36,309 designs).

**1. RL with a known objective (notebook 02).** PPO beats a greedy oracle and the CDC 2025
priority heuristics for all three stakeholders. It reaches 96–99 % of the best known design;
the greedy oracle reaches 81–97 %. The three optimal programmes are visibly different
(fig. 4): the stakeholders genuinely disagree.

**2. RLHF from pairwise answers (notebook 03, 24 runs).** The table gives the true utility of
the recommendation, % of best known, mean of 2 seeds.

| Stakeholder | random, 20 answers | random, 60 answers | disagreement, 20 answers | disagreement, 60 answers | PPO on the true utility |
|---|---|---|---|---|---|
| Traffic-safety engineer | 94 | 71 | 72 | 71 | 96 |
| Equity advocate | 67 | 57 | 61 | 75 | 96 |
| Cycling association | 81 | 86 | 77 | 84 | 99 |

* **RLHF works with little feedback.** With 20–60 answers, and without ever seeing the
  stakeholder's objective, the recommendations reach 75 % of the best known design on average.
  The reward models rank held-out pairs correctly 88–89 % of the time.
* **Active (ensemble-disagreement) queries did not clearly beat random queries.** Their accuracy
  is slightly higher (0.89 vs 0.88), but the recommendations are within seed noise (73 % vs 76 %).
* **More answers do not always help** (engineer: 94 % with 20 answers, 71 % with 60). The
  learned rewards are accurate on random pairs but saturate among the best designs (fig. 7), and
  PPO then over-optimises the proxy. This is the reward-hacking gap between RLHF and true-reward
  PPO.

**3. Several stakeholders (notebook 04).** Satisfaction, as % of best known:

| Design | Engineer | Equity | Association |
|---|---|---|---|
| RLHF: engineer | 65 | 52 | 88 |
| RLHF: equity advocate | 68 | 80 | 88 |
| RLHF: cycling association | 57 | 30 | 81 |
| Consensus PPO, egalitarian (learned rewards) | 55 | 50 | 81 |
| Consensus PPO, utilitarian (learned rewards) | 61 | 50 | 85 |
| CDC 2025 utilitarian priority | 58 | 68 | 56 |
| CDC 2025 sufficientarian priority | 50 | 81 | 64 |

* The learned designs reproduce the utilitarian / sufficientarian trade-off of the PhD (fig. 9).
* The equity advocate's learned design is as good for its stakeholder as the CDC
  sufficientarian heuristic, and much better for the other two.
* **Honest negative result: the consensus is limited by the reward models.**
  * Under the learned rewards, the consensus designs score highest.
  * Under the true utilities, the equity advocate's design dominates them.
  * Errors near the top of each model add up in the aggregate.
  * A pessimistic ensemble lower-bound aggregate did not change the choice.
  * The practical consequence for a recommender: present a shortlist with its satisfaction
    profile and ask the stakeholders to compare the consensus candidates directly.
* **Robustness (fig. 10).** On 13 perturbed twins (OD demand noise, a finer twin), satisfaction
  moves by only a few points and the ranking of the designs is essentially unchanged.
* **Transparency (figs. 11–12).**
  * Leave-one-out values show which corridors carry each design.
  * The feature sensitivities show what each reward model believes the stakeholder values. For
    the engineer and the association they agree with the truth (cos 0.82, 0.77). The equity
    model credits the 10 worst IRIS instead of J_I (cos 0.27): the two are strongly correlated,
    and a stakeholder should be shown this and asked to confirm it.

**Next steps:**
* query pairs from the top of the current reward model;
* uncertainty-aware RLHF objectives;
* interactive comparison of consensus candidates;
* real stakeholder sessions instead of simulated ones.
