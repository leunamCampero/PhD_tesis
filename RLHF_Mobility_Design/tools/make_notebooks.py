"""Generate the four notebooks in ``notebooks/`` (source of truth for their content).

    python tools/make_notebooks.py

The notebooks read the results of the steps 01-04 (no long computation inside them) and
draw the figures into ``figures/``. Execute them afterwards with ``python run_all.py --only nb``.
"""
import sys
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
import rlhf_design                                    # sets the OpenMP / torch options first
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from rlhf_design import config as C
from rlhf_design import plotting as P
from rlhf_design.common import context, load_json, reference_levels, pct_of_best
from rlhf_design.stakeholders import PERSONAS, Stakeholder
from rlhf_design.twin import FEATURES, FEATURE_LABELS
P.style()
projects, twin, scales, random_designs = context()
NAMES = list(PERSONAS)
pd.set_option("display.precision", 3)"""


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


ONLY = [a for a in sys.argv[1:] if a[:2].isdigit()]   # e.g. "03 04": only regenerate these


def write(name, cells):
    if ONLY and not any(name.startswith(o) for o in ONLY):
        return
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.mkdir(exist_ok=True)
    nbf.write(nb, NB / name)
    print("wrote", name)


# ======================================================================================== 01
write("01_digital_twin_and_design_space.ipynb", [
    md("""# 01 · Digital twin, design space and stakeholders

**Question.** A city has a budget for new separated bike lanes. Which corridors should it fund?
There is no single right answer: a traffic-safety engineer, an equity advocate and a cycling
association rank the same designs differently, and none of them can write down their objective as
a formula. They *can* say which of two designs they prefer.

This project builds a recommender that **learns each stakeholder's preferences from pairwise
comparisons (RLHF)** and uses **reinforcement learning** to search the combinatorial design space
on a **digital twin** of Grenoble's cycling network.

**From the PhD.**
* The twin is the bi-level model of my CDC 2025 paper: cyclist routing on a "cyclist distance"
  (length × slope × car-traffic exposure) with all-or-nothing assignment over the EMD 2020
  IRIS × IRIS demand, upgrades by Degree of Separation (DoS) with Cerema costs.
* The outcome indicators are the utilitarian exposure $J_E$ (ECC 2025) and the sufficientarian
  insufficiency $J_I$ (CDC 2025), plus a connectivity measure in the spirit of the largest connected
  component metric (T-ITS 2025).
* The corridor seeds come from the utilitarian and sufficientarian priorities of the CDC 2025 GA.

This notebook shows the twin, the design space (60 corridor projects) and the three simulated
stakeholders."""),
    code(SETUP),
    code("""pd.Series({k: twin[k] for k in ["nodes", "arcs", "origins", "od_pairs", "trips_per_day", "n_projects",
                                 "project_km_total", "budget", "budget_fraction", "J_E", "J_I", "below"]}).to_frame("value")"""),
    md("""## The twin today and the design space

* **Left:** the network by DoS (6 = fully separated … 1 = unmarked road shared with cars).
* **Centre:** safety insufficiency $I_r$ of the trips leaving each IRIS. A trip is insufficient when
  its path safety is below $\\lambda = 40\\,\\%$ of today's average (CDC 2025).
* **Right:** the 60 corridor projects. Each one is grown from a seed arc along adjacent arcs up to
  €400k. Seeds alternate between the utilitarian and the sufficientarian priority, so both kinds of
  needs are represented."""),
    code("""fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0))
P.network_map(ax[0], title="Today's network (DoS)", faded=False, legend=True)
P.region_map(ax[1], twin["zones"], twin["I_r"], title=r"Insufficiency $I_r$ per IRIS today", label=r"$I_r$")
P.project_map(ax[2], projects, title=f"{len(projects)} corridor projects")
plt.tight_layout(); P.save(fig, "fig01_twin_and_projects"); plt.show()
cost = np.array([p["cost"] for p in projects])
print(f"project cost {cost.min()/1e3:.0f}-{cost.max()/1e3:.0f} kEUR (mean {cost.mean()/1e3:.0f}); "
      f"budget {twin['budget']/1e6:.2f} MEUR = {twin['budget_fraction']:.0%} of B_max -> about "
      f"{twin['budget']/cost.mean():.0f} projects per design")"""),
    md("""## The decision problem as an MDP

* **State:** the projects funded so far and the remaining budget.
* **Action:** fund one more affordable project (masked categorical over the 60 projects).
* **Episode:** a full investment programme. It ends when nothing else is affordable.
* **Reward:** terminal. The digital twin re-routes all 22,000 daily bike trips on the upgraded
  network (one exact all-or-nothing assignment, 210 origins × 3,452 nodes) and returns the outcome
  features. The reward is then the stakeholder's utility (known in notebook 02), or a reward model
  learned from their answers (notebook 03).

About 18 projects out of 60 fit in the budget, so there are about $\\binom{60}{18} \\approx 10^{15}$
designs. Routes react to upgrades (cyclists detour onto safe lanes), so the effects of projects
interact: the problem is not additive.

## Outcome features and how much they conflict

Every design is summarised by six features, computed on the twin. Below are 300 random feasible
designs."""),
    code("""F = np.load(C.RESULTS / "01_random_designs.npz")["features"]
df = pd.DataFrame(F, columns=[FEATURE_LABELS[f] for f in FEATURES])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1]))
corr = df.drop(columns=[FEATURE_LABELS["budget_used"]]).corr()
im = ax[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax[0].set_xticks(range(len(corr))); ax[0].set_yticks(range(len(corr)))
ax[0].set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=6.5); ax[0].set_yticklabels(corr.columns, fontsize=6.5)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax[0].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
ax[0].grid(False); ax[0].set_title("Correlation of the outcomes (300 random designs)")
import pickle
cache = pickle.loads((C.RESULTS / "outcome_cache.pkl").read_bytes())
rnd = [cache[np.asarray(d, bool).tobytes()] for d in random_designs]
U = {n: Stakeholder(n, scales).utility(rnd) for n in NAMES}
sc = ax[1].scatter(U[NAMES[0]], U[NAMES[1]], c=U[NAMES[2]], s=8, cmap="viridis")
ax[1].set_xlabel(f"utility of the {NAMES[0].lower()}"); ax[1].set_ylabel(f"utility of the {NAMES[1].lower()}")
cb = plt.colorbar(sc, ax=ax[1]); cb.set_label(f"{NAMES[2].lower()}", fontsize=7)
ax[1].set_title("The stakeholders only partly agree")
plt.tight_layout(); P.save(fig, "fig02_outcomes_and_stakeholders"); plt.show()
pd.DataFrame(U).corr().round(2)"""),
    md("""## Simulated stakeholders

Each stakeholder has a **hidden** utility over the standardised features. The agent never sees it.
It only gets answers to "do you prefer design A or design B?". Answers follow a Bradley–Terry model,
$P(A \\succ B) = \\sigma\\big(\\beta\\,(U_A - U_B)\\big)$, with $\\beta = 8$ per standard deviation of
$U$ over random designs, plus 5 % random flips (inattentive answers). The equity advocate's utility
is a soft-min (Rawlsian) and the association's has diminishing returns, so the utilities are not
linear in the features."""),
    code("""pd.DataFrame({n: dict(description=PERSONAS[n]["description"]) for n in NAMES}).T"""),
])

# ======================================================================================== 02
write("02_rl_with_known_objectives.ipynb", [
    md("""# 02 · Reinforcement learning when the objective is known

Before learning from feedback, we check that the RL agent can solve the design problem when it is
given the stakeholder's true utility as reward. This is the upper reference for RLHF.

* **Agent:** PPO with a permutation-equivariant policy. The same small network scores every project
  from its own features (cost, length, CDC priorities, location, insufficiency of its IRIS) and the
  state (funded neighbours, same-IRIS projects, budget left). Infeasible projects are masked. The
  value function pools the project embeddings.
* **Baselines:**
  * the average random feasible design;
  * the two heuristics of the CDC 2025 paper (utilitarian and sufficientarian priority per euro);
  * a **myopic greedy oracle** that, at each step, simulates every affordable project and adds the
    one with the largest gain in true utility (it needs the utility and about 1,000 simulations).

Utilities are in units of the standard deviation over random designs. The second table rescales them to
"% of the best design known for that stakeholder" (0 % = average random design), the unit used in
the rest of the project."""),
    code(SETUP),
    code("""R = load_json("02_known_objectives.json")
ref = reference_levels(scales, random_designs)
rows = {}
for n in NAMES:
    r = R[n]
    row = {"random (mean)": r["random_mean"], "random (90th pct)": r["random_p90"]}
    row.update(r["heuristics"])
    row["greedy oracle"] = r["greedy_oracle"]
    for p in r["ppo"]:
        row[f"PPO seed {p['seed']}"] = p["utility"]
    rows[n] = row
tab = pd.DataFrame(rows).T
print("true utility (std units of random designs)"); display(tab.round(2))
print("as % of the best design known for each stakeholder (0 % = random design average)")
display(pd.DataFrame({n: pct_of_best(tab.loc[n].values, ref[n]) for n in NAMES}, index=tab.columns).T.round(1))"""),
    md("## Learning curves (mean true utility of the 24 designs proposed at each PPO iteration)"),
    code("""fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
for a, n in zip(ax, NAMES):
    r = R[n]
    for p in r["ppo"]:
        a.plot(P.smooth(p["curve"], 3), color=P.persona_color(n), lw=1.2, alpha=0.9 if p["seed"] == 0 else 0.55,
               label="PPO (true reward)" if p["seed"] == 0 else None)
    a.axhline(r["greedy_oracle"], color="k", ls="--", lw=0.9, label="greedy oracle")
    best_h = max(r["heuristics"].items(), key=lambda kv: kv[1])
    a.axhline(best_h[1], color="#999999", ls=":", lw=1.0, label="best CDC heuristic")
    a.axhline(r["random_mean"], color="#bbbbbb", lw=0.8, label="random design")
    a.set_title(n); a.set_xlabel("PPO iteration")
ax[0].set_ylabel("true utility of the proposals")
ax[0].legend(loc="lower right", fontsize=6)
plt.tight_layout(); P.save(fig, "fig03_ppo_known_objectives"); plt.show()"""),
    md("""## Each stakeholder's optimal programme is different

These are the designs found by PPO with each true utility (seed 0). The overlap between them shows
why a single "optimal design" is not enough. The recommender has to know whose preferences it is
serving."""),
    code("""D = np.load(C.RESULTS / "02_designs.npz")
sel = {n: D[f"{PERSONAS[n]['short']}_ppo_seed0"] for n in NAMES}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for a, n in zip(ax, NAMES):
    P.network_map(a, projects, sel[n], color=P.persona_color(n), title=f"{n}: {sel[n].sum()} projects")
plt.tight_layout(); P.save(fig, "fig04_designs_known_objectives"); plt.show()
jac = pd.DataFrame({a: {b: (sel[a] & sel[b]).sum() / (sel[a] | sel[b]).sum() for b in NAMES} for a in NAMES})
print("Jaccard overlap of the funded projects"); jac.round(2)"""),
])

# ======================================================================================== 03
write("03_rlhf_learning_from_preferences.ipynb", [
    md("""# 03 · RLHF: learning a stakeholder's objective from pairwise preferences

The agent no longer gets the utility. During training it shows the stakeholder pairs of designs it
has recently proposed and asks which one they prefer. The answers train a **reward-model ensemble**
(5 MLPs on the outcome features, Bradley–Terry loss, bootstrap resampling). PPO optimises the
ensemble mean.

* **Query budget:** 20 or 60 answers. 40 % are asked at the start; the rest are spread over the
  first 40 % of training, so the reward is refined around what the policy currently proposes
  (Christiano et al., 2017).
* **Query selection:**
  * *random* pairs, or
  * *active:* the pairs on which the ensemble members disagree most (variance of $P(A \\succ B)$).
* **Recommendation:** the design with the highest **learned** reward among the greedy rollout and
  64 sampled designs. The true utility is only used afterwards, to score it.
* **Grid:** 3 stakeholders × 2 strategies × 2 budgets × 2 seeds = 24 runs of 60 PPO iterations."""),
    code(SETUP),
    code("""R3 = load_json("03_rlhf.json")
R2 = load_json("02_known_objectives.json")
ref = reference_levels(scales, random_designs)
rows = []
for k, r in R3.items():
    rows.append(dict(stakeholder=r["stakeholder"], strategy=r["strategy"], answers=r["budget"], seed=r["seed"],
                     pct=float(pct_of_best(r["utility"], ref[r["stakeholder"]])), accuracy=r["accuracy"],
                     spread=r["reward_spread"]))
df = pd.DataFrame(rows)
ppo = {n: float(np.mean([pct_of_best(p["utility"], ref[n]) for p in R2[n]["ppo"]])) for n in NAMES}
greedy = {n: float(pct_of_best(R2[n]["greedy_oracle"], ref[n])) for n in NAMES}
summary = df.groupby(["stakeholder", "answers", "strategy"])[["pct", "accuracy"]].mean().unstack("strategy")
print("recommendation quality: % of the best known design (mean of 2 seeds); test accuracy of the reward model")
display(summary.round(1))
display(pd.DataFrame(dict(PPO_true_reward=ppo, greedy_oracle_true_reward=greedy)).round(1))"""),
    md("## Final quality of the recommendation"),
    code("""fig, ax = plt.subplots(figsize=(7.2, 2.6))
groups = [("random", 20), ("disagreement", 20), ("random", 60), ("disagreement", 60)]
w = 0.15
for i, n in enumerate(NAMES):
    for j, (s, b) in enumerate(groups):
        v = df[(df.stakeholder == n) & (df.strategy == s) & (df.answers == b)].pct
        x = i + (j - 2) * w
        ax.bar(x, v.mean(), w * 0.92, color=P.STRATEGY_COLORS[s], alpha=0.55 if b == 20 else 1.0,
               edgecolor="k", lw=0.3, label=f"RLHF, {s}, {b} answers" if i == 0 else None)
        ax.errorbar(x, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], color="k", lw=0.7, capsize=1.5)
    ax.bar(i + 2 * w, ppo[n], w * 0.92, color=P.persona_color(n), edgecolor="k", lw=0.3,
           label="PPO on the true utility" if i == 0 else None)
    ax.plot([i - 2.5 * w, i + 2.5 * w], [greedy[n]] * 2, color="k", ls="--", lw=0.8,
            label="greedy oracle (true utility)" if i == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(NAMES)
ax.set_ylabel("% of the best known design"); ax.set_ylim(0, 110)
ax.legend(ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.28), frameon=False)
plt.tight_layout(); P.save(fig, "fig05_rlhf_final_quality"); plt.show()"""),
    md("## Learning curves under RLHF (true utility of the proposals, never seen by the agent)"),
    code("""fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for a, n in zip(ax, NAMES):
    for s in C.QUERY_STRATEGIES:
        curves = [R3[k]["curve"] for k in R3 if R3[k]["stakeholder"] == n and R3[k]["strategy"] == s and R3[k]["budget"] == 60]
        m = np.mean(curves, 0)
        a.plot(P.smooth(pct_of_best(m, ref[n]), 3), color=P.STRATEGY_COLORS[s], lw=1.2, label=f"RLHF {s} (60)")
    c2 = np.mean([p["curve"] for p in R2[n]["ppo"]], 0)
    a.plot(P.smooth(pct_of_best(c2, ref[n]), 3), color=P.persona_color(n), lw=1.2, label="PPO true reward")
    q = R3[[k for k in R3 if R3[k]["stakeholder"] == n and R3[k]["budget"] == 60][0]]["queries"]
    for h in q:
        a.axvline(h["it"], color="#dddddd", lw=0.6, zorder=0)
    a.set_title(n); a.set_xlabel("PPO iteration"); a.set_ylim(-10, 105)
ax[0].set_ylabel("% of the best known design"); ax[0].legend(fontsize=6, loc="lower right")
plt.tight_layout(); P.save(fig, "fig06_rlhf_learning_curves"); plt.show()
print("grey lines: query rounds")"""),
    md("""## Does the reward model recover the stakeholder?

Left: accuracy of the reward model on 500 held-out pairs (true, noise-free preference) after each
query round. Right: learned reward vs. hidden utility for every design simulated in the project
(models trained with 60 active answers)."""),
    code("""from rlhf_design.reward_model import load_reward_model
import pickle
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2))
for s in C.QUERY_STRATEGIES:
    pts = [(h["answers"], h["accuracy"]) for k, r in R3.items() if r["strategy"] == s for h in r["queries"] if h["accuracy"] is not None]
    a, y = np.array(pts).T
    xs = sorted(set(a))
    ax[0].plot(xs, [y[a == x].mean() for x in xs], "o-", ms=2.5, color=P.STRATEGY_COLORS[s], label=s)
ax[0].set_xlabel("answers"); ax[0].set_ylabel("test accuracy"); ax[0].set_ylim(0.4, 1); ax[0].legend(fontsize=6)
ax[0].set_title("reward-model accuracy")
cache = pickle.loads((C.RESULTS / "outcome_cache.pkl").read_bytes()); allo = list(cache.values())
for a, n in zip(ax[1:], NAMES):
    m = load_reward_model(PERSONAS[n]["short"], scales)
    u, r = Stakeholder(n, scales).utility(allo), m(allo)
    a.scatter(u, r, s=1, alpha=0.3, color=P.persona_color(n), rasterized=True)
    a.set_title(f"{n}\\n$\\\\rho$ = {np.corrcoef(u, r)[0, 1]:.2f}", fontsize=7.5); a.set_xlabel("true utility")
ax[1].set_ylabel("learned reward")
plt.tight_layout(); P.save(fig, "fig07_reward_model_fidelity"); plt.show()"""),
    md("""## Findings

* **RLHF works with few answers.** With 20–60 pairwise answers, and without ever seeing the hidden
  utility, the recommendations reach 39–95 % of the best known design (mean 75 %; 0 % = the
  average random design). PPO on the true utility reaches 96–99 %. The reward models rank held-out
  pairs correctly 87–89 % of the time.
* **Active queries did not clearly beat random queries here.** Disagreement-based selection gives a
  slightly higher test accuracy after 40+ answers (0.89 vs 0.88), and it is more stable for the
  equity advocate. Averaged over stakeholders and seeds, however, the recommendations are within
  noise: 73 % vs 76 % of the best known design, with 2 seeds per cell.
* **More answers do not guarantee a better recommendation.** Accuracy on *random* pairs is not
  accuracy *among the best designs*. The scatter plots show the learned rewards saturating at the
  top, so PPO over-optimises the proxy (reward hacking). This is the gap between RLHF with full
  PPO and PPO on the true utility.
* **Next step:** ask about pairs from the top of the current reward model (where the policy will
  go), or use uncertainty-aware objectives during PPO."""),
])

# ======================================================================================== 04
write("04_multi_stakeholder_recommendation.ipynb", [
    md("""# 04 · Recommending a design to several stakeholders: trade-offs, robustness, transparency

The posting names three challenges for an RLHF-based design recommender: **multiple objectives**,
**robustness** of the designs, and **transparency** of the recommendation. This notebook addresses
each one with the reward models learned in notebook 03 (60 active answers per stakeholder).

1. **Multi-stakeholder consensus.** PPO on an aggregate of the three *learned* rewards, each
   standardised on random designs: *egalitarian* (soft-min, nobody far behind) or *utilitarian*
   (mean).
2. **Satisfaction matrix.** The true utility of every candidate for every stakeholder.
3. **Robustness.** The candidates on 13 perturbed twins: OD demand × log-normal noise
   ($\\sigma$ = 0.3, 0.6), and a finer twin with 10 trip ends per IRIS instead of 3.
4. **Transparency.** What each funded project contributes, and what each reward model has learned
   to value, compared with the hidden truth."""),
    code(SETUP),
    code("""R4 = load_json("04_recommendation.json")
sat = pd.DataFrame(R4["satisfaction"]).T[NAMES]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
im = ax.imshow(sat.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(3)); ax.set_xticklabels([n.replace(" ", "\\n", 1) for n in NAMES], fontsize=7); ax.set_yticks(range(len(sat))); ax.set_yticklabels(sat.index, fontsize=7)
for i in range(sat.shape[0]):
    for j in range(3):
        ax.text(j, i, f"{sat.values[i, j]:.0f}", ha="center", va="center", fontsize=7)
ax.grid(False); ax.set_title("Satisfaction: % of each stakeholder's best known design")
cb = plt.colorbar(im, ax=ax, fraction=0.05); cb.ax.tick_params(labelsize=6.5)
plt.tight_layout(); P.save(fig, "fig08_satisfaction_matrix"); plt.show()
sat.assign(minimum=sat.min(1), mean=sat.mean(1)).round(1)"""),
    md("## Trade-off between exposure (utilitarian) and insufficiency (sufficientarian)"),
    code("""cl = R4["cloud"]
fig, ax = plt.subplots(figsize=(4.2, 3.0))
ax.scatter(np.array(cl["exposure"]) * 100, np.array(cl["insufficiency"]) * 100, s=1.5, color="#cccccc", rasterized=True,
           label=f"{len(cl['exposure'])} designs simulated")
marks = {"RLHF: " + n: (P.persona_color(n), "o") for n in NAMES}
marks.update({"Consensus (egalitarian)": ("k", "*"), "Consensus (utilitarian)": ("#666666", "P"),
              "CDC utilitarian priority": ("#56B4E9", "s"), "CDC sufficientarian priority": ("#E69F00", "s")})
for k, (c, m) in marks.items():
    f = R4["outcomes"][k]["features"]
    ax.scatter(f["exposure_reduction"] * 100, f["insufficiency_reduction"] * 100, color=c, marker=m, s=45 if m == "*" else 22,
               edgecolor="k", lw=0.4, label=k, zorder=3)
ax.set_xlabel(r"exposure $J_E$ reduction (%)"); ax.set_ylabel(r"insufficiency $J_I$ reduction (%)")
ax.legend(fontsize=5.5, loc="lower right", frameon=True)
plt.tight_layout(); P.save(fig, "fig09_tradeoff"); plt.show()"""),
    md("""## Robustness on perturbed twins

For each stakeholder, the true utility of each candidate design on the 13 perturbed twins, as a
percentage of that stakeholder's nominal best known design."""),
    code("""ref = reference_levels(scales, random_designs)
rob = R4["robustness"]
keys = list(R4["satisfaction"])
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
for a, n in zip(ax, NAMES):
    data = [[pct_of_best(s["utility"][n][k], ref[n]) for s in rob] for k in keys]
    bp = a.boxplot(data, vert=False, widths=0.6, patch_artist=True, medianprops=dict(color="k"),
                   flierprops=dict(markersize=2))
    for patch, k in zip(bp["boxes"], keys):
        patch.set_facecolor(P.persona_color(k.split(": ")[1]) if k.startswith("RLHF") else "#dddddd")
    a.set_title(n); a.set_xlabel("% of nominal best")
ax[0].set_yticks(range(1, len(keys) + 1)); ax[0].set_yticklabels(keys, fontsize=6.5)
plt.tight_layout(); P.save(fig, "fig10_robustness"); plt.show()
rank = {}
for n in NAMES:
    own = f"RLHF: {n}"
    rank[n] = np.mean([max(s["utility"][n], key=s["utility"][n].get) == own for s in rob])
print("share of perturbed twins in which each stakeholder's own RLHF recommendation is still their best candidate:")
pd.Series(rank).round(2)"""),
    md("""## Transparency 1: why each project is in the consensus design

Leave-one-out contribution: how much each outcome would drop if that project were removed (all
other projects kept, cyclists re-routed by the twin)."""),
    code("""E = R4["explanation"]["Consensus (egalitarian)"]
contrib = pd.DataFrame(E["contribution"], index=[f"P{j}" for j in E["projects"]])
drops = pd.DataFrame(E["utility_drop"], index=contrib.index)
order = drops.sum(1).sort_values(ascending=False).index
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
x = np.arange(len(order)); w = 0.27
for i, n in enumerate(NAMES):
    ax[0].bar(x + (i - 1) * w, drops.loc[order, n], w, color=P.persona_color(n), label=n)
ax[0].set_xticks(x); ax[0].set_xticklabels(order, rotation=90, fontsize=6)
ax[0].set_ylabel("utility lost if removed"); ax[0].legend(fontsize=6); ax[0].set_title("Value of each funded project")
sel = np.zeros(len(projects), bool); sel[E["projects"]] = True
P.network_map(ax[1], projects, sel, color="k", title="Consensus (egalitarian) design")
for rank, lab in enumerate(order[:8]):   # label the 8 most valuable projects only (most valuable on top)
    j = int(lab[1:])
    ax[1].annotate(lab, (projects[j]["x"], projects[j]["y"]), xytext=(3, 3), textcoords="offset points",
                   fontsize=6, color="#b00000", zorder=20 - rank, fontweight="bold" if rank == 0 else None,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
plt.tight_layout(); P.save(fig, "fig11_explanation_projects"); plt.show()
(contrib[["exposure_reduction", "insufficiency_reduction", "worst_regions_reduction", "connected_km"]].loc[order] * [100, 100, 100, 1]).round(2).rename(
    columns=lambda c: c + (" (pt %)" if c != "connected_km" else " (km)")).head(10)"""),
    md("""## Transparency 2: what each reward model learned

The sensitivity of each learned reward to the six standardised features at its recommendation,
compared with the sensitivity of the hidden utility. Both are rescaled to unit norm. This is what
the recommender would show a stakeholder: *"from your 60 answers, I understood that you value …"*."""),
    code("""S = R4["sensitivity"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
y = np.arange(len(FEATURES))
for a, n in zip(ax, NAMES):
    l, t = np.array(S[n]["learned"]), np.array(S[n]["true"])
    a.barh(y + 0.2, t / np.linalg.norm(t), 0.38, color="#bbbbbb", label="hidden utility")
    a.barh(y - 0.2, l / np.linalg.norm(l), 0.38, color=P.persona_color(n), label="learned reward")
    a.axvline(0, color="k", lw=0.5); a.set_title(n)
    a.text(0.98, 0.02, f"cos = {l @ t / np.linalg.norm(l) / np.linalg.norm(t):.2f}", transform=a.transAxes, ha="right", fontsize=6.5)
ax[0].set_yticks(y); ax[0].set_yticklabels([FEATURE_LABELS[f] for f in FEATURES], fontsize=6.5); ax[0].legend(fontsize=6)
plt.tight_layout(); P.save(fig, "fig12_explanation_reward_models"); plt.show()"""),
    md("""## Maps of the recommendations"""),
    code("""D4 = np.load(C.RESULTS / "04_designs.npz")
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.3))
for a, n in zip(ax, NAMES):
    key = [k for k in D4.files if k.startswith("RLHF") and n.split()[0] in k][0]
    P.network_map(a, projects, D4[key], color=P.persona_color(n), title=f"RLHF: {n}")
key = [k for k in D4.files if k.startswith("Consensus_egalitarian")][0]
P.network_map(ax[3], projects, D4[key], color="k", title="Consensus (egalitarian)")
plt.tight_layout(); P.save(fig, "fig13_recommendation_maps"); plt.show()"""),
    md("""## Findings

* **Learned stakeholders reproduce the PhD trade-off.** The engineer's design sits at the
  exposure end of the cloud and the equity advocate's at the insufficiency end, as with the
  utilitarian and sufficientarian GA of CDC 2025. The equity advocate's learned design is as good
  for its stakeholder as the CDC sufficientarian priority (80 % vs 81 %), and much better for the
  other two (68 % and 88 %).
* **The consensus is limited by the reward models.** Under the *learned* rewards the consensus
  designs score highest (egalitarian aggregate +1.96 vs +1.76 for the equity design). Under the
  *true* utilities they are dominated by the equity advocate's design. Errors of the individual
  models near the top add up when they are aggregated. A pessimistic, ensemble lower-bound
  aggregate did not fix it. A recommender should therefore show stakeholders the shortlist
  (the satisfaction matrix) and ask them to compare consensus candidates directly, rather than
  trust a single argmax.
* **Robust.** Under demand noise and a finer twin, each design's satisfaction moves by only a few
  points, and the ranking of the candidates hardly changes.
* **Transparency.** The leave-one-out values show which corridors carry the design: one project is
  worth about 2 utility units to the cycling association. The sensitivity plot shows what each
  reward model believes. The equity model attributes value to the 10 worst IRIS rather than to
  $J_I$ (cos = 0.27). The two are strongly correlated, so 60 answers cannot tell them apart, and
  this is exactly what a stakeholder should be shown and asked to confirm."""),
])
