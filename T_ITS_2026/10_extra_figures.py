"""
Step 10 - figures of steps 8 and 9 (added after the second review round).

  fig10_ranking_fidelity   clustered-model prediction vs. real exposure of many designs (CC vs k-means)
  fig11_gw_seeded_ga       GA convergence on the original network: random / greedy / GW-transfer initialisation
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cyclenet import config as C  # noqa: E402
from cyclenet.network import Network  # noqa: E402
from cyclenet.plotting import (CLUSTER_COLORS, METHOD_COLORS, TEXT_WIDTH, beta_label, paper_style,  # noqa: E402
                               plt, print_scale, save)
from cyclenet.utils import log  # noqa: E402

R = C.RESULTS
CITIES = ("Strasbourg", "Lyon")          # same order as Figs. 6-7


def fig10():
    d = pd.read_csv(R / "09_designs.csv")
    s = pd.read_csv(R / "09_ranking.csv")
    print_scale(10, 0.78 * TEXT_WIDTH)                  # paper: width=0.78\linewidth
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.0))
    for ax, city in zip(axs, CITIES):
        for m, mk, lab in (("kmeans", "s", "$k$-means"), ("CC", "o", "CC")):
            g = d[(d.city == city) & (d.method == m)]
            r = s[(s.city == city) & (s.method == m)].iloc[0]
            ax.scatter(g.predicted, g.real, s=22, marker=mk, color=CLUSTER_COLORS[m], edgecolor="0.25", lw=0.4,
                       alpha=0.85, label=rf"{lab}: $\bar\tau={r.kendall_tau_within_beta:.2f}$, "
                                         rf"MAE $={r.mae:.3f}$")
        lo = min(d[d.city == city][["predicted", "real"]].min()) - 0.03
        ax.plot([lo, 1.02], [lo, 1.02], "k--", lw=0.8, label="exact prediction")
        ax.set_xlim(lo, 1.02)
        ax.set_ylim(lo, 1.02)
        ax.set_aspect("equal")
        ax.set_xlabel(r"Clustered model $\mathcal{E}^{clust}(\tilde{\mathbf{w}})/\mathcal{E}^{clust}(\tilde{\mathbf{w}}^0)$")
        ax.set_ylabel(r"Original $\mathcal{E}^{orig}(\mathbf{w}^{lift})/\mathcal{E}^{orig}(\mathbf{w}^0)$")
        ax.set_title(city)
        ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.3)
    fig.tight_layout()
    save(fig, "fig10_ranking_fidelity.png")


def fig11():
    st = pd.read_csv(R / "08_gw_seeded.csv")
    tr = pd.read_csv(R / "06_transfer.csv")
    style = {"Random init": ("0.45", ":", "GA, random population"),
             "Greedy init": (METHOD_COLORS["GA"], "--", "GA, greedy initialisation"),
             "GW-transfer init": (METHOD_COLORS["Transfer"], "-", "GA, GW-transfer initialisation")}
    files = {"Random init": lambda c, b: R / "05_runs_random_init" / f"{c}_GA_{b:g}.npz",
             "Greedy init": lambda c, b: R / "05_runs" / f"{c}_GA_{b:g}.npz",
             "GW-transfer init": lambda c, b: R / "08_runs" / f"{c}_GA_GW_{b:g}.npz"}
    print_scale(15, TEXT_WIDTH)                         # paper: width=1\linewidth
    fig, axs = plt.subplots(2, 4, figsize=(15, 7.6))
    for i, city in enumerate(CITIES):
        E0 = Network(city).base.exposure
        for j, b in enumerate(C.BUDGET_FRACTIONS):
            ax = axs[i, j]
            for k, (col, ls, lab) in style.items():
                x = np.load(files[k](city, b))
                ax.plot(x["times"] / 60, x["history"] / E0, ls, color=col, lw=2.2, label=lab)
            t = tr[(tr.city == city) & (tr.method == "Transfer") & (tr.beta == b)].E_norm.iloc[0]
            ax.plot(0, t, "*", ms=15, color=METHOD_COLORS["Transfer"], mec="k", mew=0.6,
                    label="GW transfer alone (< 1 s)")
            ax.set_title(f"{city}, {beta_label(b)}")
            if i == 1:
                ax.set_xlabel("Runtime (minutes)")
            if j == 0:
                ax.set_ylabel(r"Norm. exposure $\mathcal{E}^{orig}$")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig11_gw_seeded_ga.png")


def main():
    paper_style()
    fig10()
    fig11()
    log("done")


if __name__ == "__main__":
    main()
