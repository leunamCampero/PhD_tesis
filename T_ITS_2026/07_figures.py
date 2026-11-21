"""
Step 7 - figures of the paper (style of paper/T_ITS_2026.pdf) and summary tables.

fig04_exposure_flow_sweep    E^clust and Phi^clust vs number of clusters, k-means vs CC  (T-ITS Fig. 4)
Figs. 5-8 are saved one file per panel (+ <fig>_legend), assembled with \subfloat in paper_v3:
fig05_<city>_{original,kmeans,cc}   original DoS / arcs of mixed-DoS objects (k-means, CC)   (T-ITS Fig. 5)
fig06_<city>                 normalised exposure of every strategy and budget            (T-ITS Fig. 6)
fig07_<city>_{exposure,runtime}  exposure and run time over the generations, paper-like GA from a random
                             population (05_optimisation.py --random-init)                (T-ITS Fig. 7)
fig08_<city>_{a..h}          the 8 maps of the optimisation / transfer at beta = BUDGET_FIGURE (Fig. 8)
fig09_gw_distances           GW and kernel distances to Grenoble (Section VII text)
itsc_fig06_top_kernels       top-100 exposure kernels                                     (ITSC Fig. 6)
itsc_fig07_node_strength     node strength of Grenoble and the clustered cities           (ITSC Fig. 7)
results/07_summary.csv       one line per city x method x beta
"""
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cyclenet import compare as cp, config as C  # noqa: E402
from cyclenet.clustered import ClusteredNetwork  # noqa: E402
from cyclenet.network import Network  # noqa: E402
from cyclenet.plotting import (BUDGET_COLORS, CLUSTER_COLORS, FLOW_COLOR, METHOD_COLORS, beta_label,  # noqa: E402
                               COLUMN_WIDTH, TEXT_WIDTH, dos_legend_handles, fs, print_scale, BG_GREY, DOS_COLORS,
                               MIXED_COLOR, cluster_highlight_map, cluster_lonlat, dos_map_print, highlight_map,
                               paper_style, plt, save)
from cyclenet.utils import log  # noqa: E402

R = C.RESULTS


# ==============================================================================================
def fig04(sweep, k_ref):
    print_scale(13, TEXT_WIDTH)                          # paper: width=1\linewidth
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, city in zip(axs, C.TARGETS):
        d = sweep[sweep.city == city]
        km = d[d.method == "kmeans"].sort_values("k", ascending=False)
        cc = d[d.method == "CC"].sort_values("k", ascending=False)
        x = np.arange(len(km))
        E0 = km.E_orig.iloc[0]
        wdt = 0.4
        ax.bar(x - wdt / 2, km.E_clust / E0, wdt, color=CLUSTER_COLORS["kmeans"], edgecolor="0.3", lw=0.4,
               label=r"Exposure ($\mathcal{E}^{clust}$) $k$-means")
        ax.bar(x + wdt / 2, cc.E_clust / E0, wdt, color=CLUSTER_COLORS["CC"], edgecolor="0.3", lw=0.4,
               label=r"Exposure ($\mathcal{E}^{clust}$) CC Algorithm")
        for xi, (a, b) in enumerate(zip(km.dE_pct, cc.dE_pct)):
            ax.text(xi - wdt / 2, max(1, 1 + a / 100) + 0.005, f"{a:+.1f}", rotation=90, fontsize=fs(6),
                    ha="center", va="bottom", color="#2f5f8a")
            ax.text(xi + wdt / 2, max(1, 1 + b / 100) + 0.005, f"{b:+.1f}", rotation=90, fontsize=fs(6),
                    ha="center", va="bottom", color="#b36b00")
        ax.axhline(1.0, color="0.3", lw=0.8)
        lo = min(km.E_clust.min(), cc.E_clust.min()) / E0
        hi = max(km.E_clust.max(), cc.E_clust.max()) / E0
        ax.set_ylim(min(lo, 1) - 0.04, max(hi, 1) + 0.04 + 0.2 * (max(hi, 1) - min(lo, 1) + 0.08))
        ax.set_xticks(x, km.k.astype(int), rotation=60)
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel(r"Exposure $\mathcal{E}^{clust}/\mathcal{E}^{orig}$")
        e = int(np.floor(np.log10(E0)))
        P0 = km.Phi_orig.iloc[0]
        ax.set_title(rf"{city} ($\mathcal{{E}}^{{orig}}={E0 / 10 ** e:.2f}\cdot10^{{{e}}}$, "
                     rf"$\Phi^{{orig}}={P0 / 1e5:.2f}\cdot10^{{5}}$)")
        ref = int(np.flatnonzero(km.k.to_numpy() == k_ref)[0])
        ax.axvline(ref, color="blue", ls=":", lw=1.5)
        div = np.flatnonzero(np.abs(cc.dE_pct.to_numpy()) > 100 * C.CC_TAU_E0)
        if len(div):
            ax.axvline(div[0], color="red", ls=":", lw=1.5)
        ax2 = ax.twinx()
        ax2.plot(x, km.Phi_clust / km.Phi_orig.iloc[0], "--", marker="s", ms=3.5, color=CLUSTER_COLORS["kmeans"],
                 label=r"Clustered flow ($\Phi^{clust}$) $k$-means")
        ax2.plot(x, cc.Phi_clust / cc.Phi_orig.iloc[0], "--", marker="o", ms=3.5, color=FLOW_COLOR,
                 label=r"Clustered flow ($\Phi^{clust}$) CC")
        ax2.set_ylabel(r"Flow $\Phi^{clust}/\Phi^{orig}$", color=FLOW_COLOR)
        ax2.tick_params(axis="y", colors=FLOW_COLOR)
        ax2.grid(False)
        ax2.set_ylim(0.85, 1.15)
    h1, l1 = axs[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    extra = [Line2D([], [], color="blue", ls=":"), Line2D([], [], color="red", ls=":")]
    fig.legend(h1 + h2 + extra, l1 + l2 + ["Grenoble nodes", r"Divergence CC ($|\Delta\mathcal{E}|>1\%$)"],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "fig04_exposure_flow_sweep.png")


# ==============================================================================================
# Figs. 5-8 are saved as ONE FILE PER PANEL (+ one legend file) and assembled with \subfloat in the tex,
# so that the panel captions are LaTeX text.  Every panel is drawn at its printed size (canvas = printed
# panel, print_scale(P, P)), so all fonts are printed sizes and panels of the same row line up exactly.
# ==============================================================================================
PANEL = dict(fig05=0.30 * TEXT_WIDTH, fig06=COLUMN_WIDTH, fig07=0.40 * TEXT_WIDTH, fig08=0.245 * TEXT_WIDTH)


def _new_panel(w, h, axes=None):
    print_scale(w, w)
    fig = plt.figure(figsize=(w, h))
    return fig, fig.add_axes(axes or (0, 0, 1, 1))


def _save_panel(fig, name):
    with plt.rc_context({"savefig.bbox": "standard"}):     # keep the exact printed size
        save(fig, name)


def _save_legend(h, lab, name, width, ncol, height=0.42):
    fig, ax = _new_panel(width, height)
    ax.axis("off")
    ax.legend(h, lab, loc="center", ncol=ncol, frameon=False, handlelength=1.8, columnspacing=1.2,
              borderaxespad=0, handletextpad=0.5)
    _save_panel(fig, name)


def _outlined(color, lw=4):
    return Line2D([], [], color=color, lw=lw, path_effects=[pe.Stroke(linewidth=lw + 2, foreground="k"), pe.Normal()])


def fig05(nets, cns):
    """Per panel: original DoS map, then k-means / CC with the arcs of mixed-DoS objects in magenta."""
    P = PANEL["fig05"]
    rows = []
    for city, H in (("Lyon", 2.32), ("Strasbourg", 3.12)):
        net = nets[city]
        fig, ax = _new_panel(P, H)
        dos_map_print(ax, net, net.dos0)
        _save_panel(fig, f"fig05_{city.lower()}_original.png")
        for m in ("kmeans", "CC"):
            cn = cns[(city, m)]
            mixed = (cn.w0max > cn.w0)[cn.arc_obj]
            fig, ax = _new_panel(P, H)
            highlight_map(ax, net, mixed, MIXED_COLOR, lw_hl=1.0)
            _save_panel(fig, f"fig05_{city.lower()}_{m.lower()}.png")
            rows.append(dict(city=city, method=m, mixed_pct=100 * mixed.mean(), mixed_km=net.length[mixed].sum() / 1e3))
    h, lab = dos_legend_handles()
    h += [_outlined(MIXED_COLOR), Line2D([], [], color=BG_GREY, lw=2)]
    lab += ["arc in a mixed-DoS object", "other arc"]
    _save_legend(h, lab, "fig05_legend.png", 0.9 * TEXT_WIDTH, ncol=4)
    print(pd.DataFrame(rows).round(1).to_string())


def fig06(summary):
    """Per city: normalised exposure of every strategy and budget (bars); one legend file."""
    order = ["GA", "GA-Cluster", "GA-Cluster (k-means)", "Transfer", "Transfer (k-means)"]
    names = {"GA-Cluster": "GA-Cluster (CC)", "Transfer": "Transfer (CC)"}
    P = PANEL["fig06"]
    for city in ("Strasbourg", "Lyon"):
        fig, ax = _new_panel(P, 2.05, axes=(0.155, 0.20, 0.835, 0.77))
        d = summary[summary.city == city]
        meths = [m for m in order if m in set(d.method)]
        x = np.arange(len(C.BUDGET_FRACTIONS))
        w = 0.8 / len(meths)
        for i, m in enumerate(meths):
            vals = [d[(d.method == m) & np.isclose(d.beta, b)].E_norm.mean() for b in C.BUDGET_FRACTIONS]
            ax.bar(x + (i - (len(meths) - 1) / 2) * w, vals, w, color=METHOD_COLORS[m], edgecolor="0.25", lw=0.4,
                   hatch="//" if "k-means" in m else None)
            for xi, v in zip(x, vals):
                ax.text(xi + (i - (len(meths) - 1) / 2) * w, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=6, rotation=90)
        ax.set_xticks(x, [beta_label(b) for b in C.BUDGET_FRACTIONS])
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(r"Budget fraction $\beta$ ($B=\beta B_{\max}$)")
        ax.set_ylabel(r"Norm. exposure $\mathcal{E}^{orig}$")
        _save_panel(fig, f"fig06_{city.lower()}.png")
    h = [Patch(fc=METHOD_COLORS[m], ec="0.25", lw=0.4, hatch="//" if "k-means" in m else None) for m in order]
    _save_legend(h, [names.get(m, m) for m in order], "fig06_legend.png", COLUMN_WIDTH, ncol=2, height=0.55)


def fig07(runs_dir):
    """Per city: exposure over the generations, and runtime over the generations; one legend file."""
    P = PANEL["fig07"]
    for city in ("Strasbourg", "Lyon"):
        figs = {k: _new_panel(P, 2.0, axes=(0.17, 0.19, 0.80, 0.78)) for k in ("exposure", "runtime")}
        ax, axt = figs["exposure"][1], figs["runtime"][1]
        for b, colr in zip(C.BUDGET_FRACTIONS, BUDGET_COLORS):
            g = np.load(runs_dir / f"{city}_GA_{b:g}.npz")
            c = np.load(runs_dir / f"{city}_CC_{b:g}.npz")
            gens = np.arange(len(g["history"]))
            ax.plot(gens, g["history"] / g["model_base"], "-", marker="o", ms=1.6, color=colr, lw=1.0)
            if len(c["lifted"]):
                steps = np.full(len(gens), np.nan)
                for gen, val in c["lifted"]:
                    steps[int(gen):] = val / g["model_base"]
                ax.plot(gens, steps, "--", marker="*", ms=2.6, color=colr, lw=0.9)
            axt.plot(gens, g["times"] / 60, "-", marker="o", ms=1.6, color=colr, lw=1.0)
            axt.plot(np.arange(len(c["times"])), c["times"] / 60, "--", marker="*", ms=2.6, color=colr, lw=0.9)
        ax.set_ylabel(r"Norm. exposure $\mathcal{E}^{orig}$")
        axt.set_ylabel("Runtime (minutes)")
        for k, (fig, a) in figs.items():
            a.set_xlabel("Generation")
            _save_panel(fig, f"fig07_{city.lower()}_{k}.png")
    h = [Line2D([], [], color=c, lw=2.2) for c in BUDGET_COLORS]
    h += [Line2D([], [], color="0.2", ls="-", marker="o", ms=3), Line2D([], [], color="0.2", ls="--", marker="*", ms=5)]
    lab = [beta_label(b) for b in C.BUDGET_FRACTIONS] + ["GA", "GA-Cluster (lifted)"]
    _save_legend(h, lab, "fig07_legend.png", 0.8 * TEXT_WIDTH, ncol=6, height=0.3)


# zoom window of Fig. 8 (a)/(e): centre (lon, lat), half size (m), inset position (axes fraction)
ZOOM = {"Strasbourg": dict(half=200.0, inset=(0.57, 0.01, 0.42, 0.30)),
        "Lyon": dict(half=150.0, inset=(0.005, 0.01, 0.40, 0.40))}


def _zoom_window(net, cn, half):
    """Window (half size in m) with the most original nodes merged into clusters (densest reduction)."""
    ll = net.lonlat
    kx = 111_320 * np.cos(np.deg2rad(ll[:, 1].mean()))
    xy = np.column_stack([ll[:, 0] * kx, ll[:, 1] * 110_540])
    merged = np.bincount(cn.labels)[cn.labels] > 1
    best, cen = -1, None
    for p in xy[merged][:: max(1, merged.sum() // 1500)]:
        inside = (np.abs(xy - p) <= half).all(1)
        n_merged = (inside & merged).sum()
        if n_merged > best:
            best, cen = n_merged, p
    return np.array([cen[0] / kx, cen[1] / 110_540]), np.array([half / kx, half / 110_540])


def _zoom_inset(ax, net, cn, clustered):
    z = ZOOM[net.city]
    c, hw = _zoom_window(net, cn, z["half"])
    lo, hi = c - hw, c + hw
    ax.add_patch(Rectangle(lo, *(2 * hw), fill=False, ec="k", lw=0.9, zorder=6))
    ins = ax.inset_axes(z["inset"])
    if not clustered:
        seg = np.stack([net.lonlat[net.u], net.lonlat[net.v]], axis=1)
        ins.add_collection(LineCollection(seg, colors=[DOS_COLORS[d] for d in net.dos0], linewidths=1.0))
        pts = net.lonlat
    else:
        ll = cluster_lonlat(cn)
        seg = np.stack([ll[cn.inter_r], ll[cn.inter_s]], axis=1)
        ins.add_collection(LineCollection(seg, colors=[DOS_COLORS[d] for d in cn.w0[cn.n_intra:]], linewidths=1.0))
        pts = ll
    inside = ((pts >= lo) & (pts <= hi)).all(1)
    ins.scatter(*pts[inside].T, s=3.5, c="k", lw=0, zorder=3)
    ins.set_xlim(lo[0], hi[0]), ins.set_ylim(lo[1], hi[1])
    ins.set_aspect(1 / np.cos(np.deg2rad(c[1])))
    ins.set_xticks([]), ins.set_yticks([])
    ins.grid(False)
    for s in ins.spines.values():
        s.set_linewidth(0.9)
    ins.text(0.03, 0.03, f"{inside.sum()} {'clusters' if clustered else 'nodes'}", transform=ins.transAxes, fontsize=6,
             ha="left", va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.5), zorder=5)
    return inside.sum()


def fig08(city, net, H, cns, beta):
    """The 8 panels of Fig. 8 (one file each; same canvas, so they line up) + legend."""
    runs, tr = R / "05_runs", R / "06_runs"
    cn = cns[(city, "CC")]
    ga = np.load(runs / f"{city}_GA_{beta:g}.npz")
    gc = np.load(runs / f"{city}_CC_{beta:g}.npz")
    gh = np.load(runs / f"{C.REFERENCE}_GA_{beta:g}.npz")
    t = np.load(tr / f"{city}_Transfer_{beta:g}.npz")
    P, Hh = PANEL["fig08"], 2.62
    up = lambda dos: np.asarray(dos) > net.dos0  # noqa: E731
    col = lambda dos: [DOS_COLORS[d] for d in np.asarray(dos, int)]  # noqa: E731
    lift_up = lambda lv: np.asarray(lv)[cn.arc_obj] > net.dos0  # noqa: E731   arcs raised by a clustered design
    km = lambda m, n=net: n.length[m].sum() / 1e3  # noqa: E731
    stats = {}

    def a(ax):
        stats["zoom_nodes"] = _zoom_inset(ax, net, cn, clustered=False)
        dos_map_print(ax, net, net.dos0)

    def e(ax):
        stats["zoom_clusters"] = _zoom_inset(ax, net, cn, clustered=True)
        cluster_highlight_map(ax, cn)

    panels = {"a": a,
              "b": lambda ax: highlight_map(ax, net, up(ga["dos"]), col(ga["dos"])),
              "c": lambda ax: highlight_map(ax, net, up(gc["dos"]), col(gc["dos"])),
              "d": lambda ax: highlight_map(ax, net, up(t["dos"]), col(t["dos"])),
              "e": e,
              "f": lambda ax: cluster_highlight_map(ax, cn, gc["levels"], gc["levels"] > cn.w0),
              "g": lambda ax: highlight_map(ax, H, gh["dos"] > H.dos0, col(gh["dos"])),
              "h": lambda ax: cluster_highlight_map(ax, cn, t["levels"], t["levels"] > cn.w0)}
    for k, fn in panels.items():
        fig, ax = _new_panel(P, Hh)
        fn(ax)
        _save_panel(fig, f"fig08_{city.lower()}_{k}.png")
    stats.update(km_b=km(up(ga["dos"])), km_c=km(up(gc["dos"])), km_d=km(up(t["dos"])),
                 km_f=km(lift_up(gc["levels"])), km_h=km(lift_up(t["levels"])), km_g=km(gh["dos"] > H.dos0, H),
                 n_up_b=int(up(ga["dos"]).sum()), nodes=net.N, clusters=cn.k, km_net=net.length.sum() / 1e3,
                 obj_f=int((gc["levels"] > cn.w0).sum()), obj_h=int((t["levels"] > cn.w0).sum()))
    print(city, {k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()})
    h, lab = dos_legend_handles()
    h += [_outlined(DOS_COLORS[6]), _outlined(DOS_COLORS[5]), Line2D([], [], color=BG_GREY, lw=2)]
    lab += ["upgraded to DoS=6", "upgraded to DoS=5", "not upgraded"]
    _save_legend(h, lab, "fig08_legend.png", TEXT_WIDTH, ncol=5, height=0.42)


def fig09(comp):
    print_scale(10, TEXT_WIDTH)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    d = comp[comp.method.isin(["CC", "kmeans"]) & (comp.source == C.REFERENCE)]
    for ax, col, ttl in ((axs[0], "GW", r"GW($\mathcal{H}^{Grenoble}$, $\tilde{\mathcal{G}}$)"),
                         (axs[1], "kernel_distance", "kernel (graphon) distance")):
        x = np.arange(len(C.GW_SIZES)) if col == "GW" else np.arange(1)
        i = 0
        for city in C.TARGETS:
            for m, hatch in (("CC", None), ("kmeans", "//")):
                s = d[(d.target == city) & (d.method == m)]
                vals = s.GW.to_numpy() if col == "GW" else s.kernel_distance.to_numpy()[:1]
                colr = {"Lyon": "#D55E00", "Strasbourg": "#009E73"}[city]
                ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, color=colr, hatch=hatch, edgecolor="0.25", lw=0.5,
                       alpha=1 if m == "CC" else 0.55, label=f"{city} ({'CC' if m == 'CC' else 'k-means'})")
                i += 1
        ax.set_xticks(x, [f"M={m}" for m in C.GW_SIZES] if col == "GW" else [""])
        ax.set_title(ttl)
    axs[0].legend()
    fig.tight_layout()
    save(fig, "fig09_gw_distances.png")


def itsc_figs(H, cns):
    nets = [("Grenoble", cp.kernel_original(H), H.lonlat),
            ("Lyon (Clustered)", cp.kernel_clustered(cns[("Lyon", "CC")]), _cl_lonlat(cns[("Lyon", "CC")])),
            ("Strasbourg (Clustered)", cp.kernel_clustered(cns[("Strasbourg", "CC")]),
             _cl_lonlat(cns[("Strasbourg", "CC")]))]
    print_scale(12, TEXT_WIDTH)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.0))
    for ax, (name, K, ll) in zip(axs, nets):
        sub, _ = cp.top_kernel(K, ll)
        im = ax.imshow(sub, cmap="viridis", origin="lower", vmin=0, vmax=1)
        ax.set_title(f"{name.split(' ')[0]} top {C.TOP_KERNEL_NODES} nodes")
        ax.set_xlabel("Nodes"), ax.set_ylabel("Nodes")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save(fig, "itsc_fig06_top_kernels.png")

    fig, axs = plt.subplots(3, 1, figsize=(12, 7.5))
    for ax, (name, K, ll) in zip(axs, nets):
        s = cp.strength(K)
        order = np.lexsort((ll[:, 1], ll[:, 0]))
        pos = s[s > 0]
        v = np.log1p(s[order] / np.median(pos))
        ax.bar(np.arange(len(v)), v / v.max(), width=1.0, color="#4a90c8", alpha=0.6, lw=0)
        ax.set_title(f"{name} node strength")
        ax.set_ylabel("Strength")
        ax.set_xlabel("Node index (sorted by lon, lat)")
        ax.set_ylim(0, 1.02)
    fig.tight_layout()
    save(fig, "itsc_fig07_node_strength.png")


def _cl_lonlat(cn):
    from cyclenet.plotting import cluster_lonlat
    return cluster_lonlat(cn)


# ==============================================================================================
def main():
    paper_style()
    H = Network(C.REFERENCE)
    nets = {c: Network(c) for c in C.TARGETS}
    cns = {(c, m): ClusteredNetwork(nets[c], np.load(R / f"03_labels_{c}_{m}.npy")) for c in C.TARGETS
           for m in ("CC", "kmeans")}
    sweep = pd.read_csv(R / "03_sweep.csv")
    fig04(sweep, H.N)
    fig05(nets, cns)
    log("figs 4-5")
    if (R / "04_comparison.csv").exists():
        fig09(pd.read_csv(R / "04_comparison.csv"))
    itsc_figs(H, cns)
    log("ITSC figs")
    if (R / "05_optimisation.csv").exists() and (R / "06_transfer.csv").exists():
        opt = pd.read_csv(R / "05_optimisation.csv")
        trf = pd.read_csv(R / "06_transfer.csv")
        cols = ["city", "method", "beta", "budget", "cost", "E_norm", "upgraded_km"]
        summary = pd.concat([opt[cols + ["seconds"]], trf[cols + ["seconds"]]], ignore_index=True)
        summary.to_csv(R / "07_summary.csv", index=False)
        fig06(summary)
        rnd = R / "05_runs_random_init"
        fig07(rnd if any(rnd.glob("*.npz")) else R / "05_runs")
        for city in C.TARGETS:
            fig08(city, nets[city], H, cns, C.BUDGET_FIGURE)
        log("figs 6-8")
    log("done")


if __name__ == "__main__":
    main()
