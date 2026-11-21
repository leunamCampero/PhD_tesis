"""
Step 2 - toy examples.

T-ITS Fig. 2 (``paper_toy``): the 5-node network of the paper (paper/Images/G*.pdf: same DoS, lengths,
flows and layout) and its clustered networks for k = 4, 3, 2 obtained with the CC-Algorithm.  The values
are now computed by the model of Section II (feedback version of the paper):
    E_a = phi_a f_a(w_a) d_a  (real traffic factor, not normalised),  E^orig = sum_a E_a,
    E^clust = E^inter + E^intra  (sums, no division by |A| or |A~| + k),
    Phi^clust = sum of inter + intra flows (not equal to Phi^orig in general: only the OD demand is
    preserved, Theorem 2).
The paper's printed values (e.g. E_a2 = 731, Phi^clust = Phi^orig = 298) were not produced by this model.

ITSC Fig. 2 / Fig. 3: a 9-node network G clustered into k = 4, 3, 2 and compared with a 4-node network H
(GW distance and exposure kernels).

Outputs  figures/fig02_toy_{G,G_4,G_3,G_2}.png/.pdf, results/02_toy_paper.csv   (T-ITS Fig. 2)
         figures/fig02_toy_clustering.png, figures/fig03_toy_kernels.png, results/02_toy.csv  (ITSC)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cyclenet import clustering as cl, compare as cp, config as C  # noqa: E402
from cyclenet.clustered import ClusteredNetwork  # noqa: E402
from cyclenet.network import Network  # noqa: E402
from cyclenet.plotting import DOS_COLORS, TEXT_WIDTH, paper_style, plt, print_scale, save  # noqa: E402


def toy(name, xy, arcs, od):
    xy = np.asarray(xy, float)
    nodes = pd.DataFrame({"node": range(len(xy)), "lon": xy[:, 0] * 1e-5, "lat": 45 + xy[:, 1] * 1e-5,
                          "x": xy[:, 0], "y": xy[:, 1], "lcc": True})
    u, v, w = map(np.array, zip(*arcs))
    d = np.hypot(*(xy[u] - xy[v]).T)
    edges = pd.DataFrame({"u": u, "v": v, "dos": w, "length_m": d, "slope_pct": 0.0})
    dem = pd.DataFrame(od, columns=["o", "d", "q"])
    return Network(name, nodes, edges, dem)


G_XY = [(0, 0), (70, 50), (320, 0), (380, 70), (140, 320), (220, 360), (500, 330), (570, 280), (560, 400)]
G_ARCS = [(0, 1, 6), (2, 3, 4), (4, 5, 5), (6, 7, 3), (7, 8, 3), (6, 8, 3),
          (1, 2, 2), (0, 4, 1), (5, 6, 4), (3, 7, 6)]
G_OD = [(0, 8, 10), (2, 5, 6), (4, 7, 8), (1, 3, 5), (8, 2, 4)]
H_XY = [(0, 0), (300, 20), (150, 300), (500, 330)]
H_ARCS = [(0, 1, 2), (0, 2, 1), (1, 3, 6), (2, 3, 4), (1, 2, 5)]
H_OD = [(0, 3, 10), (1, 2, 6), (2, 3, 8), (0, 1, 5), (3, 1, 4)]


def label(ax, x, y, w, d, phi, E, fs=6.5):
    """{w, d (m), phi, E (thousands)} as in the paper's caption (one coloured box per value)."""
    parts = ((f"{w}", "black"), (f"{d:.0f}m", "#1f3fbf"), (f"{phi:.0f}", "#c00000"), (f"{E / 1000:.1f}k", "#0b6623"))
    txt = ax.annotate("{", (x, y), fontsize=fs, ha="right", va="center", xytext=(-40, 0), textcoords="offset points",
                      bbox=dict(fc="white", ec="none", alpha=0.0, pad=0))
    off = -40
    for i, (t, col) in enumerate(parts):
        txt = ax.annotate(t + (", " if i < 3 else "}"), (x, y), fontsize=fs, color=col, ha="left", va="center",
                          xytext=(off, 0), textcoords="offset points",
                          bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.1))
        off += 4.2 * len(t) + 6


def draw_original(ax, net):
    r = net.base
    for a in range(net.E):
        p, q = net.xy[net.u[a]], net.xy[net.v[a]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=DOS_COLORS[net.dos0[a]], lw=2.2, zorder=1)
        m = 0.5 * (p + q)
        label(ax, m[0], m[1] + 18, net.dos0[a], net.length[a], r.flow[a], r.exposure_arc[a])
    ax.scatter(*net.xy.T, s=60, c="white", edgecolors="k", zorder=3)
    for i, (x, y) in enumerate(net.xy):
        ax.text(x, y, f"$v_{i + 1}$", fontsize=6, ha="center", va="center", zorder=4)
    ax.set_title(rf"$\Phi^{{orig}}$={r.total_flow:.0f}, $\mathcal{{E}}^{{orig}}$={r.exposure / 1000:.0f}k, $|V|$={net.N}",
                 fontsize=8)


def draw_clustered(ax, cn):
    r = cn.base
    net = cn.net
    for a in range(net.E):
        p, q = net.xy[net.u[a]], net.xy[net.v[a]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color="0.85", lw=1, zorder=0)
    for g in range(cn.n_intra, cn.n_obj):
        rr, ss = cn.inter_r[g - cn.n_intra], cn.inter_s[g - cn.n_intra]
        p, q = cn.centroid[rr], cn.centroid[ss]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=DOS_COLORS[cn.w0[g]], lw=2.2, zorder=1)
        m = 0.5 * (p + q)
        label(ax, m[0], m[1] + 18, cn.w0[g], cn.d[g], r["phi"][g], r["exposure_obj"][g])
    for c in range(cn.k):
        mem = net.xy[cn.labels == c]
        rad = max(np.hypot(*(mem - cn.centroid[c]).T).max() + 45, 45)
        ax.add_patch(Circle(cn.centroid[c], rad, fill=False, ls="--", lw=1, ec="0.3"))
        ax.text(cn.centroid[c][0] - rad * 0.75, cn.centroid[c][1] + rad * 0.8, f"$C_{c + 1}$", fontsize=7)
        g = cn.intra_of_cluster[c]
        if g >= 0:
            label(ax, cn.centroid[c][0], cn.centroid[c][1] - rad - 14, cn.w0[g], cn.d[g], r["phi"][g],
                  r["exposure_obj"][g], fs=5.6)
    ax.scatter(*net.xy.T, s=12, c="k", zorder=3)
    ax.set_title(rf"$\Phi^{{clust}}$={r['total_flow']:.0f}, $\mathcal{{E}}^{{clust}}$={r['exposure'] / 1000:.0f}k, $k$={cn.k}",
                 fontsize=8)


# ==============================================================================================
# T-ITS Fig. 2: the 5-node toy network of the paper (same DoS, lengths, flows and partitions as
# paper/Images/G*.pdf), with the flows and exposures computed by the model of Section II
# (E_a = phi_a f_a(w_a) d_a with the real traffic factor, no normalisation; clustered quantities of
# Section II-D/E, E^clust = E^inter + E^intra).
# ==============================================================================================
P_XY = [(0.50, 1.00), (0.08, 0.62), (0.92, 0.62), (0.22, 0.12), (0.78, 0.12)]     # v1..v5 (layout only)
#           (u, v, DoS, d_a [m])   a1..a5 of the paper
P_ARCS = [(0, 2, 4, 4.0), (0, 1, 1, 4.0), (1, 2, 5, 6.0), (1, 3, 2, 3.0), (2, 4, 6, 3.0)]
# symmetric OD demand that reproduces the paper's flows phi = (83, 67, 0, 122, 26)
P_OD = [(0, 2, 57.0), (0, 4, 26.0), (0, 1, 27.0), (0, 3, 40.0), (1, 3, 82.0)]
# partitions of panels (b)-(d) are computed by the CC-Algorithm (cl.contract, delta_max = 50 m):
#   k = 4: {v3, v5};  k = 3: {v2, v4}, {v3, v5}  (the paper's partitions);
#   k = 2: {v1, v2, v4}, {v3, v5}  (eps_max relaxed to 1; the paper's {v1, v3, v5} mixes DoS 4 and 6)
P_DELTA = 50.0
P_NAMES = {4: ["C_1", "C_2", "C_3", "C_4"], 3: ["C_1", "C_2", "C_3"], 2: ["C_1", "C_2"]}


def paper_toy_network():
    xy = np.asarray(P_XY, float) * 6.0
    nodes = pd.DataFrame({"node": range(len(xy)), "lon": xy[:, 0] * 1e-5, "lat": 45 + xy[:, 1] * 1e-5,
                          "x": xy[:, 0], "y": xy[:, 1], "lcc": True})
    u, v, w, d = map(np.array, zip(*P_ARCS))
    edges = pd.DataFrame({"u": u, "v": v, "dos": w.astype(int), "length_m": d, "slope_pct": 0.0})
    # symmetric demand: q/2 in each direction, so that the (undirected) arc flows are the paper's
    od = [(o, t, q / 2) for o, t, q in P_OD] + [(t, o, q / 2) for o, t, q in P_OD]
    return Network("toy-paper", nodes, edges, pd.DataFrame(od, columns=["o", "d", "q"]))


def fmt(x):
    """Number for the figure: integer below 10^4, otherwise a.bc x 10^n."""
    if abs(x) < 1e4:
        return f"{x:.0f}" if abs(x - round(x)) < 0.05 or abs(x) >= 100 else f"{x:.1f}"
    e = int(np.floor(np.log10(abs(x))))
    return rf"{x / 10 ** e:.2f}\!\cdot\!10^{{{e}}}"


# The panels (a) G, (b) k = 4, (c) k = 3 are printed side by side at 0.325\textwidth.  The canvas IS the
# printed panel (inches; data units = inches), so every font size below is the printed size in pt.
PANEL_W, PANEL_H = 0.325 * TEXT_WIDTH, 2.25
TOY_PT = dict(node=6.5, arc=6.5, name=7.5, head=7.5, title=11.0)
R_SMALL = 0.115                                                  # circle of a single node / singleton cluster


def _extent(ax, t):
    b = t.get_window_extent(ax.figure.canvas.get_renderer())
    return b.width / ax.figure.dpi, b.height / ax.figure.dpi


def _arc_label(ax, x, y, name, w, d, phi, E, align="center"):
    """{w, d (m), phi, E} coloured as in the caption (black, blue, red, green), all on ONE baseline;
    (x, y) is the centre (align='center'), left end or right end of the label."""
    parts = [(rf"${name}=\{{{w},$", "black"), (rf"${fmt(d)}$m,", "blue"), (rf"${fmt(phi)}$,", "red"),
             (rf"${fmt(E)}\}}$", "#0b6623")]
    gap = 0.025
    base = y - 0.025                                              # baseline so that the label is centred on y
    txts = [ax.text(0, base, t, color=c, fontsize=TOY_PT["arc"], ha="left", va="baseline", zorder=6)
            for t, c in parts]
    widths = [_extent(ax, t)[0] for t in txts]
    total = sum(widths) + gap * (len(txts) - 1)
    x0 = {"left": x, "center": x - total / 2, "right": x - total}[align]
    ax.add_patch(Rectangle((x0 - 0.02, y - 0.065), total + 0.04, 0.13, fc="white", ec="none", zorder=5))
    for t, wd in zip(txts, widths):
        t.set_x(x0)
        x0 += wd + gap


def _cluster_box(ax, c, lines, name, name_side):
    """Dashed circle that contains its (intra-cluster) values; its radius is computed from the text."""
    dy = TOY_PT["node"] * 1.45 / 72                              # line pitch
    ys = c[1] + dy * ((len(lines) - 1) / 2 - np.arange(len(lines)))
    rad = 0.0
    for y, s in zip(ys, lines):
        t = ax.text(c[0], y, s, fontsize=TOY_PT["node"], ha="center", va="center", zorder=5)
        w, h = _extent(ax, t)
        rad = max(rad, np.hypot(w / 2, abs(y - c[1]) + h / 2))
    rad += 0.04
    ax.add_patch(Circle(c, rad, fill=True, fc="white", ls="--", lw=1.1, ec="k", zorder=4))
    sx, sy = name_side
    ax.text(c[0] + sx * rad * 0.74, c[1] + sy * rad * 0.74, f"${name}$", fontsize=TOY_PT["name"],
            ha="left" if sx > 0 else "right", va="bottom" if sy > 0 else "top", zorder=5)
    return rad


def _small_node(ax, c, name):
    ax.add_patch(Circle(c, R_SMALL, fill=True, fc="white", ls="-", lw=0.9, ec="k", zorder=4))
    ax.text(c[0], c[1], f"${name}$", fontsize=TOY_PT["name"], ha="center", va="center", zorder=5)


# layout (inches): node positions v1..v5 and, per arc a1..a5 (index 0..4), the anchor (x, y, align) of its
# label; x = None centres the label on its own line at height y
_POS = np.array([(1.165, 1.95), (0.33, 1.32), (2.00, 1.32), (0.33, 0.40), (2.00, 0.40)])
_LAB = {0: (None, 1.50, "center"), 1: (None, 1.70, "center"), 2: (1.165, 1.32, "center"),
        3: (0.40, 0.90, "left"), 4: (1.93, 0.70, "right")}
# clustered panels: centre of every cluster, and label anchor of every super-arc (keyed by the arc it is
# named after, i.e. its min-DoS arc)
_CL = {4: dict(cen={0: _POS[0], 1: _POS[1], 2: (1.86, 0.80), 3: _POS[3]},
               lab={0: (None, 1.50, "center"), 1: (None, 1.70, "center"), 2: (0.95, 1.11, "center"),
                    3: (0.40, 0.62, "left")}),
       3: dict(cen={0: _POS[0], 1: (0.47, 0.86), 2: (1.86, 0.86)},
               lab={0: (None, 1.40, "center"), 1: (None, 1.62, "center"), 2: (1.165, 0.30, "center")}),
       2: dict(cen={0: (0.50, 1.10), 1: (1.86, 1.10)}, lab={0: (1.165, 0.50, "center")})}
_NAME_SIDE = {4: {2: (1, 1)}, 3: {1: (-1, 1), 2: (1, 1)}, 2: {0: (-1, 1), 1: (1, 1)}}


def _anchor(spec, p, q):
    x, y, al = spec
    if x is None:                                                 # point of the segment p-q at height y
        t = (y - p[1]) / (q[1] - p[1])
        x = p[0] + t * (q[0] - p[0])
    return x, y, al


def draw_paper_toy(net, k=None, labels=None):
    """One panel of Fig. 2 (k=None: original network G; otherwise the clustered network of ``labels``)."""
    print_scale(PANEL_W, PANEL_W)
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, PANEL_W), ax.set_ylim(0.0, PANEL_H), ax.set_aspect("equal"), ax.axis("off")
    rows = []
    if k is None:
        r = net.base
        for a in range(net.E):
            p, q = _POS[net.u[a]], _POS[net.v[a]]
            ax.plot(*zip(p, q), color=DOS_COLORS[net.dos0[a]], lw=2.0, zorder=1)
            x, y, al = _anchor(_LAB[a], p, q)
            _arc_label(ax, x, y, f"a_{a + 1}", net.dos0[a], net.length[a], r.flow[a], r.exposure_arc[a], align=al)
            rows.append(dict(panel="G", object=f"a{a + 1}", w=net.dos0[a], d=net.length[a], phi=r.flow[a],
                             E=r.exposure_arc[a]))
        for i, c in enumerate(_POS):
            _small_node(ax, c, f"v_{i + 1}")
        head = [r"$\Phi^{\mathrm{orig}}=" + fmt(r.total_flow) + "$",
                r"$\mathcal{E}^{\mathrm{orig}}=" + fmt(r.exposure) + "$", rf"$|\mathcal{{V}}|={net.N}$"]
        title = r"$\mathcal{G}$"
        rows.append(dict(panel="G", object="total", phi=r.total_flow, E=r.exposure))
    else:
        cn = ClusteredNetwork(net, labels)
        r = cn.base
        names = P_NAMES[k]
        lay = _CL[k]
        cen = {c: np.asarray(lay["cen"][c], float) for c in range(cn.k)}
        for j, g in enumerate(range(cn.n_intra, cn.n_obj)):
            rr, ss = cn.inter_r[j], cn.inter_s[j]
            ax.plot(*zip(cen[rr], cen[ss]), color=DOS_COLORS[cn.w0[g]], lw=2.0, zorder=1)
            arcs = np.flatnonzero(cn.arc_obj == g)
            a = arcs[np.argmin(net.dos0[arcs])]                   # super-arc named after its (min-DoS) arc
            x, y, al = _anchor(lay["lab"][a], cen[rr], cen[ss])
            _arc_label(ax, x, y, rf"\tilde{{a}}_{{{a + 1}}}", cn.w0[g], cn.d[g], r["phi"][g], r["exposure_obj"][g],
                       align=al)
            rows.append(dict(panel=f"k={k}", object=f"inter {names[rr]}-{names[ss]}", w=cn.w0[g], d=cn.d[g],
                             phi=r["phi"][g], E=r["exposure_obj"][g]))
        for c in range(cn.k):
            g, n = cn.intra_of_cluster[c], names[c]
            if g < 0:                                             # single node: no internal arc, nothing inside
                _small_node(ax, cen[c], n)
                continue
            vals = (cn.w0[g], cn.d[g], r["phi"][g], r["exposure_obj"][g], cn.ell[g])
            rows.append(dict(panel=f"k={k}", object=f"intra {n}", w=vals[0], d=vals[1], phi=vals[2], E=vals[3],
                             ell=vals[4]))
            _cluster_box(ax, cen[c], [rf"$w={vals[0]}$", rf"$d={fmt(vals[1])}$", rf"$\ell={vals[4]:.2g}$",
                                      rf"$\tilde{{\phi}}={fmt(vals[2])}$",
                                      rf"$\tilde{{\mathcal{{E}}}}={fmt(vals[3])}$"], n, _NAME_SIDE[k][c])
        head = [r"$\Phi^{\mathrm{clust}}=" + fmt(r["total_flow"]) + "$",
                r"$\mathcal{E}^{\mathrm{clust}}=" + fmt(r["exposure"]) + "$", f"$k={k}$"]
        title = r"$\tilde{\mathcal{G}}$"
        rows.append(dict(panel=f"k={k}", object="total", phi=r["total_flow"], E=r["exposure"]))
    ax.text(0.02, PANEL_H - 0.02, "\n".join(head), fontsize=TOY_PT["head"], va="top", ha="left", linespacing=1.35)
    ax.text(PANEL_W - 0.04, PANEL_H - 0.03, title, fontsize=TOY_PT["title"], ha="right", va="top")
    return fig, rows


def paper_toy():
    net = paper_toy_network()
    rows = []
    for k, name in ((None, "G"), (4, "G_4"), (3, "G_3"), (2, "G_2")):      # the paper shows G, k = 4, k = 3
        labels = None if k is None else cl.contract(net, k, delta=P_DELTA)[0]
        fig, r = draw_paper_toy(net, k, labels)
        rows += r
        with plt.rc_context({"savefig.bbox": "standard"}):                 # keep the printed panel size
            save(fig, f"fig02_toy_{name}.png")
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "02_toy_paper.csv", index=False)
    print(df.to_string())
    return df


def main():
    paper_style()
    paper_toy()
    G = toy("toy-G", G_XY, G_ARCS, G_OD)
    H = toy("toy-H", H_XY, H_ARCS, H_OD)
    rows = [dict(network="G", k=G.N, E=G.base.exposure, Phi=G.base.total_flow)]
    fig, axs = plt.subplots(1, 4, figsize=(18, 5.2))
    draw_original(axs[0], G)
    clustered = {}
    for ax, k in zip(axs[1:], (4, 3, 2)):
        lab, info = cl.contract(G, k, delta=200.0)
        cn = ClusteredNetwork(G, lab)
        clustered[k] = cn
        draw_clustered(ax, cn)
        rows.append(dict(network="G~", k=k, E=cn.base["exposure"], Phi=cn.base["total_flow"], eps_used=info["eps"]))
    for ax, t in zip(axs, ["(a) Original", "(b) Cluster k=4", "(c) Cluster k=3", "(d) Cluster k=2"]):
        ax.set_xlabel(t, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(False)
        ax.margins(0.15)
    fig.text(0.5, -0.02, r"arc $a$ and clustered objects: {$w$, $d$ (m), $\phi$, $\mathcal{E}$ (thousands)}; colour = DoS",
             ha="center", fontsize=9)
    save(fig, "fig02_toy_clustering.png")

    # ---- kernel comparison H vs G~(k=4) (ITSC Fig. 3) -------------------------------------------
    cn = clustered[4]
    Kg = cp.kernel_clustered(cn).toarray()
    Kh = cp.kernel_original(H).toarray()
    mg, xg = cp.clustered_measure(cn)
    mh, xh = cp.original_measure(H)
    gw = cp.gw_between(mh, xh, mg, xg, m=4)
    dker = float(np.abs(Kg / Kg.sum() - Kh / Kh.sum()).mean())
    rows.append(dict(network="H", k=H.N, E=H.base.exposure, Phi=H.base.total_flow, GW_H_G4=gw["gw"],
                     kernel_distance=dker))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    draw_clustered(axs[0], cn)
    axs[0].set_aspect("equal"), axs[0].set_xticks([]), axs[0].set_yticks([]), axs[0].grid(False)
    vmax = max((Kg / Kg.sum()).max(), (Kh / Kh.sum()).max())
    for ax, K, lab, ttl in ((axs[1], Kg / Kg.sum(), "C", r"$\tilde{\mathcal{G}}$ (k=4)"), (axs[2], Kh / Kh.sum(), "v", r"$\mathcal{H}$")):
        im = ax.imshow(K, cmap="viridis", vmin=0, vmax=vmax, origin="lower")
        ax.set_xticks(range(4), [f"${lab}_{i + 1}$" for i in range(4)])
        ax.set_yticks(range(4), [f"${lab}_{i + 1}$" for i in range(4)])
        ax.set_title(ttl, fontsize=9)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"GW = {gw['gw']:.3f},   kernel distance = {dker:.2e}", fontsize=9, y=0.02)
    save(fig, "fig03_toy_kernels.png")
    pd.DataFrame(rows).to_csv(C.RESULTS / "02_toy.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
