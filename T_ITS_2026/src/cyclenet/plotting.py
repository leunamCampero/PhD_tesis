"""Figures in the style of paper/T_ITS_2026.pdf (serif / Computer Modern, dotted grid, same colours)."""
import json
import os

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import config as C  # noqa: E402

# DoS colours of the paper's maps (Figs. 1, 5, 8): 6 dark green ... 1 black
DOS_COLORS = {6: "#1b8a1b", 5: "#7ccc1a", 4: "#ffd21f", 3: "#ff8c00", 2: "#8b0000", 1: "#000000"}
DOS_WIDTH = {6: 0.9, 5: 0.9, 4: 0.7, 3: 0.8, 2: 0.9, 1: 0.9}
# methods (Fig. 6 of the paper: GA sky blue, GA-Cluster orange, Transfer green)
METHOD_COLORS = {"GA": "#56B4E9", "GA-Cluster": "#E69F00", "GA-Cluster (k-means)": "#999999",
                 "Transfer": "#009E73", "Transfer (k-means)": "#B3DFC9", "Transfer+": "#CC79A7"}
CLUSTER_COLORS = {"kmeans": "#5b8db8", "CC": "#fbb13c"}          # Fig. 4 bars
FLOW_COLOR = "#8b0000"
BUDGET_COLORS = ["#0072B2", "#E69F00", "#CC79A7", "#D55E00"]       # Fig. 7, one per beta
CITY_COLORS = {"Grenoble": "#0072B2", "Lyon": "#D55E00", "Strasbourg": "#009E73"}


def paper_style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.unicode_minus": False, "font.size": 10,
                         "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.6, "axes.axisbelow": True,
                         "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
                         "savefig.dpi": 220, "savefig.bbox": "tight"})


# ---- font sizes as PRINTED in the paper (pt) ---------------------------------------------------
# Every figure is drawn on a canvas of width W (inches) and included in the paper at a width P; text of
# size x on the canvas is printed at x * P / W.  print_scale(W, P) sets the matplotlib defaults so that the
# printed sizes are those below (caption size = 8 pt), and fs(pt) converts an explicit printed size.
COLUMN_WIDTH, TEXT_WIDTH = 3.5, 7.16                       # IEEEtran \columnwidth, 	extwidth (inches)
PRINT_PT = dict(label=8.0, title=8.0, tick=7.0, legend=7.0, annotation=6.0)
_SCALE = [1.0]


def print_scale(fig_width, print_width):
    s = fig_width / print_width
    _SCALE[0] = s
    plt.rcParams.update({"font.size": PRINT_PT["label"] * s, "axes.labelsize": PRINT_PT["label"] * s,
                         "axes.titlesize": PRINT_PT["title"] * s, "figure.titlesize": PRINT_PT["title"] * s,
                         "xtick.labelsize": PRINT_PT["tick"] * s, "ytick.labelsize": PRINT_PT["tick"] * s,
                         "legend.fontsize": PRINT_PT["legend"] * s, "legend.title_fontsize": PRINT_PT["legend"] * s,
                         "lines.linewidth": 1.5, "axes.linewidth": 0.8})
    return s


def fs(pt):
    """Canvas font size for a printed size of ``pt`` points (after print_scale)."""
    return pt * _SCALE[0]


def dos_legend_handles():
    return [Line2D([], [], color=DOS_COLORS[d], lw=4) for d in range(6, 0, -1)], [f"DoS={d}" for d in range(6, 0, -1)]


def save(fig, name):
    C.FIGURES.mkdir(exist_ok=True)
    path = C.FIGURES / name
    fig.savefig(path)
    if path.suffix == ".png":
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    return path


def beta_label(beta):
    return rf"$\beta={100 * beta:g}\%$"


# ==============================================================================================
# Maps
# ==============================================================================================
def boundary(ax, city, color="#1f3fbf", lw=1.3):
    try:
        gj = json.load(open(C.RAW / "boundaries.geojson", encoding="utf8"))
    except OSError:
        return None
    pts = []
    for f in gj["features"]:
        if f["properties"]["nom"] == city:
            geom = f["geometry"]
            polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for poly in polys:
                ring = np.asarray(poly[0])
                ax.plot(ring[:, 0], ring[:, 1], color=color, lw=lw, zorder=0)
                pts.append(ring[:, :2])
    return np.vstack(pts) if pts else None                         # boundary points (to frame the map)


def dos_map(ax, net, dos, title=None, legend=True, legend_title=None, highlight=None, lw=1.0, loc="upper left"):
    """Arcs of ``net`` coloured by ``dos`` (arc array).  ``highlight``: arcs drawn wider."""
    seg = np.stack([net.lonlat[net.u], net.lonlat[net.v]], axis=1)
    dos = np.asarray(dos, int)
    width = np.array([DOS_WIDTH[d] for d in dos]) * lw
    order = np.argsort(dos)[::-1]                                  # unsafe arcs on top
    if highlight is None:
        ax.add_collection(LineCollection(seg[order], colors=[DOS_COLORS[d] for d in dos[order]],
                                         linewidths=width[order], capstyle="round"))
    else:                                                          # unchanged arcs faded, upgrades on top
        hl = np.asarray(highlight, bool)
        o = order[~hl[order]]
        ax.add_collection(LineCollection(seg[o], colors=[DOS_COLORS[d] for d in dos[o]], linewidths=width[o] * 0.8,
                                         alpha=0.28, capstyle="round"))
        o = order[hl[order]]
        ax.add_collection(LineCollection(seg[o], colors="#1f3fbf", linewidths=width[o] * 4.2, alpha=0.35,
                                         capstyle="round"))
        ax.add_collection(LineCollection(seg[o], colors=[DOS_COLORS[d] for d in dos[o]], linewidths=width[o] * 2.4,
                                         capstyle="round"))
    boundary(ax, net.city)
    ax.autoscale()
    ax.set_aspect(1 / np.cos(np.deg2rad(net.lonlat[:, 1].mean())))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    if legend:
        h = [Line2D([], [], color=DOS_COLORS[d], lw=4) for d in range(6, 0, -1)]
        ax.legend(h, [f"DoS={d}" for d in range(6, 0, -1)], loc=loc, fontsize=fs(6.5), title=legend_title,
                  title_fontsize=fs(6.5), frameon=True, handlelength=1.4)
    if title:
        ax.set_title(title, fontsize=fs(PRINT_PT["title"]))


def cluster_graph_map(ax, cn, levels=None, title=None, legend=True, lw=0.9):
    """Clustered network drawn on centroids: super-arcs coloured by their (min) DoS, intra objects as dots."""
    lv = cn.w0 if levels is None else np.asarray(levels, int)
    lonlat = cluster_lonlat(cn)
    inter = lv[cn.n_intra:]
    seg = np.stack([lonlat[cn.inter_r], lonlat[cn.inter_s]], axis=1)
    order = np.argsort(inter)[::-1]
    ax.add_collection(LineCollection(seg[order], colors=[DOS_COLORS[d] for d in inter[order]],
                                     linewidths=[DOS_WIDTH[d] * lw for d in inter[order]]))
    ci = cn.obj_cluster[: cn.n_intra]
    ax.scatter(lonlat[ci, 0], lonlat[ci, 1], s=1.2, c=[DOS_COLORS[d] for d in lv[: cn.n_intra]], lw=0, zorder=3)
    boundary(ax, cn.net.city)
    ax.autoscale()
    ax.set_aspect(1 / np.cos(np.deg2rad(lonlat[:, 1].mean())))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    if legend:
        h = [Line2D([], [], color=DOS_COLORS[d], lw=4) for d in range(6, 0, -1)]
        ax.legend(h, [f"DoS={d}" for d in range(6, 0, -1)], loc="upper left", fontsize=fs(6.5), title="Min DoS",
                  title_fontsize=fs(6.5), frameon=True, handlelength=1.4)
    if title:
        ax.set_title(title, fontsize=fs(PRINT_PT["title"]))


BG_GREY, MIXED_COLOR = "0.78", "#e6007e"                   # background network / k-means DoS errors (Fig. 5)


def _frame(ax, lonlat, city, pad=0.025):
    """Crop the axes to the network AND its city boundary (nothing cut at the borders), keep the true aspect
    ratio and no frame (panel label = xlabel)."""
    ring = boundary(ax, city, lw=0.8)
    pts = lonlat if ring is None else np.vstack([lonlat, ring])
    lo, hi = pts.min(0), pts.max(0)
    m = pad * (hi - lo)
    ax.set_xlim(lo[0] - m[0], hi[0] + m[0]), ax.set_ylim(lo[1] - m[1], hi[1] + m[1])
    ax.set_aspect(1 / np.cos(np.deg2rad(lonlat[:, 1].mean())))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def highlight_map(ax, net, mask, colors, lw_bg=0.35, lw_hl=1.6, outline=True):
    """Whole network in light grey (printed width lw_bg pt); the arcs of ``mask`` drawn on top, thick
    (lw_hl pt) in ``colors`` (one colour or one per arc), with a thin black outline."""
    seg = np.stack([net.lonlat[net.u], net.lonlat[net.v]], axis=1)
    mask = np.asarray(mask, bool)
    ax.add_collection(LineCollection(seg[~mask], colors=BG_GREY, linewidths=fs(lw_bg), capstyle="round", zorder=1))
    if mask.any():
        c = colors if isinstance(colors, str) else np.asarray(colors, object)[mask].tolist()
        if outline:
            ax.add_collection(LineCollection(seg[mask], colors="k", linewidths=fs(lw_hl + 0.9), capstyle="round",
                                             zorder=2))
        ax.add_collection(LineCollection(seg[mask], colors=c, linewidths=fs(lw_hl), capstyle="round", zorder=3))
    _frame(ax, net.lonlat, net.city)


def dos_map_print(ax, net, dos, lw=0.55):
    """Arcs coloured by DoS (printed width ~lw pt, unsafe arcs on top), cropped like highlight_map."""
    seg = np.stack([net.lonlat[net.u], net.lonlat[net.v]], axis=1)
    dos = np.asarray(dos, int)
    o = np.argsort(dos)[::-1]
    ax.add_collection(LineCollection(seg[o], colors=[DOS_COLORS[d] for d in dos[o]],
                                     linewidths=[fs(lw * DOS_WIDTH[d] / DOS_WIDTH[6]) for d in dos[o]],
                                     capstyle="round"))
    _frame(ax, net.lonlat, net.city)


def cluster_highlight_map(ax, cn, levels=None, highlight=None, lw_bg=0.45, lw_hl=1.6):
    """Clustered network on its centroids.  highlight=None: coloured by (min) DoS.  Otherwise the network is
    grey and the highlighted objects (upgrades) are drawn thick in the colour of their new DoS."""
    lv = cn.w0 if levels is None else np.asarray(levels, int)
    lonlat = cluster_lonlat(cn)
    seg = np.stack([lonlat[cn.inter_r], lonlat[cn.inter_s]], axis=1)
    inter, ci = lv[cn.n_intra:], cn.obj_cluster[: cn.n_intra]
    if highlight is None:
        o = np.argsort(inter)[::-1]
        ax.add_collection(LineCollection(seg[o], colors=[DOS_COLORS[d] for d in inter[o]],
                                         linewidths=[fs(0.55 * DOS_WIDTH[d] / DOS_WIDTH[6]) for d in inter[o]]))
        ax.scatter(lonlat[ci, 0], lonlat[ci, 1], s=fs(0.6) ** 2, c=[DOS_COLORS[d] for d in lv[: cn.n_intra]], lw=0,
                   zorder=3)
    else:
        hl = np.asarray(highlight, bool)
        hi, hn = hl[cn.n_intra:], hl[: cn.n_intra]
        ax.add_collection(LineCollection(seg[~hi], colors=BG_GREY, linewidths=fs(lw_bg), zorder=1))
        if hi.any():
            ax.add_collection(LineCollection(seg[hi], colors="k", linewidths=fs(lw_hl + 0.9), capstyle="round",
                                             zorder=2))
            ax.add_collection(LineCollection(seg[hi], colors=[DOS_COLORS[d] for d in inter[hi]],
                                             linewidths=fs(lw_hl), capstyle="round", zorder=3))
        if hn.any():
            ax.scatter(lonlat[ci[hn], 0], lonlat[ci[hn], 1], s=fs(3.2) ** 2,
                       c=[DOS_COLORS[d] for d in lv[: cn.n_intra][hn]], edgecolors="k", linewidths=fs(0.5), zorder=4)
    _frame(ax, lonlat, cn.net.city)


def cluster_lonlat(cn):
    lab = cn.labels
    cnt = np.bincount(lab)
    return np.column_stack([np.bincount(lab, cn.net.lonlat[:, 0]), np.bincount(lab, cn.net.lonlat[:, 1])]) / cnt[:, None]


__all__ = ["plt", "paper_style", "print_scale", "fs", "dos_legend_handles", "COLUMN_WIDTH", "TEXT_WIDTH",
           "PRINT_PT", "save", "dos_map", "cluster_graph_map", "highlight_map", "dos_map_print",
           "cluster_highlight_map", "BG_GREY", "MIXED_COLOR", "DOS_COLORS", "METHOD_COLORS",
           "CLUSTER_COLORS", "FLOW_COLOR", "BUDGET_COLORS", "CITY_COLORS", "beta_label"]
