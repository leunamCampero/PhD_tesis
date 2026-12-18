"""Figures (matplotlib): maps of designs, learning curves, satisfaction / robustness plots."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D

from . import config as C
from .stakeholders import PERSONAS

CDC_DATA = C.CDC_SRC.parent / "data"
DOS_COLORS = {6: "#1b8a1b", 5: "#7ccc1a", 4: "#f2c014", 3: "#ff8c00", 2: "#8b0000", 1: "#000000"}
STRATEGY_COLORS = {"random": "#999999", "disagreement": "#CC79A7"}
INK = "#222222"


def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.linestyle": ":", "grid.alpha": 0.6, "axes.axisbelow": True,
                         "savefig.dpi": 220, "savefig.bbox": "tight", "figure.dpi": 110})


def save(fig, name):
    C.FIGURES.mkdir(exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png")
    fig.savefig(C.FIGURES / f"{name}.pdf")


def persona_color(name):
    return PERSONAS[name]["color"]


# ----------------------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------------------
_GEO = {}


def geometry():
    if not _GEO:
        nodes = pd.read_csv(CDC_DATA / "network" / "grenoble_nodes.csv")
        edges = pd.read_csv(CDC_DATA / "network" / "grenoble_edges.csv")
        xy = nodes[["lon", "lat"]].to_numpy()
        _GEO.update(xy=xy, u=edges["u"].to_numpy(), v=edges["v"].to_numpy(), dos0=edges["dos"].to_numpy(),
                    zone=nodes["zone_id"].to_numpy())
        gj = json.loads((CDC_DATA / "regions" / "grenoble_iris.geojson").read_text(encoding="utf-8"))
        polys = {}
        for f in gj["features"]:
            g = f["geometry"]
            rings = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
            polys[int(f["properties"]["zone_id"])] = [np.asarray(p[0]) for p in rings]
        _GEO["polys"] = polys
    return _GEO


def _frame(ax):
    xy = geometry()["xy"]
    pad = 0.003
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_aspect(1 / np.cos(np.radians(xy[:, 1].mean())))
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def iris_outline(ax, color="#BBBBBB", lw=0.35):
    for rings in geometry()["polys"].values():
        for r in rings:
            ax.plot(r[:, 0], r[:, 1], color=color, lw=lw, zorder=0)


def network_map(ax, projects=None, selected=None, title=None, color="#1f3fbf", faded=True, legend=False):
    """Today's network by DoS (faded); funded projects drawn thick in ``color``."""
    g = geometry()
    iris_outline(ax)
    seg = np.stack([g["xy"][g["u"]], g["xy"][g["v"]]], axis=1)
    for lvl in (4, 3, 2, 1, 5, 6):
        idx = g["dos0"] == lvl
        ax.add_collection(LineCollection(seg[idx], colors=DOS_COLORS[lvl], linewidths=0.5,
                                         alpha=0.35 if faded else 0.9))
    if projects is not None and selected is not None:
        arcs = np.concatenate([projects[j]["arcs"] for j in np.flatnonzero(selected)]) if np.any(selected) else []
        if len(arcs):
            ax.add_collection(LineCollection(seg[arcs], colors="white", linewidths=3.6, zorder=3))
            ax.add_collection(LineCollection(seg[arcs], colors=color, linewidths=2.2, zorder=4))
    _frame(ax)
    if legend:
        h = [Line2D([], [], color=DOS_COLORS[d], lw=2) for d in range(6, 0, -1)]
        ax.legend(h, [f"DoS {d}" for d in range(6, 0, -1)], loc="upper center", bbox_to_anchor=(0.5, 0.02),
                  ncol=3, frameon=False, fontsize=6, handlelength=1.2, columnspacing=0.8)
    if title:
        ax.set_title(title)


def project_map(ax, projects, color_by="kind", title=None):
    g = geometry()
    iris_outline(ax)
    seg = np.stack([g["xy"][g["u"]], g["xy"][g["v"]]], axis=1)
    ax.add_collection(LineCollection(seg, colors="#c8c8c8", linewidths=0.4))
    colors = {"utilitarian": "#0072B2", "sufficientarian": "#D55E00"}
    for p in projects:
        ax.add_collection(LineCollection(seg[p["arcs"]], colors=colors[p[color_by]], linewidths=2.0, zorder=3))
    _frame(ax)
    ax.legend([Line2D([], [], color=c, lw=2) for c in colors.values()],
              [f"{k} seed" for k in colors], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1,
              frameon=False, fontsize=6.5)
    if title:
        ax.set_title(title)


def region_map(ax, zones, values, cmap="magma_r", vmin=0, vmax=None, title=None, label=None):
    polys = geometry()["polys"]
    verts, vals = [], []
    for z, v in zip(zones, values):
        for r in polys.get(int(z), []):
            verts.append(r)
            vals.append(v)
    pc = PolyCollection(verts, array=np.asarray(vals), cmap=cmap, edgecolors="white", linewidths=0.3)
    pc.set_clim(vmin, vmax if vmax is not None else max(vals))
    ax.add_collection(pc)
    _frame(ax)
    cb = plt.colorbar(pc, ax=ax, fraction=0.04, pad=0.01)
    cb.ax.tick_params(labelsize=6.5)
    if label:
        cb.set_label(label, fontsize=7)
    if title:
        ax.set_title(title)
    return pc


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    pad = np.r_[np.full(k // 2, y[0]), y, np.full(k // 2, y[-1])]
    return np.convolve(pad, np.ones(k) / k, mode="valid")
