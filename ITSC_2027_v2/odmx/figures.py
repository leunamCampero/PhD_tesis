"""Figures of the paper and the slides (called from the notebooks)."""
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from . import config as C
from .models import ZONE_GROUPS
from .plotting import COL, MODEL_COLORS, MODEL_ORDER, SHORT, WIDE, panel, save, style

PRED = C.RESULTS / "predictions"
OURS = "ScaleFree-DC (ours)"
GROUP_LABELS = {"pop": "population (census)", "res": "residential buildings / land", "nonres": "non-residential bld. / land",
                "bld": "all buildings", "act": "activity POIs", "transit": "transit stops", "major": "major roads",
                "minor": "minor roads"}


def key(tag, city, model):
    return f"{tag}__{city}__{model}".replace(" ", "_").replace("(", "").replace(")", "")


def truth(tag, city):
    return np.load(PRED / f"{key(tag, city, 'truth')}.npz", allow_pickle=True)


def pred(tag, city, model):
    return np.load(PRED / f"{key(tag, city, model)}.npz")["P"].astype(float)


def zones(country):
    if country == "FR":
        return gpd.read_file(C.FRANCE / "zones_france.gpkg").to_crs(C.CRS_FR)
    return gpd.read_file(C.MEXICO / "zones_mexico.gpkg").to_crs(C.CRS_MX)


# ------------------------------------------------------------------------------------------ maps
def flow_map(ax, geo, xy, M, O, top=60, color="#0072B2", lw_max=3.0, title=None, vmax=None, labels=None):
    """Zones (grey), centroids as points (size ~ workers), the `top` largest flows between zones."""
    geo.plot(ax=ax, color="#F2F2F2", edgecolor="#BDBDBD", linewidth=0.3)
    off = M.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:top], off.shape))[0]
    vmax = vmax or off.max()
    segs, lws = [], []
    for i, j in idx:
        if off[i, j] <= 0:
            continue
        segs.append([xy[i], xy[j]])
        lws.append(0.2 + lw_max * off[i, j] / vmax)
    ax.add_collection(LineCollection(segs, linewidths=lws, colors=color, alpha=0.65, capstyle="round", zorder=2))
    s = 4 + 60 * O / O.max()
    ax.scatter(xy[:, 0], xy[:, 1], s=s, c="#333333", edgecolor="white", linewidth=0.4, zorder=3)
    if labels is not None:
        for k, txt in labels.items():
            ax.annotate(txt, xy[k], xytext=(3, 3), textcoords="offset points", fontsize=6, zorder=4,
                        color="#222222")
    ax.set_axis_off()
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    return vmax


def overview_maps(name="fig02_study_areas"):
    """All 16 study areas: zones and their centroids (point size ~ workers living there)."""
    style()
    fr, mx = zones("FR"), zones("MX")
    fig, axes = plt.subplots(3, 6, figsize=(WIDE, 4.1))
    slots = [("FR", c, axes[k // 6, k % 6]) for k, c in enumerate(C.FR_CITIES)]
    slots += [("MX", c, axes[2, k]) for k, c in enumerate(C.MX_CITIES)]
    for ax in axes.ravel():
        ax.set_axis_off()
    for cc, city, ax in slots:
        g = (fr if cc == "FR" else mx)
        g = g[g.city == city]
        t = truth("FR" if cc == "FR" else "MX", city)
        g.plot(ax=ax, color="#EEF3F8" if cc == "FR" else "#FBEFE6", edgecolor="#AAAAAA", linewidth=0.2)
        O = t["O"]
        ax.scatter(t["xy"][:, 0], t["xy"][:, 1], s=0.5 + 18 * O / O.max(), c="#0072B2" if cc == "FR" else "#D55E00",
                   linewidth=0)
        nm = city                     # cmr10 has no accented glyphs
        ax.set_title(f"{nm} ({len(g)})", fontsize=7)
        ax.set_aspect("equal")
    axes[2, 5].text(0.5, 0.5, "France: INSEE 2023\ncommunes (blue)\n\nMexico: Census 2020\nmunicipalities (orange)\n\n"
                    "point size $\\propto$ workers\nliving in the zone", transform=axes[2, 5].transAxes,
                    ha="center", va="center", fontsize=6.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.25)
    save(fig, name)


def coverage_figure(name="fig03_osm_coverage"):
    """Per-capita amount of each OSM feature group, Mexico relative to France (label-free check)."""
    style()
    js = json.load(open(C.RESULTS / "mx_coverage.json"))
    r = pd.Series(js["ratio"]).drop("pop")
    kept = set(js["kept"])
    r = r.sort_values()
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    colors = ["#0072B2" if g in kept else "#BBBBBB" for g in r.index]
    ax.barh([GROUP_LABELS[g] for g in r.index], r.values, color=colors)
    ax.set_xscale("log")
    ax.axvline(1, color="k", lw=0.8)
    ax.axvspan(1 / 3, 3, color="#0072B2", alpha=0.07, lw=0)
    ax.set_xlabel("per-capita OSM amount, Mexico / France (log)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#0072B2"), plt.Rectangle((0, 0), 1, 1, color="#BBBBBB")],
              labels=["kept (within $\\times 3$)", "dropped"], loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, name)
    return r


# --------------------------------------------------------------------------------------- results
def _order(df):
    return [m for m in MODEL_ORDER if m in set(df.model)]


def loco_figure(df, name="fig04_france_loco", metric="CPC", metric2="CPC_off"):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.2), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    cities = sorted(df.city.unique())
    ms = _order(df)
    w = 0.8 / len(ms)
    for k, m in enumerate(ms):
        d = df[df.model == m].set_index("city").reindex(cities)
        ax.bar(np.arange(len(cities)) + (k - len(ms) / 2 + 0.5) * w, d[metric], w, color=MODEL_COLORS[m],
               label=SHORT.get(m, m))
    ax.set_xticks(np.arange(len(cities)))
    ax.set_xticklabels(cities, rotation=30, ha="right")
    ax.set_ylabel(f"{metric} (held-out city)")
    ax.set_ylim(0.3, 1)
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.68, 1.27), columnspacing=1.0)
    panel(ax, "a")
    ax = axes[1]
    mean = df.groupby("model")[[metric, metric2]].mean().reindex(ms)
    y = np.arange(len(ms))
    ax.scatter(mean[metric], y, color=[MODEL_COLORS[m] for m in ms], marker="o", label="all flows", zorder=3)
    ax.scatter(mean[metric2], y, color=[MODEL_COLORS[m] for m in ms], marker="D", facecolor="white",
               label="between zones", zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(m, m) for m in ms])
    ax.set_xlabel("mean CPC over the 11 cities")
    ax.legend(loc="lower right")
    panel(ax, "b")
    save(fig, name)


def ablation_figure(df, name="fig05_ablation"):
    style()
    m = df.groupby("model")[["CPC", "CPC_off"]].mean()
    full = m.loc["ours (full)"]
    m = m.drop("ours (full)").sort_values("CPC_off")
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    y = np.arange(len(m))
    ax.barh(y - 0.18, (m.CPC - full.CPC) * 100, 0.36, color="#0072B2", label="all flows")
    ax.barh(y + 0.18, (m.CPC_off - full.CPC_off) * 100, 0.36, color="#56B4E9", label="between zones")
    ax.set_yticks(y)
    ax.set_yticklabels(m.index)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("change in mean CPC vs. full model (points)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", visible=False)
    save(fig, name)


def mexico_bars(df, name="fig06_mexico_zero_shot", metrics=("CPC", "CPC_off")):
    style()
    fig, axes = plt.subplots(1, len(metrics), figsize=(WIDE, 2.1), sharey=False)
    cities = C.MX_CITIES
    ms = _order(df)
    w = 0.8 / len(ms)
    for ax, met, letter in zip(axes, metrics, "abc"):
        for k, m in enumerate(ms):
            d = df[df.model == m].set_index("city").reindex(cities)
            ax.bar(np.arange(len(cities)) + (k - len(ms) / 2 + 0.5) * w, d[met], w, color=MODEL_COLORS[m],
                   label=SHORT.get(m, m), yerr=d.get("CPC_seed_sd") if met == "CPC" else None,
                   error_kw={"lw": 0.5})
        ax.set_xticks(np.arange(len(cities)))
        ax.set_xticklabels([c.replace("Valle de Mexico", "V. de Mexico") for c in cities], rotation=15)
        ax.set_ylabel({"CPC": "CPC, all flows", "CPC_off": "CPC, between municipalities"}.get(met, met))
        ax.set_ylim(0, 1)
        panel(ax, letter)
    axes[0].legend(ncol=7, loc="upper center", bbox_to_anchor=(1.1, 1.2), columnspacing=1.0)
    save(fig, name)


def scatter_obs_pred(ax, T, P, color, label):
    off = ~np.eye(len(T), dtype=bool)
    t, p = T[off], P[off]
    m = (t > 0) | (p > 0)
    ax.scatter(t[m] + 1, p[m] + 1, s=3, color=color, alpha=0.5, linewidth=0, label=label)
    lim = [1, max(t.max(), p.max()) * 1.5]
    ax.plot(lim, lim, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("observed flow + 1")
    ax.set_ylabel("predicted flow + 1")


def distance_distribution(ax, T, P_by_model, D, bins=None):
    off = ~np.eye(len(T), dtype=bool)
    bins = bins if bins is not None else np.logspace(np.log10(max(D[off].min(), 0.5)), np.log10(D[off].max()), 18)
    h, _ = np.histogram(D[off], bins, weights=T[off])
    x = np.sqrt(bins[1:] * bins[:-1])
    ax.plot(x, h / h.sum(), color="k", lw=1.6, label="observed")
    for m, P in P_by_model.items():
        hp, _ = np.histogram(D[off], bins, weights=P[off])
        ax.plot(x, hp / hp.sum(), color=MODEL_COLORS[m], lw=1.0, label=SHORT.get(m, m))
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("distance between centroids (km)")
