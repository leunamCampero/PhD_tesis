"""Figures of the extended study (59 French areas, 27 Mexican metros)."""
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from . import config as C
from .figures import flow_map, pred, truth
from .plotting import COL, WIDE, panel, save, style

EXT = C.RESULTS / "ext"
TRAIN_C, TEST_C = "#0072B2", "#D55E00"
OURS = "Ours (SF-DC v3)"
COLORS = {"Radiation": "#999999", "Gravity": "#E69F00", "GAT": "#56B4E9", "Deep Gravity": "#D55E00",
          "Deep Gravity + multi-scale": "#F0A07A", "GBM": "#CC79A7", "GBM + multi-scale": "#882255",
          OURS: "#0072B2"}
ORDER = list(COLORS)
LABEL = {OURS: "Ours (SF-DC v3)", "Deep Gravity + multi-scale": "Deep Grav. + multi-scale",
         "Deep Gravity": "Deep Gravity"}
DISPLAY = {}


def show(c):
    if not DISPLAY:
        for p in (C.FRANCE / "areas_ext.json", C.MEXICO / "metros_ext.json"):
            DISPLAY.update({k: v.get("display", k) for k, v in json.loads(p.read_text(encoding="utf-8")).items()})
        DISPLAY["Valle de Mexico"] = "Valle de México"
    return DISPLAY.get(c, c)


def split():
    return json.loads((C.RESULTS / "split_ext.json").read_text(encoding="utf-8"))


def areas_map(name="fig12_areas_ext"):
    style()
    s = split()
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    fr = gpd.read_file(C.FRANCE / "zones_france_ext.gpkg").to_crs(C.CRS_FR)
    mx = gpd.read_file(C.MEXICO / "zones_mexico_ext.gpkg").to_crs(C.CRS_MX)
    # administrative borders, drawing only (not model inputs):
    #   France: 13 regions + 96 departements (gregoiredavid/france-geojson, simplified IGN/OSM)
    #   Mexico: 32 states (angelnmara/geojson, mexicoHigh)
    regs = gpd.read_file(C.FRANCE / "regions_france_simplified.geojson").to_crs(C.CRS_FR)
    regs = regs[regs.nom != "Corse"]
    deps = gpd.read_file(C.FRANCE / "departements_france_simplified.geojson").to_crs(C.CRS_FR)
    deps = deps[~deps.code.isin(["2A", "2B"])]
    states = gpd.read_file(C.MEXICO / "states_mexico.geojson").to_crs(C.CRS_MX)
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 2.9), gridspec_kw=dict(width_ratios=[1, 1.25]))
    # France: departements (thin) and regions (thick)
    deps.plot(ax=axs[0], color="#F4F4F4", edgecolor="#D2D2D2", linewidth=0.25)
    regs.boundary.plot(ax=axs[0], color="#7A7A7A", linewidth=0.6)
    # Mexico: all 32 states
    states.plot(ax=axs[1], color="#F4F4F4", edgecolor="#8A8A8A", linewidth=0.45)
    for ax, g, tr, te, title in [(axs[0], fr, s["FR_TRAIN"], s["FR_TEST"],
                                  "France: 59 areas, 13 regions (INSEE 2023)"),
                                 (axs[1], mx, s["MX_TRAIN"], s["MX_TEST"],
                                  "Mexico: 27 metros, 32 states (Census 2020)")]:
        d = g.dissolve(by="city").reset_index()
        d["role"] = np.where(d.city.isin(te), "test", "train")
        d.plot(ax=ax, color=np.where(d.role == "test", TEST_C, TRAIN_C), edgecolor="none", alpha=0.9, zorder=3)
        te_d = d[d.role == "test"].copy()
        te_d["x"] = [p.representative_point().x for p in te_d.geometry]
        te_d = te_d.sort_values("x")
        key = []
        for k, (_, r) in enumerate(te_d.iterrows(), 1):
            p = r.geometry.representative_point()
            if ax is axs[0]:
                lab = {"Cherbourg-en-Cotentin": "Cherbourg"}.get(r.city, show(r.city))
                off = {"Cherbourg-en-Cotentin": (-4, 3, "right"), "Arras": (-4, -2, "right"),
                       "Lille": (3, 2, "left"), "Rouen": (3, 4, "left"), "Le Mans": (0, 9, "center")}.get(r.city, (3, 2, "left"))
            else:
                lab, off = str(k), (2, 2, "left")
                key.append(f"{k} {show(r.city)}")
            ax.annotate(lab, (p.x, p.y), xytext=off[:2], textcoords="offset points", fontsize=6, ha=off[2],
                        color="#5A2A00", zorder=4, path_effects=halo)
        if key:
            ax.text(0.80, 1.0, "test metros:\n" + "\n".join(key), transform=ax.transAxes, fontsize=5.5,
                    va="top", ha="left", color="#5A2A00")
        ax.set_title(title, loc="left")
        ax.set_axis_off()
        ax.set_aspect("equal")
    fig.legend(handles=[
        Patch(color=TRAIN_C, label=f"training: {len(s['FR_TRAIN'])} French areas + {len(s['MX_TRAIN'])} Mexican metros"),
        Patch(color=TEST_C, label=f"test, never used to train: {len(s['FR_TEST'])} + {len(s['MX_TEST'])}"),
        Patch(facecolor="#F4F4F4", edgecolor="#7A7A7A", label="French regions (thin lines: départements) / Mexican states")],
        loc="lower center", ncol=3, fontsize=6, frameon=False, handlelength=1.2, bbox_to_anchor=(0.5, 0.07))
    panel(axs[0], "a"); panel(axs[1], "b")
    save(fig, name)


def load_results():
    out = []
    for st in ["E1", "E2", "E3", "E4"]:
        for p in sorted(EXT.glob(f"{st}*.csv")):          # E3.csv or the per-group files E3_a.csv, ...
            out.append(pd.read_csv(p).assign(stage=st))
    return pd.concat(out, ignore_index=True)


def summary_table(r, metric="CPC"):
    r = r.copy()
    r["exp"] = r.stage + np.where((r.stage == "E4") & (r.country == "FR"), " (FR)", "")
    t = r.groupby(["model", "exp"])[metric].mean().unstack()
    return t.reindex([m for m in ORDER if m in t.index])


def bars(r, stage, country, name, metrics=("CPC", "CPC_off"), title=None):
    style()
    d = r[(r.stage == stage) & (r.country == country)]
    models = [m for m in ORDER if m in d.model.unique()]
    fig, axs = plt.subplots(1, len(metrics), figsize=(WIDE, 2.4), sharey=True)
    for ax, met in zip(np.atleast_1d(axs), metrics):
        means = d.groupby("model")[met].mean().reindex(models)
        y = np.arange(len(models))
        ax.barh(y, means.values, color=[COLORS[m] for m in models], height=0.65)
        for k, m in enumerate(models):
            v = d[d.model == m][met].values
            ax.scatter(v, np.full(len(v), k) + np.random.default_rng(k).uniform(-0.2, 0.2, len(v)), s=5,
                       color="#222222", alpha=0.5, zorder=3, linewidths=0)
            ax.text(1.03, k, f"{means[m]:.3f}", va="center", fontsize=6.5,
                    fontweight="bold" if means[m] == means.max() else "normal")
        ax.set_yticks(y, [LABEL.get(m, m) for m in models])
        ax.set_xlim(0, 1.14)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel({"CPC": "CPC, all flows", "CPC_off": "CPC, between zones only"}[met])
        ax.invert_yaxis()
    if title:
        fig.suptitle(title, fontsize=8, y=1.02)
    save(fig, name)


def per_city(r, stage, country, name, models):
    style()
    d = r[(r.stage == stage) & (r.country == country)]
    t = d.pivot_table(index="city", columns="model", values="CPC").reindex(columns=models)
    t = t.loc[t[models[0]].sort_values().index]
    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    x = np.arange(len(t))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w, t[m], width=w, color=COLORS[m], label=LABEL.get(m, m))
    ax.set_xticks(x, [show(c) for c in t.index], rotation=30, ha="right")
    ax.set_ylabel("CPC")
    ax.set_ylim(0, 1)
    ax.legend(ncol=len(models), loc="upper left", bbox_to_anchor=(0, 1.15))
    save(fig, name)


def dev_figure(name="fig15_dev_variants"):
    style()
    d = pd.concat([pd.read_csv(f) for f in EXT.glob("dev*.csv")])
    s = d.groupby("model")[["CPC", "CPC_off"]].mean().sort_values("CPC")
    sel = json.loads((EXT / "selected_variant.json").read_text())["selected"]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    y = np.arange(len(s))
    col = ["#0072B2" if m == f"Ours {sel}" else ("#9CC3E0" if m.startswith("Ours") else "#CC79A7") for m in s.index]
    ax.barh(y, s.CPC, color=col)
    for k, v in enumerate(s.CPC):
        ax.text(v + 0.005, k, f"{v:.3f}", va="center", fontsize=6.5)
    ax.set_yticks(y, s.index)
    ax.set_xlim(s.CPC.min() - 0.08, s.CPC.max() + 0.05)
    ax.set_xlabel("mean CPC, 16 Mexican training metros (4-fold)")
    save(fig, name)


def maps(city, models, stage="E3", name=None, top=30):
    style()
    t = truth(stage, city)
    z = gpd.read_file(C.MEXICO / "zones_mexico_ext.gpkg").to_crs(C.CRS_MX)
    z = z[z.city == city].set_index("code").loc[t["codes"]].reset_index()
    T = t["T"].astype(float)
    xy = t["xy"]
    panels = [("observed (Census 2020)", T, "#333333")] + [(m, pred(stage, city, m), COLORS[m]) for m in models]
    vmax = np.max([np.where(np.eye(len(T)) > 0, 0, M).max() for _, M, _ in panels])
    fig, axs = plt.subplots(1, len(panels), figsize=(WIDE, 2.4))
    from .metrics import cpc
    for ax, (lab, M, col) in zip(axs, panels):
        flow_map(ax, z, xy, M, t["O"], top=top, color=col, vmax=vmax)
        if lab.startswith("observed"):
            ax.set_title(lab)
        else:
            off = lambda A: A - np.diag(np.diag(A))
            ax.set_title(f"{LABEL.get(lab, lab)}\nCPC {cpc(T, M):.2f} | between {cpc(off(T), off(M)):.2f}")
        ax.set_axis_off()
    fig.suptitle(f"{show(city)} ({len(T)} municipalities, test metro)", fontsize=8, y=1.13)
    save(fig, name or f"fig16_map_{city.replace(' ', '_')}")


# ----------------------------------------------------------------------------- the two countries (59 + 27 areas)
def countries(fr, mx, cov=None, name="fig17_ext_countries"):
    """(a) zone population, (b) own-zone share vs median zone size per area, (c) OSM per-capita coverage."""
    from .figures import GROUP_LABELS
    from .models import coverage_ratio
    style()
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    pf = np.concatenate([c.X.population.values for c in fr]).astype(float)
    pm = np.concatenate([c.X.population.values for c in mx]).astype(float)
    bins = np.logspace(1, 7.2, 40)
    axs[0].hist(pf, bins=bins, color=TRAIN_C, alpha=0.7, density=True, label=f"France ({len(pf):,} communes)")
    axs[0].hist(pm, bins=bins, color=TEST_C, alpha=0.7, density=True, label=f"Mexico ({len(pm)} municipalities)")
    axs[0].set_xscale("log")
    axs[0].set_xlabel("zone population")
    axs[0].set_yticks([])
    axs[0].legend(loc="upper left", fontsize=6, frameon=False)
    for cs, col, lab in [(fr, TRAIN_C, "France"), (mx, TEST_C, "Mexico")]:
        x = [np.median(c.X.population.values) for c in cs]
        y = [np.trace(c.T) / c.T.sum() for c in cs]
        axs[1].scatter(x, y, s=9, color=col, label=lab, alpha=0.85, linewidths=0)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("median zone population of the area")
    axs[1].set_ylabel("workers who stay in their zone")
    axs[1].set_ylim(0, 1)
    axs[1].legend(loc="upper left", fontsize=6, frameon=False)
    r = pd.Series(coverage_ratio(*(cov or (fr, mx)))).drop("pop").sort_values()
    kept = [g for g, v in r.items() if 1 / 3 <= v <= 3]
    axs[2].barh([GROUP_LABELS[g] for g in r.index], r.values,
                color=["#0072B2" if g in kept else "#BBBBBB" for g in r.index])
    axs[2].set_xscale("log")
    axs[2].axvline(1, color="k", lw=0.8)
    axs[2].axvspan(1 / 3, 3, color="#0072B2", alpha=0.07, lw=0)
    axs[2].set_xlabel("OSM per inhabitant, MX / FR")
    axs[2].tick_params(axis="y", labelsize=6)
    axs[2].grid(axis="y", visible=False)
    for a, l in zip(axs, "abc"):
        panel(a, l)
    fig.tight_layout()
    save(fig, name)
    self_fr = np.sum([np.trace(c.T) for c in fr]) / np.sum([c.T.sum() for c in fr])
    self_mx = np.sum([np.trace(c.T) for c in mx]) / np.sum([c.T.sum() for c in mx])
    return dict(self_fr=self_fr, self_mx=self_mx, ratio=np.median(pm) / np.median(pf), coverage=r, kept=kept,
                bld=1 / r.get("bld", np.nan))


def _test_cities(stage, country="MX"):
    s = split()
    return s["MX_TEST"] if country == "MX" else s["FR_TEST"]


def with_mexico(r, name="fig18_ext_with_mexico"):
    """CPC between zones on the Mexican test metros: trained on France only (E2) -> France + Mexico (E3)."""
    style()
    d = r[(r.country == "MX") & r.stage.isin(["E2", "E3"])]
    m = d.groupby(["model", "stage"]).CPC_off.mean().unstack()
    m = m.reindex([x for x in ORDER if x in m.index])
    fig, ax = plt.subplots(figsize=(COL * 1.25, 2.3))
    for k, (mo, row) in enumerate(m.iterrows()):
        ax.annotate("", (row.E3, k), (row.E2, k), arrowprops=dict(arrowstyle="-|>", color=COLORS[mo], lw=1.4))
        ax.scatter([row.E2], [k], color=COLORS[mo], s=14, zorder=3)
        ax.text(max(row.E2, row.E3) + 0.01, k, f"{row.E2:.2f} → {row.E3:.2f}", va="center", fontsize=6)
    ax.set_yticks(range(len(m)), [LABEL.get(x, x) for x in m.index])
    ax.invert_yaxis()
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("CPC between municipalities, 11 Mexican test metros")
    ax.set_title("dot: France only (E2)   arrow: + 16 Mexican metros (E3)", fontsize=7)
    save(fig, name)
    return m


def self_share(models, name="fig19_ext_selfshare"):
    """Share of workers who stay in their municipality: observed vs predicted, per Mexican test metro."""
    style()
    cities = split()["MX_TEST"]
    fig, axs = plt.subplots(1, 2, figsize=(WIDE * 0.75, 2.5), sharey=True)
    err = {}
    for ax, st, title in [(axs[0], "E2", "E2: trained on France only"), (axs[1], "E3", "E3: France + 16 Mexican metros")]:
        for mo in models:
            ob, pr = [], []
            for c in cities:
                t = truth(st, c)["T"].astype(float)
                P = pred(st, c, mo)
                ob.append(np.trace(t) / t.sum())
                pr.append(np.trace(P) / P.sum())
            ax.scatter(ob, pr, s=12, color=COLORS[mo], label=LABEL.get(mo, mo), alpha=0.9, linewidths=0)
            err[(st, mo)] = 100 * np.mean(np.abs(np.array(pr) - np.array(ob)))
        ax.plot([0.4, 1], [0.4, 1], color="k", lw=0.7)
        ax.set_xlim(0.4, 1); ax.set_ylim(0.4, 1)
        ax.set_xlabel("observed share staying in own municipality")
        ax.set_title(title, fontsize=7)
    axs[0].set_ylabel("predicted share")
    axs[1].legend(loc="lower right", fontsize=6, frameon=False)
    panel(axs[0], "a"); panel(axs[1], "b")
    save(fig, name)
    return err


def scatter_off(models, stage="E3", name="fig20_ext_scatter"):
    """Observed vs predicted flows between different municipalities, all Mexican test metros pooled."""
    from .metrics import cpc
    style()
    cities = split()["MX_TEST"]
    fig, axs = plt.subplots(1, len(models), figsize=(WIDE, 2.0), sharex=True, sharey=True)
    for ax, mo in zip(axs, models):
        ob, pr = [], []
        for c in cities:
            t = truth(stage, c)["T"].astype(float)
            P = pred(stage, c, mo)
            off = ~np.eye(len(t), dtype=bool)
            ob.append(t[off]); pr.append(P[off])
        ob, pr = np.concatenate(ob), np.concatenate(pr)
        ax.scatter(ob + 1, pr + 1, s=3, color=COLORS[mo], alpha=0.5, linewidths=0)
        ax.plot([1, 1e6], [1, 1e6], color="k", lw=0.7)
        ax.set_xscale("log"); ax.set_yscale("log")
        rho = np.corrcoef(np.log1p(ob), np.log1p(pr))[0, 1]
        ax.set_title(f"{LABEL.get(mo, mo)}\ncorr(log) {rho:.2f}", fontsize=7)
        ax.set_xlabel("observed + 1")
    axs[0].set_ylabel("predicted + 1")
    save(fig, name)
