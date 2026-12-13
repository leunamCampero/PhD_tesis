"""Figures, numbers (values.tex) and table of the extended study, from results/ext/*.csv.

Usage: python tools/report_ext.py
"""
import json
import sys

sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from odmx import config as C, figures_ext as F, report as R
from odmx.plotting import WIDE, save, style

EXT = C.RESULTS / "ext"
OURS = F.OURS
STAGES = [("E1", "FR", "One"), ("E2", "MX", "Two"), ("E3", "MX", "Three"), ("E4", "MX", "Four"),
          ("E4", "FR", "FourFR")]
EXP_LABEL = {"One": "E1: France $\\to$ France", "Two": "E2: France $\\to$ Mexico",
             "Three": "E3: France + Mexico $\\to$ Mexico", "Four": "E4: Mexico $\\to$ Mexico",
             "FourFR": "E4: Mexico $\\to$ France"}
SHORT = {"One": "E1\nFR→FR", "Two": "E2\nFR→MX", "Three": "E3\nFR+MX→MX", "Four": "E4\nMX→MX",
         "FourFR": "E4\nMX→FR"}

r = F.load_results()
s = F.split()

# ---------------------------------------------------------------- data counts
import geopandas as gpd
fr = gpd.read_file(C.FRANCE / "zones_france_ext.gpkg")
mx = gpd.read_file(C.MEXICO / "zones_mexico_ext.gpkg")
for nm, g in [("Fr", fr), ("Mx", mx)]:
    n = g.groupby("city").size()
    up = nm.upper()
    R.put(f"X{nm}Areas", len(n))
    R.put(f"X{nm}Zones", f"{n.sum():,}")
    for part in ["Train", "Test"]:
        c = s[f"{up}_{part.upper()}"]
        R.put(f"X{nm}{part}", len(c))
        R.put(f"X{nm}{part}Zones", f"{n.reindex(c).sum():,}")

# ---------------------------------------------------------------- dev stage
sel = json.loads((EXT / "selected_variant.json").read_text())
R.put("XSelected", sel["selected"])
dev = pd.concat([pd.read_csv(f) for f in EXT.glob("dev*.csv")])
dm = dev.groupby("model")[["CPC", "CPC_off"]].mean()
R.put("XDevVone", dm.loc["Ours v1", "CPC"], "{:.3f}")
R.put("XDevSel", dm.loc[f"Ours {sel['selected']}", "CPC"], "{:.3f}")
R.put("XDevSelOff", dm.loc[f"Ours {sel['selected']}", "CPC_off"], "{:.3f}")
R.put("XDevVoneOff", dm.loc["Ours v1", "CPC_off"], "{:.3f}")
base_dev = dm[~dm.index.str.startswith("Ours")]
if len(base_dev):
    b = base_dev.CPC.idxmax()
    R.put("XDevBestBase", b)
    R.put("XDevBestBaseCPC", base_dev.loc[b, "CPC"], "{:.3f}")
    R.put("XDevBestBaseOff", base_dev.loc[b, "CPC_off"], "{:.3f}")
print(dm.round(3))

# ---------------------------------------------------------------- per experiment
rows = []
for st, ctry, w in STAGES:
    d = r[(r.stage == st) & (r.country == ctry)]
    if d.empty:
        continue
    m = d.groupby("model")[["CPC", "CPC_off"]].mean()
    base = m.drop(index=OURS, errors="ignore")
    bb = base.CPC.idxmax()
    bo = base.CPC_off.idxmax()
    R.put(f"X{w}Ours", m.loc[OURS, "CPC"], "{:.3f}")
    R.put(f"X{w}OursOff", m.loc[OURS, "CPC_off"], "{:.3f}")
    R.put(f"X{w}Best", bb)
    R.put(f"X{w}BestCPC", base.loc[bb, "CPC"], "{:.3f}")
    R.put(f"X{w}BestOff", base.CPC_off.max(), "{:.3f}")
    R.put(f"X{w}BestOffName", bo)
    R.put(f"X{w}Grav", m.loc["Gravity", "CPC"], "{:.3f}")
    piv = d.pivot_table(index="city", columns="model", values="CPC")
    pivo = d.pivot_table(index="city", columns="model", values="CPC_off")
    R.put(f"X{w}Wins", int((piv.idxmax(axis=1) == OURS).sum()))
    R.put(f"X{w}WinsOff", int((pivo.idxmax(axis=1) == OURS).sum()))
    R.put(f"X{w}N", len(piv))
    R.put(f"X{w}Gain", 100 * (m.loc[OURS, "CPC"] - base.loc[bb, "CPC"]), "{:+.1f}")
    R.put(f"X{w}GainOff", 100 * (m.loc[OURS, "CPC_off"] - base.CPC_off.max()), "{:+.1f}")
    rows.append(m.assign(exp=w))
    print(st, ctry, "\n", m.sort_values("CPC", ascending=False).round(3))
tab = pd.concat(rows)
R.write_tex()

# ---------------------------------------------------------------- LaTeX table
exps = [w for _, _, w in STAGES if w in set(tab.exp)]
models = [mo for mo in F.ORDER if mo in set(tab.index)]
head = {"One": "E1", "Two": "E2", "Three": "E3", "Four": "E4", "FourFR": "E4"}
sub = {"One": "FR$\\to$FR", "Two": "FR$\\to$MX", "Three": "FR+MX$\\to$MX", "Four": "MX$\\to$MX",
       "FourFR": "MX$\\to$FR"}
L = [r"\begin{tabular}{l" + "c" * len(exps) + "}", r"\toprule",
     "Model & " + " & ".join(head[e] for e in exps) + r"\\",
     " & " + " & ".join(sub[e] for e in exps) + r"\\", r"\midrule"]
for mo in models:
    cells = []
    for e in exps:
        t = tab[tab.exp == e]
        if mo not in t.index:
            cells.append("--")
            continue
        a, b = t.loc[mo, "CPC"], t.loc[mo, "CPC_off"]
        fa = f"\\textbf{{{a:.3f}}}" if np.isclose(a, t.CPC.max()) else f"{a:.3f}"
        fb = f"\\textbf{{{b:.3f}}}" if np.isclose(b, t.CPC_off.max()) else f"{b:.3f}"
        cells.append(f"{fa} / {fb}")
    name = "\\ours{} (proposed)" if mo == OURS else mo
    L.append(f"{name} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
(C.ROOT / "paper" / "tables" / "tab_ext.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
(C.ROOT / "slides" / "tab_ext.tex").write_text("\n".join(L).replace("\\ours{} (proposed)",
                                                "\\textcolor{ours}{\\textbf{Ours (SF-DC)}}") + "\n",
                                               encoding="utf-8")

# ---------------------------------------------------------------- figures
F.areas_map()
F.dev_figure()


def overview(name="fig13_ext_overview"):
    """One picture: ours vs the best competitor vs gravity, per experiment, CPC and CPC between zones."""
    style()
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 2.5), sharey=True)
    for ax, met, lab in [(axs[0], "CPC", "CPC, all flows"), (axs[1], "CPC_off", "CPC, between zones only")]:
        x = np.arange(len(exps))
        o = [tab[tab.exp == e].loc[OURS, met] for e in exps]
        bnames = [tab[(tab.exp == e)].drop(index=OURS)[met].idxmax() for e in exps]
        bv = [tab[tab.exp == e].loc[bn, met] for e, bn in zip(exps, bnames)]
        g = [tab[tab.exp == e].loc["Gravity", met] for e in exps]
        w = 0.27
        ax.bar(x - w, o, w, color=F.COLORS[OURS], label="Ours (SF-DC)")
        ax.bar(x, bv, w, color="#882255", label="best competitor")
        ax.bar(x + w, g, w, color=F.COLORS["Gravity"], label="Gravity")
        for k in range(len(exps)):
            ax.text(x[k] - w, o[k] + 0.01, f"{o[k]:.2f}", ha="center", fontsize=6, rotation=90)
            ax.text(x[k], bv[k] + 0.01, f"{bv[k]:.2f}", ha="center", fontsize=6, rotation=90)
            ax.text(x[k], 0.03, bnames[k].replace(" + multi-scale", "+MS").replace("Deep Gravity", "DG"),
                    ha="center", fontsize=5.5, rotation=90, color="white")
        ax.set_xticks(x, [SHORT[e] for e in exps], fontsize=6)
        ax.set_ylim(0, 1.12)
        ax.set_title(lab)
    axs[0].set_ylabel("mean CPC over test areas")
    axs[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.25), frameon=False)
    save(fig, name)


overview()
for st, ctry, w in STAGES:
    if w in exps:
        F.bars(r, st, ctry, f"fig14_ext_{st}_{ctry}")
cmp = [OURS, "GBM + multi-scale", "GBM", "Deep Gravity", "Gravity"]
F.per_city(r, "E3", "MX", "fig14_ext_E3_cities", [m for m in cmp if m in set(r[r.stage == "E3"].model)])
F.per_city(r, "E2", "MX", "fig14_ext_E2_cities", [m for m in cmp if m in set(r[r.stage == "E2"].model)])
for city in ["Oaxaca de Juarez", "Xalapa", "San Luis Potosi"]:
    mods = [m for m in [OURS, "GBM + multi-scale", "Gravity"] if m in set(r[r.stage == "E3"].model)]
    F.maps(city, mods, stage="E3")

# ---------------------------------------------------------------- the two countries + mechanism figures
from odmx import dataset
from odmx.figures import GROUP_LABELS
FR = dataset.load_france(s["FR_TRAIN"] + s["FR_TEST"], ext=True)
MX = dataset.load_mexico(s["MX_TRAIN"] + s["MX_TEST"], ext=True)
st = F.countries(FR, MX, cov=(FR[:len(s["FR_TRAIN"])], MX[:len(s["MX_TRAIN"])]))
R.put("XFrSelf", 100 * st["self_fr"], "{:.0f}%")
R.put("XMxSelf", 100 * st["self_mx"], "{:.0f}%")
R.put("XZoneRatio", st["ratio"], "{:.0f}")
R.put("XBldRatio", st["bld"], "{:.0f}")
R.put("XKept", " and ".join(GROUP_LABELS[g] for g in st["kept"]) if st["kept"] else "none")
R.put("XFrWorkers", sum(c.T.sum() for c in FR) / 1e6, "{:.1f}\,M")
R.put("XMxWorkers", sum(c.T.sum() for c in MX) / 1e6, "{:.1f}\,M")
print("countries", {k: v for k, v in st.items() if k != "coverage"}, st["coverage"].round(3).to_dict())
F.with_mexico(r)
err = F.self_share([OURS, "GBM + multi-scale", "Deep Gravity"])
print("self-share abs error (pts)", {k: round(v, 1) for k, v in err.items()})
for (stg, mo), v in err.items():
    tag = {"Ours (SF-DC v3)": "Ours", "GBM + multi-scale": "Gbmms", "Deep Gravity": "Dg"}[mo]
    R.put(f"XSelfErr{tag}{'Two' if stg == 'E2' else 'Three'}", v, "{:.1f}")
F.scatter_off([OURS, "GBM + multi-scale", "Deep Gravity", "Gravity"])
F.per_city(r, "E1", "FR", "fig14_ext_E1_cities", [OURS, "Deep Gravity + multi-scale", "Deep Gravity", "GBM", "Gravity"])
R.write_tex()
print("written")
