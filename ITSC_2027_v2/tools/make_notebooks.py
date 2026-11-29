"""Generate the notebooks (python tools/make_notebooks.py [01 02 ...]).

The heavy model training is done by tools/run_experiments.py (results/*.csv, results/predictions/);
the notebooks read those results, explain them and draw every figure of the paper and the slides.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
ONLY = [a for a in sys.argv[1:] if a[:2].isdigit()]


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def write(name, cells):
    if ONLY and not any(name.startswith(o) for o in ONLY):
        return
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NB.mkdir(exist_ok=True)
    nbf.write(nb, NB / name)
    print("wrote", name)


SETUP = r"""
import sys, pathlib, json
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from odmx import config as C, dataset, models as M, metrics, figures as F, report as R
from odmx.plotting import style, save, panel, COL, WIDE, MODEL_COLORS, MODEL_ORDER, SHORT
style(); pd.set_option("display.width", 160); pd.set_option("display.precision", 3)
OURS = "ScaleFree-DC (ours)"
def load(stage):   # results/<stage>__<model group>.csv written by tools/run_experiments.py
    return pd.concat([pd.read_csv(f) for f in sorted(C.RESULTS.glob(f"{stage}__*.csv"))], ignore_index=True)
"""

# ============================================================================================ 01
write("01_data_france_mexico.ipynb", [
    md(r"""
# 01 · Data: French benchmark and Mexican metros

**Question.** What do we know in each country, and how different are the two?

| | France (training, benchmark) | Mexico (test) |
|---|---|---|
| OD ground truth | INSEE home–work flows 2023, commune → commune | INEGI Census 2020 extended questionnaire, municipality → municipality; EOD 2017 (Valle de México) |
| Zones | communes (Paris, Lyon: arrondissements) | municipalities |
| Study areas | core + communes sending ≥ 15 % of workers to the core (INSEE *aire d'attraction* rule), contiguous | official metropolitan zones 2020 (SEDATU–CONAPO–INEGI) |
| Inputs given to every model | workers living in each zone $O_i$, population $N_i$, OSM features, distances | same |

Data sources and licences: `data/README.md`.
"""),
    code(SETUP + r"""
fr = dataset.load_france(); mx = dataset.load_mexico()
rows = []
for c in fr + mx:
    rows.append({"country": c.country, "area": c.name, "zones": c.n, "workers": c.T.sum(),
                 "population": c.X.population.sum(), "median zone pop.": np.median(c.X.population),
                 "own-zone share": np.trace(c.T) / c.T.sum(), "city scale L (km)": M.city_scale(c)})
tab = pd.DataFrame(rows); tab
"""),
    md(r"""
The two countries differ most in **zone size**: a Mexican municipality has a median population 30–100×
larger than a French commune. As a result, most Mexican workers work in their own municipality, while in
France only a third or so do. A model trained on French communes therefore has to **extrapolate** to
Mexican municipalities, which is the main difficulty of the transfer.
"""),
    code(r"""
s = tab.groupby("country").agg(zones=("zones", "sum"), workers=("workers", "sum"),
                               own=("own-zone share", "mean"), med=("median zone pop.", "median"))
R.put("FRzones", int(s.loc["FR", "zones"]), "{:,}"); R.put("FRworkers", s.loc["FR", "workers"] / 1e6, "{:.1f}\\,M")
R.put("MXzones", int(s.loc["MX", "zones"]), "{:,}"); R.put("MXworkers", s.loc["MX", "workers"] / 1e6, "{:.1f}\\,M")
R.put("FRself", s.loc["FR", "own"] * 100, "{:.0f}%"); R.put("MXself", s.loc["MX", "own"] * 100, "{:.0f}%")
R.put("FRselfmin", tab[tab.country == "FR"]["own-zone share"].min() * 100, "{:.0f}%")
R.put("MXselfmax", tab[tab.country == "MX"]["own-zone share"].max() * 100, "{:.0f}%")
R.put("zoneSizeRatio", s.loc["MX", "med"] / s.loc["FR", "med"], "{:.0f}")
s
"""),
    md("## Study areas (points = zone centroids, size ∝ workers living there)"),
    code(r"""
F.overview_maps()
from IPython.display import Image; Image(str(C.FIGURES / "fig02_study_areas.png"), width=900)
"""),
    md(r"""
## OpenStreetMap completeness: Mexico vs France

For each feature group we compare the median **per-capita** amount in the Mexican metros with the French
areas. This check uses only inputs (no OD data), so it can be run in any new city before predicting.
Buildings are mapped far less in Mexico; roads and points of interest much less unequally.
"""),
    code(r"""
ratio = M.coverage_ratio(fr, mx); kept = M.select_groups(fr, mx)
json.dump({"ratio": ratio, "kept": kept}, open(C.RESULTS / "mx_coverage.json", "w"), indent=1)
r = F.coverage_figure()
dropped = [F.GROUP_LABELS[g] for g in ratio if g not in kept]
R.put("MXdropped", ", ".join(dropped) if dropped else "no group")
R.put("bldRatio", 1 / ratio["bld"], "{:.0f}")
pd.Series(ratio).rename("Mexico / France per capita").to_frame().assign(kept=lambda d: d.index.isin(kept))
"""),
    code(r"""
from IPython.display import Image; Image(str(C.FIGURES / "fig03_osm_coverage.png"), width=450)
"""),
    code("R.write_tex()"),
])

# ============================================================================================ 02
write("02_france_benchmark.ipynb", [
    md(r"""
# 02 · French benchmark: leave-one-city-out

Train on 10 French areas, predict the 11th, for every area. **Every design choice of the proposed model
was made here** — the Mexican data are never used for tuning.

Metric: **CPC** (common part of commuters), $2\sum\min(T,\hat T)/(\sum T+\sum \hat T)$, 1 = perfect.
`CPC_off` is the same on the flows between *different* zones only (harder: it excludes people working in
their own zone).
"""),
    code(SETUP + r"""
df = load("fr_loco")
summary = df.groupby("model")[["CPC", "CPC_off", "corr_log", "dist_err", "dest_cpc"]].mean().reindex(
    [m for m in MODEL_ORDER if m in set(df.model)])
summary
"""),
    code(r"""
wide = df.pivot(index="city", columns="model", values="CPC")[summary.index]
wins = (wide.idxmax(axis=1) == OURS).sum()
R.put("FRoursCPC", summary.loc[OURS, "CPC"], "{:.3f}"); R.put("FRoursCPCoff", summary.loc[OURS, "CPC_off"], "{:.3f}")
best_base = summary.drop(OURS).CPC.idxmax()
R.put("FRbestBase", SHORT.get(best_base, best_base)); R.put("FRbestBaseCPC", summary.loc[best_base, "CPC"], "{:.3f}")
R.put("FRbestBaseCPCoff", summary.drop(OURS).CPC_off.max(), "{:.3f}")
R.put("FRgravCPC", summary.loc["Gravity", "CPC"], "{:.3f}")
R.put("FRwins", int(wins)); print("cities where ours is best:", wins, "/ 11")
wide.round(3)
"""),
    code(r"""
F.loco_figure(df[df.model.isin(MODEL_ORDER)])
from IPython.display import Image; Image(str(C.FIGURES / "fig04_france_loco.png"), width=900)
"""),
    md(r"""
## Other variants (same protocol)

* `ours v1 (fine zones only)`: the proposed model trained on communes only (first version).
* `GBM + multi-scale`, `Deep Gravity + multi-scale`: the two best baselines given the same multi-scale
  training as the final proposed model (fairness check).
"""),
    code(r"""
df.groupby("model")[["CPC", "CPC_off", "corr_log", "dist_err"]].mean().sort_values("CPC", ascending=False)
"""),
    md(r"""
## Choosing the design for Mexico without Mexican data: coarse French zones

Mexican municipalities are much larger than French communes. To imitate that in France, the held-out
area is also evaluated on a **coarse zoning** (core communes merged into one zone, the other communes
grouped by k-means into $k=\mathrm{clip}(n/8,6,40)$ super-zones). Rule fixed in advance: keep the variant
with the best mean coarse CPC whose fine CPC is within 0.01 of v1.
"""),
    code(r"""
sc = load("fr_scale")
tab_sc = sc.groupby(["model", "country"])[["CPC", "CPC_off"]].mean().unstack().round(3)
R.put("FRCvOne", tab_sc.loc["v1", ("CPC", "FR-coarse")], "{:.3f}")
R.put("FRCmulti", tab_sc.loc["v1 + multi-scale training", ("CPC", "FR-coarse")], "{:.3f}")
R.put("FRCgbm", tab_sc.loc["GBM", ("CPC", "FR-coarse")], "{:.3f}")
R.put("FRCdg", tab_sc.loc["Deep Gravity", ("CPC", "FR-coarse")], "{:.3f}")
tab_sc
"""),
    md(r"""
## Ablation of the proposed model (France LOCO, one seed)

Each line removes one ingredient. A negative bar means that the ingredient helps.
"""),
    code(r"""
ab = load("fr_ablation")
abm = ab.groupby("model")[["CPC", "CPC_off"]].mean(); display(abm)
F.ablation_figure(ab)
Image(str(C.FIGURES / "fig05_ablation.png"), width=450)
"""),
    code("R.write_tex()"),
])

# ============================================================================================ 03
write("03_transfer_to_mexico.ipynb", [
    md(r"""
# 03 · Transfer to Mexico (zero-shot)

All models are trained on the **11 French areas only** and predict the five Mexican metropolitan zones.
Truth: INEGI Census 2020 municipal commuting (and EOD 2017 for the Valle de México). The proposed model
uses the OSM groups kept by the coverage check of notebook 01 (decided without Mexican flows).
"""),
    code(SETUP + r"""
z = load("mx_zero_shot")
main = z
order = [m for m in MODEL_ORDER if m in set(main.model)]
tab = main.pivot(index="model", columns="city", values="CPC").reindex(order)[C.MX_CITIES]
tab["mean"] = tab.mean(1); tab.round(3)
"""),
    code(r"""
tab_off = main.pivot(index="model", columns="city", values="CPC_off").reindex(order)[C.MX_CITIES]
tab_off["mean"] = tab_off.mean(1); tab_off.round(3)
"""),
    code(r"""
s = main.groupby("model")[["CPC", "CPC_off", "corr_log", "dist_err", "dest_cpc"]].mean().reindex(order)
best_base = s.drop(OURS).CPC.idxmax(); best_base_off = s.drop(OURS).CPC_off.idxmax()
R.put("MXoursCPC", s.loc[OURS, "CPC"], "{:.3f}"); R.put("MXoursCPCoff", s.loc[OURS, "CPC_off"], "{:.3f}")
R.put("MXbestBase", SHORT.get(best_base, best_base)); R.put("MXbestBaseCPC", s.loc[best_base, "CPC"], "{:.3f}")
R.put("MXbestBaseOff", SHORT.get(best_base_off, best_base_off)); R.put("MXbestBaseCPCoff", s.loc[best_base_off, "CPC_off"], "{:.3f}")
R.put("MXdgCPC", s.loc["Deep Gravity", "CPC"], "{:.3f}"); R.put("MXdgCPCoff", s.loc["Deep Gravity", "CPC_off"], "{:.3f}")
R.put("MXgravCPC", s.loc["Gravity", "CPC"], "{:.3f}"); R.put("MXgravCPCoff", s.loc["Gravity", "CPC_off"], "{:.3f}")
R.put("MXwins", int((tab[C.MX_CITIES].idxmax() == OURS).sum()))
R.put("MXwinsOff", int((tab_off[C.MX_CITIES].idxmax() == OURS).sum()))
abl = main.groupby("model")[["CPC", "CPC_off", "self_err"]].mean().sort_values("CPC", ascending=False)
R.put("MXallGroupsCPC", abl.loc["ours, all OSM groups", "CPC"], "{:.3f}")
R.put("MXallGroupsCPCoff", abl.loc["ours, all OSM groups", "CPC_off"], "{:.3f}")
R.put("MXgbmmsCPC", abl.loc["GBM + multi-scale", "CPC"], "{:.3f}")
R.put("MXgbmmsCPCoff", abl.loc["GBM + multi-scale", "CPC_off"], "{:.3f}")
R.put("MXgbmCPC", abl.loc["GBM", "CPC"], "{:.3f}"); R.put("MXgbmCPCoff", abl.loc["GBM", "CPC_off"], "{:.3f}")
R.put("MXdgmsCPCoff", abl.loc["Deep Gravity + multi-scale", "CPC_off"], "{:.3f}")
R.put("MXgbmmsGain", (abl.loc["GBM + multi-scale", "CPC"] - abl.loc["GBM", "CPC"]) * 100, "{:.0f}")
R.put("MXdgmsGain", (abl.loc["Deep Gravity + multi-scale", "CPC"] - abl.loc["Deep Gravity", "CPC"]) * 100, "{:.0f}")
R.put("MXdgmsCPC", abl.loc["Deep Gravity + multi-scale", "CPC"], "{:.3f}")
R.put("MXvOneCPC", abl.loc["ours v1 (fine zones only)", "CPC"], "{:.3f}")
R.put("MXgbmSelfErr", -abl.loc["GBM", "self_err"] * 100, "{:.0f}")
R.put("MXoursSelfErr", -abl.loc[OURS, "self_err"] * 100, "{:.0f}")
display(abl); s
"""),
    code(r"""
F.mexico_bars(main)
from IPython.display import Image; Image(str(C.FIGURES / "fig06_mexico_zero_shot.png"), width=900)
"""),
    md("## Second ground truth: EOD 2017, Valle de México (trips from home to work)"),
    code(r"""
e = load("mx_eod").set_index("model").reindex(order)
R.put("EODoursCPCoff", e.loc[OURS, "CPC_off"], "{:.3f}")
R.put("EODgbmmsCPCoff", e.loc["GBM + multi-scale", "CPC_off"], "{:.3f}")
R.put("EODdgmsCPCoff", load("mx_eod").set_index("model").loc["Deep Gravity + multi-scale", "CPC_off"], "{:.3f}")
R.put("EODgbmCPCoff", e.loc["GBM", "CPC_off"], "{:.3f}"); R.put("EODdgCPCoff", e.loc["Deep Gravity", "CPC_off"], "{:.3f}")
R.put("EODbestBaseCPCoff", e.drop(OURS).CPC_off.max(), "{:.3f}")
R.put("EODbestBase", SHORT.get(e.drop(OURS).CPC_off.idxmax(), e.drop(OURS).CPC_off.idxmax()))
e[["CPC", "CPC_off", "corr_log", "dist_err"]]
"""),
    md(r"""
The EOD counts *trips* (people working at home make none) while the census counts *workers*, so the
diagonal differs a lot (39 % vs 64 % in their own municipality). Between municipalities the two
definitions agree, which is why `CPC_off` is the relevant score here.
"""),
    md("## With some Mexican data: France + the other four metros (leave-one-metro-out)"),
    code(r"""
lo = load("mx_lomo")
lt = lo.pivot(index="model", columns="city", values="CPC_off").reindex(order).dropna(how="all")[C.MX_CITIES]
lt["mean"] = lt.mean(1)
R.put("LOMOoursCPCoff", lt.loc[OURS, "mean"], "{:.3f}"); R.put("LOMObestBaseCPCoff", lt.drop(OURS)["mean"].max(), "{:.3f}")
R.put("LOMOoursCPC", lo[lo.model == OURS].CPC.mean(), "{:.3f}")
R.put("LOMObestBaseCPC", lo[lo.model.isin(order) & (lo.model != OURS)].groupby("model").CPC.mean().max(), "{:.3f}")
lt.round(3)
"""),
    code(r"""
style()
fig, ax = plt.subplots(figsize=(COL, 2.0))
zs = main.groupby("model").CPC_off.mean().reindex(order); ls = lo.groupby("model").CPC_off.mean().reindex(order)
order = [m for m in order if pd.notna(ls[m])]
y = np.arange(len(order))
for k, m in enumerate(order):
    ax.plot([zs[m], ls[m]], [k, k], color=MODEL_COLORS[m], lw=1.5)
    ax.scatter(zs[m], k, color=MODEL_COLORS[m], marker="o", zorder=3)
    ax.scatter(ls[m], k, color=MODEL_COLORS[m], marker=">", zorder=3)
ax.set_yticks(y); ax.set_yticklabels([SHORT.get(m, m) for m in order])
ax.set_xlabel("mean CPC between municipalities (5 metros)")
ax.scatter([], [], marker="o", color="k", label="France only"); ax.scatter([], [], marker=">", color="k", label="+ 4 Mexican metros")
ax.legend(loc="lower right"); ax.grid(axis="y", visible=False)
save(fig, "fig08_lomo"); plt.show()
"""),
    md("## Summary table (paper Table I)"),
    code(r"""
fl = load("fr_loco"); ms = ["Radiation", "Gravity", "GAT", "Deep Gravity", "Deep Gravity + multi-scale", "GBM",
                            "GBM + multi-scale", "ours v1 (fine zones only)", OURS]
T1 = pd.DataFrame({
    ("France LOCO", "CPC"): fl.groupby("model").CPC.mean(),
    ("France LOCO", "between"): fl.groupby("model").CPC_off.mean(),
    ("Mexico census", "CPC"): main.groupby("model").CPC.mean(),
    ("Mexico census", "between"): main.groupby("model").CPC_off.mean(),
}).reindex(ms)
T1[("EOD 2017", "between")] = load("mx_eod").set_index("model").CPC_off.reindex(ms)
BS = chr(92)   # backslash
names = {OURS: BS + "textbf{SF-DC (ours)}", "ours v1 (fine zones only)": "SF-DC, communes only (v1)",
         "GBM + multi-scale": "GBM + our multi-scale training", "Deep Gravity + multi-scale": "Deep Gravity + our multi-scale"}
(C.ROOT / "paper" / "tables").mkdir(exist_ok=True)
lines = [BS + "begin{tabular}{lccccc}", BS + "toprule",
         " & " + BS + "multicolumn{2}{c}{France (LOCO)} & " + BS + "multicolumn{2}{c}{Mexico, census} & EOD " + BS * 2,
         BS + "cmidrule(lr){2-3}" + BS + "cmidrule(lr){4-5}" + BS + "cmidrule(lr){6-6}",
         "Model & CPC & between & CPC & between & between " + BS * 2, BS + "midrule"]
best = T1.max()
for m, row in T1.iterrows():
    cells = ["--" if pd.isna(v) else (BS + "textbf{%.3f}" % v if abs(v - best[col]) < 5e-4 else "%.3f" % v)
             for col, v in row.items()]
    lines.append(names.get(m, m) + " & " + " & ".join(cells) + " " + BS * 2)
lines += [BS + "bottomrule", BS + "end{tabular}"]
(C.ROOT / "paper" / "tables" / "tab_main.tex").write_text(chr(10).join(lines) + chr(10))
T1.round(3)
"""),
    code("R.write_tex()"),
])

# ============================================================================================ 04
write("04_mexico_maps.ipynb", [
    md(r"""
# 04 · What the predictions look like in Mexican cities

Maps of the **observed** (Census 2020) and **predicted** (zero-shot, trained in France) commuting flows
between municipalities. Points are municipality centroids (size ∝ workers living there); lines are the
largest flows between two different municipalities (width ∝ flow).
"""),
    code(SETUP + r"""
from IPython.display import Image
zmx = F.zones("MX")
CITIES = ["Guadalajara", "Monterrey", "Valle de Mexico"]
def maps(city, models=("ScaleFree-DC (ours)", "GBM + multi-scale", "Deep Gravity"), top=40, name=None):
    t = F.truth("MX", city); T = t["T"]; xy = t["xy"]; O = t["O"]
    geo = zmx[zmx.city == city]
    fig, axes = plt.subplots(1, 1 + len(models), figsize=(WIDE, 1.9))
    fig.subplots_adjust(wspace=0.02)
    import unicodedata
    big = np.argsort(O)[::-1][:2]
    asc = lambda x: unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode()
    lab = {k: asc(t["names"][k]).replace("San Pedro ", "").replace(" de Morelos", "").replace(" de Zuniga", "")
           .replace("Gustavo A. Madero", "G. A. Madero") for k in big}
    vmax = F.flow_map(axes[0], geo, xy, T, O, top=top, color="k", title="observed\n(INEGI Census 2020)", labels=lab)
    for ax, m in zip(axes[1:], models):
        P = F.pred("MX_ZERO", city, m)
        cpc = metrics.evaluate(type("c", (), {"T": T, "D": t["D"], "n": len(T)})(), P)
        F.flow_map(ax, geo, xy, P, O, top=top, color=MODEL_COLORS[m], vmax=vmax,
                   title=f"{SHORT.get(m, m)}\nCPC {cpc['CPC']:.2f} | between {cpc['CPC_off']:.2f}")
    save(fig, name or f"fig07_map_{city.replace(' ', '_')}")
    plt.show()
for c in CITIES: maps(c)
"""),
    md("## Observed vs predicted flows between municipalities, and commuting distances"),
    code(r"""
style()
fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.2))
for ax, city in zip(axes, ["Guadalajara", "Monterrey", "Valle de Mexico"]):
    t = F.truth("MX", city)
    for m in ["Deep Gravity", "GBM + multi-scale", OURS]:
        F.scatter_obs_pred(ax, t["T"], F.pred("MX_ZERO", city, m), MODEL_COLORS[m], SHORT.get(m, m))
    ax.set_title(city)
axes[0].legend(loc="upper left", markerscale=3)
save(fig, "fig09_scatter_mexico"); plt.show()
fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.0))
for ax, city in zip(axes, ["Guadalajara", "Monterrey", "Valle de Mexico"]):
    t = F.truth("MX", city)
    F.distance_distribution(ax, t["T"], {m: F.pred("MX_ZERO", city, m) for m in ["Gravity", "Deep Gravity", "GBM + multi-scale", OURS]}, t["D"])
    ax.set_title(city)
axes[0].legend(loc="upper right"); axes[0].set_ylabel("share of commuters\nbetween zones")
save(fig, "fig10_distance_mexico"); plt.show()
"""),
    md(r"""
## Uncertainty: where can we trust the prediction?

The proposed model is an ensemble of three networks trained with different seeds. The spread of their
predictions gives a band for every flow; flows whose band contains the census value are *covered*.
"""),
    code(r"""
rows = []
for city in C.MX_CITIES:
    t = F.truth("MX", city); T = t["T"]
    z = np.load(F.PRED / f"{F.key('MX_ZERO', city, OURS)}.npz"); P, sd = z["P"], z["band"]
    off = ~np.eye(len(T), dtype=bool); big = off & (T > np.quantile(T[off], 0.75))
    rows.append({"city": city, "median relative band (top 25 % flows)": np.median(2 * sd[big] / np.maximum(P[big], 1)),
                 "covered by ±2 sd (top 25 %)": np.mean(np.abs(T[big] - P[big]) <= 2 * sd[big])})
unc = pd.DataFrame(rows); R.put("MXcover", unc.iloc[:, 2].mean() * 100, "{:.0f}%"); unc
"""),
    md(r"""
The seed spread is narrow and covers only part of the census flows: it measures the uncertainty of the
*training*, not the error of the transfer from France. A calibrated band needs a few Mexican
observations (e.g. the EOD of one city), which is the leave-one-metro-out setting of notebook 03.
"""),
    md("## Valle de México at a glance: census, EOD 2017 and prediction"),
    code(r"""
t = F.truth("MX", "Valle de Mexico"); te = F.truth("MX_EOD", "Valle de Mexico")
geo = zmx[zmx.city == "Valle de Mexico"]; O = t["O"]
fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.7))
vmax = F.flow_map(axes[0], geo, t["xy"], t["T"], O, top=50, color="k", title="Census 2020 (workers)")
Te = te["T"] / te["T"].sum() * t["T"].sum()
F.flow_map(axes[1], geo, t["xy"], Te, O, top=50, color="#444444", title="EOD 2017 (trips, rescaled)", vmax=vmax)
F.flow_map(axes[2], geo, t["xy"], F.pred("MX_ZERO", "Valle de Mexico", OURS), O, top=50,
           color=MODEL_COLORS[OURS], title="Ours (trained in France)", vmax=vmax)
save(fig, "fig11_valle_de_mexico_three"); plt.show()
"""),
    code("R.write_tex()"),
])
