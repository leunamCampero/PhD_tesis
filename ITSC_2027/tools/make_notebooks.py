"""Generate the notebooks of the project (python tools/make_notebooks.py [01 02 ...])."""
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
import sys, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == "notebooks" else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from welfare import config as C, data as D, plotting as P, report as R
from welfare.model import WelfareModel, YEARS, COMPONENTS, COMPONENT_LABELS, inputs, diversion, carbon_value_2015
from welfare import optimize as O, uncertainty as U
P.style(); pd.set_option("display.width", 160); pd.set_option("display.precision", 3)
(ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
"""

# ============================================================================================ 01
write("01_data_and_inputs.ipynb", [
    md(r"""
# 01 · Data and inputs of the welfare model

**Question.** What does Grenoble look like today (trips, modes, crashes) and which official values turn
effects into euros?

| Input | Source | File |
|---|---|---|
| Trips, mode shares, trip lengths of Grenoble residents (2020) | Cerema EMC² atlas + SMMAG EMC² 2019–2020 tables | `data/EMC2/` |
| Bike share as a function of the cumulative budget, 2026 → | Backup repository (LTS / MLCC model, all trips) | `data/Backup_model/` |
| Injury crashes in Grenoble 2019–2024 | BAAC (ONISR, data.gouv.fr) | `data/Road_safety_and_car_accidents/` |
| Mortality 20–64, population | Eurostat (`demo_magec`, `demo_pjan`), INSEE census 2022 | `data/INSEE/` |
| Value of time, life, carbon, pollution, noise; discount rate; COFP | French *fiches-outils* (DGITM, 2019) | `data/French_economic_values/` |
| Health effect of cycling and walking | WHO HEAT methods (2024 update) | `data/Monetary_health_benefits/` |
| Construction costs | Réseau vélo et marche cost platform (2023), used by Backup | `data/French_cycling_construction_costs/` |
| Car emission factor | ADEME Base Empreinte (element 43791, 2025) | `data/Other_dataset/` |

Outputs: `results/01_*.csv`, `paper/tables/tab_values.tex`, figure `fig01_inputs`.
"""),
    code(SETUP),
    md("## Mobility of Grenoble residents (EMC² 2020)"),
    code(r"""
e = D.emc2_grenoble(); inp = inputs()
tt = D.emc2_times_and_lengths()
summary = pd.Series({"population": e["population"], "respondents": e["respondents"], "trips per day": e["trips_per_day"],
                     "trips per person per day": e["trips_per_person"], "bike share of trips": e["bike_share"],
                     "bike share of km": e["bike_km_share"], "mean bike trip (km)": e["bike_trip_km"],
                     "mean car-driver trip (km)": e["car_driver_trip_km"], "mean bike trip time (min, area)": tt["time_min"]["bike"],
                     "bike trips by 18-64 (share)": D.adult_share("bike"), "walk trips by 18-64 (share)": D.adult_share("walk")})
R.put("TripsPerDay", e["trips_per_day"] / 1e3, "{:.0f}"); R.put("Respondents", e["respondents"], "{:,}")
R.put("BikeShareSurvey", 100 * e["bike_share"], "{:.1f}"); R.put("WalkShareSurvey", 100 * e["shares"]["walk"], "{:.1f}")
R.put("CarDriverShareSurvey", 100 * e["shares"]["car_driver"], "{:.1f}"); R.put("BikeTripKm", e["bike_trip_km"], "{:.1f}")
R.put("BikeTripMin", tt["time_min"]["bike"], "{:.1f}"); R.put("AdultBike", 100 * D.adult_share("bike"), "{:.0f}")
R.put("AdultWalk", 100 * D.adult_share("walk"), "{:.0f}")
summary.to_frame("Grenoble 2020")
"""),
    md(r"""
New cyclists come from the other modes. With a logit model (independence of irrelevant alternatives)
they come from each mode in proportion to its share of the non-bike trips. In Grenoble almost half of
them would otherwise walk, which matters for health: walking the same distance is *more* physical
activity than cycling it.
"""),
    code(r"""
div = pd.Series(diversion(C.BASE))
R.put("DivWalk", 100 * div["walk"], "{:.0f}"); R.put("DivCar", 100 * div["car_driver"], "{:.0f}")
R.put("DivTransit", 100 * (div["transit"] + div["other_transit"]), "{:.0f}")
pd.DataFrame({"trip share": pd.Series(e["shares"]), "origin of a new bike trip": div}).round(3)
"""),
    md("## Road safety in Grenoble (BAAC 2019–2024)"),
    code(r"""
cyc, oth = D.casualties_by_year()
table = pd.concat({"cyclists": cyc, "other users, crashes with a car": oth}, axis=1)
mean = table.mean()
R.put("CycKilled", mean[("cyclists", "killed")], "{:.2f}"); R.put("CycHosp", mean[("cyclists", "hospitalised")], "{:.1f}")
R.put("CycLight", mean[("cyclists", "slightly injured")], "{:.1f}")
R.put("CarKilled", mean[("other users, crashes with a car", "killed")], "{:.1f}")
R.put("CarHosp", mean[("other users, crashes with a car", "hospitalised")], "{:.1f}")
R.put("AccidentsPerYear", D.baac_grenoble().groupby("year")["Num_Acc"].nunique().mean(), "{:.0f}")
table.to_csv(C.RESULTS / "01_baac_grenoble_casualties.csv")
table
"""),
    md("## Mortality, prices and unit values"),
    code(r"""
m, deaths, pop = D.mortality_20_64(2023)
f15 = D.eur2015_to_price_year()
R.put("Mortality", 1e5 * m, "{:.0f}"); R.put("HicpFactor", f15, "{:.3f}")
p = C.BASE
km_b = p.bike_ref_min_week / 60 * 52 * p.bike_speed_kmh
km_w = p.walk_ref_min_week / 60 * 52 * p.walk_speed_kmh
h_bike = m * (1 - p.rr_bike) / km_b * p.vsl_2015 * f15
h_walk = m * (1 - p.rr_walk) / km_w * p.vsl_2015 * f15
R.put("HealthPerKmBike", h_bike, "{:.2f}"); R.put("HealthPerKmWalk", h_walk, "{:.2f}")
R.put("KmRefBike", km_b, "{:,.0f}"); R.put("KmRefWalk", km_w, "{:.0f}")
print(f"France, 20-64: {deaths:,.0f} deaths / {pop:,.0f} = {1e5*m:.0f} per 100,000; EUR2015 -> EUR2023 x {f15:.3f}")
print(f"HEAT, mortality value per km (2015 VSL, EUR2023): cycling {h_bike:.2f}, walking {h_walk:.2f}")
"""),
    code(r"""
rows = [
    ("Value of time, urban, all purposes", f"{p.vot_2015*f15:.2f} EUR/h (2015), + 0.7 x GDP/cap", "fiche Valeurs prescrites (2019)"),
    ("Value of a statistical life (VSL)", f"{p.vsl_2015*f15/1e6:.2f} MEUR (2015), + GDP/cap", "idem"),
    ("Hospitalised / slightly injured", "12.5 % / 0.5 % of VSL", "idem"),
    ("Carbon value 2030 / 2050", f"{246*f15:.0f} / {763*f15:.0f} EUR/tCO2", "idem (Quinet 2019)"),
    ("Air pollution, car, very dense urban", f"{p.air_eur2015_per_vkm*f15*100:.1f} EUR/100 vkm", "idem"),
    ("Noise, car, marginal, very dense urban", f"{p.noise_eur2015_per_vkm*f15*1000:.2f} EUR/1000 vkm", "idem"),
    ("Car emission factor", f"{p.car_co2_kg_per_vkm*1000:.0f} gCO2e/vkm, -{100*p.car_co2_decline:.0f} %/yr", "ADEME 43791 (2025)"),
    ("Discount rate, COFP, PFRFP", f"{100*p.discount_rate:.1f} %, {p.cofp:.2f}, {p.pfrfp:.2f}", "fiches Risques, COFP (2019, 2014)"),
    ("Cycling: RR 0.90 for 100 min/week at 14 km/h", f"{h_bike:.2f} EUR per km (20-64)", "WHO HEAT (2024)"),
    ("Walking: RR 0.89 for 168 min/week at 5.3 km/h", f"{h_walk:.2f} EUR per km (20-64)", "WHO HEAT (2024)"),
    ("Upgrade to LTS 1 (from LTS 2/3/4/5)", "200 / 415 / 590 / 750 EUR/m", "Backup; Reseau velo et marche (2023)"),
    ("Maintenance and renewal", f"{100*p.maintenance_rate:.0f} % of capex per year", "assumption (range 1-8 %)"),
]
vals = pd.DataFrame(rows, columns=["item", f"value (EUR{C.PRICE_YEAR})", "source"])
vals.to_csv(C.RESULTS / "01_unit_values.csv", index=False)
tex = "\n".join(f"{a} & {b.replace('%', chr(92)+'%').replace('CO2', 'CO$_2$').replace('EUR', chr(92)+'euro{}')} & {c.replace('%', chr(92)+'%')} \\\\" for a, b, c in rows)
(ROOT / "paper" / "tables" / "tab_values.tex").write_text(tex, encoding="utf-8")
vals
"""),
    md("## Figure 1 — inputs"),
    code(r"""
fig, ax = plt.subplots(1, 3, figsize=(P.WIDE, 1.95), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
lab = {"walk": "walking", "transit": "urban transit", "car_driver": "car driver", "bike": "bicycle",
       "car_passenger": "car passenger", "other_transit": "other transit", "other": "other", "motorbike": "motorbike"}
order = ["walk", "transit", "car_driver", "bike", "car_passenger"]
y = np.arange(len(order))
ax[0].barh(y + 0.2, [100 * e["shares"][k] for k in order], 0.38, color="#9ecae1", label="share of trips")
ax[0].barh(y - 0.2, [100 * div.get(k, 0) for k in order], 0.38, color="#0072B2", label="origin of new bike trips")
ax[0].set_yticks(y, [lab[k] for k in order]); ax[0].invert_yaxis(); ax[0].set_xlabel("%")
ax[0].legend(loc="lower right", fontsize=6.5); P.panel(ax[0], "a")
yrs = cyc.index.values
ax[1].bar(yrs - 0.2, cyc.sum(1), 0.38, color="#D55E00", label="cyclists")
ax[1].bar(yrs + 0.2, oth.sum(1), 0.38, color="#999999", label="others, crashes with a car")
ax[1].set_ylabel("casualties per year"); ax[1].set_xticks(yrs, [str(v)[2:] for v in yrs]); ax[1].legend(fontsize=6.5)
ax[1].set_xlabel("year (20..)"); P.panel(ax[1], "b")
yy = np.arange(2026, 2071)
ax[2].plot(yy, carbon_value_2015(yy) * f15, color="#56B4E9", label=r"carbon value (\euro/t)" if False else "carbon value (EUR/t)")
ax2 = ax[2].twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(yy, 1000 * p.car_co2_kg_per_vkm * (1 - p.car_co2_decline) ** (yy - 2025), color="#444444", ls="--", label="car g/vkm")
ax[2].set_xlabel("year"); ax[2].set_ylabel(r"EUR$_{2023}$ per tCO$_2$"); ax2.set_ylabel(r"gCO$_2$e per car km")
h1, l1 = ax[2].get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax[2].legend(h1 + h2, l1 + l2, loc="center left", fontsize=6.5); P.panel(ax[2], "c")
fig.tight_layout(w_pad=1.2); P.save(fig, "fig01_inputs"); plt.show()
R.write_tex();
"""),
])

# ============================================================================================ 02
write("02_demand_and_user_surplus.ipynb", [
    md(r"""
# 02 · From the bike-share model to user surplus

The Backup model predicts the all-trip bike share $P(B)$ reached with a cumulative budget $B$ (MLCC
order of upgrades). We read it as a **binary logit with a ceiling**: a share $\bar P$ of the trips can be
cycled, and for them the bike is chosen with probability $\sigma(V)$, so

$$P = \bar P\,\sigma(V) \;\Longrightarrow\; V(B) = \operatorname{logit}\!\left(\frac{P(B)}{\bar P}\right).$$

The **log-sum** (expected maximum utility per cyclable trip) is $\ln(1+e^{V}) = -\ln(1-P/\bar P)$, and the
change of consumer surplus per year is

$$\Delta CS = \frac{\mathrm{VoT}}{\beta_t}\,\bar P\,T\left[\ln\!\left(1-\tfrac{P_0}{\bar P}\right)-\ln\!\left(1-\tfrac{P}{\bar P}\right)\right],
\qquad \beta_t = \frac{-\varepsilon_t}{\bar t\,(1-P_0/\bar P)},$$

where $T$ is the number of trips per year, $\bar t$ the mean bike trip time and $\varepsilon_t$ the
elasticity of bike demand to bike time. $\Delta V/\beta_t$ is the improvement expressed in **minutes of
bike time per trip**. The rule of a half, $T\,\Delta V\,(P_0+\tfrac12\Delta P)/\beta_t$, is its first-order
approximation.
"""),
    code(SETUP),
    code(r"""
rows = []
for m, lab in C.MODELS.items():
    W = WelfareModel(m)
    full = W.share(W.B_saturation if W.B_saturation < 60 else 53.1)
    rows.append(dict(model=lab, ceiling=W.Pbar, P0=W.P0, B_saturation=W.B_saturation,
                     P_at_53=W.share(53.1), dV_minutes_53=(W.utility(W.share(53.1)) - W.utility(W.P0)) / W.beta_time,
                     beta_t=W.beta_time, eur_per_util_2030=W.eur_per_util(np.array([2030]))[0]))
models = pd.DataFrame(rows).set_index("model"); models.to_csv(C.RESULTS / "02_demand_models.csv")
W = WelfareModel(C.BASE_MODEL)
R.put("Pzero", 100 * W.P0, "{:.1f}"); R.put("CeilA", 100 * W.Pbar, "{:.1f}"); R.put("BetaT", W.beta_time, "{:.3f}")
R.put("PFull", 100 * W.share(53.1), "{:.1f}"); R.put("BSat", W.B_saturation, "{:.1f}")
R.put("DVMinFull", models.iloc[0]["dV_minutes_53"], "{:.1f}"); R.put("EurPerUtil", models.iloc[0]["eur_per_util_2030"], "{:.2f}")
models
"""),
    md("### Log-sum versus rule of a half (base model, network complete)"),
    code(r"""
yrs = np.array([2035]); T = W.trips_per_year(yrs)[0]; P1 = W.share(53.1)
dV = W.utility(P1) - W.utility(W.P0)
exact = W.eur_per_util(yrs)[0] * W.Pbar * T * (W.logsum(P1) - W.logsum(W.P0))
existing = W.eur_per_util(yrs)[0] * T * W.P0 * dV
new = W.eur_per_util(yrs)[0] * T * 0.5 * (P1 - W.P0) * dV
R.put("CSexact", exact / 1e6, "{:.0f}"); R.put("CSroh", (existing + new) / 1e6, "{:.0f}")
R.put("CSexistingShare", 100 * existing / (existing + new), "{:.0f}")
pd.Series({"log-sum (MEUR/yr)": exact / 1e6, "rule of a half": (existing + new) / 1e6,
           "  of which existing cyclists": existing / 1e6, "  of which new cyclists": new / 1e6})
"""),
    md("## Figure 2 — demand and user surplus"),
    code(r"""
fig, ax = plt.subplots(1, 3, figsize=(P.WIDE, 2.0))
B = np.linspace(0, 60, 601)
for m, lab in C.MODELS.items():
    Wm = WelfareModel(m); Pm = Wm.share(B)
    kw = dict(color=P.MODEL_COLORS[m], ls=P.MODEL_STYLES[m], lw=1.4 if m == C.BASE_MODEL else 1.0)
    ax[0].plot(B, 100 * Pm, label=lab, **kw)
    ax[1].plot(B, (Wm.utility(Pm) - Wm.utility(Wm.P0)) / Wm.beta_time, **kw)
    cs = Wm.eur_per_util(np.array([2035]))[0] * Wm.Pbar * Wm.trips_per_year(np.array([2035]))[0] * (Wm.logsum(Pm) - Wm.logsum(Wm.P0))
    ax[2].plot(B, cs / 1e6, **kw)
Pb = W.share(B); dVb = W.utility(Pb) - W.utility(W.P0)
roh = W.eur_per_util(np.array([2035]))[0] * W.trips_per_year(np.array([2035]))[0] * dVb * (W.P0 + 0.5 * (Pb - W.P0))
ax[2].plot(B, roh / 1e6, color="k", ls=":", lw=1.0, label="rule of a half (base)")
ax[0].set_ylabel("all-trip bike share (%)"); ax[1].set_ylabel(r"$\Delta V/\beta_t$ (min per bike trip)")
ax[2].set_ylabel("user surplus 2035 (MEUR/yr)")
for a, l in zip(ax, "abc"):
    a.set_xlabel("cumulative budget $B$ (MEUR)"); P.panel(a, l)
ax[0].legend(fontsize=5.6, loc="upper left", handlelength=1.6); ax[2].legend(fontsize=6, loc="upper left")
fig.tight_layout(w_pad=1.0); P.save(fig, "fig02_demand"); plt.show()

# single panels for the slides
for name, ylab, fn in [("slide_share", "all-trip bike share (%)", lambda Wm, Pm: 100 * Pm),
                       ("slide_minutes", r"$\Delta V/\beta_t$ (min per bike trip)", lambda Wm, Pm: (Wm.utility(Pm) - Wm.utility(Wm.P0)) / Wm.beta_time)]:
    f2, a2 = plt.subplots(figsize=(3.3, 2.4))
    for m, lab in C.MODELS.items():
        Wm = WelfareModel(m)
        a2.plot(B, fn(Wm, Wm.share(B)), color=P.MODEL_COLORS[m], ls=P.MODEL_STYLES[m], lw=1.4 if m == C.BASE_MODEL else 1.0, label=lab)
    a2.set_xlabel("cumulative budget $B$ (MEUR)"); a2.set_ylabel(ylab); a2.legend(fontsize=5.6, loc="upper left")
    f2.tight_layout(); P.save(f2, name); plt.close(f2)
R.write_tex();
"""),
])

# ============================================================================================ 03
write("03_welfare_of_a_budget.ipynb", [
    md(r"""
# 03 · Social value of a budget

Each budget $B$ is spent in 2027 (network open in 2028) and evaluated over 2028–2070 plus the residual
value (2071–2140), discounted at 4.5 % to 2026. Benefits: user surplus, health (HEAT), cyclist safety,
car crashes avoided, CO$_2$, air pollution, noise. Costs: construction and maintenance, times
$1+\mathrm{COFP}=1.2$. The **marginal** benefit–cost ratio tells whether the last euro of a budget is
worth spending; the French guidance ranks projects under scarce funds with $1+\mathrm{COFP}+\mathrm{PFRFP}=1.25$.
"""),
    code(SETUP),
    code(r"""
W = WelfareModel(C.BASE_MODEL)
budgets = np.array([1, 2.5, 5, 10, 20, 30, 53.1])
r = W.one_shot(budgets)
comp = pd.DataFrame({COMPONENT_LABELS.get(k, k): v / 1e6 for k, v in r.pv.items()}, index=budgets)
comp["NPV"] = r.npv / 1e6; comp["BCR"] = r.bcr; comp.index.name = "budget (MEUR)"
comp.to_csv(C.RESULTS / "03_components_by_budget.csv")
full = comp.loc[53.1]
R.put("NpvFull", full["NPV"], "{:,.0f}"); R.put("BcrFull", full["BCR"], "{:.0f}"); R.put("BcrOne", comp.loc[1.0, "BCR"], "{:.0f}")
R.put("NpvOne", comp.loc[1.0, "NPV"], "{:.0f}")
ben = full[[COMPONENT_LABELS[c] for c in COMPONENTS]]
R.put("ShareUser", 100 * ben.iloc[0] / ben.sum(), "{:.0f}"); R.put("ShareHealth", 100 * ben.iloc[1] / ben.sum(), "{:.0f}")
R.put("PvUser", ben.iloc[0], "{:,.0f}"); R.put("PvHealth", ben.iloc[1], "{:.0f}"); R.put("PvSafety", -ben.iloc[2], "{:.0f}")
R.put("PvCarExt", ben.iloc[3:].sum(), "{:.0f}")
fl = pd.Series(W.annual_flows_at(53.1, 2035)) / 1e6
R.put("AnnualFull", fl.sum(), "{:.0f}")
comp.round(1)
"""),
    md("### Same budget, every demand model"),
    code(r"""
rows = []
for m, lab in C.MODELS.items():
    Wm = WelfareModel(m); rr = Wm.one_shot([53.1, 10])
    rows.append(dict(model=lab, share_2035=100 * rr.share[0, 8], npv_53=rr.npv[0] / 1e6, bcr_53=rr.bcr[0],
                     npv_10=rr.npv[1] / 1e6, bcr_10=rr.bcr[1]))
cmpm = pd.DataFrame(rows).set_index("model"); cmpm.to_csv(C.RESULTS / "03_models_full_network.csv")
R.put("BcrSymSeventeen", cmpm.iloc[4]["bcr_53"], "{:.1f}"); R.put("BcrFirstOrder", cmpm.iloc[5]["bcr_53"], "{:.1f}")
R.put("BcrRouteB", cmpm.iloc[1]["bcr_53"], "{:.0f}")
tex = "\n".join(f"{i} & {r.share_2035:.1f} & {r.npv_10:,.0f} & {r.bcr_10:.1f} & {r.npv_53:,.0f} & {r.bcr_53:.1f} \\\\"
                for i, r in cmpm.iterrows())
(ROOT / "paper" / "tables" / "tab_models.tex").write_text(tex.replace("EUR", r"\euro{}"), encoding="utf-8")
cmpm.round(1)
"""),
    md("### Marginal benefit–cost ratio along the MLCC order"),
    code(r"""
grid = np.round(np.arange(0.25, 60.01, 0.25), 2)
curves = {}
for m in C.MODELS:
    Wm = WelfareModel(m); rr = Wm.one_shot(grid)
    pub = rr.pv_public_cost; ben = rr.npv + pub
    mb = np.gradient(ben, grid) / np.gradient(pub, grid)
    mb[grid > Wm.B_saturation] = np.nan          # network complete: no more streets to upgrade
    smooth = pd.Series(mb).rolling(9, center=True, min_periods=1).median().to_numpy()   # 2 MEUR window
    curves[m] = pd.DataFrame(dict(budget=grid, npv=rr.npv / 1e6, bcr=rr.bcr, marginal_bcr=mb, marginal_bcr_smooth=smooth))
mc = pd.concat(curves, names=["model"]).reset_index(level=0); mc.to_csv(C.RESULTS / "03_npv_curves.csv", index=False)
c0 = curves[C.BASE_MODEL]
R.put("MbcrLast", c0.loc[(c0.budget > 45) & (c0.budget <= 53), "marginal_bcr"].min(), "{:.1f}")
below = {m: (c.loc[c.marginal_bcr < 1.25, "budget"].min() if (c.marginal_bcr < 1.25).any() else None) for m, c in curves.items()}
below
"""),
    md(r"""
### Benchmark: yearly benefit per km upgraded

Fosgerau et al. (2023) estimate **0.4 MEUR per km of bike lane per year** for Copenhagen (generalised
cost, health and accidents). Lengths of the MLCC upgrades come from `tools/mlcc_phases.py`.
"""),
    code(r"""
ph = C.RESULTS / "04_mlcc_phases.csv.gz"
if ph.exists():
    phases = pd.read_csv(ph)
    km = phases.groupby("budget_meur")["length_m"].sum().cumsum() / 1000
    km_full = float(km.iloc[-1])
    per_km = {m: sum(WelfareModel(m).annual_flows_at(53.1, 2035).values()) / 1e6 / km_full for m in C.MODELS}
    R.put("KmFull", km_full, "{:.0f}"); R.put("PerKmBase", per_km[C.BASE_MODEL], "{:.2f}")
    R.put("PerKmSym", per_km["sym_ours_0.17"], "{:.2f}")
    print(f"MLCC upgrades {km_full:.0f} km of streets for 53.1 MEUR")
    display(pd.Series(per_km, name="MEUR per km per year (2035)").round(2))
else:
    print("run tools/mlcc_phases.py first")
"""),
    md("## Figures 3 and 4"),
    code(r"""
fig, ax = plt.subplots(figsize=(P.COL, 2.1))
show = [1, 5, 10, 20, 53.1]
x = np.arange(len(show)); bottom_p = np.zeros(len(show)); bottom_n = np.zeros(len(show))
for c in COMPONENTS + ["construction", "maintenance"]:
    v = np.array([r.pv[c][list(budgets).index(b)] for b in show]) / 1e6
    pos = np.clip(v, 0, None); neg = np.clip(v, None, 0)
    ax.bar(x, pos, 0.6, bottom=bottom_p, color=P.PALETTE[c], label=COMPONENT_LABELS[c]); bottom_p += pos
    ax.bar(x, neg, 0.6, bottom=bottom_n, color=P.PALETTE[c]); bottom_n += neg
ax.plot(x, [r.npv[list(budgets).index(b)] / 1e6 for b in show], "kD", ms=3, label="NPV")
ax.set_xticks(x, [f"{b:g}" for b in show]); ax.set_xlabel("budget spent in 2027 (MEUR)"); ax.set_ylabel("present value (MEUR)")
ax.legend(fontsize=5.6, ncol=2, loc="upper left")
fig.tight_layout(); P.save(fig, "fig03_components"); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(P.WIDE, 2.0))
for m, lab in C.MODELS.items():
    c = curves[m]; kw = dict(color=P.MODEL_COLORS[m], ls=P.MODEL_STYLES[m], lw=1.4 if m == C.BASE_MODEL else 1.0)
    ax[0].plot(c.budget, c.npv, label=lab, **kw); ax[1].plot(c.budget, c.marginal_bcr_smooth, **kw)
ax[1].axhline(1.25, color="k", lw=0.8, ls=":"); ax[1].text(1, 1.05, "1 + COFP + PFRFP = 1.25", ha="left", va="top", fontsize=6.5)
ax[1].axvline(53.1, color="#888888", lw=0.6); ax[1].text(52.3, 300, "network\ncomplete", ha="right", va="top", fontsize=6.5)
ax[1].set_yscale("log"); ax[1].set_ylim(0.6, 600)
ax[0].set_ylabel("NPV (MEUR)"); ax[1].set_ylabel("marginal benefit-cost ratio")
for a, l in zip(ax, "ab"):
    a.set_xlabel("budget spent in 2027 (MEUR)"); P.panel(a, l)
ax[0].legend(fontsize=6, loc="upper left")
fig.tight_layout(w_pad=1.2); P.save(fig, "fig04_npv_models"); plt.show()
R.write_tex();
"""),
])

# ============================================================================================ 04
write("04_dynamic_investment_plan.ipynb", [
    md(r"""
# 04 · How fast to invest: welfare-optimal yearly plans

The MLCC order fixes **which** streets come next, so the state of the network is the cumulative money
spent. A city can spend at most a cap per year. Dynamic programming finds the welfare-maximising
yearly spending (`welfare/optimize.py`), which is then evaluated exactly (with the 5-year health
build-up). We compare it with the Backup **backcasting** plans (cheapest plans reaching a 35 %
commuting share in 2050).
"""),
    code(SETUP),
    code(r"""
W = WelfareModel(C.BASE_MODEL)
caps = [1, 2, 3, 4, 6, 10, 53.1]
rows, plans = [], {}
for cap in caps:
    sp, rr = O.optimal_plan(W, cap)
    plans[cap] = (sp, rr)
    done = YEARS[np.cumsum(sp) >= sp.sum() - 1e-9][0]
    rows.append(dict(cap=cap, total=sp.sum(), last_year=done, npv=rr.npv[0] / 1e6, bcr=rr.bcr[0]))
dyn = pd.DataFrame(rows).set_index("cap"); dyn.to_csv(C.RESULTS / "04_optimal_plans_by_cap.csv")
R.put("NpvCapOne", dyn.loc[1, "npv"], "{:,.0f}"); R.put("NpvCapTwo", dyn.loc[2, "npv"], "{:,.0f}")
R.put("NpvCapTen", dyn.loc[10, "npv"], "{:,.0f}"); R.put("LastYearCapTwo", dyn.loc[2, "last_year"], "{}")
R.put("BcrCapTwo", dyn.loc[2, "bcr"], "{:.0f}")
R.put("DelayCost", (dyn.loc[4, "npv"] - dyn.loc[2, "npv"]), "{:,.0f}")
sp25, rr25 = O.optimal_plan(W, 2, public_cost_factor=1 + C.BASE.cofp + C.BASE.pfrfp)
print("with PFRFP (x1.25): total", sp25.sum(), "MEUR - same plan:", np.allclose(sp25, plans[2][0]))
dyn.round(1)
"""),
    md("### The backcasting plans of the Backup repository"),
    code(r"""
rows = []
for sc in D.backcasting_plan()["scenario"].unique():
    sp = O.plan_from_backcasting(D.backcasting_plan(sc)); rr = W.evaluate(sp[None])
    rows.append(dict(plan=f"backcasting 35 % ({sc})", total=sp.sum(), npv=rr.npv[0] / 1e6, bcr=rr.bcr[0]))
    plans[sc] = (sp, rr)
sp2, rr2 = plans[2]
rows.append(dict(plan="welfare optimum, 2 MEUR/yr", total=sp2.sum(), npv=rr2.npv[0] / 1e6, bcr=rr2.bcr[0]))
bc = pd.DataFrame(rows).set_index("plan"); bc.to_csv(C.RESULTS / "04_backcasting_vs_optimum.csv")
R.put("NpvBackcast", bc.iloc[1]["npv"], "{:.0f}"); R.put("TotalBackcast", bc.iloc[1]["total"], "{:.1f}")
bc.round(1)
"""),
    md("### Other demand models: is the optimum always the full network?"),
    code(r"""
rows = []
for m, lab in C.MODELS.items():
    Wm = WelfareModel(m)
    for cap in [2, 10]:
        sp, rr = O.optimal_plan(Wm, cap)
        rows.append(dict(model=lab, cap=cap, total=sp.sum(), npv=rr.npv[0] / 1e6, bcr=rr.bcr[0]))
dm = pd.DataFrame(rows); dm.to_csv(C.RESULTS / "04_optimal_plans_by_model.csv", index=False)
dm.pivot(index="model", columns="cap", values=["total", "npv", "bcr"]).round(1)
"""),
    md("## Figure 5 — plans"),
    code(r"""
fig, ax = plt.subplots(1, 3, figsize=(P.WIDE, 2.0))
cmap = plt.get_cmap("Blues")
for i, cap in enumerate([1, 2, 4, 10]):
    sp, rr = plans[cap]; col = cmap(0.35 + 0.17 * i)
    ax[0].step(YEARS, np.cumsum(sp), where="post", color=col, label=f"optimum, {cap} MEUR/yr")
    ax[1].plot(YEARS, 100 * rr.share[0], color=col)
for sc, ls in [("Linear annual milestones", "--")]:
    sp, rr = plans[sc]
    ax[0].step(YEARS, np.cumsum(sp), where="post", color="#D55E00", ls=ls, label="backcasting 35 %")
    ax[1].plot(YEARS, 100 * rr.share[0], color="#D55E00", ls=ls)
ax[0].set_ylabel("cumulative spending (MEUR)"); ax[1].set_ylabel("all-trip bike share (%)")
h, l = ax[0].get_legend_handles_labels()
ax[1].legend(h, l, fontsize=5.8, loc="lower right")
capg = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20])
for m in [C.BASE_MODEL, "sym_ours_0.17", "first_order_rho"]:
    Wm = WelfareModel(m)
    npv = [O.optimal_plan(Wm, c)[1].npv[0] / 1e6 for c in capg]
    ax[2].plot(capg, npv, color=P.MODEL_COLORS[m], ls=P.MODEL_STYLES[m], marker="o", ms=2, label=C.MODELS[m])
ax[2].set_xscale("log"); ax[2].set_xlabel("yearly cap (MEUR/yr)"); ax[2].set_ylabel("NPV of the optimal plan (MEUR)")
ax[2].legend(fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 1.02))
for a, l in zip(ax[:2], "ab"):
    a.set_xlabel("year"); P.panel(a, l)
P.panel(ax[2], "c")
fig.tight_layout(w_pad=1.0); P.save(fig, "fig05_plans"); plt.show()
"""),
    md("## Figure 6 — where and when (2 MEUR/yr optimal plan)"),
    code(r"""
ph = C.RESULTS / "04_mlcc_phases.csv.gz"
if ph.exists():
    from shapely import wkt
    from matplotlib.collections import LineCollection
    net = pd.read_csv(C.RESULTS / "04_network_2026.csv.gz"); phases = pd.read_csv(ph)
    sp = plans[2][0]; cum = np.cumsum(sp)
    open_year = lambda b: int(YEARS[np.searchsorted(cum, min(b, cum[-1]) - 1e-9)] + 1)
    phases["open"] = phases["budget_meur"].apply(open_year)
    seg = lambda g: np.asarray(wkt.loads(g).coords)
    fig, ax = plt.subplots(figsize=(P.COL, 3.3))
    base = net[net.lts <= 4]
    lts_col = {1: "#1b7837", 2: "#7fbf7b", 3: "#f1a340", 4: "#b2182b"}
    for l, c in lts_col.items():
        sub = base[base.lts == l]
        ax.add_collection(LineCollection([seg(g) for g in sub.wkt], colors=c, linewidths=0.35, alpha=0.55))
    ax.add_collection(LineCollection([seg(g) for g in net[net.lts == 5].wkt], colors="#cccccc", linewidths=0.25))
    geom = {frozenset((str(a), str(b))): g for a, b, g in zip(net.u, net.v, net.wkt)}
    phases["wkt"] = [geom[frozenset((str(a), str(b)))] for a, b in zip(phases.u, phases.v)]
    norm = plt.Normalize(phases.open.min(), phases.open.max()); cm = plt.get_cmap("viridis_r")
    lc = LineCollection([seg(g) for g in phases.wkt], colors=cm(norm(phases.open)), linewidths=1.3)
    ax.add_collection(lc); ax.autoscale(); ax.set_aspect(1 / np.cos(np.radians(45.18)))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.01); cb.set_label("year the upgrade opens", fontsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2) for c in lts_col.values()] + [Line2D([], [], color="#cccccc", lw=1.2)]
    ax.legend(h, ["LTS 1", "LTS 2", "LTS 3", "LTS 4", "car road (LTS 5)"], fontsize=6, loc="upper center",
              bbox_to_anchor=(0.5, 0.0), ncol=3, title="2026 network (thin lines)", title_fontsize=6)
    fig.tight_layout(); P.save(fig, "fig06_map"); plt.show()
    R.put("KmUpgraded", phases.length_m.sum() / 1000, "{:.0f}")
    R.put("KmFirstFive", phases.loc[phases.open <= 2031, "length_m"].sum() / 1000, "{:.0f}")
else:
    print("run tools/mlcc_phases.py first")
R.write_tex();
"""),
])

# ============================================================================================ 05
write("05_uncertainty.ipynb", [
    md(r"""
# 05 · Uncertainty

Two kinds: **parameters** (unit values, elasticity, health, safety, costs; ranges in
`welfare/config.py`) and the **demand model** itself (how much of the growth of cycling is due to the
network: Backup models A, B and the symmetric attributions α). The plan evaluated is the welfare
optimum under a 2 MEUR/yr cap (network complete in about 27 years).
"""),
    code(SETUP),
    code(r"""
W = WelfareModel(C.BASE_MODEL)
plan, _ = O.optimal_plan(W, 2)
tor, ref, refb = U.tornado(plan)
tor.to_csv(C.RESULTS / "05_tornado.csv", index=False)
R.put("TorTop", tor.iloc[0]["label"]); R.put("TorSecond", tor.iloc[1]["label"])
tor.assign(low=tor.low / 1e6, high=tor.high / 1e6, swing=tor.swing / 1e6)[["label", "low_value", "high_value", "low", "high", "swing"]].round(0)
"""),
    code(r"""
mcs = {}
for m in [C.BASE_MODEL, "sym_ours_0.17", "first_order_rho"]:
    Wm = WelfareModel(m); pl, _ = O.optimal_plan(Wm, 2)
    mcs[m] = U.monte_carlo(pl, model=m, n=1000, seed=1)
mc = pd.concat(mcs, names=["model"]).reset_index(level=0); mc.to_csv(C.RESULTS / "05_monte_carlo.csv", index=False)
q = mc.groupby("model")["bcr"].quantile([0.05, 0.5, 0.95]).unstack()
q["P(BCR > 1.25)"] = mc.groupby("model")["bcr"].apply(lambda s: (s > 1.25).mean())
R.put("McMedian", q.loc[C.BASE_MODEL, 0.5], "{:.0f}"); R.put("McLow", q.loc[C.BASE_MODEL, 0.05], "{:.0f}")
R.put("McHigh", q.loc[C.BASE_MODEL, 0.95], "{:.0f}"); R.put("McSymLow", q.loc["sym_ours_0.17", 0.05], "{:.1f}")
R.put("McFoLow", q.loc["first_order_rho", 0.05], "{:.1f}"); R.put("McFoMedian", q.loc["first_order_rho", 0.5], "{:.1f}")
R.put("McProbAll", 100 * q["P(BCR > 1.25)"].min(), "{:.0f}")
q.round(2)
"""),
    md("## Figures 7 and 8"),
    code(r"""
fig, ax = plt.subplots(figsize=(P.COL, 2.5))
t = tor.head(10).iloc[::-1]; y = np.arange(len(t))
ax.barh(y, (t.low - ref) / 1e6, left=ref / 1e6, color="#56B4E9", label="low value")
ax.barh(y, (t.high - ref) / 1e6, left=ref / 1e6, color="#0072B2", label="high value")
ax.axvline(ref / 1e6, color="k", lw=0.8); ax.set_yticks(y, t.label); ax.set_xlabel("NPV of the 2 MEUR/yr plan (MEUR)")
ax.legend(fontsize=6, loc="lower right"); fig.tight_layout(); P.save(fig, "fig07_tornado"); plt.show()

fig, ax = plt.subplots(figsize=(P.COL, 1.9))
bins = np.logspace(np.log10(max(0.5, mc.bcr.min() * 0.9)), np.log10(mc.bcr.max() * 1.1), 50)
for m in mcs:
    ax.hist(mc.loc[mc.model == m, "bcr"], bins=bins, histtype="stepfilled", alpha=0.45, color=P.MODEL_COLORS[m], label=C.MODELS[m])
ax.axvline(1.25, color="k", ls=":", lw=0.8); ax.set_xscale("log"); ax.set_xlabel("benefit-cost ratio of the 2 MEUR/yr plan")
ax.set_ylabel("draws"); ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
ax.text(1.3, ax.get_ylim()[1] * 0.95, "1.25", fontsize=6.5, va="top"); fig.tight_layout(); P.save(fig, "fig08_monte_carlo"); plt.show()
print(R.write_tex(), "values written to paper/values.tex and slides/values.tex")
"""),
])
