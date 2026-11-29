"""The welfare model: from an investment schedule to a social net present value.

Demand. The Backup model gives the all-trip bike share P(B) reached with a cumulative budget B (MLCC
plan). We read it as a binary logit with a ceiling: a share Pbar of trips can be cycled, and for them
the probability of choosing the bike is sigma(V), so that

    P = Pbar * sigma(V)            =>   V(B) = logit(P(B) / Pbar).

User surplus. For a logit, the expected maximum utility per cyclable trip is the log-sum
ln(1 + e^V) = -ln(1 - P/Pbar). Its change, divided by the marginal utility of money, is the
consumer surplus of existing and new cyclists (the rule of a half is its first-order approximation):

    dCS = (VoT / beta_t) * Pbar * T * [ ln(1 - P0/Pbar) - ln(1 - P/Pbar) ],

with T trips per year and beta_t the marginal utility of bike time, calibrated on a bike-time
elasticity:  eps = -beta_t * t * (1 - P0/Pbar).

External effects of the dP * T new bike trips (not perceived by users): health (WHO HEAT, net of the
walking they replace), road safety (BAAC casualties, safety in numbers), car externalities (CO2,
air pollution, noise, car crashes) of the car-driver trips they replace. Costs: construction and
maintenance, times (1 + COFP). Discounted at the French rate to 2026, horizon 2070 + residual value.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config as C
from . import data as D

YEARS = np.arange(C.FIRST_YEAR, C.LAST_YEAR + 1)
COMPONENTS = ["user_surplus", "health", "cyclist_safety", "car_safety", "co2", "air", "noise"]
COMPONENT_LABELS = {
    "user_surplus": "user surplus (log-sum)",
    "health": "health (HEAT)",
    "cyclist_safety": "cyclist safety",
    "car_safety": "car crashes avoided",
    "co2": r"CO$_2$",
    "air": "air pollution",
    "noise": "noise",
    "construction": "construction",
    "maintenance": "maintenance",
}


# ---------------------------------------------------------------------------------------------
# Inputs that do not depend on the parameters
# ---------------------------------------------------------------------------------------------
@lru_cache
def inputs():
    e = D.emc2_grenoble()
    cyc, oth = D.casualties_by_year()
    m, _, _ = D.mortality_20_64(2023)
    shares = dict(e["shares"])
    nonbike = {k: v for k, v in shares.items() if k != "bike"}
    return dict(
        trips_per_day=e["trips_per_day"], survey_share=e["bike_share"],
        bike_trip_km=e["bike_trip_km"], car_driver_trip_km=e["car_driver_trip_km"],
        nonbike_shares=nonbike, mortality=m,
        adult_bike=D.adult_share("bike"), adult_walk=D.adult_share("walk"),
        cyclist_casualties=cyc.mean().reindex(["killed", "hospitalised", "slightly injured"]).fillna(0).to_dict(),
        car_casualties=oth.mean().reindex(["killed", "hospitalised", "slightly injured"]).fillna(0).to_dict(),
        eur2015=D.eur2015_to_price_year(C.PRICE_YEAR),
    )


def carbon_value_2015(years):
    """Tutelary carbon value, EUR2015 per tonne (French guidance 2019)."""
    pts = C.CARBON_POINTS_2015
    xs = np.array(sorted(pts))
    ys = np.array([pts[x] for x in xs])
    out = np.interp(years, xs, ys)
    between = (years > 2050) & (years < 2060)
    out[between] = pts[2050] * 1.045 ** (years[between] - 2050)
    out[years >= 2060] = pts[2060]
    return out


def diversion(p: C.Params):
    """Origin of new bike trips: logit (IIA) proportional to the other modes' trip shares."""
    s = dict(inputs()["nonbike_shares"])
    s["walk"] *= p.walk_diversion_factor
    tot = sum(s.values())
    return {k: v / tot for k, v in s.items()}


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------
@dataclass
class Result:
    years: np.ndarray
    flows: dict          # component -> (n_plans, n_years) EUR per year (benefit > 0)
    pv: dict             # component -> (n_plans,) present value, EUR
    npv: np.ndarray
    bcr: np.ndarray
    pv_public_cost: np.ndarray
    share: np.ndarray    # (n_plans, n_years) all-trip bike share
    new_trips: np.ndarray

    def table(self, i=0):
        import pandas as pd
        return pd.Series({k: v[i] for k, v in self.pv.items()}) / 1e6


class WelfareModel:
    def __init__(self, model: str = C.BASE_MODEL, params: C.Params = C.BASE):
        tab = D.budget_share_table()
        self.model = model
        self.p = params
        self.B = tab["budget_meur"].to_numpy()
        self.P = tab[model].to_numpy() / 100
        self.Pbar = D.model_ceiling(model)
        self.P0 = float(self.P[0])
        moved = np.flatnonzero(np.abs(np.diff(self.P)) > 1e-9)
        self.B_saturation = float(self.B[moved[-1] + 1]) if len(moved) else 0.0
        self.inp = inputs()

    # --- demand -------------------------------------------------------------------------------
    def share(self, budget_meur):
        return np.interp(budget_meur, self.B, self.P)

    def utility(self, P):
        """Systematic utility of the bike among cyclable trips (logit inversion)."""
        x = np.clip(P / self.Pbar, 1e-9, 1 - 1e-9)
        return np.log(x / (1 - x))

    def logsum(self, P):
        return -np.log1p(-np.clip(P / self.Pbar, 0, 1 - 1e-9))

    @property
    def beta_time(self):
        """Marginal utility of one minute of bike time, from the elasticity at the 2026 share."""
        p = self.p
        return -p.time_elasticity / (p.bike_trip_time_min * (1 - self.P0 / self.Pbar))

    def eur_per_util(self, years):
        """Money value of one unit of utility for one trip, EUR2023 (VoT / beta_t)."""
        p = self.p
        gpc = (1 + p.gdp_pc_growth) ** (years - 2015)
        vot_min = p.vot_2015 * self.inp["eur2015"] * gpc ** p.vot_income_elasticity / 60
        return vot_min / self.beta_time

    def trips_per_year(self, years):
        return self.inp["trips_per_day"] * self.p.days_per_year * (1 + self.p.pop_growth) ** (years - C.SURVEY_YEAR)

    # --- evaluation ---------------------------------------------------------------------------
    def evaluate(self, spend_meur, public_cost_factor=None, residual=True):
        """Social NPV of spending plans.

        spend_meur: (n_plans, n_years) money spent each year of YEARS (MEUR2023); a project paid in year y
        is open from y + 1.
        """
        p = self.p
        S = np.atleast_2d(np.asarray(spend_meur, float))
        n, ny = S.shape
        years = YEARS[:ny]
        opened = np.concatenate([np.zeros((n, 1)), np.cumsum(S, axis=1)[:, :-1]], axis=1)   # MEUR open in year y
        P = self.share(opened)
        flows, dN = self.benefit_flows(P, years, buildup=True)

        # costs
        capex = S * 1e6 * p.cost_multiplier
        maint = opened * 1e6 * p.cost_multiplier * p.maintenance_rate
        f = (1 + p.cofp) if public_cost_factor is None else public_cost_factor
        disc = (1 + p.discount_rate) ** -(years - C.YEAR0)

        pv = {c: (flows[c] * disc).sum(1) for c in COMPONENTS}
        pv["construction"] = -(capex * disc).sum(1) * f
        pv["maintenance"] = -(maint * disc).sum(1) * f
        if residual:   # 2071-2140 at frozen values (carbon grows at the discount rate)
            ann = self.residual_annuity()
            for c in COMPONENTS:
                pv[c] += flows[c][:, -1] * (C.RESIDUAL_YEARS * disc[-1] if c == "co2" else ann)
            pv["maintenance"] += -maint[:, -1] * f * ann
        benefits = sum(pv[c] for c in COMPONENTS)
        public = -(pv["construction"] + pv["maintenance"])
        npv = benefits - public
        with np.errstate(divide="ignore", invalid="ignore"):
            bcr = np.where(public > 0, benefits / public, np.nan)
        return Result(years, flows, pv, npv, bcr, public, P, dN)

    def residual_annuity(self):
        """Present value (at 2026) of 1 EUR per year over 2071-2140."""
        r = self.p.discount_rate
        return float(sum((1 + r) ** -np.arange(1, C.RESIDUAL_YEARS + 1)) * (1 + r) ** -(C.LAST_YEAR - C.YEAR0))

    def benefit_flows(self, P, years, buildup=True):
        """Yearly benefits (EUR, > 0 = gain) of the shares P (n, n_years) against the 2026 network."""
        p, inp = self.p, self.inp
        P = np.atleast_2d(P)
        n, ny = P.shape
        P0 = self.P0
        T = self.trips_per_year(years)[None, :]
        dN = (P - P0) * T                                   # new bike trips per year
        L = inp["bike_trip_km"]
        div = diversion(p)
        gpc = (1 + p.gdp_pc_growth) ** (years - 2015)
        e15 = inp["eur2015"]
        vsl = p.vsl_2015 * e15 * gpc
        flows = {}

        # user surplus (log-sum)
        flows["user_surplus"] = self.eur_per_util(years)[None, :] * self.Pbar * T * (self.logsum(P) - self.logsum(P0))

        # health (HEAT): new cycling minus the walking it replaces, adults, 5-year build-up
        km_ref_bike = p.bike_ref_min_week / 60 * 52 * p.bike_speed_kmh
        km_ref_walk = p.walk_ref_min_week / 60 * 52 * p.walk_speed_kmh
        m = inp["mortality"]
        deaths_target = dN * L * (inp["adult_bike"] * m * (1 - p.rr_bike) / km_ref_bike
                                  - div["walk"] * inp["adult_walk"] * m * (1 - p.rr_walk) / km_ref_walk)
        if buildup:
            inc = np.diff(np.concatenate([np.zeros((n, 1)), deaths_target], axis=1), axis=1)
            w = np.minimum(1.0, np.arange(1, ny + 1) / p.health_buildup_years)
            deaths = np.zeros_like(deaths_target)
            for j in range(ny):
                deaths[:, j:] += inc[:, [j]] * w[None, : ny - j]
        else:
            deaths = deaths_target
        flows["health"] = deaths * vsl[None, :] * (1 - p.health_internalised)

        # cyclist safety: casualties ~ (bike km)^theta, calibrated on BAAC 2019-2024 at the 2020 survey share
        K_ref = inp["survey_share"] * self.inp["trips_per_day"] * p.days_per_year * L
        K = P * T * L
        K0 = P0 * T * L
        unit = {"killed": 1.0, "hospitalised": p.hosp_share * p.injury_underreporting,
                "slightly injured": p.light_share * p.injury_underreporting}
        cas_value = sum(unit[s] * inp["cyclist_casualties"][s] for s in unit)     # VSL-equivalents per year at K_ref
        th = p.safety_in_numbers
        flows["cyclist_safety"] = -cas_value * vsl[None, :] * ((K / K_ref) ** th - (K0 / K_ref) ** th)

        # car-driver trips replaced
        dvkm = dN * div["car_driver"] * L
        car_vkm_ref = inp["trips_per_day"] * inp["nonbike_shares"]["car_driver"] * inp["car_driver_trip_km"] * p.days_per_year
        car_cas_value = sum({"killed": 1.0, "hospitalised": p.hosp_share, "slightly injured": p.light_share}[s]
                            * inp["car_casualties"][s] for s in unit)
        flows["car_safety"] = (dvkm * car_cas_value / car_vkm_ref * vsl[None, :]) if p.include_car_safety else 0 * dvkm
        ef = p.car_co2_kg_per_vkm * (1 - p.car_co2_decline) ** np.maximum(years - 2025, 0)
        flows["co2"] = dvkm * (ef / 1000 * carbon_value_2015(years) * e15)[None, :]
        flows["air"] = dvkm * p.air_eur2015_per_vkm * e15
        flows["noise"] = dvkm * p.noise_eur2015_per_vkm * e15
        return flows, dN

    # --- convenience ----------------------------------------------------------------------------
    def one_shot(self, budgets_meur, year=C.FIRST_YEAR, **kw):
        """Each budget spent entirely in ``year``."""
        b = np.atleast_1d(budgets_meur).astype(float)
        S = np.zeros((len(b), len(YEARS)))
        S[:, year - C.FIRST_YEAR] = b
        return self.evaluate(S, **kw)

    def annual_flows_at(self, budget_meur, year=2035):
        """Yearly benefits (EUR/yr, all effects fully built up) of a network bought with ``budget_meur``."""
        r = self.one_shot([budget_meur], year=C.FIRST_YEAR)
        j = year - C.FIRST_YEAR
        return {c: float(r.flows[c][0, j]) for c in COMPONENTS}
