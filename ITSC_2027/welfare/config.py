"""Folders and every parameter of the welfare model, with its source.

Money is expressed in constant euros of 2023 (EUR2023). French official values are given in EUR2015
for 2015; they are converted with the French HICP (Eurostat) and indexed on GDP per capita as the
guidance prescribes. Discounting is to 2026, the year of the decision; spending starts in 2027.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
BACKUP_MODEL = DATA / "Backup_model"          # copies of the Backup repository outputs (see its README)
BACKUP_REPO = ROOT.parents[1] / "Backup"      # the Backup repository itself (only needed for the map)

PRICE_YEAR = 2023
YEAR0 = 2026          # discounting year (decision)
FIRST_YEAR = 2027     # first year of spending; a project paid in year y is open from y + 1
LAST_YEAR = 2070      # evaluation horizon of the French guidance
RESIDUAL_YEARS = 70   # residual value: net benefits of 2071-2140 (French guidance)
SURVEY_YEAR = 2020    # EMC2 Grenoble survey (trips, shares, distances)


@dataclass(frozen=True)
class Params:
    """Base values. ``RANGES`` gives the (low, high) used in the sensitivity analyses."""
    # --- appraisal rules (French "fiches-outils", 2019) --------------------------------------
    discount_rate: float = 0.045        # elementary computation rate, fiche "Risques" (2019)
    cofp: float = 0.20                  # opportunity cost of public funds, fiche "COFP et PFRFP"
    pfrfp: float = 0.05                 # shadow price of scarce public funds (ranking only)
    gdp_pc_growth: float = 0.012        # GDP 1.5 %/yr - population 0.3 %/yr, fiche "Scenario de reference"
    pop_growth: float = 0.003           # population growth, same fiche
    # --- value of time and safety (fiche "Valeurs de reference prescrites", EUR2015 in 2015) --
    vot_2015: float = 8.4               # EUR/h, urban, all modes, purpose not detailed
    vot_income_elasticity: float = 0.7
    vsl_2015: float = 3.2e6             # value of a statistical life
    hosp_share: float = 0.125           # hospitalised casualty, share of VSL
    light_share: float = 0.005          # slightly injured, share of VSL
    # --- environment (same fiche) -------------------------------------------------------------
    air_eur2015_per_vkm: float = 0.116  # passenger car, "urbain tres dense" (>4500 inh/km2; Grenoble 8400)
    noise_eur2015_per_vkm: float = 0.00276  # marginal, light vehicle, urban very dense, municipal road
    car_co2_kg_per_vkm: float = 0.214   # ADEME Base Empreinte 43791 (2025): combustion + upstream
    car_co2_decline: float = 0.03       # yearly decline of the fleet emission factor (electrification)
    # --- demand / user surplus ----------------------------------------------------------------
    time_elasticity: float = -1.11      # bike demand elasticity to bike time (Hallberg et al. 2021, used by Paulsen & Rich 2024)
    bike_trip_time_min: float = 15.6    # mean door-to-door bike trip time, EMC2 2020 (table cd29)
    days_per_year: float = 300.0        # weekday survey -> year
    # --- health (WHO HEAT 2024) ---------------------------------------------------------------
    rr_bike: float = 0.90               # all-cause mortality RR for 100 min/week of cycling
    bike_ref_min_week: float = 100.0
    bike_speed_kmh: float = 14.0
    rr_walk: float = 0.89               # RR for 168 min/week of walking
    walk_ref_min_week: float = 168.0
    walk_speed_kmh: float = 5.3
    health_buildup_years: int = 5
    health_internalised: float = 0.0   # share of health benefits already perceived by users (in the log-sum)
    walk_diversion_factor: float = 1.0  # multiplies the logit (IIA) diversion from walking
    # --- road safety (BAAC) -------------------------------------------------------------------
    safety_in_numbers: float = 0.5      # casualties ~ (bike km)^theta (theta = 1: constant risk per km)
    injury_underreporting: float = 1.0  # multiplier on BAAC injuries (police records miss many cyclist injuries)
    # --- costs --------------------------------------------------------------------------------
    cost_multiplier: float = 1.0        # on the Backup unit costs (200/415/590/750 EUR/m)
    maintenance_rate: float = 0.03      # yearly maintenance + renewal, share of cumulative capex
    # --- options ------------------------------------------------------------------------------
    include_car_safety: bool = True

    def with_(self, **kw):
        return replace(self, **kw)


BASE = Params()

# (low, high) for one-at-a-time sensitivity (tornado) and uniform sampling (Monte Carlo).
RANGES = {
    "discount_rate": (0.025, 0.045),
    "cofp": (0.0, 0.2),
    "gdp_pc_growth": (0.007, 0.017),
    "vot_2015": (7.2, 10.6),
    "vsl_2015": (2.4e6, 4.0e6),
    "time_elasticity": (-1.6, -0.6),
    "bike_trip_time_min": (12.0, 19.0),
    "days_per_year": (250.0, 365.0),
    "rr_bike": (0.87, 0.94),
    "health_internalised": (0.0, 0.5),
    "walk_diversion_factor": (0.5, 1.5),
    "safety_in_numbers": (0.3, 1.0),
    "injury_underreporting": (1.0, 2.0),
    "cost_multiplier": (0.8, 1.5),
    "maintenance_rate": (0.01, 0.08),
    "car_co2_decline": (0.01, 0.05),
}

LABELS = {
    "discount_rate": "discount rate",
    "cofp": "opportunity cost of public funds",
    "gdp_pc_growth": "GDP per capita growth",
    "vot_2015": "value of time",
    "vsl_2015": "value of statistical life",
    "time_elasticity": "bike time elasticity",
    "bike_trip_time_min": "bike trip time",
    "days_per_year": "days per year",
    "rr_bike": "HEAT relative risk (cycling)",
    "health_internalised": "health already perceived",
    "walk_diversion_factor": "diversion from walking",
    "safety_in_numbers": "safety-in-numbers exponent",
    "injury_underreporting": "injury under-reporting",
    "cost_multiplier": "construction cost",
    "maintenance_rate": "maintenance rate",
    "car_co2_decline": "car CO$_2$ decline",
}

# Carbon value (Quinet 2019 as transposed by the 2019 fiche), EUR2015 per tCO2, linear between points,
# +4.5 %/yr between 2050 and 2060, constant after 2060.
CARBON_POINTS_2015 = {2018: 53.0, 2030: 246.0, 2040: 491.0, 2050: 763.0, 2060: 1184.0}

# Demand models of the Backup repository (columns of budget_to_share_long_run.csv).
MODELS = {
    "ours_A": "LTS/MLCC, route A (converted)",
    "ours_B": "LTS/MLCC, route B (refit)",
    "sym_ours_0.25": r"LTS/MLCC, $\alpha$ = 0.25",
    "sym_ours_0.21": r"LTS/MLCC, $\alpha$ = 0.21",
    "sym_ours_0.17": r"LTS/MLCC, $\alpha$ = 0.17",
    "first_order_rho": "lane length, $\\rho$ rule",
    "sym_first_order_0.21": r"lane length, $\alpha$ = 0.21",
}
BASE_MODEL = "ours_A"
