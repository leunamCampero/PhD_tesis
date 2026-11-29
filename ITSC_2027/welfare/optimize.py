"""How much to invest, and when: dynamic programming over the cumulative budget.

The MLCC plan fixes the ORDER of the upgrades (Backup repository), so the state of the city in a
year is fully described by the cumulative money spent, B. Each year the city chooses how much to
spend, b in [0, cap]; the network bought is open the next year. The value function

    V_y(B) = d_y F_y(B) + max_b [ -d_y (1+mu) b + V_{y+1}(B + b) ],   V_2071(B) = residual value,

with F_y(B) the yearly benefits net of maintenance and d_y the discount factor, is solved backwards
on a 0.05 MEUR grid. The DP uses fully built-up health effects; the chosen plan is then re-evaluated
exactly with ``WelfareModel.evaluate``.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .model import COMPONENTS, YEARS, WelfareModel

STEP = 0.05   # MEUR, the grid of the Backup budget-share table


def _state_grid(W: WelfareModel, b_max=None):
    top = W.B_saturation if b_max is None else min(b_max, W.B[-1])
    return np.round(np.arange(0, top + STEP / 2, STEP), 6)


def optimal_plan(W: WelfareModel, cap_meur_per_year: float, b_max=None, public_cost_factor=None):
    """Welfare-maximising yearly spending under a yearly cap. Returns (spend per year, exact Result)."""
    p = W.p
    f = (1 + p.cofp) if public_cost_factor is None else public_cost_factor
    Bg = _state_grid(W, b_max)
    ns, ny = len(Bg), len(YEARS)
    disc = (1 + p.discount_rate) ** -(YEARS - C.YEAR0)
    P = W.share(np.repeat(Bg[:, None], ny, axis=1))
    flows, _ = W.benefit_flows(P, YEARS, buildup=False)
    maint = Bg[:, None] * 1e6 * p.cost_multiplier * p.maintenance_rate * f
    F = sum(flows[c] for c in COMPONENTS) - maint                     # (ns, ny) EUR/yr
    ann = W.residual_annuity()
    V = sum(flows[c][:, -1] * (C.RESIDUAL_YEARS * disc[-1] if c == "co2" else ann) for c in COMPONENTS) \
        - maint[:, -1] * ann                                         # value of the network open in 2071
    K = int(round(cap_meur_per_year / STEP))
    ks = np.arange(K + 1)
    policy = np.zeros((ny, ns), int)
    for j in range(ny - 1, -1, -1):
        nxt = np.arange(ns)[:, None] + ks[None, :]
        feasible = nxt < ns
        cand = np.where(feasible, V[np.minimum(nxt, ns - 1)], -np.inf) \
            - disc[j] * f * p.cost_multiplier * 1e6 * STEP * ks[None, :]
        policy[j] = np.argmax(cand, axis=1)
        V = disc[j] * F[:, j] + cand[np.arange(ns), policy[j]]
    s, spend = 0, np.zeros(ny)
    for j in range(ny):
        k = policy[j, s]
        spend[j] = k * STEP
        s += k
    return spend, W.evaluate(spend[None, :], public_cost_factor=public_cost_factor)


def uniform_plan(total_meur, per_year_meur, start=C.FIRST_YEAR):
    """Spend ``per_year_meur`` each year from ``start`` until ``total_meur`` is spent."""
    spend = np.zeros(len(YEARS))
    left, j = total_meur, start - C.FIRST_YEAR
    while left > 1e-9 and j < len(YEARS):
        spend[j] = min(per_year_meur, left)
        left -= spend[j]
        j += 1
    return spend


def plan_from_backcasting(df):
    """Backup backcasting table (cumulative allocation per year, network of year y bought by y) ->
    spending per year in our convention (paid in y - 1, open in y)."""
    cum = df.set_index("year")["cumulative_allocated_eur"] / 1e6
    spend = np.zeros(len(YEARS))
    prev = 0.0
    for y, c in cum.items():
        j = y - 1 - C.FIRST_YEAR
        if 0 <= j < len(YEARS):
            spend[j] += max(c - prev, 0)
        prev = c
    return spend
