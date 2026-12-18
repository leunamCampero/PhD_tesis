"""Simulated stakeholders: hidden utilities over the design outcome, noisy pairwise answers.

The RL agent never sees these utilities. It only sees which of two designs a stakeholder
prefers. Answers follow a Bradley-Terry model, P(A > B) = sigmoid(beta * (U_A - U_B)),
plus a share of random flips (inattentive answers).

Features are standardised with the mean / std of random feasible designs (``scales``).

* Traffic-safety engineer   utilitarian: total exposure to car traffic, then network continuity
* Equity advocate           sufficientarian / Rawlsian: the worst of (insufficiency reduction,
                            reduction in the 10 worst IRIS), plus geographic coverage
* Cycling association       a continuous separated network (largest DoS-6 component), with
                            diminishing returns, and exposure
"""
import numpy as np

from . import config as C
from .twin import FEATURES


def _z(f, scales):
    return {k: (f[k] - scales[k][0]) / scales[k][1] for k in FEATURES}


def softmin(a, b, k=4.0):
    return -np.log(np.exp(-k * a) + np.exp(-k * b)) / k


PERSONAS = {
    "Traffic-safety engineer": dict(
        color="#0072B2", short="engineer",
        utility=lambda z: 1.0 * z["exposure_reduction"] + 0.25 * z["connected_km"],
        description="minimise total exposure of cyclists to car traffic (utilitarian)"),
    "Equity advocate": dict(
        color="#D55E00", short="equity",
        utility=lambda z: softmin(z["insufficiency_reduction"], z["worst_regions_reduction"])
        + 0.3 * z["regions_reached"],
        description="nobody left below a sufficient safety level, worst districts first (sufficientarian)"),
    "Cycling association": dict(
        color="#009E73", short="association",
        utility=lambda z: 1.2 * np.tanh(z["connected_km"] / 1.5) + 0.4 * z["exposure_reduction"],
        description="one continuous separated network, diminishing returns (connectivity)"),
}


class Stakeholder:
    def __init__(self, name, scales, beta=C.RATIONALITY, flip=C.FLIP_PROB, seed=0):
        self.name = name
        self.spec = PERSONAS[name]
        self.scales = scales
        self.beta, self.flip = beta, flip
        self.rng = np.random.default_rng(seed)
        self.n_queries = 0
        self.u_std = scales.get("_utility_std", {}).get(name, 1.0)

    def utility(self, outcomes):
        """Hidden utility of every design (in units of the std over random designs)."""
        return np.array([self.spec["utility"](_z(o["features"], self.scales)) for o in outcomes]) / self.u_std

    def prefers(self, outcomes_a, outcomes_b):
        """1 if A is preferred, 0 if B (noisy answers)."""
        d = self.utility(outcomes_a) - self.utility(outcomes_b)
        p = 1 / (1 + np.exp(-self.beta * d))
        ans = (self.rng.random(len(d)) < p).astype(float)
        flip = self.rng.random(len(d)) < self.flip
        ans[flip] = 1 - ans[flip]
        self.n_queries += len(d)
        return ans
