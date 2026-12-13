"""OD-prediction models. Every model is fitted on a list of `City` objects and predicts the full
matrix of an unseen city given its zone features, distances and the number of workers living in
each zone O_i (production-constrained: every predicted row sums to O_i, as in Deep Gravity).

Baselines (as published, re-implemented on the same inputs):
    Gravity        singly-constrained power-law gravity with population masses (Zipf / Wilson)
    Radiation      parameter-free radiation model (Simini et al., 2012)
    DeepGravity    MLP over origin/destination OSM features + distance, softmax per origin
                   (Simini et al., Nat. Commun. 2021)
    GBM            gradient-boosted Poisson regression on pair features (tabular ML benchmark)
    GAT            graph-attention encoder over neighbouring zones + MLP decoder
                   (Atwal et al., Comput. Urban Sci. 2025; Erdol et al., ISC2 2025)
Proposed:
    ScaleFreeDC    scale-free destination choice: features relative to the city, distance relative
                   to the city scale, intervening opportunities, a separate "work in my own zone"
                   utility, and a doubly-constrained (Furness) balance on a predicted attraction.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .dataset import RAW_FEATURES

try:
    import torch
    import torch.nn as nn
except ImportError:          # the classical models still work
    torch = None


CITIES_PER_STEP = 3     # training cities sampled at each gradient step
# Extended study: when Mexican metros are in the training set, every learned model receives the same
# country indicator (1 = Mexico) as an extra zone feature (set by tools/run_ext.py).
DOMAIN_FLAG = False


def _country(c):
    return float(str(c.country).startswith("MX"))


def _rescale_rows(W, O):
    W = np.maximum(W, 1e-300)
    return W / W.sum(1, keepdims=True) * O[:, None]


def furness(T, O, Dt, iters=200, tol=1e-8):
    """Doubly-constrained balancing (IPF) of T to row sums O and column sums Dt (sum(Dt) = sum(O))."""
    T = T.copy()
    for _ in range(iters):
        T *= (O / np.maximum(T.sum(1), 1e-12))[:, None]
        c = Dt / np.maximum(T.sum(0), 1e-12)
        T *= c[None, :]
        if np.abs(c - 1).max() < tol:
            break
    return T * (O / np.maximum(T.sum(1), 1e-12))[:, None]


# ----------------------------------------------------------------------------- classical models
class Gravity:
    name = "Gravity"

    def fit(self, cities):
        def nll(p):
            a, g = p
            tot = 0.0
            for c in cities:
                U = a * np.log(c.X.population.values + 1)[None, :] - g * np.log(c.D)
                L = U - logsumexp(U, axis=1, keepdims=True)
                tot -= (c.T * L).sum() / c.T.sum()
            return tot
        self.p = minimize(nll, [1.0, 2.0], method="L-BFGS-B").x
        return self

    def predict(self, c):
        a, g = self.p
        U = a * np.log(c.X.population.values + 1)[None, :] - g * np.log(c.D)
        return _rescale_rows(np.exp(U - U.max(1, keepdims=True)), c.O)


class Radiation:
    name = "Radiation"

    def fit(self, cities):
        return self

    def predict(self, c):
        m = c.X.population.values.astype(float)
        W = m[:, None] * m[None, :] / ((m[:, None] + c.S) * (m[:, None] + m[None, :] + c.S))
        return _rescale_rows(W, c.O)


# ----------------------------------------------------------------------------- shared helpers
def _log_feats(c):
    x = np.log1p(c.X[RAW_FEATURES].values.astype(float))
    if DOMAIN_FLAG:
        x = np.column_stack([x, np.full(c.n, _country(c))])
    return x


class _Std:
    def fit(self, A):
        self.m, self.s = A.mean(0), A.std(0) + 1e-6
        return self

    def __call__(self, A):
        return (A - self.m) / self.s


def _seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mlp(d_in, hidden, layers, d_out=1, dropout=0.0):
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.LeakyReLU()]
        if dropout:
            mods.append(nn.Dropout(dropout))
        d = hidden
    mods.append(nn.Linear(d, d_out))
    return nn.Sequential(*mods)


def _origin_batches(c, k, rng):
    n = c.n
    w = c.O / c.O.sum()
    return rng.choice(n, size=min(k, n), replace=False, p=None if n <= k else w)


# ----------------------------------------------------------------------------- Deep Gravity
class DeepGravity:
    """Simini et al. (2021): p(j|i) = softmax_j MLP([x_i, x_j, d_ij]); loss = cross-entropy of flows."""
    name = "Deep Gravity"

    def __init__(self, hidden=64, layers=3, dropout=0.35, steps=1200, lr=1e-3, origins=24, seed=0):
        self.kw = dict(hidden=hidden, layers=layers, dropout=dropout)
        self.steps, self.lr, self.origins, self.seed = steps, lr, origins, seed

    def _inputs(self, c, rows):
        x = self.std(_log_feats(c))
        n = c.n
        xi = np.repeat(x[rows], n, axis=0)
        xj = np.tile(x, (len(rows), 1))
        d = np.log(c.D[rows]).reshape(-1, 1)
        return torch.tensor(np.hstack([xi, xj, d]), dtype=torch.float32)

    def fit(self, cities):
        _seed(self.seed)
        self.std = _Std().fit(np.vstack([_log_feats(c) for c in cities]))
        d_in = 2 * _log_feats(cities[0]).shape[1] + 1
        self.net = _mlp(d_in, **self.kw)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        rng = np.random.default_rng(self.seed)
        for step in range(self.steps):
            loss = 0.0
            pick = rng.choice(len(cities), size=min(CITIES_PER_STEP, len(cities)), replace=False)
            for c in [cities[k] for k in pick]:
                rows = _origin_batches(c, self.origins, rng)
                logit = self.net(self._inputs(c, rows)).view(len(rows), c.n)
                T = torch.tensor(c.T[rows], dtype=torch.float32)
                loss = loss - (T * torch.log_softmax(logit, 1)).sum() / T.sum()
            opt.zero_grad()
            (loss / len(pick)).backward()
            opt.step()
        return self

    @torch.no_grad() if torch else (lambda f: f)
    def predict(self, c):
        self.net.eval()
        out = np.zeros((c.n, c.n))
        for s in range(0, c.n, 64):
            rows = np.arange(s, min(s + 64, c.n))
            out[rows] = torch.softmax(self.net(self._inputs(c, rows)).view(len(rows), c.n), 1).numpy()
        self.net.train()
        return out * c.O[:, None]


# ----------------------------------------------------------------------------- GBM
class GBM:
    """Gradient-boosted Poisson regression of the share T_ij / O_i on [x_i, x_j, log d_ij, log O_i, 1(i=j)],
    weighted by O_i / T_city (every city weighs the same); rows are then rescaled to O_i.
    (Regressing the absolute flows instead gave a much weaker baseline in France: CPC ~0.5.)"""
    name = "GBM"

    def __init__(self, seed=0, max_iter=600):
        self.seed, self.max_iter = seed, max_iter

    @staticmethod
    def _pairs(c):
        x = _log_feats(c)
        n = c.n
        return np.hstack([np.repeat(x, n, 0), np.tile(x, (n, 1)), np.log(c.D).reshape(-1, 1),
                          np.repeat(np.log1p(c.O), n).reshape(-1, 1),
                          np.eye(n).reshape(-1, 1)])

    def fit(self, cities):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = np.vstack([self._pairs(c) for c in cities])
        y = np.concatenate([(c.T / np.maximum(c.O, 1e-9)[:, None]).reshape(-1) for c in cities])
        w = np.concatenate([np.repeat(c.O / c.T.sum(), c.n) for c in cities])
        self.m = HistGradientBoostingRegressor(loss="poisson", max_iter=self.max_iter, learning_rate=0.05,
                                               max_leaf_nodes=63, min_samples_leaf=40,
                                               random_state=self.seed)
        self.m.fit(X, y, sample_weight=w * len(y) / w.sum())
        return self

    def predict(self, c):
        return _rescale_rows(self.m.predict(self._pairs(c)).reshape(c.n, c.n), c.O)


# ----------------------------------------------------------------------------- GAT
class _GATLayer(nn.Module if torch else object):
    def __init__(self, d_in, d_out, heads=4):
        super().__init__()
        self.W = nn.Linear(d_in, d_out * heads, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, d_out) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, d_out) * 0.1)
        self.h, self.d = heads, d_out

    def forward(self, x, mask):
        n = x.shape[0]
        Wh = self.W(x).view(n, self.h, self.d)
        e = (Wh * self.a_src).sum(-1)[:, None, :] + (Wh * self.a_dst).sum(-1)[None, :, :]   # (n, n, h)
        e = torch.nn.functional.leaky_relu(e, 0.2).masked_fill(~mask[:, :, None], -1e9)
        att = torch.softmax(e, dim=1)
        out = torch.einsum("ijh,jhd->ihd", att, Wh)
        return torch.nn.functional.elu(out.reshape(n, self.h * self.d))


class GAT:
    """Graph attention over the k nearest zones, decoder MLP([h_i, h_j, log d_ij]) -> log flow (Poisson)."""
    name = "GAT"

    def __init__(self, hidden=32, heads=4, k=8, steps=1500, lr=1e-3, origins=48, seed=0):
        self.hidden, self.heads, self.k = hidden, heads, k
        self.steps, self.lr, self.origins, self.seed = steps, lr, origins, seed

    def _graph(self, c):
        x = torch.tensor(self.std(_log_feats(c)), dtype=torch.float32)
        nn_idx = np.argsort(c.D, axis=1)[:, : self.k + 1]
        mask = np.zeros((c.n, c.n), bool)
        mask[np.repeat(np.arange(c.n), nn_idx.shape[1]), nn_idx.reshape(-1)] = True
        return x, torch.tensor(mask | mask.T)

    def _encode(self, x, mask):
        h = self.g1(x, mask)
        return self.g2(h, mask)

    def _decode(self, h, c, rows):
        n = c.n
        hi = h[rows].repeat_interleave(n, 0)
        hj = h.repeat(len(rows), 1)
        d = torch.tensor(np.log(c.D[rows]).reshape(-1, 1), dtype=torch.float32)
        return self.dec(torch.cat([hi, hj, d], 1)).view(len(rows), n)

    def fit(self, cities):
        _seed(self.seed)
        self.std = _Std().fit(np.vstack([_log_feats(c) for c in cities]))
        d_in = _log_feats(cities[0]).shape[1]
        self.g1 = _GATLayer(d_in, self.hidden, self.heads)
        self.g2 = _GATLayer(self.hidden * self.heads, self.hidden, self.heads)
        self.dec = _mlp(2 * self.hidden * self.heads + 1, 64, 2)
        params = list(self.g1.parameters()) + list(self.g2.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(params, lr=self.lr)
        graphs = [self._graph(c) for c in cities]
        rng = np.random.default_rng(self.seed)
        for step in range(self.steps):
            loss = 0.0
            pick = rng.choice(len(cities), size=min(CITIES_PER_STEP, len(cities)), replace=False)
            for c, (x, mask) in [(cities[k], graphs[k]) for k in pick]:
                h = self._encode(x, mask)
                rows = _origin_batches(c, self.origins, rng)
                lam = self._decode(h, c, rows)                 # log of flow / mean flow of the city
                T = torch.tensor(c.T[rows] / c.T.mean(), dtype=torch.float32)
                loss = loss + (torch.exp(lam) - T * lam).mean()
            opt.zero_grad()
            (loss / len(pick)).backward()
            opt.step()
        return self

    def predict(self, c):
        with torch.no_grad():
            x, mask = self._graph(c)
            h = self._encode(x, mask)
            W = torch.exp(self._decode(h, c, np.arange(c.n))).numpy()
        return _rescale_rows(W, c.O)


# ----------------------------------------------------------------------------- proposed model
ZONE_GROUPS = {
    "pop": ["population"],
    "res": ["bld_res_area", "lu_res_area"],
    "nonres": ["bld_nonres_area", "lu_com_area", "lu_ind_area"],
    "bld": ["bld_res_area", "bld_nonres_area", "bld_unk_area"],
    "act": ["poi_shop", "poi_food", "poi_office", "poi_civic", "poi_edu", "poi_health", "poi_amenity_other"],
    "transit": ["poi_transit"],
    "major": ["road_major_km"],
    "minor": ["road_minor_km"],
}


def coverage_ratio(train, target):
    """OSM completeness check that uses only inputs (no flows): median per-capita amount of each feature
    group in the target cities divided by the same median in the training cities."""
    def per_capita(cs, fs):
        return np.median([c.X[fs].values.sum() / c.X.population.sum() for c in cs])
    return {g: per_capita(target, fs) / max(per_capita(train, fs), 1e-12) for g, fs in ZONE_GROUPS.items()}


def select_groups(train, target, tol=3.0):
    """Keep the feature groups whose coverage in the target is within a factor `tol` of training."""
    r = coverage_ratio(train, target)
    return [g for g, v in r.items() if g == "pop" or 1 / tol <= v <= tol]


def scale_free_zone(c, groups=None):
    """Zone descriptors relative to the city: log(x_j / mean_k x_k) and relative densities."""
    cols = []
    area = c.area_km2
    for g, fs in ZONE_GROUPS.items():
        if groups is not None and g not in groups:
            continue
        x = c.X[fs].values.sum(1).astype(float)
        mean = x.mean() + 1e-9
        cols.append(np.log((x + 0.01 * mean) / mean))                       # relative size
        dens = (x + 0.01 * mean) / area
        cols.append(np.log(dens / (x.sum() / area.sum() + 1e-12)))         # relative density
    cols.append(np.log(area / area.mean()))
    cols.append(c.core.astype(float))
    return np.column_stack(cols)


def city_scale(c):
    """Population-weighted mean distance between different zones (no flow information)."""
    p = c.X.population.values.astype(float)
    W = p[:, None] * p[None, :]
    np.fill_diagonal(W, 0)
    return (W * c.D).sum() / W.sum()


def scale_free_pairs(c, rows, relative=True, io=True, absolute=False):
    L = city_scale(c) if relative else 1.0
    p = c.X.population.values.astype(float)
    dl = np.log(c.D[rows] / L)
    s = np.log1p(c.S[rows] / (p[rows, None] + 1))                           # radiation-like rank
    sP = c.S[rows] / p.sum()
    self_ = (np.arange(c.n)[None, :] == rows[:, None]).astype(float)
    if not io:
        s, sP = 0 * s, 0 * sP
    if absolute:   # distance in km as well (commuting budgets are absolute); the own-zone flag stays last
        return np.stack([dl, dl ** 2, s, sP, np.log(c.D[rows]), self_], -1)
    return np.stack([dl, dl ** 2, s, sP, self_], -1)                         # (r, n, 5)


class ScaleFreeDC:
    """Proposed model (see module docstring).

    U_ij = a(z_j) + f(pair_ij, z_i) + 1[i=j] * s(z_i)   ;   p(j|i) = softmax_j U_ij
    then T = Furness(O_i p_ij, O, D_hat) where D_hat_j ∝ sum_i O_i p_ij blended with the attraction
    a(z_j) (only when `balance` is True).
    """
    name = "ScaleFree-DC (ours)"

    def __init__(self, hidden=32, steps=1500, lr=3e-3, origins=64, seed=0, balance=False, wd=1e-4,
                 zone="scalefree", relative=True, io=True, self_term=True, groups=None, abs_size=False,
                 abs_self=False, mx_weight=None):
        self.hidden, self.steps, self.lr, self.origins, self.seed = hidden, steps, lr, origins, seed
        self.balance, self.wd = balance, wd
        # ablation switches: zone descriptors ("scalefree" | "raw"), distance relative to the city
        # scale, intervening-opportunity features, separate own-zone utility
        self.zone, self.relative, self.io, self.self_term = zone, relative, io, self_term
        self.groups = groups          # feature groups kept (None = all; see select_groups)
        self.abs_size = abs_size      # add absolute zone population, area and distance (km)
        # v3 (extended study): the own-zone network also reads the ABSOLUTE size of the home zone
        # (log population, area, workers, density): the share of workers who stay in their zone depends on
        # how many jobs are inside it, which relative descriptors cannot see.  Attraction and deterrence stay
        # scale-free.
        self.abs_self = abs_self
        self.mx_weight = mx_weight    # share of the training steps drawn from Mexican metros (None = uniform)

    def _zone(self, c):
        z = scale_free_zone(c, self.groups) if self.zone == "scalefree" else _log_feats(c)
        if self.abs_size:
            z = np.column_stack([z, np.log(c.X.population.values + 1), np.log(c.area_km2)])
        if DOMAIN_FLAG and self.zone == "scalefree":
            z = np.column_stack([z, np.full(c.n, _country(c))])
        return z

    @staticmethod
    def _abs(c):
        pop = c.X.population.values.astype(float) + 1
        return np.column_stack([np.log(pop), np.log(c.area_km2), np.log(c.O + 1), np.log(pop / c.area_km2)])

    def _self_in(self, c, z):
        if not self.abs_self:
            return z
        return torch.cat([z, torch.tensor(self.astd(self._abs(c)), dtype=torch.float32)], 1)

    def _pairs(self, c, rows):
        return scale_free_pairs(c, rows, self.relative, self.io, self.abs_size)

    def _forward(self, z, pair, rows, zs=None):
        a = self.att(z).view(1, -1)                                          # (1, n)
        zi = z[rows]                                                         # (r, F)
        r, n = pair.shape[:2]
        f = self.dec(torch.cat([pair, zi[:, None, :].expand(r, n, zi.shape[1])], -1)).view(r, n)
        if not self.self_term:
            return a + f
        s = self.slf((zs if zs is not None else z)[rows]).view(r, 1) * pair[:, :, -1]
        return a + f + s

    def _tensors(self, c, rows):
        z = torch.tensor(self.zstd(self._zone(c)), dtype=torch.float32)
        pair = torch.tensor(self._pairs(c, rows), dtype=torch.float32)
        return z, pair

    def fit(self, cities):
        _seed(self.seed)
        self.zstd = _Std().fit(np.vstack([self._zone(c) for c in cities]))
        if self.abs_self:
            self.astd = _Std().fit(np.vstack([self._abs(c) for c in cities]))
        F = self._zone(cities[0]).shape[1]
        h = self.hidden
        self.att = _mlp(F, h, 2)
        self.slf = _mlp(F + (4 if self.abs_self else 0), h, 2)
        self.dec = _mlp(self._pairs(cities[0], np.arange(1)).shape[-1] + F, h, 2)
        params = list(self.att.parameters()) + list(self.slf.parameters()) + list(self.dec.parameters())
        opt = torch.optim.Adam(params, lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.steps)
        rng = np.random.default_rng(self.seed)
        zs = [torch.tensor(self.zstd(self._zone(c)), dtype=torch.float32) for c in cities]
        zss = [self._self_in(c, z) for c, z in zip(cities, zs)]
        is_mx = np.array([_country(c) for c in cities])
        prob = None
        if self.mx_weight is not None and 0 < is_mx.sum() < len(cities):
            prob = np.where(is_mx > 0, self.mx_weight / is_mx.sum(), (1 - self.mx_weight) / (1 - is_mx).sum())
        for step in range(self.steps):
            loss = 0.0
            pick = rng.choice(len(cities), size=min(CITIES_PER_STEP, len(cities)), replace=False, p=prob)
            for c, z, zsk in [(cities[k], zs[k], zss[k]) for k in pick]:
                rows = _origin_batches(c, self.origins, rng)
                pair = torch.tensor(self._pairs(c, rows), dtype=torch.float32)
                U = self._forward(z, pair, rows, zsk)
                T = torch.tensor(c.T[rows], dtype=torch.float32)
                loss = loss - (T * torch.log_softmax(U, 1)).sum() / T.sum()
            opt.zero_grad()
            (loss / len(pick)).backward()
            opt.step()
            sched.step()
        return self

    def predict(self, c):
        with torch.no_grad():
            rows = np.arange(c.n)
            z, pair = self._tensors(c, rows)
            P = torch.softmax(self._forward(z, pair, rows, self._self_in(c, z)), 1).numpy()
        T = P * c.O[:, None]
        if self.balance:
            with torch.no_grad():
                a = torch.softmax(self.att(z).view(-1), 0).numpy()
            Dt = 0.5 * T.sum(0) + 0.5 * a * c.O.sum()
            T = furness(T, c.O, Dt)
        return T


class Ensemble:
    """Average of the same model trained with several seeds (also gives an uncertainty band)."""

    def __init__(self, factory, seeds=(0, 1, 2)):
        self.factory, self.seeds = factory, seeds
        self.name = factory(0).name

    def fit(self, cities):
        self.members = [self.factory(s).fit(cities) for s in self.seeds]
        return self

    def predict_all(self, c):
        return np.stack([m.predict(c) for m in self.members])

    def predict(self, c):
        return self.predict_all(c).mean(0)


REGISTRY = {
    "Gravity": lambda s=0: Gravity(),
    "Radiation": lambda s=0: Radiation(),
    "Deep Gravity": lambda s=0: DeepGravity(seed=s),
    "GBM": lambda s=0: GBM(seed=s),
    "GAT": lambda s=0: GAT(seed=s),
    "ScaleFree-DC (ours)": lambda s=0: ScaleFreeDC(seed=s),
}
