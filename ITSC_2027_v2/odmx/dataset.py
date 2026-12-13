"""One `City` object per study area: zone features, distances and the observed OD matrix."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .osm_features import FEATURES

RAW_FEATURES = ["population", "area_km2"] + FEATURES


@dataclass
class City:
    name: str
    country: str                 # "FR" or "MX"
    codes: np.ndarray            # zone ids
    names: np.ndarray
    X: pd.DataFrame              # raw zone features (RAW_FEATURES)
    xy: np.ndarray               # (n, 2) metres, building-weighted centroid
    area_km2: np.ndarray
    T: np.ndarray                # observed flows (n, n), diagonal = live and work in the same zone
    core: np.ndarray
    D: np.ndarray = field(init=False)      # distance (km), diagonal = internal distance
    S: np.ndarray = field(init=False)      # intervening population (radiation s_ij)

    def __post_init__(self):
        dx = self.xy[:, None, :] - self.xy[None, :, :]
        D = np.sqrt((dx ** 2).sum(-1)) / 1000.0
        # mean distance between two random points of a disc of the zone's area ~ 0.905 r
        r = np.sqrt(self.area_km2 / np.pi)
        np.fill_diagonal(D, np.maximum(0.905 * r, 0.3))
        self.D = D
        pop = self.X.population.values.astype(float)
        n = len(pop)
        S = np.zeros((n, n))
        for i in range(n):
            order = np.argsort(D[i])
            cum = np.cumsum(pop[order]) - pop[order]          # population strictly closer than j
            s = np.empty(n)
            s[order] = cum
            S[i] = np.maximum(s - pop[i], 0.0)                 # exclude the origin itself
        np.fill_diagonal(S, 0.0)
        self.S = S

    @property
    def n(self):
        return len(self.codes)

    @property
    def O(self):
        return self.T.sum(1)

    @property
    def Dj(self):
        return self.T.sum(0)


def _zone_table(zones, feats, key="code"):
    z = zones.merge(feats.drop(columns=["city"], errors="ignore"), on=key, how="left")
    z["area_km2"] = z.geometry.area / 1e6
    return z


def build_city(name, country, zones, feats, flows):
    z = _zone_table(zones, feats).reset_index(drop=True)
    z[FEATURES] = z[FEATURES].fillna(0.0)
    idx = {c: k for k, c in enumerate(z.code)}
    T = np.zeros((len(z), len(z)))
    f = flows[flows.o.isin(idx) & flows.d.isin(idx)]
    np.add.at(T, (f.o.map(idx).values, f.d.map(idx).values), f.flow.values)
    xy = z[["cx", "cy"]].values.astype(float)
    return City(name, country, z.code.values, z.name.values, z[RAW_FEATURES].astype(float),
                xy, z.area_km2.values, T, z.core.values.astype(bool))


def coarsen(c, zones_per_area=None, seed=0):
    """Mexican-like zoning of a French area, built only from French data.

    The core communes are merged into one zone (in Mexico the core city is one municipality) and the other
    communes are grouped by population-weighted k-means on their centroids into k super-zones,
    k = clip(n/8, 6, 40). Flows, features and areas are summed; the centroid is the worker-weighted mean.
    """
    from sklearn.cluster import KMeans
    rest = np.where(~c.core)[0]
    k = zones_per_area or int(np.clip(round(len(rest) / 8), 6, 40))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    lab_rest = km.fit_predict(c.xy[rest], sample_weight=c.X.population.values[rest] + 1)
    lab = np.zeros(c.n, int)
    lab[rest] = lab_rest + 1                    # 0 = merged core
    m = k + 1
    A = np.zeros((m, c.n))
    A[lab, np.arange(c.n)] = 1.0
    T = A @ c.T @ A.T
    X = pd.DataFrame(A @ c.X.values, columns=c.X.columns)
    w = c.O + 1
    xy = (A * w) @ c.xy / (A @ w)[:, None]
    names = np.array(["core"] + [f"group {g}" for g in range(1, m)])
    return City(c.name, "FR-coarse", np.array([f"{c.name}_{g}" for g in range(m)]), names, X, xy,
                A @ c.area_km2, T, np.arange(m) == 0)


def load_france(cities=None, ext=False):
    from . import france
    zones, flows = france.load(ext)
    out = []
    for c in cities or (list(C.FR_EXT_CORES) if ext else C.FR_CITIES):
        feats = pd.read_csv(C.OSM / f"zone_features_{c}.csv", dtype={"code": str})
        out.append(build_city(c, "FR", zones[zones.city == c], feats, flows[flows.city == c]))
    return out


def load_mexico(cities=None, truth="census", ext=False):
    from . import mexico
    zones, flows = mexico.load(ext)
    if truth == "eod":
        flows = pd.read_csv(mexico.EOD_OD, dtype={"o": str, "d": str})
    out = []
    for c in cities or (list(C.MX_EXT_CORES) if ext else C.MX_CITIES):
        feats = pd.read_csv(C.OSM / f"zone_features_{c}.csv", dtype={"code": str})
        fl = flows if truth == "eod" else flows[flows.city == c]
        out.append(build_city(c, "MX", zones[zones.city == c], feats, fl))
    return out
