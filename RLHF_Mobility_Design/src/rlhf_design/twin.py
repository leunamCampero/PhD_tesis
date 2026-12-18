"""Digital twin of Grenoble's cycling network: the bi-level model of the CDC 2025 paper.

Lower level: every cyclist takes the shortest path for the cyclist distance
b = d * slope factor * traffic factor^rho (all-or-nothing assignment). Upper level indicators:

    J_E    total exposure to car traffic (utilitarian)
    J_I    safety insufficiency: share of the "sufficient" path safety that trips miss (sufficientarian)
    I_r    insufficiency of the trips leaving IRIS r (70 regions)

``Twin.outcome(dos)`` re-routes the cyclists (exact all-or-nothing assignment) and returns the
indicators. The assignment is a vectorised rewrite of ``cdc_cycling.Network.assign``
(pointer jumping along the shortest-path trees + level-by-level accumulation): same numbers,
~10x faster, so that RL can afford thousands of evaluations.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from . import config as C
from cdc_cycling import costs                          # noqa: E402  (path set in config)
from cdc_cycling.justice import Sufficiency, path_safety  # noqa: E402
from cdc_cycling.model import Network, minmax          # noqa: E402

FEATURES = ["exposure_reduction", "insufficiency_reduction", "worst_regions_reduction",
            "connected_km", "regions_reached", "budget_used"]
FEATURE_LABELS = {"exposure_reduction": "exposure $J_E$ reduction",
                  "insufficiency_reduction": "insufficiency $J_I$ reduction",
                  "worst_regions_reduction": "10 worst IRIS reduction",
                  "connected_km": "largest DoS-6 network (km)",
                  "regions_reached": "IRIS with an upgrade",
                  "budget_used": "budget used"}


class Twin:
    def __init__(self, nodes_per_iris=C.NODES_PER_IRIS, lam=C.LAMBDA, demand_noise=0.0, demand_scale=1.0,
                 seed=0):
        """``demand_noise`` (log-normal sigma per OD pair) and ``demand_scale`` perturb the trip
        matrix (robustness scenarios); the thresholds are then fixed on the perturbed today."""
        self.net = Network(nodes_per_iris=nodes_per_iris)
        net = self.net
        if demand_noise or demand_scale != 1.0:
            rng = np.random.default_rng(seed)
            net.Q = net.Q * demand_scale * rng.lognormal(-demand_noise ** 2 / 2, demand_noise, net.Q.shape)                 if demand_noise else net.Q * demand_scale
        self.lam = lam
        self.S = len(net.sources)
        self.r = np.arange(self.S)[:, None]
        self.B_max = costs.max_budget(net)
        self.cost6 = net.length * costs.COST_MATRIX[net.dos0, 6]
        self.ev0 = self.evaluate(net.dos0)
        self.suf = Sufficiency(net, self.ev0)            # thresholds fixed on today's network
        self.thr = self.suf.thresholds[lam]
        self.mask = net.Q > 0
        self.Qsum = net.Q.sum()
        self.row_zone = np.searchsorted(self.suf.zones, net.source_zone)
        self.zone_trips = np.bincount(self.row_zone, net.Q.sum(1), minlength=len(self.suf.zones))
        self.base = self._indicators(net.dos0, self.ev0)
        self.worst_zones = np.argsort(-self.base["I_r"])[: C.WORST_REGIONS]
        self.base["worst"] = float(self.base["I_r"][self.worst_zones].mean())

    # ------------------------------------------------------------------------------------
    def assign(self, dos, Q=None):
        """All-or-nothing assignment: (arc flows, path exposure S x S).  Same as CDC's assign."""
        net = self.net
        fwd, bwd = net.arc_costs(dos)
        A = csr_matrix((np.concatenate([fwd, bwd]), (net.tail, net.head)), shape=(net.N, net.N))
        _, pred = dijkstra(A, directed=True, indices=net.sources, return_predecessors=True)
        S, N = self.S, net.N
        cols = np.broadcast_to(np.arange(N, dtype=np.int32), (S, N))
        has = pred >= 0
        par = np.where(has, pred, cols).astype(np.int32)                # roots point to themselves
        arc = np.where(has, net.arc_index[par, cols], -1).ravel()
        e_arc = np.tile(net.exposure_arc(dos), 2)
        # pointer jumping on the flattened forest (node t of tree s -> s * N + t): after k rounds
        # every node holds the sum over the 2^k arcs above it; the root holds 0.
        offset = (np.arange(S, dtype=np.int32) * N)[:, None]
        flat_par = (offset + par).ravel()
        val = np.where(arc >= 0, e_arc[arc], 0.0)
        depth = (arc >= 0).astype(np.int32)
        anc = flat_par.copy()
        for _ in range(int(np.ceil(np.log2(N)))):
            val += val[anc]
            depth += depth[anc]
            anc = anc[anc]
        Ep = val.reshape(S, N)
        # flows: push the demand from the deepest nodes to their parents, one level at a time
        load = np.zeros((S, N))
        load[:, net.sources] = net.Q if Q is None else Q
        flat_depth = depth
        order = np.argsort(flat_depth.astype(np.uint16), kind="stable")[::-1]   # radix sort, deepest first
        d_sorted = flat_depth[order]
        bounds = np.flatnonzero(np.diff(d_sorted)) + 1
        groups = np.split(order, bounds)
        lf = load.ravel()
        for g in groups:
            if flat_depth[g[0]] == 0:
                break
            np.add.at(lf, flat_par[g], lf[g])
        a = arc
        ok = a >= 0
        x = np.bincount(a[ok], lf[ok], minlength=2 * net.E)
        return x[: net.E] + x[net.E:], Ep[:, net.sources]

    def evaluate(self, dos):
        dos = np.asarray(dos, dtype=int)
        x, Ep = self.assign(dos)
        x_hat = minmax(x)
        return dict(dos=dos, flows=x, x_hat=x_hat, J_E=float(np.sum(self.net.exposure_arc(dos) * x_hat)),
                    path_exposure=Ep)

    # ------------------------------------------------------------------------------------
    def _indicators(self, dos, ev):
        I = np.maximum(0.0, (self.thr - path_safety(ev["path_exposure"])) / self.thr) * self.net.Q
        I_r = np.bincount(self.row_zone, I.sum(1), minlength=len(self.zone_trips)) / np.maximum(self.zone_trips, 1e-12)
        J_I = float(I.sum() / self.Qsum)
        below = float(self.net.Q[(path_safety(ev["path_exposure"]) < self.thr) & self.mask].sum() / self.Qsum)
        return dict(J_E=ev["J_E"], J_I=J_I, I_r=I_r, below=below)

    def connected_km(self, dos):
        """Length of the largest connected sub-network of DoS-6 arcs (km)."""
        net = self.net
        idx = np.flatnonzero(np.asarray(dos) == 6)
        if idx.size == 0:
            return 0.0
        A = csr_matrix((np.ones(idx.size), (net.u[idx], net.v[idx])), shape=(net.N, net.N))
        _, lab = connected_components(A, directed=False)
        km = np.bincount(lab[net.u[idx]], net.length[idx])
        return float(km.max() / 1000)

    def outcome(self, dos, upgraded_regions=None):
        """Indicators + the stakeholder feature vector of a design (DoS per arc)."""
        dos = np.asarray(dos, dtype=int)
        ev = self.evaluate(dos)
        ind = self._indicators(dos, ev)
        worst = float(ind["I_r"][self.worst_zones].mean())
        b = self.base
        changed = np.flatnonzero(dos != self.net.dos0)
        zones_hit = np.unique(self.net.zone[np.concatenate([self.net.u[changed], self.net.v[changed]])]) \
            if changed.size else np.array([])
        feats = dict(
            exposure_reduction=(b["J_E"] - ind["J_E"]) / b["J_E"],
            insufficiency_reduction=(b["J_I"] - ind["J_I"]) / b["J_I"],
            worst_regions_reduction=(b["worst"] - worst) / b["worst"],
            connected_km=self.connected_km(dos),
            regions_reached=len(zones_hit) / len(self.zone_trips),
            budget_used=costs.upgrade_cost(self.net, dos) / self.B_max,
        )
        return dict(features=feats, J_E=ind["J_E"], J_I=ind["J_I"], below=ind["below"], worst=worst,
                    I_r=ind["I_r"], flows=ev["flows"])
