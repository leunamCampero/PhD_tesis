"""Design space: corridor projects.

A planner does not decide arc by arc but funds *projects*: a corridor of adjacent street
segments upgraded to a fully separated bike lane (DoS 6). Projects are built once:

1. two rankings of the upgradeable arcs, the two priorities of the CDC 2025 paper
   (utilitarian: exposure-weighted flow saved per euro; sufficientarian: flow of the trips
   below the safety threshold saved per euro);
2. seeds are taken alternately from the two rankings; a project grows from its seed along
   adjacent candidate arcs (best priority first) until it costs ``PROJECT_MAX_COST``.

A design = the set of funded projects (within the programme budget).
"""
import numpy as np

from . import config as C
from cdc_cycling import ga                                 # noqa: E402


def build_projects(tw, n_projects=C.N_PROJECTS, max_cost=C.PROJECT_MAX_COST, pool=C.PROJECT_SEEDS_FROM):
    net = tw.net
    pu = ga.utilitarian_priority(net, tw.ev0)
    ps = ga.sufficientarian_priority(net, tw.ev0, tw.suf, tw.lam, 0.05)
    ok = tw.cost6 > 0
    rank_u = [a for a in np.argsort(-pu, kind="stable") if ok[a]][:pool]
    rank_s = [a for a in np.argsort(-ps, kind="stable") if ok[a]][:pool]
    cand = np.zeros(net.E, bool)
    cand[rank_u] = True
    cand[rank_s] = True
    # combined score in [0, 1]: best of the two normalised ranks
    score = np.zeros(net.E)
    for rank in (rank_u, rank_s):
        score[rank] = np.maximum(score[rank], 1 - np.arange(len(rank)) / len(rank))
    node_arcs = [[] for _ in range(net.N)]
    for a in np.flatnonzero(cand):
        node_arcs[net.u[a]].append(a)
        node_arcs[net.v[a]].append(a)

    used = np.zeros(net.E, bool)
    projects = []
    seeds = [x for pair in zip(rank_u, rank_s) for x in pair]
    kinds = ["utilitarian", "sufficientarian"] * len(rank_u)
    for seed, kind in zip(seeds, kinds):
        if len(projects) == n_projects:
            break
        if used[seed]:
            continue
        arcs, cost = [seed], tw.cost6[seed]
        used[seed] = True
        nodes = {net.u[seed], net.v[seed]}
        while cost < max_cost:
            front = {a for n in nodes for a in node_arcs[n] if not used[a] and cost + tw.cost6[a] <= max_cost}
            if not front:
                break
            a = max(front, key=lambda k: (score[k], -k))
            arcs.append(a)
            used[a] = True
            cost += tw.cost6[a]
            nodes |= {net.u[a], net.v[a]}
        arcs = np.array(sorted(arcs))
        zones = np.unique(net.zone[np.concatenate([net.u[arcs], net.v[arcs]])])
        xy = net.xy[np.concatenate([net.u[arcs], net.v[arcs]])].mean(0)
        projects.append(dict(id=len(projects), kind=kind, arcs=arcs.tolist(), cost=float(cost),
                             km=float(net.length[arcs].sum() / 1000), zones=zones.tolist(),
                             x=float(xy[0]), y=float(xy[1]),
                             util_score=float(pu[arcs].sum() * 1e6), suf_score=float(ps[arcs].sum() * 1e6),
                             nodes=sorted(int(n) for n in nodes)))
    return projects


def adjacency(projects):
    """Projects that share a node (a funded neighbour extends the same corridor)."""
    P = len(projects)
    sets = [set(p["nodes"]) for p in projects]
    A = np.zeros((P, P), bool)
    for i in range(P):
        for j in range(i + 1, P):
            if sets[i] & sets[j]:
                A[i, j] = A[j, i] = True
    return A


def design_dos(tw, projects, selected):
    """DoS per arc of a design (boolean / index list of funded projects)."""
    dos = tw.net.dos0.copy()
    sel = np.flatnonzero(selected) if np.asarray(selected).dtype == bool else np.asarray(selected, int)
    for j in sel:
        dos[projects[j]["arcs"]] = 6
    return dos
