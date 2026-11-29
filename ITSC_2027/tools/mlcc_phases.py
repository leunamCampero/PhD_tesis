"""Re-run the Backup MLCC plan on Grenoble's 2026 network and record WHEN each street is upgraded.

For the map of the welfare-optimal plan (notebook 04): the cumulative budget at which every edge is
upgraded to LTS 1, with the edge geometry. Needs the Backup repository next to PhD_tesis
(../../Backup) and its simplified 2026 network. About 5-10 minutes.

    python tools/mlcc_phases.py            -> results/04_mlcc_phases.csv.gz, results/04_network_2026.csv.gz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from welfare import config as C  # noqa: E402

sys.path.insert(0, str(C.BACKUP_REPO))
from cyclelts.config import grenoble_graph  # noqa: E402
from cyclelts.metrics import edge_level, edge_length_m  # noqa: E402
from cyclelts.mode_share import GRENOBLE_MODEL  # noqa: E402
from cyclelts.optimization import COSTS_LOOKUP, UpgradeProblem  # noqa: E402

STEP_MEUR = 0.5   # record the network every 0.5 MEUR of cumulative budget


def wkt(G, u, v, d):
    g = d.get("geometry")
    if g is not None:
        return g.wkt
    return f"LINESTRING ({G.nodes[u]['x']} {G.nodes[u]['y']}, {G.nodes[v]['x']} {G.nodes[v]['y']})"


def main():
    G = grenoble_graph(2026)
    problem = UpgradeProblem(G, COSTS_LOOKUP, GRENOBLE_MODEL)
    full = problem.full_cost_eligible / 1e6
    print(f"{G.number_of_edges()} edges; full upgrade of eligible edges {full:.1f} MEUR", flush=True)
    net = pd.DataFrame([dict(u=u, v=v, lts=int(edge_level(d)), length_m=edge_length_m(d), wkt=wkt(G, u, v, d))
                        for u, v, d in G.edges(data=True)])
    net.to_csv(C.RESULTS / "04_network_2026.csv.gz", index=False)
    H, spent, seen, rows = G.copy(), 0.0, set(), []
    for b in np.arange(STEP_MEUR, full + STEP_MEUR, STEP_MEUR):
        _, H, state = problem.run_mlcc(H, max(0.0, b * 1e6 - spent))
        spent += float(state["spent_budget"])
        for e in problem.upgraded_edge_set(H):
            key = frozenset(e)
            if key not in seen:
                seen.add(key)
                u, v = tuple(e)
                rows.append(dict(u=u, v=v, budget_meur=round(float(b), 3), lts_before=int(edge_level(G[u][v])),
                                 length_m=edge_length_m(G[u][v])))
        print(f"  {b:6.1f} MEUR: {len(seen)} edges upgraded, spent {spent/1e6:.2f}", flush=True)
        if state.get("stop_reason") == "completed" or len(seen) >= len(problem.gene_edges):
            break
    pd.DataFrame(rows).to_csv(C.RESULTS / "04_mlcc_phases.csv.gz", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    C.RESULTS.mkdir(exist_ok=True)
    main()
