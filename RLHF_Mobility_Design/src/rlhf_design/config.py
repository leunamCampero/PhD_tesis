"""All parameters of the project in one place."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CDC_SRC = ROOT.parent / "CDC_2025" / "src"          # the Grenoble model of the CDC 2025 paper
if str(CDC_SRC) not in sys.path:
    sys.path.insert(0, str(CDC_SRC))

SEED = 0

# ----------------------------------------------------------------------------------------
# Digital twin (CDC 2025 bi-level model of Grenoble)
# ----------------------------------------------------------------------------------------
NODES_PER_IRIS = 3          # trip ends per IRIS: 70 x 3 = 210 origins, 43k OD pairs
LAMBDA = 0.4                # sufficiency threshold s_thr = LAMBDA * s_G (CDC paper, Figs. 3-4)
WORST_REGIONS = 10          # equity indicator: mean insufficiency of the 10 worst IRIS

# ----------------------------------------------------------------------------------------
# Design space: corridor projects (groups of adjacent arcs upgraded to DoS 6)
# ----------------------------------------------------------------------------------------
N_PROJECTS = 60
PROJECT_MAX_COST = 400_000   # EUR: a project is grown until this cost
PROJECT_SEEDS_FROM = 400     # seeds are drawn from the 400 best arcs of the two CDC priorities
BUDGET_FRACTION = 0.03       # programme budget = 3 % of B_max (~3.8 M EUR)

# ----------------------------------------------------------------------------------------
# Simulated stakeholders (hidden utilities, Bradley-Terry answers)
# ----------------------------------------------------------------------------------------
RATIONALITY = 8.0            # beta of P(A > B) = sigmoid(beta * (U_A - U_B)) on normalised U
FLIP_PROB = 0.05             # extra share of answers flipped at random (inattentive answers)

# ----------------------------------------------------------------------------------------
# PPO
# ----------------------------------------------------------------------------------------
PPO = dict(iterations=60, episodes_per_iter=24, epochs=8, minibatch=128, lr=1e-3, clip=0.2,
           gamma=1.0, gae_lambda=0.95, entropy=0.003, value_coef=0.5, hidden=64)

# ----------------------------------------------------------------------------------------
# RLHF
# ----------------------------------------------------------------------------------------
ENSEMBLE = 5                 # reward models in the ensemble
QUERY_BUDGETS = (20, 60)
QUERY_STRATEGIES = ("random", "disagreement")
QUERY_ROUNDS = 6             # queries are asked in rounds during the first part of training
RLHF_SEEDS = (0, 1)
