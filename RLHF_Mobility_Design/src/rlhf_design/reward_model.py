"""Reward model learned from pairwise preferences (Bradley-Terry), as an ensemble.

    r_theta(design) = MLP(standardised outcome features)
    P(A > B)        = sigmoid(r_theta(A) - r_theta(B))
    loss            = binary cross-entropy on the stakeholder's answers

Every member is trained on a bootstrap resample of the answers. The ensemble mean is the
reward given to PPO; the spread between members measures the uncertainty, used to choose the
most informative next query (active learning) and reported with the recommendation.
"""
import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .twin import FEATURES


class _MLP(nn.Module):
    def __init__(self, n, hidden=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                               nn.Linear(hidden, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


class RewardEnsemble:
    def __init__(self, scales, n_members=C.ENSEMBLE, seed=0):
        self.scales = scales
        self.n = n_members
        self.seed = seed
        self.members = None
        self.A, self.B, self.y = [], [], []

    def x(self, outcomes):
        return np.array([[(o["features"][k] - self.scales[k][0]) / self.scales[k][1] for k in FEATURES]
                         for o in outcomes], dtype=np.float32)

    def add(self, out_a, out_b, answers):
        self.A.append(self.x(out_a))
        self.B.append(self.x(out_b))
        self.y.append(np.asarray(answers, np.float32))

    @property
    def n_answers(self):
        return int(sum(len(y) for y in self.y))

    def fit(self, epochs=300, lr=1e-2, weight_decay=1e-3):
        XA, XB, Y = (torch.from_numpy(np.concatenate(v)) for v in (self.A, self.B, self.y))
        rng = np.random.default_rng(self.seed + self.n_answers)
        self.members = []
        for m in range(self.n):
            torch.manual_seed(self.seed * 100 + m)
            net = _MLP(XA.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
            idx = torch.from_numpy(rng.integers(0, len(Y), len(Y))) if self.n > 1 else torch.arange(len(Y))
            for _ in range(epochs):
                logit = net(XA[idx]) - net(XB[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(logit, Y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.members.append(net)
        return self

    @torch.no_grad()
    def predict_all(self, outcomes):
        """(members x designs) rewards."""
        X = torch.from_numpy(self.x(outcomes))
        return np.stack([m(X).numpy() for m in self.members])

    def __call__(self, outcomes):
        return self.predict_all(outcomes).mean(0)

    def preference_prob(self, out_a, out_b):
        """(members x pairs) P(A > B)."""
        d = self.predict_all(out_a) - self.predict_all(out_b)
        return 1 / (1 + np.exp(-d))

    def gradient(self, outcome):
        """d reward / d standardised feature at one design (mean over members), for explanations."""
        x = torch.from_numpy(self.x([outcome])).requires_grad_(True)
        torch.stack([m(x) for m in self.members]).mean().backward()
        return x.grad.numpy()[0]


def load_reward_model(short, scales):
    """Reward-model ensemble saved by step 3 (``results/03_reward_models/<short>.pt``)."""
    d = torch.load(C.RESULTS / "03_reward_models" / f"{short}.pt", weights_only=False)
    m = RewardEnsemble(scales)
    m.A, m.B, m.y = d["A"], d["B"], d["y"]
    m.members = []
    for st in d["states"]:
        net = _MLP(len(FEATURES))
        net.load_state_dict(st)
        m.members.append(net)
    return m
