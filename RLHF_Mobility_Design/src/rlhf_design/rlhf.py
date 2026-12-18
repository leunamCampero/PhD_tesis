"""RLHF loop: PPO on a reward model learned from a stakeholder's pairwise preferences.

    for every PPO iteration:
        roll out a batch of designs (the policy's current proposals)
        if it is a query round:
            build candidate pairs from the recent proposals
            choose the queries  (random | ensemble disagreement = active learning)
            ask the stakeholder "which of these two designs do you prefer?"
            refit the reward-model ensemble on all answers
        reward of each design = ensemble mean  (the stakeholder's utility is never used)

Queries are spread over the first part of the training (``QUERY_ROUNDS`` rounds), as in
Christiano et al. (2017): early queries shape the reward, later ones refine it around what
the policy proposes.
"""
import numpy as np

from . import config as C
from .reward_model import RewardEnsemble
from .rl import train


def query_rounds(iterations, n_rounds=C.QUERY_ROUNDS):
    """Iterations at which queries are asked: ``n_rounds`` rounds spread over the first 40 % of training."""
    step = max(1, int(round(iterations * 0.4 / n_rounds)))
    return [k * step for k in range(n_rounds)]


def choose_pairs(pool, model, n, strategy, rng, n_candidates=400):
    """Indices (i, j) of the ``n`` pairs to ask, among random candidate pairs of ``pool``."""
    m = len(pool)
    cand = rng.integers(0, m, size=(n_candidates, 2))
    cand = cand[cand[:, 0] != cand[:, 1]]
    if strategy == "random" or model is None or model.members is None:
        return cand[:n]
    p = model.preference_prob([pool[i] for i in cand[:, 0]], [pool[j] for j in cand[:, 1]])
    score = p.std(0)                                          # disagreement between members
    return cand[np.argsort(-score)[:n]]


class RLHFRun:
    def __init__(self, stakeholder, scales, query_budget, strategy, seed=0, test_pairs=None):
        self.sh = stakeholder
        self.model = RewardEnsemble(scales, seed=seed)
        self.budget, self.strategy = query_budget, strategy
        self.rng = np.random.default_rng(1000 + seed)
        self.pool_designs, self.pool_out, self.seen = [], [], set()
        self.rounds = None
        self.per_round = None
        self.test = test_pairs                                # (outcomes A, outcomes B, true label)
        self.history = []

    def _accuracy(self):
        if self.test is None or self.model.members is None:
            return None
        a, b, y = self.test
        p = self.model.preference_prob(a, b).mean(0)
        return float(np.mean((p > 0.5) == y))

    def callback(self, it, agent, designs, outcomes):
        if self.rounds is None:
            self.rounds = query_rounds(self.iterations)
            # 40 % of the answers in the first round (a usable reward from the start), the rest
            # spread evenly over the later rounds
            first = int(round(0.4 * self.budget))
            rest = np.diff(np.linspace(0, self.budget - first, len(self.rounds)).round().astype(int))
            sizes = [first, *rest]
            self.per_round = dict(zip(self.rounds, sizes))
        for d, o in zip(designs, outcomes):                  # pool of the proposals seen so far
            k = d.tobytes()
            if k not in self.seen:
                self.seen.add(k)
                self.pool_designs.append(d)
                self.pool_out.append(o)
        if it in self.per_round and self.per_round[it] > 0:
            recent = max(0, len(self.pool_out) - 6 * len(designs))   # focus on the recent proposals
            pool = self.pool_out[recent:]
            pairs = choose_pairs(pool, self.model, self.per_round[it], self.strategy, self.rng)
            a = [pool[i] for i in pairs[:, 0]]
            b = [pool[j] for j in pairs[:, 1]]
            self.model.add(a, b, self.sh.prefers(a, b))
            self.model.fit()
            agent.norm.reset()                                # the reward scale changed
            self.history.append(dict(it=it, answers=self.model.n_answers, accuracy=self._accuracy()))
        return dict(true_utility=float(self.sh.utility(outcomes).mean()), answers=self.model.n_answers)

    def reward(self, outcomes, designs):
        if self.model.members is None:
            return np.zeros(len(outcomes))
        return self.model(outcomes)

    def run(self, env, evaluator, iterations=None, seed=0, verbose=False):
        self.iterations = iterations or C.PPO["iterations"]
        agent, log = train(env, evaluator, self.reward, iterations=self.iterations, seed=seed,
                           callback=self.callback, verbose=verbose)
        return agent, log


def test_pairs(stakeholder, outcomes, n=500, seed=123):
    """Held-out pairs of designs labelled with the stakeholder's TRUE preference (noise-free)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(outcomes), size=(n, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    a = [outcomes[i] for i in idx[:, 0]]
    b = [outcomes[j] for j in idx[:, 1]]
    y = stakeholder.utility(a) > stakeholder.utility(b)
    return a, b, y
