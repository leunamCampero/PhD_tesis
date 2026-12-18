"""The design MDP and a PPO agent.

MDP (one episode = one investment programme):
    state   funded projects so far, remaining budget
    action  fund one more affordable project (masked categorical over the P projects)
    end     when no remaining project is affordable
    reward  terminal: R(design) from the digital twin - the true objective of a stakeholder,
            or a reward model learned from the stakeholder's preferences (RLHF)

Policy: the same small network scores every project from its own features + the global state
(permutation-equivariant, so it does not depend on the order of the projects); the value
function pools the project embeddings. Trained with PPO (clipped objective, GAE).
"""
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .evaluator import load_projects
from .projects import adjacency


# ========================================================================================
# Environment (B episodes in parallel; the reward is computed outside, at the end)
# ========================================================================================
class DesignEnv:
    def __init__(self, budget_eur, projects=None):
        self.projects = projects or load_projects()
        P = self.P = len(self.projects)
        self.cost = np.array([p["cost"] for p in self.projects])
        self.budget = float(budget_eur)
        self.adj = adjacency(self.projects).astype(float)
        zones = sorted({z for p in self.projects for z in p["zones"]})
        self.zone_mat = np.zeros((P, len(zones)))
        for i, p in enumerate(self.projects):
            self.zone_mat[i, [zones.index(z) for z in p["zones"]]] = 1
        same_zone = (self.zone_mat @ self.zone_mat.T > 0).astype(float)
        np.fill_diagonal(same_zone, 0)
        self.same_zone = same_zone

        def z(x):
            x = np.asarray(x, float)
            return (x - x.mean()) / (x.std() + 1e-9)

        def rank(x):
            return np.argsort(np.argsort(x)) / (len(x) - 1)

        self.static = np.column_stack([
            z(np.log(self.cost)), z([p["km"] for p in self.projects]),
            rank([p["util_score"] for p in self.projects]), rank([p["suf_score"] for p in self.projects]),
            z([p.get("base_insufficiency", 0.0) for p in self.projects]),
            z([p["x"] for p in self.projects]), z([p["y"] for p in self.projects]),
            [p["kind"] == "sufficientarian" for p in self.projects], z(self.adj.sum(1)),
        ]).astype(np.float32)
        self.n_proj_feat = self.static.shape[1] + 5
        self.n_glob = 3
        self.typical_len = self.budget / self.cost.mean()

    def reset(self, B):
        self.sel = np.zeros((B, self.P), bool)
        self.left = np.full(B, self.budget)
        self.done = np.zeros(B, bool)
        self.t = 0
        self._update_done()
        return self.obs()

    def mask(self):
        return (~self.sel) & (self.cost[None, :] <= self.left[:, None])

    def _update_done(self):
        self.done |= ~self.mask().any(1)

    def obs(self):
        B = self.sel.shape[0]
        s = self.sel.astype(float)
        dyn = np.stack([s, self.mask().astype(float), s @ self.adj, s @ self.same_zone,
                        self.cost[None, :] / np.maximum(self.left[:, None], 1.0)], axis=2)
        dyn[..., 4] = np.minimum(dyn[..., 4], 5.0)
        proj = np.concatenate([np.broadcast_to(self.static, (B,) + self.static.shape), dyn], axis=2)
        glob = np.column_stack([self.left / self.budget, s.sum(1) / self.typical_len,
                                np.full(B, self.t / self.typical_len)])
        return proj.astype(np.float32), glob.astype(np.float32)

    def step(self, actions):
        """Fund ``actions[b]`` for every running episode b (ignored for finished ones)."""
        run = ~self.done
        b = np.flatnonzero(run)
        self.sel[b, actions[b]] = True
        self.left[b] -= self.cost[actions[b]]
        self.t += 1
        self._update_done()
        return self.obs()


# ========================================================================================
# Policy / value network
# ========================================================================================
class PolicyValue(nn.Module):
    def __init__(self, n_proj_feat, n_glob, hidden=C.PPO["hidden"]):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_proj_feat + n_glob, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.logit = nn.Linear(hidden, 1)
        self.value = nn.Sequential(nn.Linear(2 * hidden + n_glob, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, proj, glob, mask):
        g = glob[:, None, :].expand(-1, proj.shape[1], -1)
        h = self.enc(torch.cat([proj, g], -1))
        logits = self.logit(h).squeeze(-1).masked_fill(~mask, -1e9)
        m = mask[..., None].float()
        pooled = torch.cat([(h * m).sum(1) / m.sum(1).clamp(min=1), h.max(1).values, glob], -1)
        return logits, self.value(pooled).squeeze(-1)


class RunningNorm:
    """Running mean / std of the terminal rewards (reset when the reward model changes)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def update(self, x):
        for v in np.asarray(x, float):
            self.n += 1
            d = v - self.mean
            self.mean += d / self.n
            self.m2 += d * (v - self.mean)

    def __call__(self, x):
        std = np.sqrt(self.m2 / max(self.n - 1, 1)) if self.n > 1 else 1.0
        return (np.asarray(x) - self.mean) / (std + 1e-8)


# ========================================================================================
# PPO
# ========================================================================================
class PPO:
    def __init__(self, env, seed=0, **kw):
        self.cfg = {**C.PPO, **kw}
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env = env
        self.net = PolicyValue(env.n_proj_feat, env.n_glob, self.cfg["hidden"])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg["lr"])
        self.norm = RunningNorm()

    # ------------------------------------------------------------------------------------
    @torch.no_grad()
    def rollout(self, B, greedy=False):
        """B episodes. Returns the transitions and the final designs (B x P bool)."""
        env = self.env
        proj, glob = env.reset(B)
        T = []
        while not env.done.all():
            mask = env.mask()
            logits, v = self.net(torch.from_numpy(proj), torch.from_numpy(glob), torch.from_numpy(mask))
            dist = torch.distributions.Categorical(logits=logits)
            a = logits.argmax(-1) if greedy else dist.sample()
            alive = ~env.done.copy()
            T.append(dict(proj=proj, glob=glob, mask=mask, a=a.numpy(), logp=dist.log_prob(a).numpy(),
                          v=v.numpy(), alive=alive))
            proj, glob = env.step(a.numpy())
        return T, env.sel.copy()

    def update(self, T, terminal_reward):
        """PPO update from one batch. ``terminal_reward``: (B,) reward of each final design."""
        cfg = self.cfg
        self.norm.update(terminal_reward)
        R = self.norm(terminal_reward)
        n = len(T)
        B = len(R)
        alive = np.stack([t["alive"] for t in T])                      # n x B
        V = np.stack([t["v"] for t in T]) * alive
        last = alive.sum(0) - 1                                        # index of each episode's last step
        rew = np.zeros((n, B))
        rew[last, np.arange(B)] = R
        adv = np.zeros((n, B))
        gae = np.zeros(B)
        for k in range(n - 1, -1, -1):
            v_next = V[k + 1] if k + 1 < n else np.zeros(B)
            delta = rew[k] + cfg["gamma"] * v_next - V[k]
            gae = delta + cfg["gamma"] * cfg["gae_lambda"] * gae * (alive[k + 1] if k + 1 < n else 0)
            adv[k] = gae * alive[k]
        ret = adv + V
        idx = np.argwhere(alive)                                       # (step, episode) pairs
        proj = np.stack([T[k]["proj"][b] for k, b in idx])
        glob = np.stack([T[k]["glob"][b] for k, b in idx])
        mask = np.stack([T[k]["mask"][b] for k, b in idx])
        act = np.array([T[k]["a"][b] for k, b in idx])
        logp0 = np.array([T[k]["logp"][b] for k, b in idx])
        A = adv[idx[:, 0], idx[:, 1]]
        A = (A - A.mean()) / (A.std() + 1e-8)
        G = ret[idx[:, 0], idx[:, 1]]
        tens = [torch.from_numpy(x) for x in (proj, glob, mask)]
        act, logp0, A, G = (torch.as_tensor(x, dtype=torch.float32 if x.dtype.kind == "f" else torch.int64)
                            for x in (act, logp0, A, G))
        N = len(act)
        stats = []
        for _ in range(cfg["epochs"]):
            perm = self.rng.permutation(N)
            for s in range(0, N, cfg["minibatch"]):
                mb = perm[s:s + cfg["minibatch"]]
                logits, v = self.net(tens[0][mb], tens[1][mb], tens[2][mb])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(act[mb]) - logp0[mb])
                pg = -torch.min(ratio * A[mb], ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A[mb]).mean()
                vl = ((v - G[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + cfg["value_coef"] * vl - cfg["entropy"] * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats.append((pg.item(), vl.item(), ent.item()))
        return np.mean(stats, axis=0)


def train(env, evaluator, reward_fn, iterations=None, episodes=None, seed=0, callback=None, verbose=True):
    """Generic PPO loop.  ``reward_fn(outcomes, designs) -> (B,)``.

    ``callback(it, agent, designs, outcomes)`` runs before each update (RLHF uses it to ask
    queries and refit the reward model) and may return a dict that is stored in the log.
    """
    iterations = iterations or C.PPO["iterations"]
    episodes = episodes or C.PPO["episodes_per_iter"]
    agent = PPO(env, seed=seed)
    log = []
    t0 = time.time()
    for it in range(iterations):
        T, designs = agent.rollout(episodes)
        outcomes = evaluator(list(designs))
        extra = callback(it, agent, designs, outcomes) if callback else {}
        r = np.asarray(reward_fn(outcomes, designs), float)
        pg, vl, ent = agent.update(T, r)
        log.append(dict(it=it, reward=float(r.mean()), reward_max=float(r.max()), entropy=float(ent),
                        unique=len({d.tobytes() for d in designs}), time_s=time.time() - t0, **(extra or {})))
        if verbose and (it % 10 == 0 or it == iterations - 1):
            print(f"  it {it:3d}  reward {r.mean():+.3f} (max {r.max():+.3f})  entropy {ent:.2f}  "
                  f"unique {log[-1]['unique']}/{episodes}  {time.time() - t0:.0f} s", flush=True)
    return agent, log


def recommend(agent, evaluator, samples=64):
    """The agent's recommendation: its greedy design, plus the best of ``samples`` sampled ones
    under the agent's own reward is chosen by the caller."""
    _, greedy = agent.rollout(1, greedy=True)
    _, sampled = agent.rollout(samples)
    return greedy[0], sampled
