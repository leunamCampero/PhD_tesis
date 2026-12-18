"""Unit tests:  python tests/run_tests.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rlhf_design  # noqa: F401  (OpenMP / torch options)
import numpy as np
from rlhf_design.twin import Twin
from cdc_cycling import ga

def test_fast_assignment_equals_cdc(tw):
    rng = np.random.default_rng(0)
    for trial in range(3):
        dos = tw.net.dos0.copy()
        if trial:
            idx = rng.choice(tw.net.E, 300, replace=False); dos[idx] = 6
        t = time.time(); x1, E1 = tw.assign(dos); t1 = time.time() - t
        t = time.time(); x2, E2 = tw.net.assign(dos); t2 = time.time() - t
        assert np.allclose(x1, x2, rtol=1e-9, atol=1e-7), np.abs(x1 - x2).max()
        assert np.allclose(E1, E2, rtol=1e-9, atol=1e-9), np.abs(E1 - E2).max()
    print(f"  fast assignment {t1*1000:.0f} ms vs CDC {t2*1000:.0f} ms")

def test_outcome_today_is_zero(tw):
    f = tw.outcome(tw.net.dos0)["features"]
    for k in ("exposure_reduction", "insufficiency_reduction", "worst_regions_reduction", "budget_used"):
        assert abs(f[k]) < 1e-12, (k, f[k])

def test_env_respects_budget(tw):
    from rlhf_design.evaluator import load_projects
    from rlhf_design.rl import DesignEnv, PPO
    projects = load_projects()
    env = DesignEnv(3e6, projects)
    agent = PPO(env, seed=0)
    T, designs = agent.rollout(16)
    cost = np.array([p["cost"] for p in projects])
    spent = designs @ cost
    assert (spent <= 3e6 + 1e-6).all(), spent.max()
    # finished episodes cannot afford any remaining project
    left = 3e6 - spent
    assert all((cost[~d] > l).all() for d, l in zip(designs, left))
    # one PPO update runs and returns finite statistics
    stats = agent.update(T, np.random.default_rng(0).normal(size=16))
    assert np.all(np.isfinite(stats))


def test_projects_are_disjoint(tw):
    from rlhf_design.evaluator import load_projects
    arcs = np.concatenate([p["arcs"] for p in load_projects()])
    assert len(arcs) == len(np.unique(arcs))
    assert (tw.cost6[arcs] > 0).all()


def test_reward_model_recovers_linear_preference(tw):
    from rlhf_design.reward_model import RewardEnsemble
    from rlhf_design.twin import FEATURES
    rng = np.random.default_rng(0)
    scales = {k: (0.0, 1.0) for k in FEATURES}
    w = rng.normal(size=len(FEATURES))
    def outs(X):
        return [dict(features=dict(zip(FEATURES, x))) for x in X]
    XA, XB = rng.normal(size=(300, len(FEATURES))), rng.normal(size=(300, len(FEATURES)))
    m = RewardEnsemble(scales, n_members=3)
    m.add(outs(XA), outs(XB), (XA @ w > XB @ w).astype(float))
    m.fit(epochs=200)
    XT = rng.normal(size=(500, len(FEATURES)))
    r = m(outs(XT))
    assert np.corrcoef(r, XT @ w)[0, 1] > 0.9


def test_stakeholder_answers_follow_utility(tw):
    from rlhf_design.stakeholders import PERSONAS, Stakeholder
    from rlhf_design.twin import FEATURES
    rng = np.random.default_rng(1)
    scales = {k: (0.0, 1.0) for k in FEATURES}
    A = [dict(features=dict(zip(FEATURES, x))) for x in rng.normal(size=(2000, len(FEATURES)))]
    B = [dict(features=dict(zip(FEATURES, x))) for x in rng.normal(size=(2000, len(FEATURES)))]
    for n in PERSONAS:
        sh = Stakeholder(n, scales, flip=0.0, beta=50.0)
        agree = np.mean(sh.prefers(A, B) == (sh.utility(A) > sh.utility(B)))
        assert agree > 0.95, (n, agree)


if __name__ == "__main__":
    tw = Twin()
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    if len(sys.argv) > 1:
        tests = [t for t in tests if any(a in t.__name__ for a in sys.argv[1:])]
    for t in tests:
        t(tw); print("ok", t.__name__)
