"""Sensitivity (one parameter at a time) and Monte Carlo over the parameters of ``config.RANGES``."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .model import WelfareModel


def tornado(spend, model=C.BASE_MODEL, base=C.BASE, ranges=C.RANGES):
    """NPV of the plan ``spend`` with each parameter at its low and high value (others at base)."""
    ref = WelfareModel(model, base).evaluate(spend[None, :])
    rows = []
    for k, (lo, hi) in ranges.items():
        r = {}
        for tag, v in [("low", lo), ("high", hi)]:
            res = WelfareModel(model, base.with_(**{k: v})).evaluate(spend[None, :])
            r[tag] = float(res.npv[0])
            r[tag + "_bcr"] = float(res.bcr[0])
        rows.append(dict(param=k, label=C.LABELS[k], low_value=lo, high_value=hi, **r))
    df = pd.DataFrame(rows)
    df["swing"] = (df["high"] - df["low"]).abs()
    return df.sort_values("swing", ascending=False).reset_index(drop=True), float(ref.npv[0]), float(ref.bcr[0])


def monte_carlo(spend, model=C.BASE_MODEL, n=1000, seed=0, base=C.BASE, ranges=C.RANGES):
    """Independent uniform draws of every parameter in ``ranges``; NPV and BCR of the plan ``spend``."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        draw = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in ranges.items()}
        res = WelfareModel(model, base.with_(**draw)).evaluate(spend[None, :])
        rows.append(draw | dict(npv=float(res.npv[0]), bcr=float(res.bcr[0]),
                                **{f"pv_{c}": float(v[0]) for c, v in res.pv.items()}))
    return pd.DataFrame(rows)
