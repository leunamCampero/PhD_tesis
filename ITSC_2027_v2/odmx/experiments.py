"""Experiment protocols.

* France leave-one-city-out (LOCO): train on 10 French areas, predict the 11th. Used for every
  design choice of the proposed model (Mexico is never used for tuning).
* France -> Mexico (zero-shot): train on the 11 French areas, predict the 5 Mexican metros
  (truth: Census 2020 municipal commuting; and EOD 2017 for the Valle de Mexico).
* France + Mexico leave-one-metro-out: as above but the other 4 Mexican metros are added to training.
"""
import time

import numpy as np
import pandas as pd

from . import config as C
from . import metrics
from .models import REGISTRY, Ensemble

PRED = C.RESULTS / "predictions"
PRED.mkdir(exist_ok=True, parents=True)


def run(train, tests, model_names=None, tag="", seeds=(0, 1, 2), save=True, factories=None):
    factories = factories or {k: REGISTRY[k] for k in (model_names or REGISTRY)}
    rows = []
    for name, fac in factories.items():
        t0 = time.time()
        deterministic = name in ("Gravity", "Radiation")
        m = (fac(0) if deterministic else Ensemble(fac, seeds)).fit(train)
        for c in tests:
            if hasattr(m, "predict_all"):
                allp = m.predict_all(c)
                P = allp.mean(0)
            else:
                P, allp = m.predict(c), None
            r = metrics.evaluate(c, P)
            r.update(model=name, city=c.name, country=c.country, tag=tag, n_zones=c.n,
                     seconds=time.time() - t0)
            if allp is not None:
                r["CPC_seed_sd"] = float(np.std([metrics.cpc(c.T, p) for p in allp]))
            rows.append(r)
            if save:
                key = f"{tag}__{c.name}__{name}".replace(" ", "_").replace("(", "").replace(")", "")
                np.savez_compressed(PRED / f"{key}.npz", P=P.astype(np.float32),
                                    band=(allp.std(0).astype(np.float32) if allp is not None else np.zeros(1)))
        print(f"{tag:12s} {name:22s} {time.time() - t0:6.0f}s  "
              + " ".join(f"{c.name}:{r_['CPC']:.3f}" for c, r_ in zip(tests, rows[-len(tests):])), flush=True)
    return pd.DataFrame(rows)


def loco(cities, model_names=None, tag="FR_LOCO", **kw):
    out = []
    for k, test in enumerate(cities):
        train = [c for j, c in enumerate(cities) if j != k]
        out.append(run(train, [test], model_names, tag=tag, **kw))
    return pd.concat(out, ignore_index=True)


def save_truth(cities, tag):
    for c in cities:
        np.savez_compressed(PRED / f"{tag}__{c.name.replace(' ', '_')}__truth.npz", T=c.T.astype(np.float32),
                            D=c.D.astype(np.float32), xy=c.xy, codes=c.codes.astype(str),
                            names=np.array([str(x) for x in c.names]), O=c.O)
