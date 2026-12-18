"""Parallel, cached evaluation of designs on the digital twin.

A design is a boolean vector over the projects. Each evaluation re-routes all cyclists
(~0.5-0.8 s), so evaluations run in worker processes (each holds its own Twin) and every
outcome is cached (``results/outcome_cache.pkl``): the same design is never simulated twice,
across all experiments.
"""
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as C

_W = {}


def _init(twin_kwargs):
    from .projects import design_dos
    from .twin import Twin
    _W["tw"] = Twin(**twin_kwargs)
    _W["projects"] = load_projects()
    _W["design_dos"] = design_dos


def _evaluate(key):
    sel = np.frombuffer(key, dtype=bool)
    tw = _W["tw"]
    out = tw.outcome(_W["design_dos"](tw, _W["projects"], sel))
    out["I_r"] = out["I_r"].astype(np.float32)
    out.pop("flows")
    return key, out


def load_projects():
    return json.loads((C.RESULTS / "01_projects.json").read_text())


def key_of(mask):
    return np.asarray(mask, dtype=bool).tobytes()


class Evaluator:
    def __init__(self, workers=None, cache_name="outcome_cache.pkl", **twin_kwargs):
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.twin_kwargs = twin_kwargs
        self.cache_path = C.RESULTS / cache_name
        self.cache = pickle.loads(self.cache_path.read_bytes()) if self.cache_path.exists() else {}
        self.pool = None
        self.n_simulated = 0

    def _ensure_pool(self):
        if self.pool is None:
            self.pool = ProcessPoolExecutor(self.workers, initializer=_init, initargs=(self.twin_kwargs,))

    def __call__(self, masks):
        """Outcomes of a list of designs (boolean masks), in the same order."""
        keys = [key_of(m) for m in masks]
        todo = list({k for k in keys if k not in self.cache})
        if todo:
            self._ensure_pool()
            for k, out in self.pool.map(_evaluate, todo, chunksize=max(1, len(todo) // (4 * self.workers))):
                self.cache[k] = out
            self.n_simulated += len(todo)
        return [self.cache[k] for k in keys]

    def save(self):
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.cache))
        tmp.replace(self.cache_path)

    def close(self):
        self.save()
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def feature_matrix(outcomes, names=None):
    from .twin import FEATURES
    names = names or FEATURES
    return np.array([[o["features"][n] for n in names] for o in outcomes], dtype=float)
