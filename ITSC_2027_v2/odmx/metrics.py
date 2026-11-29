"""Evaluation of a predicted OD matrix against the observed one."""
import numpy as np


def cpc(T, P):
    """Common part of commuters (Lenormand et al. 2012): 1 = perfect, 0 = no overlap."""
    return 2 * np.minimum(T, P).sum() / (T.sum() + P.sum())


def evaluate(c, P):
    T = c.T
    off = ~np.eye(c.n, dtype=bool)
    To, Po = np.where(off, T, 0), np.where(off, P, 0)
    lt, lp = np.log1p(T[off]), np.log1p(P[off])
    mean_d = lambda M: (M * c.D * off).sum() / max((M * off).sum(), 1e-9)
    return {
        "CPC": cpc(T, P),
        "CPC_off": cpc(To, Po),                       # flows between different zones only
        "corr_log": float(np.corrcoef(lt, lp)[0, 1]),
        "NRMSE": float(np.sqrt(((T - P) ** 2).mean()) / T.mean()),
        "dist_err": float(mean_d(P) / mean_d(T) - 1),  # relative error of the mean commuting distance
        "self_err": float(np.trace(P) / P.sum() - np.trace(T) / T.sum()),
        "dest_cpc": cpc(T.sum(0), P.sum(0)),          # how well the job locations are recovered
    }
