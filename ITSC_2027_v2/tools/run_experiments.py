"""All experiments.  Usage:  python tools/run_experiments.py [stage ...]

options: --models=Name1,Name2   only these models (one result file per model group: <stage>__<tag>.csv)
         --tag=xyz                suffix of the result files (default: all)
stages:  fr_loco      France leave-one-city-out, 6 models                -> results/fr_loco.csv
         fr_ablation  ablations of the proposed model, France LOCO        -> results/fr_ablation.csv
         mx_zero      train on France (11 areas), predict 5 Mexican metros -> results/mx_zero_shot.csv
         mx_eod       same models, Valle de Mexico against EOD 2017       -> results/mx_eod.csv
         mx_lomo      France + 4 Mexican metros, predict the 5th          -> results/mx_lomo.csv
"""
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one thread per process; run processes in parallel
sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import pandas as pd
import torch

torch.set_num_threads(1)

from odmx import config as C, dataset, experiments as E, models as M

opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
stages = [a for a in sys.argv[1:] if not a.startswith("--")] or ["fr_loco", "fr_ablation", "mx_zero", "mx_eod",
                                                                  "mx_lomo"]
ALIAS = {"gravity": "Gravity", "radiation": "Radiation", "dg": "Deep Gravity", "gbm": "GBM", "gat": "GAT",
         "ours": "ScaleFree-DC (ours)", "ours_all": "ours, all OSM groups", "gbm_ms": "GBM + multi-scale",
         "dg_ms": "Deep Gravity + multi-scale"}
OURS = "ScaleFree-DC (ours)"
# models trained on the French areas at two zonings (communes + Mexico-like coarse zones): the final
# proposed model (selected by the fr_scale stage) and, for fairness, the two best baselines
MULTI = {OURS, "ours, all OSM groups", "GBM + multi-scale", "Deep Gravity + multi-scale"}
ONLY = [ALIAS.get(m, m) for m in opts["models"].split(",")] if "models" in opts else None
SUF = "__" + opts.get("tag", "all")


def out(stage):
    return C.RESULTS / f"{stage}{SUF}.csv"


def pick(factories):
    return {k: v for k, v in factories.items() if ONLY is None or k in ONLY}


def run_split(train, train_coarse, tests, tag, factories, **kw):
    """Run the single-scale models on `train` and the multi-scale ones on `train + train_coarse`."""
    single = {k: v for k, v in factories.items() if k not in MULTI}
    multi = {k: v for k, v in factories.items() if k in MULTI}
    r = []
    if single:
        r.append(E.run(train, tests, tag=tag, factories=single, **kw))
    if multi:
        r.append(E.run(train + train_coarse, tests, tag=tag, factories=multi, **kw))
    return pd.concat(r, ignore_index=True)

t0 = time.time()
fr = dataset.load_france()
E.save_truth(fr, "FR")
print("France:", {c.name: c.n for c in fr})
fr_coarse = [dataset.coarsen(c) for c in fr]
FRF = dict(M.REGISTRY)
FRF["GBM + multi-scale"] = lambda s=0: M.GBM(seed=s)
FRF["Deep Gravity + multi-scale"] = lambda s=0: M.DeepGravity(seed=s)

if "fr_loco" in stages:
    res = []
    for k, test in enumerate(fr):
        tr = [c for j, c in enumerate(fr) if j != k]
        trc = [c for j, c in enumerate(fr_coarse) if j != k]
        res.append(run_split(tr, trc, [test], "FR_LOCO", pick(FRF), seeds=(0,)))
    pd.concat(res).to_csv(out("fr_loco"), index=False)

if "fr_ablation" in stages:
    V = {
        "ours (full)": dict(),
        "raw zone features": dict(zone="raw"),
        "absolute distance": dict(relative=False),
        "no intervening opp.": dict(io=False),
        "no own-zone utility": dict(self_term=False),
        "+ Furness balance": dict(balance=True),
    }
    rows = []
    for label, kw in V.items():
        fac = {label: (lambda s=0, kw=kw: M.ScaleFreeDC(seed=s, **kw))}
        r = E.loco(fr, tag="FR_ABL", factories=fac, save=False, seeds=(0,))
        rows.append(r)
    pd.concat(rows).to_csv(out("fr_ablation"), index=False)

if "fr_scale" in stages:
    # Design selection for the Mexican setting, with French data only: test on a coarse (Mexico-like)
    # zoning of the held-out French area. Rule fixed in advance: pick the variant with the best mean
    # coarse CPC whose mean fine CPC is within 0.01 of v1.
    coarse = [dataset.coarsen(c) for c in fr]
    E.save_truth([c for c in coarse], "FRC")
    variants = {
        "v1": (dict(), False),
        "v1 + multi-scale training": (dict(), True),
        "v1 + absolute size": (dict(abs_size=True), False),
        "v1 + both": (dict(abs_size=True), True),
        "GBM": (None, False), "GBM + multi-scale training": (None, True),
        "Deep Gravity": ("dg", False),
    }
    want = [int(v) for v in opts["variants"].split("_")] if "variants" in opts else None   # indices
    rows = []
    for vi, (label, (kw, multi)) in enumerate(variants.items()):
        if want and vi not in want:
            continue
        if kw is None:
            fac = lambda s=0: M.GBM(seed=s)
        elif kw == "dg":
            fac = lambda s=0: M.DeepGravity(seed=s)
        else:
            fac = lambda s=0, kw=kw: M.ScaleFreeDC(seed=s, **kw)
        for k in range(len(fr)):
            train = [c for j, c in enumerate(fr) if j != k]
            if multi:
                train = train + [c for j, c in enumerate(coarse) if j != k]
            r = E.run(train, [fr[k], coarse[k]], tag="FR_SCALE", factories={label: fac}, seeds=(0,), save=False)
            rows.append(r)
    pd.concat(rows).to_csv(out("fr_scale"), index=False)

if any(s.startswith("mx") for s in stages):
    import json
    mx = dataset.load_mexico()
    E.save_truth(mx, "MX")
    print("Mexico:", {c.name: c.n for c in mx})
    # label-free OSM completeness check: keep feature groups with similar per-capita coverage
    ratio = M.coverage_ratio(fr, mx)
    groups = M.select_groups(fr, mx)
    json.dump({"ratio": ratio, "kept": groups}, open(C.RESULTS / "mx_coverage.json", "w"), indent=1)
    print("coverage Mexico/France:", {k: round(v, 2) for k, v in ratio.items()}, "kept:", groups)
    MXF = {k: v for k, v in FRF.items() if k != OURS}
    MXF[OURS] = lambda s=0: M.ScaleFreeDC(seed=s, groups=groups)
    MXF["ours, all OSM groups"] = lambda s=0: M.ScaleFreeDC(seed=s)

if "mx_zero" in stages:
    run_split(fr, fr_coarse, mx, "MX_ZERO", pick(MXF)).to_csv(out("mx_zero_shot"), index=False)

if "mx_eod" in stages:
    vm = dataset.load_mexico(["Valle de Mexico"], truth="eod")
    E.save_truth(vm, "MX_EOD")
    run_split(fr, fr_coarse, vm, "MX_EOD", pick(MXF)).to_csv(out("mx_eod"), index=False)

if "mx_lomo" in stages:
    res = []
    for k, test in enumerate(mx):
        train = fr + [c for j, c in enumerate(mx) if j != k]
        res.append(run_split(train, fr_coarse, [test], "MX_LOMO", pick(MXF)))
    pd.concat(res).to_csv(out("mx_lomo"), index=False)

print(f"done in {(time.time() - t0) / 60:.1f} min")
