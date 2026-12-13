"""Extended study: 59 French areas, 27 Mexican metros, split fixed in results/split_ext.json.

Usage: python tools/run_ext.py STAGE [models=a,b] [variants=v1,v3a]
Stages
  dev   4-fold cross-validation over the 16 Mexican TRAINING metros (train on French training areas + the
        other 12 Mexican training metros).  Used to choose the final version of our model (rule: highest
        mean CPC over the 16 metros).  The Mexican and French TEST areas are never loaded.
  E1    train on the 49 French training areas -> 10 French test areas
  E2    train on the 49 French training areas -> 11 Mexican test metros (zero-shot)
  E3    train on French training areas + 16 Mexican training metros -> 11 Mexican test metros  (main)
  E4    train on the 16 Mexican training metros only -> 11 Mexican test metros and 10 French test areas
"""
import json
import sys
import time

sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import numpy as np
import pandas as pd

from odmx import config as C, dataset, experiments as E, models as M

OUT = C.RESULTS / "ext"
OUT.mkdir(exist_ok=True)
split = json.loads((C.RESULTS / "split_ext.json").read_text(encoding="utf-8"))
args = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
stage = sys.argv[1]

t0 = time.time()
fr_train = dataset.load_france(split["FR_TRAIN"], ext=True)
mx_train = dataset.load_mexico(split["MX_TRAIN"], ext=True)
fr_coarse = [dataset.coarsen(c) for c in fr_train]
print(f"loaded {len(fr_train)} FR + {len(mx_train)} MX training areas in {time.time() - t0:.0f}s", flush=True)

# label-free OSM coverage check, France training areas vs Mexican training metros (inputs only)
GROUPS = M.select_groups(fr_train, mx_train)
print("kept groups:", GROUPS, flush=True)

OURS_VARIANTS = {   # versions of our model compared in the dev stage (all multi-scale, 3 seeds)
    "v1": dict(groups=GROUPS),                                         # first study's final model
    "v3a": dict(groups=GROUPS, abs_self=True),                         # + absolute size in own-zone term
    "v3b": dict(groups=GROUPS, abs_self=True, mx_weight=0.5),          # + half of the steps on Mexico
    "v3c": dict(abs_self=True, mx_weight=0.5),                         # v3b with all OSM groups
    "v3d": dict(groups=GROUPS, abs_size=True, mx_weight=0.5),          # absolute size everywhere
    "v3e": dict(groups=GROUPS, abs_self=True, mx_weight=0.5, hidden=64, steps=3000),
}
SELECTED = C.RESULTS / "ext" / "selected_variant.json"


def ours(kw, name):
    f = lambda s=0: M.ScaleFreeDC(seed=s, **kw)
    return {name: f}


BASE = {"Gravity": M.REGISTRY["Gravity"], "Radiation": M.REGISTRY["Radiation"],
        "Deep Gravity": M.REGISTRY["Deep Gravity"], "GAT": M.REGISTRY["GAT"], "GBM": M.REGISTRY["GBM"],
        "GBM + multi-scale": M.REGISTRY["GBM"], "Deep Gravity + multi-scale": M.REGISTRY["Deep Gravity"]}
MULTI = {"GBM + multi-scale", "Deep Gravity + multi-scale"}


def run_models(factories, train, coarse, tests, tag):
    single = {k: v for k, v in factories.items() if k not in MULTI and not k.startswith("Ours")}
    multi = {k: v for k, v in factories.items() if k in MULTI or k.startswith("Ours")}
    r = []
    if single:
        r.append(E.run(train, tests, tag=tag, factories=single))
    if multi:
        r.append(E.run(train + coarse, tests, tag=tag, factories=multi))
    return pd.concat(r, ignore_index=True)


def pick(names):
    sel = args.get("models")
    return {k: v for k, v in names.items() if sel is None or k in sel.split(",")}


def final_ours():
    v = json.loads(SELECTED.read_text())["selected"]
    return {"Ours (SF-DC v3)": lambda s=0: M.ScaleFreeDC(seed=s, **OURS_VARIANTS[v])}, v


suffix = args.get("tag", "")
if stage == "dev":
    M.DOMAIN_FLAG = True
    order = sorted(mx_train, key=lambda c: c.n)
    folds = [order[k::4] for k in range(4)]
    variants = args.get("variants")
    facs = {}
    for v, kw in OURS_VARIANTS.items():
        if variants is None or v in variants.split(","):
            facs.update(ours(kw, f"Ours {v}"))
    if args.get("models"):
        facs.update(pick(BASE))
    res = []
    for k, test in enumerate(folds):
        train_mx = [c for c in mx_train if c not in test]
        res.append(run_models(facs, fr_train + train_mx, fr_coarse, test, f"DEV{k}"))
    out = pd.concat(res, ignore_index=True)
    out.to_csv(OUT / f"dev{suffix}.csv", index=False)
    print(out.groupby("model")[["CPC", "CPC_off"]].mean().round(3))

elif stage == "select":
    d = pd.concat([pd.read_csv(f) for f in OUT.glob("dev*.csv")])
    s = d[d.model.str.startswith("Ours v")].groupby("model")[["CPC", "CPC_off"]].mean()
    best = s.sort_values(["CPC", "CPC_off"], ascending=False).index[0].split()[-1]
    SELECTED.write_text(json.dumps({"selected": best, "dev_mean": s.round(4).to_dict()}, indent=1))
    print(s.round(3)); print("selected:", best)

else:
    fr_test = dataset.load_france(split["FR_TEST"], ext=True)
    mx_test = dataset.load_mexico(split["MX_TEST"], ext=True)
    E.save_truth(fr_test + mx_test, stage)
    fo, v = final_ours()
    facs = pick({**BASE, **fo})
    if stage == "E1":
        out = run_models(facs, fr_train, fr_coarse, fr_test, "E1")
    elif stage == "E2":
        out = run_models(facs, fr_train, fr_coarse, mx_test, "E2")
    elif stage == "E3":
        M.DOMAIN_FLAG = True
        out = run_models(facs, fr_train + mx_train, fr_coarse, mx_test, "E3")
    elif stage == "E4":
        facs = {k: f for k, f in facs.items() if k not in MULTI}
        out = run_models(facs, mx_train, [], mx_test + fr_test, "E4")
    else:
        raise SystemExit(stage)
    out["ours_variant"] = v
    out.to_csv(OUT / f"{stage}{suffix}.csv", index=False)
    print(out.groupby(["country", "model"])[["CPC", "CPC_off"]].mean().round(3))
print(f"done in {time.time() - t0:.0f}s")
