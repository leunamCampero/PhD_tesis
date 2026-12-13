"""Train / test split of the extended study, fixed (seed 2027) BEFORE any model is trained on it.

Areas already used in the first study (11 French areas, 5 Mexican metros) are always training areas.
New areas are sorted by size, cut into consecutive pairs, and one area of each pair is drawn at random
for the test set (size-balanced).  France: 10 test areas.  Mexico: half of the new metros (11).
The test areas are never used for training, model design or tuning.
"""
import json, sys
sys.path.insert(0, __file__.rsplit("tools", 1)[0])
import numpy as np
from odmx import config as C

rng = np.random.default_rng(2027)
fr = json.loads((C.FRANCE / "areas_ext.json").read_text(encoding="utf-8"))
mx = json.loads((C.MEXICO / "metros_ext.json").read_text(encoding="utf-8"))


def paired_draw(sizes, n_test):
    keys = sorted(sizes, key=lambda k: sizes[k])
    pairs = [keys[i:i + 2] for i in range(0, len(keys), 2)]
    test = [p[rng.integers(len(p))] for p in pairs if len(p) == 2]
    return sorted(rng.choice(test, size=n_test, replace=False).tolist()) if n_test < len(test) else sorted(test)


fr_new = {k: v["n"] for k, v in fr.items() if not v["original"]}
mx_new = {k: len(v["members"]) for k, v in mx.items() if not v["original"]}
fr_test = paired_draw(fr_new, 10)
mx_test = paired_draw(mx_new, len(mx_new) // 2)
split = {"FR_TRAIN": sorted(k for k in fr if k not in fr_test), "FR_TEST": fr_test,
         "MX_TRAIN": sorted(k for k in mx if k not in mx_test), "MX_TEST": mx_test}
(C.RESULTS / "split_ext.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
for k, v in split.items():
    print(k, len(v), v)
