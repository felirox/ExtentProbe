"""Caption-only leakage score R^2_cap (ridge R^2 for log lesion area, computed with the
unchanged functions of extentprobe/caption_leak_score.py) for the training caption sets of
the retraining experiments.

Usage: python -m extentprobe.retrain_caption_leak
Output: data/scores/rtgen_caption_leak.json
"""
import json
import numpy as np
from extentprobe import caption_leak_score as C
from extentprobe.paths import SCORES
res = {}
for ds, arms in (("Covid19", ("orig", "zoneblind", "zoneonly", "null")),
                 ("BUSI", ("orig", "nosize", "sizeonly", "null", "shuffled"))):
    for arm in arms:
        rng = np.random.default_rng(C.SEED)
        d = C.frame(ds, "Train", f"Prompts_cf_{arm}", "Train_text")
        r = C.score(d, rng, force_whole=True)
        res[f"{ds}/{arm}/Train"] = r
        print(ds, arm, "n_lesion", r["n_lesion"], "distinct", r["n_distinct_captions"],
              "R2_cap", r["ridge"]["r2"], "(shuffled", r["ridge"]["r2_shuffled_mean"], ")",
              "MI/H tercile", r["mi"]["tercile"]["mi_over_H"], flush=True)
json.dump(res, open(SCORES / "rtgen_caption_leak.json", "w"), indent=1)
