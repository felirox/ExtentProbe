"""Image-only captions from pipeline B of the leak check (`honest_B` and `x_fine{3,20}_hB`).

Needs the released Kvasir MedCLIPSeg checkpoint to extract features; runs on CPU.

Pipeline B (`estimator_leak_check.py`) runs the released MedCLIPSeg forward with a
constant caption ("a medical image"): no test annotation enters anywhere, and the
adapters it passes through were trained on the Kvasir training split only. It is the
caption-free version of the first estimator, and it beats the adapter-free vision tower
(`extent_estimator_v2.py`) on extent (Kvasir log-area MAE 0.318 vs 0.445).

Every caption slot is predicted from those features, fitted on the Kvasir training
split only:
  extent     ridge on log area, penalty by closed-form LOO (`area_regressor.fit_ridge_loo`)
  count      logistic head, labels from the training masks (`attr_head.mask_targets`)
  location   logistic head, same labels as the attribute-head describer
  colour/shape dropped, as in the attribute-head describer.
Check: the extent estimate must reproduce the leak check's `a_B` (correlation printed).

Writes captions x_fine3_hB and x_fine20_hB per target to data/captions/,
data/scores/honest_describer_b.{json,parquet} (rendered to `honest_B` by
`honest_v2_captions.py --from b`), and a feature cache
data/scores/feats_b_<dataset>_<split>.npz.

    CUDA_VISIBLE_DEVICES= python -m extentprobe.honest_describer_b
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extentprobe.area_regressor import fit_ridge_loo
from extentprobe.attr_head import COUNT_CLASSES, LOC_CLASSES, mask_targets
from extentprobe.captions import read_prompts, schema_for
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.conditions_finegrained import level_of, words_for
from extentprobe.describers import render
from extentprobe.estimator_leak_check import NULL, feats, with_caption
from extentprobe.infer import checkpoint_for
from extentprobe.masks import load_mask, split_dir
from extentprobe.mcs import load_config, build_model
from extentprobe.paths import SCORES

INDEX = SCORES
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI"]


def heads_fit(Z, y, n_cls, seed=0):
    """L2 logistic head, strength chosen by 5-fold CV on the training split. An
    unregularised head on 512 features from 800 images separates the training set and
    memorises its minority classes (95 % of Kvasir training images have one polyp; the
    v2 head, fitted that way, predicts "two" on most one-polyp test images)."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import KFold
    clf = LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=KFold(5, shuffle=True, random_state=seed),
                               max_iter=5000, scoring="accuracy")
    clf.fit(Z, np.asarray(y))
    return clf, float(clf.score(Z, np.asarray(y)))


def main():
    torch.set_num_threads(10)
    t0 = time.time()
    cfg = load_config("Kvasir", output_dir="", seed=666, data_percentage=100,
                      source_dataset="Kvasir", prompt_design="original")
    cfg.MODEL.DEVICE = "cpu"
    model = build_model(cfg, checkpoint_for("Kvasir")); model.device = "cpu"

    def get(dataset, split, sheet):
        f = INDEX / f"feats_b_{dataset}_{split}.npz"
        if f.exists():
            z = np.load(f); return z["X"], [str(n) for n in z["names"]]
        rows = read_prompts(dataset, sheet).to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(dataset, split)) + "/"
        X, names = feats(model, cfg, with_caption(rows, NULL))
        np.savez(f, X=X, names=np.array(names))
        print(f"  features {dataset}/{split} n={len(names)} ({time.time()-t0:.0f}s)", flush=True)
        return X, names

    Xtr, ntr = get("Kvasir", "Train", "Train_text")
    a_tr = np.array([float(load_mask("Kvasir", n, "Train").mean()) for n in ntr])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    nz = a_tr > 0
    w, alpha, loo = fit_ridge_loo(Z[nz], np.log(a_tr[nz]))
    lab, _ = mask_targets("Kvasir", "Train", ntr)
    yl = [LOC_CLASSES.index(c) if c in LOC_CLASSES else LOC_CLASSES.index("center") for c in lab.cell]
    yc = [COUNT_CLASSES.index(int(c)) for c in lab["count"]]
    hl, acc_l = heads_fit(Z, yl, len(LOC_CLASSES)); hc, acc_c = heads_fit(Z, yc, len(COUNT_CLASSES))
    maj_l = max(np.bincount(yl)) / len(yl); maj_c = max(np.bincount(yc)) / len(yc)
    print(f"heads: location C={float(hl.C_[0]):.3g}, count C={float(hc.C_[0]):.3g}", flush=True)
    print(f"extent ridge alpha={alpha:.3g} LOO RMSE={np.sqrt(loo):.3f} | location head train acc {acc_l:.3f} "
          f"(majority {maj_l:.3f}) | count head train acc {acc_c:.3f} (majority {maj_c:.3f})", flush=True)

    ref = pd.read_parquet(INDEX / "estimator_leak_check.parquet")
    edges = {n: np.array(json.loads((INDEX / f"finegrained_bins_fine{n}.json").read_text())["edges"]) for n in (3, 20)}
    summ = {"alpha": alpha, "loo_rmse": float(np.sqrt(loo)),
            "train_acc": {"location": acc_l, "count": acc_c, "location_majority": maj_l, "count_majority": maj_c},
            "targets": {}}
    rows_out = []
    for tgt in TARGETS:
        X, names = get(tgt, "Test", "Test_text_original")
        Zt = (X - mu) / sd
        a_hat = np.exp(np.hstack([Zt, np.ones((len(Zt), 1))]) @ w)
        loc = hl.predict(Zt); cnt = hc.predict(Zt)
        a = np.array([float(load_mask(tgt, n, "Test").mean()) for n in names])
        truth, _ = mask_targets(tgt, "Test", names)
        rb = ref[ref.dataset == tgt].set_index("image")["a_B"].reindex(names).to_numpy()
        rep = float(np.corrcoef(np.log(rb), np.log(a_hat))[0, 1])
        m = a > 0
        s = {"n": len(names), "repro_corr_vs_leakcheck_B": rep,
             "logMAE": float(np.abs(np.log(a_hat[m]) - np.log(a[m])).mean()),
             "bin3_acc": float((np.array([level_of(x, edges[3]) for x in a_hat]) == np.array([level_of(x, edges[3]) for x in a])).mean() * 100),
             "location_acc": float((np.array(LOC_CLASSES)[loc] == truth.cell.to_numpy()).mean()),
             "count_acc": float((np.array(COUNT_CLASSES)[cnt] == truth["count"].to_numpy()).mean()),
             "count_majority_acc": float((truth["count"] == truth["count"].mode()[0]).mean())}
        summ["targets"][tgt] = s
        schema = schema_for(tgt)
        for n in (3, 20):
            words = words_for(n)
            with (CAPTION_ROOT / tgt / f"x_fine{n}_hB.jsonl").open("w") as fh:
                for nm, x, l, c in zip(names, a_hat, loc, cnt):
                    d = render({"count": COUNT_CLASSES[int(c)], "size": words[level_of(float(x), edges[n])],
                                "location": LOC_CLASSES[int(l)], "colour": "", "shape": ""}, schema)
                    fh.write(json.dumps({"Image": nm, "Ground Truth": nm, "Description": d}) + "\n")
        for i, nm in enumerate(names):
            rows_out.append({"dataset": tgt, "image": nm, "gt_area": a[i], "a_hat": a_hat[i],
                             "loc": LOC_CLASSES[int(loc[i])], "count": COUNT_CLASSES[int(cnt[i])]})
        print(f"{tgt:9s} n={len(names):3d} repro r={rep:.4f} logMAE {s['logMAE']:.3f} bin3 {s['bin3_acc']:.0f}% "
              f"loc {s['location_acc']:.2f} count {s['count_acc']:.2f} (majority {s['count_majority_acc']:.2f})", flush=True)
    pd.DataFrame(rows_out).to_parquet(INDEX / "honest_describer_b.parquet", index=False)
    (INDEX / "honest_describer_b.json").write_text(json.dumps(summ, indent=1, default=float))
    print(f"wrote {INDEX / 'honest_describer_b.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
