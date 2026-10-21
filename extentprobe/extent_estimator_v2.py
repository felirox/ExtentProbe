"""An extent estimator and describer that are image-only by construction.

Needs the released Kvasir MedCLIPSeg checkpoint (for its frozen vision tower); runs on CPU.

The first estimator (`area_regressor.py` -> `a_hat` -> `x_fineN_pred`) and the
attribute-head describer (`attr_head.py` -> `honest_attrhead`) read image features from
the released MedCLIPSeg forward with the test caption, whose size word was written from
the test mask, and MedCLIPSeg's adapters inject text into the image tokens.
`x_fineN_pred` also keeps the released caption's count / colour / shape / location slots,
which are written from the test annotation too. `estimator_leak_check.py` measures
whether that leaks; this version removes the question instead of answering it.

It reads only the frozen UniMedCLIP vision tower (conv1 -> 12 blocks -> ln_post -> proj):
no caption, no PVL adapter, nothing trained by MedCLIPSeg. It is fitted on the Kvasir
training split only (MedCLIPSeg's domain-generalisation protocol) and applied unchanged
to every target. Horizontal-flip TTA: features are averaged over the image and its
mirror (fixed before any test number was seen).

Extent estimators (log area):
  E1  ridge on mean-pooled patch tokens (the first estimator's recipe, made caption- and
      adapter-free)
  E2  dense probe: ridge from each of the 196 patch tokens to that patch's lesion fraction;
      area = mean of the clipped patch predictions
  E3  geometric blend of E1 and E2
Selection rule, fixed before any test split is read: the estimator with the lowest 5-fold
cross-validated log-area MAE on the Kvasir training split (image-level folds, seed 0).
Test metrics are computed only after selection and are descriptive.

Count and location: logistic heads on the same pooled features, trained on the same
mask-derived labels as `attr_head.py` (`mask_targets`). Colour and shape are dropped, as
in the attribute-head describer (no mask-based definition; ablating them costs <= 1.2 %).

Writes, per target, image-only captions for the fine-grained retrained models:
  x_fine3_hv2, x_fine20_hv2   "<count> <level word> polyp, located in <cell> of the image"
                              with every slot predicted from the image alone
to data/captions/, plus data/scores/extent_estimator_v2.{parquet,json} and a feature
cache data/scores/feats_v2_<dataset>_<split>.npz.

    CUDA_VISIBLE_DEVICES= python -m extentprobe.extent_estimator_v2
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extentprobe.attr_head import COUNT_CLASSES, LOC_CLASSES, mask_targets
from extentprobe.captions import read_prompts, schema_for
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.conditions_finegrained import level_of, words_for
from extentprobe.describers import render
from extentprobe.infer import checkpoint_for
from extentprobe.masks import load_mask, split_dir
from extentprobe.mcs import build_loader, build_model, load_config
from extentprobe.paths import SCORES

INDEX = SCORES
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI"]
ALPHAS = np.geomspace(1e-2, 1e5, 30)
EPS = 1e-4


@torch.no_grad()
def vision_tokens(model, image):
    """Frozen UniMedCLIP vision tower alone: [B, 1+196, 512] after ln_post and proj."""
    v = model.vision_model
    x = v.conv1(image)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    x = torch.cat([v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1],
                   dtype=x.dtype, device=x.device), x], dim=1)
    x = v.ln_pre(x + v.positional_embedding.to(x.dtype)).permute(1, 0, 2)
    for block in v.transformer.resblocks:
        x = block(x)
    x = v.ln_post(x.permute(1, 0, 2))
    return x @ v.proj if v.proj is not None else x


@torch.no_grad()
def extract(model, cfg, rows, dataset, split, bs=32):
    """Pooled + per-patch features (flip-averaged), per-patch lesion fractions, areas."""
    loader = build_loader(cfg, rows, batch_size=bs)
    P, F, T, names = [], [], [], []
    for batch in loader:
        img = batch["image"]
        a = vision_tokens(model, img)
        b = vision_tokens(model, torch.flip(img, dims=[3]))
        # mirror the flipped patch grid back so patch j is the same image region in a and b
        bp = b[:, 1:].reshape(b.shape[0], 14, 14, -1).flip(2).reshape(b.shape[0], 196, -1)
        patch = (a[:, 1:] + bp) / 2
        cls = (a[:, 0] + b[:, 0]) / 2
        F.append(patch.half().numpy())
        P.append(torch.cat([cls, patch.mean(1)], -1).numpy())
        m = batch["ground_truth_mask"].float().reshape(-1, 14, 16, 14, 16).mean((2, 4))
        T.append(m.reshape(-1, 196).half().numpy())
        names.extend(str(n) for n in batch["image_name"])
    area = np.array([float(load_mask(dataset, n, split).mean()) for n in names])
    return {"pooled": np.concatenate(P), "patch": np.concatenate(F), "ptarget": np.concatenate(T),
            "area": area, "names": np.array(names)}


def ridge_fit(X, y, alpha):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    A = Xb.T @ Xb + alpha * np.eye(Xb.shape[1]); A[-1, -1] -= alpha   # no penalty on bias
    return np.linalg.solve(A, Xb.T @ y)


def ridge_pred(X, w):
    return np.hstack([X, np.ones((len(X), 1))]) @ w


class E1:
    name = "E1_pooled_ridge"
    def fit(self, d, idx, alpha):
        X = d["pooled"][idx]; self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.w = ridge_fit((X - self.mu) / self.sd, np.log(np.maximum(d["area"][idx], EPS)), alpha)
        return self
    def area(self, d, idx=None):
        X = d["pooled"] if idx is None else d["pooled"][idx]
        return np.exp(ridge_pred((X - self.mu) / self.sd, self.w))


class E2:
    name = "E2_dense_probe"
    def fit(self, d, idx, alpha):
        X = d["patch"][idx].reshape(-1, d["patch"].shape[-1]).astype(np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        y = d["ptarget"][idx].reshape(-1).astype(np.float32)
        self.w = ridge_fit((X - self.mu) / self.sd, y, alpha)
        return self
    def area(self, d, idx=None):
        Fp = d["patch"] if idx is None else d["patch"][idx]
        n = Fp.shape[0]
        X = Fp.reshape(-1, Fp.shape[-1]).astype(np.float32)
        p = np.clip(ridge_pred((X - self.mu) / self.sd, self.w), 0, 1).reshape(n, -1)
        return np.maximum(p.mean(1), EPS)


def log_mae(a_hat, a):
    m = a > 0
    return float(np.abs(np.log(np.maximum(a_hat[m], EPS)) - np.log(a[m])).mean())


def cv_select(d, k=5, seed=0):
    """5-fold image-level CV on the training split: best alpha per estimator, then best estimator."""
    n = len(d["area"]); fold = np.random.default_rng(seed).permutation(n) % k
    res = {}
    for cls in (E1, E2):
        best = (np.inf, None)
        for a in ALPHAS[::3]:                   # 10 penalties, log-spaced 1e-2 .. 1e5
            oof = np.zeros(n)
            for f in range(k):
                tr, va = np.where(fold != f)[0], np.where(fold == f)[0]
                oof[va] = cls().fit(d, tr, a).area(d, va)
            s = log_mae(oof, d["area"])
            if s < best[0]:
                best = (s, a, oof)
        res[cls.name] = {"cv_logMAE": best[0], "alpha": float(best[1]), "oof": best[2]}
    blend = np.exp((np.log(res[E1.name]["oof"]) + np.log(res[E2.name]["oof"])) / 2)
    res["E3_blend"] = {"cv_logMAE": log_mae(blend, d["area"])}
    choice = min(res, key=lambda k_: res[k_]["cv_logMAE"])
    return res, choice


def fit_heads(d, tr_labels, seed=0, epochs=400):
    torch.manual_seed(seed)
    X = torch.tensor(d["pooled"], dtype=torch.float32); mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    yl = torch.tensor([LOC_CLASSES.index(c) if c in LOC_CLASSES else LOC_CLASSES.index("center")
                       for c in tr_labels.cell])
    yc = torch.tensor([COUNT_CLASSES.index(int(c)) for c in tr_labels["count"]])
    hl, hc = torch.nn.Linear(X.shape[1], len(LOC_CLASSES)), torch.nn.Linear(X.shape[1], len(COUNT_CLASSES))
    opt = torch.optim.AdamW(list(hl.parameters()) + list(hc.parameters()), lr=1e-3, weight_decay=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(hl(X), yl) + torch.nn.functional.cross_entropy(hc(X), yc)
        loss.backward(); opt.step()
    return lambda Z: (hl(((torch.tensor(Z, dtype=torch.float32) - mu) / sd)).argmax(1).numpy(),
                      hc(((torch.tensor(Z, dtype=torch.float32) - mu) / sd)).argmax(1).numpy())


def main():
    torch.set_num_threads(10)
    t0 = time.time()
    cfg = load_config("Kvasir", output_dir="", seed=666, data_percentage=100,
                      source_dataset="Kvasir", prompt_design="original")
    cfg.MODEL.DEVICE = "cpu"
    model = build_model(cfg, checkpoint_for("Kvasir")); model.device = "cpu"

    def get(dataset, split, sheet):
        f = INDEX / f"feats_v2_{dataset}_{split}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False); return {k: z[k] for k in z.files}
        rows = read_prompts(dataset, sheet).to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(dataset, split)) + "/"
        d = extract(model, cfg, rows, dataset, split)
        np.savez(f, **d)
        print(f"  features {dataset}/{split}: n={len(d['area'])} ({time.time()-t0:.0f}s)", flush=True)
        return d

    tr = get("Kvasir", "Train", "Train_text")
    res, choice = cv_select(tr)
    for k, v in res.items():
        print(f"CV (Kvasir train, 5-fold) {k:16s} log-area MAE {v['cv_logMAE']:.4f}"
              + (f"  alpha={v['alpha']:.3g}" if "alpha" in v else ""), flush=True)
    print(f"selected (by training-split CV only): {choice}", flush=True)

    idx = np.arange(len(tr["area"]))
    e1 = E1().fit(tr, idx, res[E1.name]["alpha"]); e2 = E2().fit(tr, idx, res[E2.name]["alpha"])
    def area_of(d):
        a1, a2 = e1.area(d), e2.area(d)
        return {"E1_pooled_ridge": a1, "E2_dense_probe": a2, "E3_blend": np.exp((np.log(a1) + np.log(a2)) / 2)}
    labels, _ = mask_targets("Kvasir", "Train", list(tr["names"]))
    heads = fit_heads(tr, labels)

    edges = {n: np.array(json.loads((INDEX / f"finegrained_bins_fine{n}.json").read_text())["edges"]) for n in (3, 20)}
    out_rows, summ = [], {"cv": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in res.items()},
                          "selected": choice, "targets": {}}
    for tgt in TARGETS:
        d = get(tgt, "Test", "Test_text_original")
        A = area_of(d); a = d["area"]
        loc, cnt = heads(d["pooled"])
        truth, _ = mask_targets(tgt, "Test", list(d["names"]))
        s = {"n": int(len(a)), "location_acc": float((np.array(LOC_CLASSES)[loc] == truth.cell.to_numpy()).mean()),
             "count_acc": float((np.array(COUNT_CLASSES)[cnt] == truth["count"].to_numpy()).mean())}
        for k, ah in A.items():
            s[k] = {"logMAE": log_mae(ah, a),
                    **{f"bin{n}_acc": float((level_of_arr(ah, edges[n]) == level_of_arr(a, edges[n])).mean() * 100) for n in (3, 20)}}
        summ["targets"][tgt] = s
        sel = A[choice]
        schema = schema_for(tgt)
        for n in (3, 20):
            words = words_for(n)
            rows = [{"Image": nm, "Ground Truth": nm,
                     "Description": render({"count": COUNT_CLASSES[int(c)], "size": words[level_of(float(x), edges[n])],
                                            "location": LOC_CLASSES[int(l)], "colour": "", "shape": ""}, schema)}
                    for nm, x, l, c in zip(d["names"], sel, loc, cnt)]
            p = CAPTION_ROOT / tgt / f"x_fine{n}_hv2.jsonl"
            with p.open("w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        for i, nm in enumerate(d["names"]):
            out_rows.append({"dataset": tgt, "image": str(nm), "gt_area": float(a[i]),
                             **{f"a_{k}": float(v[i]) for k, v in A.items()}, "a_selected": float(sel[i]),
                             "loc": LOC_CLASSES[int(loc[i])], "count": COUNT_CLASSES[int(cnt[i])]})
        print(f"{tgt:9s} n={len(a):3d} loc acc {s['location_acc']:.2f} count acc {s['count_acc']:.2f}  " +
              "  ".join(f"{k[:2]} logMAE {s[k]['logMAE']:.3f} bin3 {s[k]['bin3_acc']:.0f}% bin20 {s[k]['bin20_acc']:.0f}%"
                        for k in A) + f"  e.g. {rows[0]['Description']!r}", flush=True)
    pd.DataFrame(out_rows).to_parquet(INDEX / "extent_estimator_v2.parquet", index=False)
    (INDEX / "extent_estimator_v2.json").write_text(json.dumps(summ, indent=1, default=float))
    print(f"wrote {INDEX / 'extent_estimator_v2.json'} ({time.time()-t0:.0f}s)")


def level_of_arr(a, e):
    return np.where(np.asarray(a) <= 0, 0, np.searchsorted(e, a, side="right"))


if __name__ == "__main__":
    main()
