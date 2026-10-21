"""Does the image-only area estimator read the caption written from the test mask?

Needs the released Kvasir MedCLIPSeg checkpoint to extract features; runs on CPU.

`area_regressor.py` (-> `a_hat` -> every `x_fineN_pred` condition) and `attr_head.py`
(-> `honest_attrhead`) build their image features with the released MedCLIPSeg forward
`encode_text_image(tok, emb, images)` using each row's caption: `Train_text` for the fit
and `Test_text_original` at test. MedCLIPSeg's PVL adapters add text-conditioned updates
to the image tokens at ten depths, so a caption whose size word was written from the test
mask can reach the features. This script measures how much.

Same model (released Kvasir checkpoint), same feature (mean-pooled patch tokens of the
final projected image features), same ridge with closed-form LOO penalty, same Kvasir
training split. Three pipelines:

  A  fit on Train_text captions,        apply with Test_text_original  (as in area_regressor.py)
  B  fit on the null caption,           apply with the null caption    (caption-free)
  C  fit on Train_text captions,        apply with the null caption    (A's regressor, caption-free input)

Check first: A must reproduce the stored `a_hat` in area_regressor.parquet (correlation of
log a_hat). Reported per target: log-area MAE on non-empty masks, and exact-bin accuracy
under the fine3 and fine20 edges (Kvasir training-split quantiles, the same files the
fine-grained conditions use).

    python -m extentprobe.estimator_leak_check

Output: data/scores/estimator_leak_check.{parquet,json}
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from extentprobe.area_regressor import fit_ridge_loo
from extentprobe.captions import read_prompts
from extentprobe.infer import checkpoint_for
from extentprobe.masks import load_mask, split_dir
from extentprobe.mcs import build_loader, build_model, load_config
from extentprobe.paths import SCORES

INDEX = SCORES
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI"]
NULL = "a medical image"
SEED = 20260923


@torch.no_grad()
def feats(model, cfg, rows, bs=32):
    """Same as attr_head.extract_features, with a fixed seed per batch (the
    probabilistic adapters sample noise)."""
    loader = build_loader(cfg, rows, batch_size=bs)
    out, names = [], []
    for b, batch in enumerate(loader):
        torch.manual_seed(SEED + b)
        images = batch["image"].to(cfg.MODEL.DEVICE)
        tok = model.tokenizer(list(batch["text_prompt"])).to(model.device)
        emb = model.text_model.transformer.embeddings.word_embeddings(tok).type(model.dtype)
        f, _ = model.encode_text_image(tok, emb, images)
        out.append(f[:, 1:, :].mean(1).float().cpu().numpy())
        names.extend(str(n) for n in batch["image_name"])
    return np.concatenate(out), names


def with_caption(rows, cap):
    return [{**r, "Description": cap} for r in rows] if cap else rows


def edges(tag):
    return np.array(json.loads((INDEX / f"finegrained_bins_{tag}.json").read_text())["edges"])


def level(a, e):
    return np.where(a <= 0, 0, np.searchsorted(e, a, side="right"))


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    cfg = load_config("Kvasir", output_dir="", seed=666, data_percentage=100,
                      source_dataset="Kvasir", prompt_design="original")
    cfg.MODEL.DEVICE = "cpu"
    model = build_model(cfg, checkpoint_for("Kvasir"))
    model.device = "cpu"

    tr = read_prompts("Kvasir", "Train_text").to_dict(orient="records")
    cfg.DATASET.TEST_PATH = str(split_dir("Kvasir", "Train")) + "/"
    X = {}
    X["tr_orig"], ntr = feats(model, cfg, tr)
    X["tr_null"], _ = feats(model, cfg, with_caption(tr, NULL))
    print(f"train features {X['tr_orig'].shape} ({time.time()-t0:.0f}s)", flush=True)
    a_tr = np.array([float(load_mask("Kvasir", n, "Train").mean()) for n in ntr])
    nz = a_tr > 0

    fits = {}
    for k in ("orig", "null"):
        mu, sd = X[f"tr_{k}"].mean(0), X[f"tr_{k}"].std(0) + 1e-6
        w, alpha, loo = fit_ridge_loo(((X[f"tr_{k}"] - mu) / sd)[nz], np.log(a_tr[nz]))
        fits[k] = (mu, sd, w)
        print(f"fit on {k:4s} captions: alpha={alpha:.3g} LOO log-area RMSE={np.sqrt(loo):.3f}", flush=True)

    def predict(fit, Xte):
        mu, sd, w = fit
        Z = (Xte - mu) / sd
        return np.exp(np.hstack([Z, np.ones((len(Z), 1))]) @ w)

    stored = pd.read_parquet(INDEX / "area_regressor.parquet")
    stored = stored[stored["source"] == "Kvasir"] if "source" in stored else stored
    e3, e20 = edges("fine3"), edges("fine20")
    rows, summ = [], {}
    for tgt in TARGETS:
        te = read_prompts(tgt, "Test_text_original").to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(tgt, "Test")) + "/"
        Xo, names = feats(model, cfg, te)
        Xn, _ = feats(model, cfg, with_caption(te, NULL))
        # Match by name, not position: `load_mask` takes the image filename (it maps BKAI's
        # img/<id>.png to label/<id>.jpeg itself), and `names` is in the loader's order.
        a = np.array([float(load_mask(tgt, n, "Test").mean()) for n in names])
        P = {"A": predict(fits["orig"], Xo), "B": predict(fits["null"], Xn), "C": predict(fits["orig"], Xn)}
        st = dict(zip(stored[stored["dataset"] == tgt]["image"].astype(str),
                      stored[stored["dataset"] == tgt]["a_hat"].astype(float)))
        s_hat = np.array([st.get(n, np.nan) for n in names])
        ok = np.isfinite(s_hat) & (s_hat > 0)
        rep = float(np.corrcoef(np.log(s_hat[ok]), np.log(P["A"][ok]))[0, 1]) if ok.sum() > 2 else float("nan")
        m = a > 0
        summ[tgt] = {"n": int(len(a)), "repro_corr_logA_vs_stored": rep,
                     "repro_max_abs_log_diff": float(np.nanmax(np.abs(np.log(s_hat[ok]) - np.log(P["A"][ok])))) if ok.any() else None}
        for k, p in P.items():
            summ[tgt][k] = {"logMAE": float(np.abs(np.log(p[m]) - np.log(a[m])).mean()),
                            "bin3_acc": float((level(p, e3) == level(a, e3)).mean() * 100),
                            "bin20_acc": float((level(p, e20) == level(a, e20)).mean() * 100),
                            "bin20_mae": float(np.abs(level(p, e20) - level(a, e20)).mean())}
        for i, n in enumerate(names):
            rows.append({"dataset": tgt, "image": n, "gt_area": a[i], "a_stored": s_hat[i],
                         **{f"a_{k}": P[k][i] for k in P}})
        s = summ[tgt]
        print(f"{tgt:9s} n={len(a):3d} repro r={rep:.4f}  " + "  ".join(
            f"{k}: logMAE {s[k]['logMAE']:.3f} bin3 {s[k]['bin3_acc']:.1f}% bin20 {s[k]['bin20_acc']:.1f}%"
            for k in P) + f"  ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_parquet(INDEX / "estimator_leak_check.parquet", index=False)
    (INDEX / "estimator_leak_check.json").write_text(json.dumps(summ, indent=1))
    print("wrote", INDEX / "estimator_leak_check.json")


if __name__ == "__main__":
    main()
