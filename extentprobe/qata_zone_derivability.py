"""Is the QaTa-COV19 lung-zone phrase derivable from the reference mask?

The procedure was fixed in advance:
  - target: 6-bit zone vector (patient left/right x upper/middle/lower) parsed from the
    captions the paper uses (Prompts_Folder/Train_text.xlsx, Test_text_original.xlsx);
  - Rule A: image halves x image-height thirds; Rule B: per-side bounding box of a
    label-free lung segmentation (data/qata_deriv/lungfield.parquet), thirds of the box
    height, falling back to Rule A for a side with < 200 lung pixels;
  - side convention fixed on the training split's unilateral captions;
  - involvement: |mask & zone| / |zone| >= tau (primary), |mask & zone| / |mask| >= tau
    (secondary); (rule, tau) selected on training-split exact match, evaluated once on
    the test split;
  - upper bound: per-zone HistGradientBoosting on mask-geometry features, 5-fold CV on
    the training split and train -> test.

Usage: python -m extentprobe.qata_zone_derivability
Outputs: data/qata_deriv/derivability.json, rule_grid.csv, test_frozen_rule.parquet
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import KFold

from extentprobe.conditions_paraphrase import qata_parse
from extentprobe.paths import DATA, MEDCLIPSEG_DATA

ROOT = MEDCLIPSEG_DATA / "Covid19"
OUT = DATA / "qata_deriv"
CAPS = {"train": ROOT / "Prompts_Folder/Train_text.xlsx",
        "test": ROOT / "Prompts_Folder/Test_text_original.xlsx"}
FOLDER = {"train": "Train_Folder", "test": "Test_Folder"}
SIDES = ("left", "right")
THIRDS = ("upper", "middle", "lower")
ZONES = [f"{s[0].upper()}{t[0]}" for s in SIDES for t in THIRDS]     # Lu Lm Ll Ru Rm Rl
TAUS = [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
MIN_LUNG_PX = 200
H = W = 224
ROW_CUTS = [(0, 75), (75, 150), (150, 224)]


def load(split: str):
    caps = pd.read_excel(CAPS[split])
    y, n_cap, names, masks = [], [], [], []
    for img, desc in zip(caps["Image"], caps["Description"]):
        p = qata_parse(desc)
        y.append([int(s in p["lungs"] and t in p["lungs"][s]) for s in SIDES for t in THIRDS])
        n_cap.append(p["n"])
        names.append(img)
        masks.append(np.array(Image.open(ROOT / FOLDER[split] / "label" / img)) > 0)
    return np.array(names), np.array(y, bool), np.array(n_cap), np.stack(masks)


def side_cols(side: str, radiological: bool) -> tuple[int, int]:
    """image columns of a patient side. radiological: patient left = image right."""
    image_right = (side == "left") == radiological
    return (112, 224) if image_right else (0, 112)


def zone_boxes(lf: pd.Series | None, radiological: bool, rule: str):
    """6 boxes (y0, y1, x0, x1), half-open, in ZONES order; plus fallback flags."""
    boxes, fell = [], []
    for side in SIDES:
        x0, x1 = side_cols(side, radiological)
        if rule == "A":
            boxes += [(a, b, x0, x1) for a, b in ROW_CUTS]
            continue
        # caption side -> segmenter's anatomical lung under the adopted convention
        seg = side if radiological else ("right" if side == "left" else "left")
        if lf[f"{seg}_px"] < MIN_LUNG_PX:
            fell.append(side)
            boxes += [(a, b, x0, x1) for a, b in ROW_CUTS]
            continue
        y0, y1 = int(lf[f"{seg}_y0"]), int(lf[f"{seg}_y1"]) + 1
        bx0, bx1 = int(lf[f"{seg}_x0"]), int(lf[f"{seg}_x1"]) + 1
        e = np.linspace(y0, y1, 4).round().astype(int)
        boxes += [(e[i], max(e[i + 1], e[i] + 1), bx0, bx1) for i in range(3)]
    return boxes, fell


def coverage(masks, boxes_per_img):
    """per image per zone: (|m & z|, |z|)."""
    inter = np.zeros((len(masks), 6))
    area = np.zeros((len(masks), 6))
    for i, (m, boxes) in enumerate(zip(masks, boxes_per_img)):
        for j, (y0, y1, x0, x1) in enumerate(boxes):
            inter[i, j] = m[y0:y1, x0:x1].sum()
            area[i, j] = (y1 - y0) * (x1 - x0)
    return inter, area


def involve(inter, area, msum, tau, mode):
    if tau == 0.0:
        return inter > 0
    frac = inter / area if mode == "zone" else inter / msum[:, None]
    return frac >= tau


def metrics(pred, y):
    exact = (pred == y).all(1)
    inter = (pred & y).sum(1); union = (pred | y).sum(1)
    jac = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    per = {}
    for j, z in enumerate(ZONES):
        per[z] = {"agree": float((pred[:, j] == y[:, j]).mean()),
                  "kappa": float(cohen_kappa_score(y[:, j], pred[:, j])),
                  "caption_rate": float(y[:, j].mean()), "rule_rate": float(pred[:, j].mean())}
    return {"exact": float(exact.mean()), "jaccard": float(jac.mean()), "per_zone": per,
            "min_kappa": float(min(v["kappa"] for v in per.values()))}


def cluster_boot(values, clusters, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values.astype(float)); cnt = np.bincount(inv)
    idx = rng.integers(0, len(u), (n, len(u)))
    bs = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def subject(name: str) -> str:
    m = re.search(r"sub-(S\d+)", name)
    return m.group(1) if m else name


def features(masks, inter_a, area_a, inter_b, area_b, boxes_b):
    rows = []
    for i, m in enumerate(masks):
        ms = m.sum()
        f = list(inter_a[i] / area_a[i]) + list(inter_a[i] / ms) + list(inter_b[i] / area_b[i]) + list(inter_b[i] / ms)
        # 6x6 coverage grid of each side's Rule-B box
        for s in range(2):
            y0 = boxes_b[i][3 * s][0]; y1 = boxes_b[i][3 * s + 2][1]
            x0, x1 = boxes_b[i][3 * s][2], boxes_b[i][3 * s][3]
            ey = np.linspace(y0, y1, 7).round().astype(int); ex = np.linspace(x0, x1, 7).round().astype(int)
            for a in range(6):
                for b in range(6):
                    sub = m[ey[a]:max(ey[a + 1], ey[a] + 1), ex[b]:max(ex[b + 1], ex[b] + 1)]
                    f.append(sub.mean() if sub.size else 0.0)
        lab, k = ndimage.label(m, structure=np.ones((3, 3)))
        sizes = np.bincount(lab.ravel())[1:]
        ys, xs = np.nonzero(m)
        f += [ms / (H * W), m[:, :112].sum() / (H * W), m[:, 112:].sum() / (H * W),
              int((sizes >= 20).sum()), ys.mean() / H, xs.mean() / W,
              ys.min() / H, ys.max() / H, xs.min() / W, xs.max() / W]
        rows.append(f)
    return np.array(rows, float)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lf = pd.read_parquet(OUT / "lungfield.parquet").set_index(["split", "image"])
    data = {s: load(s) for s in ("train", "test")}
    res: dict = {"declaration": "registered in the research record on 5 Oct 2026, before the test read",
                 "n": {s: int(len(data[s][0])) for s in data}}

    # ---- side convention, Train unilateral captions only
    names, y, _, masks = data["train"]
    left_only = y[:, :3].any(1) & ~y[:, 3:].any(1)
    right_only = y[:, 3:].any(1) & ~y[:, :3].any(1)
    share_r = masks[:, :, 112:].sum((1, 2)) / masks.sum((1, 2))
    sl, sr = float(share_r[left_only].mean()), float(share_r[right_only].mean())
    radiological = sl > sr
    res["side_convention"] = {"train_left_only_n": int(left_only.sum()), "train_right_only_n": int(right_only.sum()),
                              "image_right_share_left_captions": sl, "image_right_share_right_captions": sr,
                              "adopted": "radiological (patient left = image right)" if radiological else "flipped"}
    print(json.dumps(res["side_convention"], indent=1))

    cov, boxes_all = {}, {}
    for split, (names, y, _, masks) in data.items():
        for rule in ("A", "B"):
            bx, fell = [], 0
            for nm in names:
                b, f = zone_boxes(lf.loc[(split, nm)] if rule == "B" else None, radiological, rule)
                bx.append(b); fell += len(f)
            cov[(split, rule)] = coverage(masks, bx)
            boxes_all[(split, rule)] = bx
            if rule == "B":
                res.setdefault("ruleB_fallback_sides", {})[split] = fell

    # ---- grid on both splits
    grid = []
    for split, (names, y, _, masks) in data.items():
        msum = masks.sum((1, 2))
        for rule in ("A", "B"):
            inter, area = cov[(split, rule)]
            for mode in ("zone", "mass"):
                for tau in TAUS:
                    m = metrics(involve(inter, area, msum, tau, mode), y)
                    grid.append({"split": split, "rule": rule, "mode": mode, "tau": tau,
                                 "exact": m["exact"], "jaccard": m["jaccard"], "min_kappa": m["min_kappa"]})
    g = pd.DataFrame(grid)
    g.to_csv(OUT / "rule_grid.csv", index=False)
    tr = g[(g.split == "train") & (g["mode"] == "zone")].sort_values("exact", ascending=False)
    best = tr.iloc[0]
    rule, tau = best["rule"], float(best["tau"])
    print("\nTrain grid (primary, zone-normalised), top 8:\n", tr.head(8).to_string(index=False))
    res["selected"] = {"rule": rule, "tau": tau, "train_exact": float(best["exact"])}

    # ---- frozen rule on Test
    names, y, ncap, masks = data["test"]
    msum = masks.sum((1, 2))
    inter, area = cov[("test", rule)]
    pred = involve(inter, area, msum, tau, "zone")
    mt = metrics(pred, y)
    subj = np.array([subject(n) for n in names])
    exact = (pred == y).all(1)
    mt["exact_ci95_cluster"] = cluster_boot(exact, subj)
    mt["n_subjects"] = int(len(np.unique(subj)))
    # majority-class baseline (most common Train zone set applied to Test)
    ytr = data["train"][1]
    keys, counts = np.unique(ytr, axis=0, return_counts=True)
    maj = keys[counts.argmax()]
    mt["majority_baseline_exact"] = float((y == maj).all(1).mean())
    mt["majority_zone_set"] = [z for z, b in zip(ZONES, maj) if b]
    # laterality and count
    side_pred = np.stack([pred[:, :3].any(1), pred[:, 3:].any(1)], 1)
    side_cap = np.stack([y[:, :3].any(1), y[:, 3:].any(1)], 1)
    mt["laterality_agree"] = float((side_pred == side_cap).all(1).mean())
    ncc = []
    for m in masks:
        lab, _ = ndimage.label(m, structure=np.ones((3, 3)))
        ncc.append(int((np.bincount(lab.ravel())[1:] >= 20).sum()))
    ncc = np.minimum(np.array(ncc), 3)
    mt["count_agree_sides"] = float((side_pred.sum(1) == ncap).mean())
    mt["count_agree_caption_sides"] = float((side_cap.sum(1) == ncap).mean())
    mt["count_agree_cc"] = float((ncc == np.minimum(ncap, 3)).mean())
    # failure anatomy: per-zone confusion
    mt["confusion"] = {z: {"cap1_rule0": int((y[:, j] & ~pred[:, j]).sum()),
                           "cap0_rule1": int((~y[:, j] & pred[:, j]).sum())} for j, z in enumerate(ZONES)}
    res["test_frozen_rule"] = mt
    print("\nTest, frozen rule:", json.dumps({k: v for k, v in mt.items() if k not in ("per_zone", "confusion")}, indent=1))
    print("per-zone:", json.dumps(mt["per_zone"], indent=1))
    pd.DataFrame({"image": names, "subject": subj, **{f"cap_{z}": y[:, j] for j, z in enumerate(ZONES)},
                  **{f"rule_{z}": pred[:, j] for j, z in enumerate(ZONES)}, "exact": exact}
                 ).to_parquet(OUT / "test_frozen_rule.parquet")
    # best Test cell (context only: what an oracle-chosen tau would give)
    te = g[(g.split == "test") & (g["mode"] == "zone")].sort_values("exact", ascending=False).iloc[0]
    res["test_best_cell_context_only"] = te.to_dict()

    # ---- classifier upper bound
    X = {}
    for split, (names, y, _, masks) in data.items():
        ia, aa = cov[(split, "A")]; ib, ab = cov[(split, "B")]
        X[split] = features(masks, ia, aa, ib, ab, boxes_all[(split, "B")])
    Xtr, Ytr = X["train"], data["train"][1]
    oof = np.zeros_like(Ytr)
    for f_tr, f_va in KFold(5, shuffle=True, random_state=0).split(Xtr):
        for j in range(6):
            c = HistGradientBoostingClassifier(random_state=0).fit(Xtr[f_tr], Ytr[f_tr, j])
            oof[f_va, j] = c.predict(Xtr[f_va])
    cv = metrics(oof.astype(bool), Ytr)
    pte = np.zeros_like(data["test"][1])
    for j in range(6):
        c = HistGradientBoostingClassifier(random_state=0).fit(Xtr, Ytr[:, j])
        pte[:, j] = c.predict(X["test"])
    ct = metrics(pte.astype(bool), data["test"][1])
    ct["exact_ci95_cluster"] = cluster_boot((pte.astype(bool) == data["test"][1]).all(1), subj)
    res["classifier"] = {"n_features": int(Xtr.shape[1]), "train_cv5": cv, "test": ct}
    print(f"\nclassifier: {Xtr.shape[1]} features; train 5-fold exact {cv['exact']:.3f} min-kappa {cv['min_kappa']:.3f};"
          f" test exact {ct['exact']:.3f} CI {ct['exact_ci95_cluster']} min-kappa {ct['min_kappa']:.3f}")
    print("classifier test per-zone kappa:", {z: round(v["kappa"], 3) for z, v in ct["per_zone"].items()})

    (OUT / "derivability.json").write_text(json.dumps(res, indent=1, default=float))
    print("\nwrote", OUT / "derivability.json")


if __name__ == "__main__":
    main()
