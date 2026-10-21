"""Is MedCLIPSeg's text benefit a ranking signal or only an area selector?

The text benefit Delta_t = DSC(oracle) - DSC(null) is large on every target, and the
attribute ablations put most of it on the size slot. This module separates two
mechanisms:

    (a) ranking          does the caption change which pixels score highest?
    (b) operating point  does it only change how many pixels cross the threshold?

Everything is computed from the cached 30-sample MC mean-probability maps
(data/maps/mc/<target>/medclipseg/<condition>/<image>.npz); no GPU, no new inference,
no caption is re-encoded:

    DSC_best(c)        = max over k of DSC(top-k pixels of p_bar[c])
                         the best any threshold could do on that condition's map,
                         i.e. ranking quality with the operating point removed.

    DSC(c @ area(c'))  = DSC of condition c's map cut at condition c''s area,
                         which transplants only the scalar area between conditions.

Two readings, stated in advance:

  * If DSC_best(oracle) ~= DSC_best(null), the caption adds nothing to the ranking
    and all of Delta_t is threshold placement: the text channel is a scalar.
  * If DSC(null @ area_oracle) ~= DSC(oracle), one number copied from the caption
    reproduces the whole published text benefit without the text.

Scoring follows MedCLIPSeg's own convention (extentprobe/scoring.py): predictions are
nearest-neighbour upsampled to native ground-truth resolution, empty/empty scores 1.0,
and a prediction on an empty ground truth scores 0.0.

Usage: python -m extentprobe.area_channel
Outputs: data/scores/area_channel.parquet and area_channel_summary.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from extentprobe.masks import load_mask
from extentprobe.paths import MAPS, SCORES

MC_ROOT = MAPS / "mc"
INDEX = SCORES
METHOD = "medclipseg"
SIDE = 224
N_PIX = SIDE * SIDE

# Threshold grid for the ranking ceiling: log-spaced pixel counts from 0.02 % of
# the image to 60 % of it, plus the empty prediction. k = 0 matters: BUSI's test
# split contains 13 images with an empty ground truth, which MedCLIPSeg's convention
# scores 1.0 only when the prediction is also empty. Without k = 0 the "best
# threshold" ceiling can fall below the fixed-0.5 score on BUSI, which is
# impossible for a ceiling.
K_GRID = np.concatenate([[0], np.unique(
    np.round(np.geomspace(10, 0.60 * N_PIX, 96)).astype(int))])

PAIRS = [("BUSI", "BUSI"), ("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"),
         ("Kvasir", "CVC300"), ("Kvasir", "BKAI"), ("Kvasir", "ColonDB")]

CONDITIONS = ["oracle", "null", "honest_attrhead", "shuffled",
              "corrupt_1.00", "abl_size", "abl_location",
              # size-channel probes (conditions_size.py); absent ones are skipped
              "x_sizeonly", "x_size_small", "x_size_medium", "x_size_large",
              "x_bare_small", "x_bare_medium", "x_bare_large",
              "x_noun_rock", "x_numeric"]


def dice(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = float(np.logical_and(gt, pred).sum())
    denom = float(gt.sum() + pred.sum())
    return 1.0 if denom == 0 else 2.0 * inter / denom


def dsc_native(pred224: np.ndarray, gt: np.ndarray) -> float:
    """MedCLIPSeg's convention: NN-upsample the 224 prediction to the GT grid."""
    p = pred224.astype(np.uint8)
    if p.shape != gt.shape:
        p = cv2.resize(p, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    p = p.astype(bool)
    if not gt.any() and not p.any():
        return 1.0
    if not gt.any() or not p.any():
        return 0.0
    return dice(gt, p)


def topk(p: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k highest-probability pixels (k clipped to [0, N])."""
    k = int(np.clip(k, 0, p.size))
    if k == 0:
        return np.zeros(p.shape, dtype=bool)
    if k >= p.size:
        return np.ones(p.shape, dtype=bool)
    flat = p.ravel()
    idx = np.argpartition(flat, -k)[-k:]
    out = np.zeros(flat.size, dtype=bool)
    out[idx] = True
    return out.reshape(p.shape)


def per_image(target: str, image: str, mask_name: str) -> dict | None:
    """Every quantity for one image, across every condition present on disk."""
    maps: dict[str, np.ndarray] = {}
    stem = Path(image).stem
    for c in CONDITIONS:
        f = MC_ROOT / target / METHOD / c / f"{stem}.npz"
        if f.exists():
            maps[c] = np.load(f)["p_bar"].astype(np.float32)
    if "oracle" not in maps or "null" not in maps:
        return None

    gt = load_mask(target, mask_name, "Test")
    row: dict = {"dataset": target, "image": image,
                 "gt_area_frac": float(gt.mean())}

    # area of the GT expressed on the 224 grid, which is where thresholding happens
    gt224 = cv2.resize(gt.astype(np.uint8), (SIDE, SIDE),
                       interpolation=cv2.INTER_NEAREST).astype(bool)
    row["k_gt"] = int(gt224.sum())

    # own operating point (threshold 0.5) and own area, per condition
    for c, p in maps.items():
        own = p > 0.5
        row[f"dsc_own__{c}"] = dsc_native(own, gt)
        row[f"k_own__{c}"] = int(own.sum())

    # ranking ceiling: the best DSC any threshold could reach on this map
    for c, p in maps.items():
        order = np.argsort(p.ravel())[::-1]
        best, best_k = -1.0, 0
        cum = np.zeros(p.size, dtype=bool)
        prev = 0
        for k in K_GRID:
            cum[order[prev:int(k)]] = True
            prev = int(k)
            d = dsc_native(cum.reshape(p.shape), gt)
            if d > best:
                best, best_k = d, int(k)
        row[f"dsc_best__{c}"] = best
        row[f"k_best__{c}"] = best_k

    # area transplants: cut condition c's map at condition c''s area
    for c in maps:
        for src in maps:
            if c == src:
                continue
            row[f"dsc_{c}__at_k_{src}"] = dsc_native(topk(maps[c], row[f"k_own__{src}"]), gt)
        row[f"dsc_{c}__at_k_gt"] = dsc_native(topk(maps[c], row["k_gt"]), gt)

    # rank agreement between the oracle map and the null map (does text re-order?)
    a, b = maps["oracle"].ravel(), maps["null"].ravel()
    sub = np.random.default_rng(0).choice(a.size, 8000, replace=False)
    ra = pd.Series(a[sub]).rank().to_numpy()
    rb = pd.Series(b[sub]).rank().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.corrcoef(ra, rb)[0, 1]
    # a map that is constant over the subsample has no rank order to compare
    row["spearman_oracle_null"] = float(rho) if np.isfinite(rho) else np.nan
    return row


def run_pair(args) -> pd.DataFrame:
    source, target = args
    scores = pd.read_parquet(INDEX / f"scores_{source}__{target}.parquet")
    pairs = (scores[scores["condition"] == "oracle"][["image", "mask"]]
             .drop_duplicates().to_dict(orient="records"))
    rows = []
    for r in pairs:
        out = per_image(target, str(r["image"]), str(r["mask"]))
        if out is not None:
            out["source"] = source
            rows.append(out)
    df = pd.DataFrame(rows)
    print(f"{source}->{target}: {len(df)} images", flush=True)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(INDEX / "area_channel.parquet"))
    args = ap.parse_args()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = list(ex.map(run_pair, PAIRS))
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out}  ({len(df)} rows)")

    # headline table
    summary = {}
    for (src, tgt), g in df.groupby(["source", "dataset"]):
        d = {}
        for c in CONDITIONS:
            if f"dsc_own__{c}" not in g:
                continue
            d[f"own__{c}"] = float(g[f"dsc_own__{c}"].mean())
            d[f"best__{c}"] = float(g[f"dsc_best__{c}"].mean())
        for key in ("dsc_null__at_k_oracle", "dsc_null__at_k_gt",
                    "dsc_oracle__at_k_null", "dsc_null__at_k_honest_attrhead",
                    "dsc_oracle__at_k_gt"):
            if key in g:
                d[key] = float(g[key].mean())
        d["spearman_oracle_null"] = float(g["spearman_oracle_null"].mean(skipna=True))
        d["n"] = int(len(g))
        summary[f"{src}->{tgt}"] = d
    (INDEX / "area_channel_summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n{'pair':18s} {'own_null':>9s} {'own_orac':>9s} {'D_t':>7s} "
          f"{'best_null':>10s} {'best_orac':>10s} {'D_best':>7s} "
          f"{'null@k_or':>10s} {'null@k_gt':>10s} {'rho':>6s}")
    for k, d in summary.items():
        dt = d["own__oracle"] - d["own__null"]
        db = d["best__oracle"] - d["best__null"]
        print(f"{k:18s} {d['own__null']*100:9.2f} {d['own__oracle']*100:9.2f} "
              f"{dt*100:7.2f} {d['best__null']*100:10.2f} {d['best__oracle']*100:10.2f} "
              f"{db*100:7.2f} {d['dsc_null__at_k_oracle']*100:10.2f} "
              f"{d['dsc_null__at_k_gt']*100:10.2f} {d['spearman_oracle_null']:6.3f}")


if __name__ == "__main__":
    main()
