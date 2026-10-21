"""Label-free area rules for a fixed ranking.

The prompt ensemble (prompt_ensemble.py) already ranks pixels about as well as the oracle
caption; what the caption adds beyond that is mainly the area at which the ranking is
cut. Area sources external to the map (the null prompt's own area, a median training
prior, a calibrator on null-map statistics) do not close that gap.

This module takes the area from the map itself. Given a score map `s`, the cut is
chosen from the shape of `s`, with no label and no second model:

  half      |s > 0.5|, the published convention
  otsu      Otsu's threshold on the score histogram
  drop      the steepest descent of the sorted score profile: the k at which the
            derivative of the descending sorted scores is most negative. A
            well-separated object produces one sharp cliff; this finds it without
            knowing how big the object is.
  plateau   the flattest stretch of the area-vs-threshold curve, i.e. the k that is
            most stable to a perturbation of the threshold. `drop` looks for a cliff
            in score, `plateau` for an interval of thresholds that all give the same
            mask.
  agree     the k whose mask best agrees (mean Dice) with the pool members' own
            0.5-masks, so the members vote on the extent rather than on the word.
  grad      the k whose mask boundary sits on the largest mean score gradient,
            the cut that follows the sharpest edge in the map.
  compact   the k maximising mask compactness 4*pi*A/P^2 times the mean score
            inside it: a lesion is roughly blob-shaped, and over-cutting a score
            map produces scattered speckle with a large perimeter.
  gradimg   the same boundary criterion as `grad` but measured on the image
            gradient rather than the score map, so the cut follows an edge in the
            pixels rather than one in the model's output.
  gradcomp  `grad` times the compactness term (sharp and blob-shaped).
  contrast  the k maximising (mean score inside) - (mean score outside), the cut
            that best separates the score distribution.
  gradwin   `grad` restricted to areas within a factor of 4 of the null prompt's
            own area, which bounds the search by the model's unprompted guess
            instead of by the frame size.
  gdrop     the geometric mean of the `grad` and `drop` areas. The two disagree
            (correlation of log k 0.36-0.81) and do best on different targets;
            this tests whether averaging them helps.

Empty predictions. Every rule above cuts at k >= 1, so none can return an empty mask,
while 13 of the 78 BUSI test images are "No tumor" cases whose ground truth is empty
and which score DSC 1.0 only if the prediction is also empty. Without handling, BUSI
falls below its null score because the method cannot predict "no lesion". The gate
is the ensemble's own: if `s > 0.5` is empty, every rule returns empty. This uses no
label.

All rules are label-free. They are reported against `gt` (the cut at the true area)
and `best` (the best threshold), which are upper bounds, and against the oracle caption.

Usage:
    python -m extentprobe.area_rules [--pairs SRC:TGT,...] [--pool c1,c2,...] [--out NAME.parquet]
Outputs: data/scores/<out>.parquet and <out>_summary.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from extentprobe.area_channel import PAIRS, dsc_native, topk
from extentprobe.masks import load_mask
from extentprobe.prompt_ensemble import POOLS, best_dsc
from extentprobe.paths import MAPS, MEDCLIPSEG_DATA, SCORES

MC_ROOT = MAPS / "mc"
INDEX = SCORES
METHOD = "medclipseg"
SIDE = 224
POOL = "p9"
# QaTa-COV19 carries the scale axis in lobe-involvement phrases, not size words,
# so its ensemble is built from the forced-extent ladder plus the same axis
# phrased with scale words inside the medical frame. The `grad` rule was chosen on
# the polyp and breast targets, so QaTa-COV19 tests it on a held-out modality with
# no re-tuning.
COVID_POOL = ["x_lobe_1", "x_lobe_2", "x_lobe_4", "x_lobe_6",
              "x_cxr_small", "x_cxr_medium", "x_cxr_large"]
# Candidate cuts: geometric in area so small objects get the same resolution as
# large ones. Bounded below at 0.1 % and above at 60 % of the frame.
KS = np.unique(np.round(np.geomspace(0.001 * SIDE * SIDE, 0.60 * SIDE * SIDE, 96)).astype(int))


IMG_ROOT = MEDCLIPSEG_DATA


def read_gray(target: str, image: str) -> np.ndarray | None:
    """The test image at map resolution, greyscale float, for `gradimg`."""
    p = IMG_ROOT / target / "Test_Folder" / "img" / image
    if not p.exists():
        return None
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    return cv2.resize(im, (SIDE, SIDE)).astype(np.float32) / 255.0


def _load(target: str, condition: str, stem: str):
    f = MC_ROOT / target / METHOD / condition / f"{stem}.npz"
    return np.load(f) if f.exists() else None


def k_drop(sorted_desc: np.ndarray) -> int:
    """k at the steepest descent of the sorted score profile."""
    v = sorted_desc[KS]
    d = np.gradient(v, KS.astype(float))
    return int(KS[int(np.argmin(d))])


def k_plateau(sorted_desc: np.ndarray) -> int:
    """k whose mask is most stable to a threshold perturbation.

    The area-vs-threshold curve is `KS` against the score at that rank; a
    plateau in area is a stretch where the score barely changes, so the flattest
    relative change in score per decade of area wins.
    """
    v = np.clip(sorted_desc[KS], 1e-6, None)
    dv = np.abs(np.gradient(np.log(v), np.log(KS.astype(float))))
    return int(KS[int(np.argmin(dv))])


def k_grad(s: np.ndarray) -> int:
    """k whose mask boundary sits on the largest mean score gradient."""
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    g = np.sqrt(gx * gx + gy * gy)
    best, bk = -1.0, int(KS[len(KS) // 2])
    for k in KS:
        m = topk(s, int(k)).astype(np.uint8)
        b = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        if not b.any():
            continue
        v = float(g[b].mean())
        if v > best:
            best, bk = v, int(k)
    return bk


def _boundary(m: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT,
                            np.ones((3, 3), np.uint8)).astype(bool)


def _compactness(m: np.ndarray) -> float:
    """4*pi*A/P^2 in [0, 1]; 1 is a disc, near 0 is speckle."""
    a = float(m.sum())
    p = float(_boundary(m).sum())
    return float(4 * np.pi * a / (p * p)) if p > 0 else 0.0


def k_criterion(s: np.ndarray, score, ks=None) -> int:
    """The k in `ks` maximising `score(mask, k)`."""
    best, bk = -np.inf, int(KS[len(KS) // 2])
    for k in (KS if ks is None else ks):
        m = topk(s, int(k))
        v = score(m)
        if np.isfinite(v) and v > best:
            best, bk = v, int(k)
    return bk


def k_agree(s: np.ndarray, members: np.ndarray) -> int:
    """k whose mask has the highest mean Dice with the members' own 0.5-masks."""
    M = members > 0.5
    best, bk = -1.0, int(KS[len(KS) // 2])
    for k in KS:
        m = topk(s, int(k))
        inter = (M & m).reshape(len(M), -1).sum(1)
        denom = M.reshape(len(M), -1).sum(1) + m.sum()
        v = float(np.mean(2 * inter / np.maximum(denom, 1)))
        if v > best:
            best, bk = v, int(k)
    return bk


def k_otsu(s: np.ndarray) -> int:
    q = np.clip((s * 255).astype(np.uint8), 0, 255)
    t, _ = cv2.threshold(q, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int((q > t).sum())


def per_image(target: str, image: str, mask_name: str,
              pool: list[str] | None = None) -> dict | None:
    stem = Path(image).stem
    pool = pool or POOLS[POOL]
    extra_image = read_gray(target, image)
    z_null, z_or = _load(target, "null", stem), _load(target, "oracle", stem)
    zs = [_load(target, c, stem) for c in pool]
    if z_null is None or z_or is None or any(z is None for z in zs):
        return None
    gt = load_mask(target, mask_name, "Test")
    P = np.stack([z["p_bar"].astype(np.float32) for z in zs])
    s = P.mean(0)
    p_null = z_null["p_bar"].astype(np.float32)
    p_or = z_or["p_bar"].astype(np.float32)
    sd = np.sort(s.ravel())[::-1]

    k_half = int((s > 0.5).sum())
    if k_half == 0:
        # the ensemble predicts nothing here; every rule returns an empty mask
        ks = {r: 0 for r in ("half", "otsu", "drop", "plateau", "agree", "grad",
                             "compact", "gradimg", "gradcomp", "contrast",
                             "gradwin", "gdrop")}
    else:
        kd, kg = k_drop(sd), k_grad(s)
        gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
        gmap = np.sqrt(gx * gx + gy * gy)
        img = extra_image if extra_image is not None else s
        ix = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        iy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        imap = np.sqrt(ix * ix + iy * iy)
        tot = float(s.sum())
        n = s.size

        def _grad_of(g):
            def f(m):
                b = _boundary(m)
                return float(g[b].mean()) if b.any() else -np.inf
            return f

        def _compact(m):
            return _compactness(m)

        def _contrast(m):
            k = int(m.sum())
            if k == 0 or k == n:
                return -np.inf
            si = float(s[m].sum())
            return si / k - (tot - si) / (n - k)

        k_null_area = int((p_null > 0.5).sum()) if p_null is not None else k_half
        win = KS[(KS >= max(k_null_area // 4, 1)) & (KS <= max(k_null_area * 4, 2))]
        ks = {"half": k_half, "otsu": k_otsu(s), "drop": kd,
              "plateau": k_plateau(sd), "agree": k_agree(s, P), "grad": kg,
              "compact": k_criterion(s, _compact),
              "gradimg": k_criterion(s, _grad_of(imap)),
              "gradcomp": k_criterion(s, lambda m: _grad_of(gmap)(m) * _compact(m)),
              "contrast": k_criterion(s, _contrast),
              "gradwin": k_criterion(s, _grad_of(gmap), win if len(win) else KS),
              "gdrop": int(round(np.sqrt(max(kd, 1) * max(kg, 1))))}
    ks["gt"] = int(round(gt.mean() * s.size))
    row = {"dataset": target, "image": image, "gt_area": float(gt.mean()),
           "dsc__null": dsc_native(p_null > 0.5, gt),
           "dsc__oracle": dsc_native(p_or > 0.5, gt),
           "best__ens": best_dsc(s, gt)}
    for name, k in ks.items():
        row[f"ens__{name}"] = dsc_native(topk(s, k), gt)
        row[f"k__{name}"] = int(k)
    return row


def run_pair(args) -> pd.DataFrame:
    source, target, pool = args
    scores = pd.read_parquet(INDEX / f"scores_{source}__{target}.parquet")
    pairs = (scores[scores["condition"] == "oracle"][["image", "mask"]]
             .drop_duplicates().to_dict(orient="records"))
    rows = [r for r in (per_image(target, str(p["image"]), str(p["mask"]), pool)
                        for p in pairs) if r is not None]
    for r in rows:
        r["source"] = source
    print(f"{source}->{target}: {len(rows)} images", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--pairs", default="", help="e.g. Covid19:Covid19; default: the six polyp/BUSI pairs")
    ap.add_argument("--pool", default="", help="comma-separated conditions; default: p9")
    ap.add_argument("--out", default="area_rules.parquet")
    args = ap.parse_args()
    pool = args.pool.split(",") if args.pool else POOLS[POOL]
    pairs = ([tuple(x.split(":")) for x in args.pairs.split(",")] if args.pairs
             else list(PAIRS))
    jobs = [(s, t, pool) for s, t in pairs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = [f for f in ex.map(run_pair, jobs) if len(f)]
    df = pd.concat(frames, ignore_index=True)
    out = INDEX / args.out
    df.to_parquet(out, index=False)
    print(f"\nwrote {out} ({len(df)} rows)\n")

    rules = ["half", "otsu", "drop", "plateau", "agree", "grad", "compact",
             "gradimg", "gradcomp", "contrast", "gradwin", "gdrop"]
    summary = {}
    print(f"{'pair':18s} {'null':>7s} {'oracle':>7s} | " +
          " ".join(f"{r:>8s}" for r in rules) + f" | {'gt-area':>8s} {'best':>8s}")
    for (src, tgt), g in df.groupby(["source", "dataset"]):
        print(f"{src}->{tgt:11s} {g['dsc__null'].mean()*100:7.2f} "
              f"{g['dsc__oracle'].mean()*100:7.2f} | " +
              " ".join(f"{g[f'ens__{r}'].mean()*100:8.2f}" for r in rules) +
              f" | {g['ens__gt'].mean()*100:8.2f} {g['best__ens'].mean()*100:8.2f}")
        summary[f"{src}->{tgt}"] = {"n": int(len(g)),
                                    "null": float(g["dsc__null"].mean()),
                                    "oracle": float(g["dsc__oracle"].mean()),
                                    "gt_area_cut": float(g["ens__gt"].mean()),
                                    "best": float(g["best__ens"].mean()),
                                    **{r: float(g[f"ens__{r}"].mean()) for r in rules}}
    (INDEX / f"{Path(args.out).stem}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
