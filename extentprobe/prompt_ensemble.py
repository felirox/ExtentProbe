"""Label-free prompt ensembling: can the caption be replaced by averaging over it?

The mean of the three forced-size maps ranks pixels about as well as the oracle
caption's own map (best-threshold DSC), yet scores clearly worse at the fixed 0.5
threshold. The ranking is already there; only the operating point is wrong.

That is a thresholding problem, not an information problem, and thresholds can be
chosen without labels. Averaging probability maps that disagree pushes the contested
band below 0.5, so `area(mean_m p_m > 0.5)` is systematically smaller than the areas
the members themselves assert. The rule tested here keeps the ensemble's ranking and
takes its area from the members, which needs no label:

    k_memmean   mean over members of |p_m > 0.5|
    k_memmed    median of the same
    k_vote      |majority of members > 0.5|
    k_null      |p_null > 0.5|, the model's unconditioned area
    k_half      |s > 0.5|, the plain ensemble cut

crossed with seven ways to combine the members into a score map `s`, including
rank-averaging (invariant to each member's calibration, which is what differs between
size prompts) and log-odds averaging.

Prompt pools run from the three `x_sizeonly_*` commands out to a 15-term lexical scale
axis: `tiny`/`huge`/`enormous` are outside the training vocabulary but land in the
right order, and the `x_gib_*` controls sit at the null, so a wide pool spans the axis
rather than adding noise. Every pool member is a fixed string known before the test
image is seen: no mask, no describer, no training, no label.

Bounds reported: `best_*` is each score map at its own best threshold (uses labels; an
upper bound on any thresholding rule), and the oracle caption at both thresholds.

Everything is read from the MC map cache (data/maps/mc/); no GPU.

Usage: python -m extentprobe.prompt_ensemble
Outputs: data/scores/prompt_ensemble.parquet and prompt_ensemble_summary.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.area_channel import PAIRS, dsc_native, topk
from extentprobe.masks import load_mask
from extentprobe.paths import MAPS, SCORES

MC_ROOT = MAPS / "mc"
INDEX = SCORES
METHOD = "medclipseg"
SIDE = 224
K_GRID = np.concatenate([[0], np.unique(
    np.round(np.geomspace(10, 0.60 * SIDE * SIDE, 64)).astype(int))])

SIZES = ("small", "medium", "large")
POOLS = {
    # the three commands the quantiser actually emits
    "p3":    [f"x_sizeonly_{w}" for w in SIZES],
    "p3bare": [f"x_bare_{w}" for w in SIZES],
    # same axis, three phrasings each
    "p9":    [f"x_{fam}_{w}" for fam in ("sizeonly", "bare", "size") for w in SIZES],
    # the whole lexical scale axis, ordered small -> large
    "p15":   ["x_bare_small", "x_sizeonly_small", "x_word_tiny", "x_word_minuscule",
              "x_bare_medium", "x_sizeonly_medium", "x_gib_1", "x_gib_2",
              "x_comp_smaller", "x_comp_larger", "x_word_enormous", "x_word_huge",
              "x_bare_large", "x_sizeonly_large", "x_size_large"],
    # the two extremes only -- does the axis need its middle?
    "p2ends": ["x_bare_small", "x_bare_large"],
}
REFS = ("null", "oracle", "shuffled", "honest_attrhead", "x_sizeonly")


def _load(target: str, condition: str, stem: str):
    f = MC_ROOT / target / METHOD / condition / f"{stem}.npz"
    return np.load(f) if f.exists() else None


def best_dsc(p: np.ndarray, gt: np.ndarray) -> float:
    order = np.argsort(p.ravel())[::-1]
    cum = np.zeros(p.size, dtype=bool)
    best, prev = -1.0, 0
    for k in K_GRID:
        cum[order[prev:int(k)]] = True
        prev = int(k)
        best = max(best, dsc_native(cum.reshape(p.shape), gt))
    return best


def combine(P: np.ndarray) -> dict[str, np.ndarray]:
    """Seven score maps from the member probability stack `P` = [M, H, W]."""
    eps = 1e-6
    Pc = np.clip(P, eps, 1 - eps)
    conf = np.abs(2 * P - 1).mean(axis=(1, 2))
    w = conf / max(conf.sum(), 1e-9)
    # rank-average: each member's pixels replaced by their within-map rank, so a
    # member that simply sits at a different operating point cannot dominate.
    R = np.stack([pd.Series(p.ravel()).rank(pct=True).to_numpy().reshape(p.shape)
                  for p in P])
    return {
        "mean":   P.mean(0),
        "wmean":  (P * w[:, None, None]).sum(0),
        "logit":  1 / (1 + np.exp(-np.log(Pc / (1 - Pc)).mean(0))),
        "rank":   R.mean(0),
        "median": np.median(P, axis=0),
        "max":    P.max(0),
        "min":    P.min(0),
    }


def per_image(target: str, image: str, mask_name: str, pools: dict) -> dict | None:
    stem = Path(image).stem
    z_null = _load(target, "null", stem)
    if z_null is None:
        return None
    gt = load_mask(target, mask_name, "Test")
    p_null = z_null["p_bar"].astype(np.float32)
    row: dict = {"dataset": target, "image": image, "gt_area": float(gt.mean())}

    for c in REFS:
        z = _load(target, c, stem)
        if z is None:
            continue
        p = z["p_bar"].astype(np.float32)
        row[f"dsc__{c}"] = dsc_native(p > 0.5, gt)
        row[f"best__{c}"] = best_dsc(p, gt)
        row[f"k__{c}"] = int((p > 0.5).sum())

    k_null = int((p_null > 0.5).sum())
    got = False
    for pool, conds in pools.items():
        zs = [_load(target, c, stem) for c in conds]
        if any(z is None for z in zs):
            continue
        got = True
        P = np.stack([z["p_bar"].astype(np.float32) for z in zs])
        ks = (P > 0.5).reshape(len(P), -1).sum(1)
        k_cands = {
            "half": None,                                    # per score map
            "memmean": int(round(float(ks.mean()))),
            "memmed": int(round(float(np.median(ks)))),
            "vote": int(((P > 0.5).sum(0) > len(P) / 2).sum()),
            "null": k_null,
        }
        row[f"{pool}__k_memmean"] = k_cands["memmean"]
        row[f"{pool}__k_vote"] = k_cands["vote"]
        for name, s in combine(P).items():
            row[f"{pool}__{name}__best"] = best_dsc(s, gt)
            for kname, k in k_cands.items():
                kk = int((s > 0.5).sum()) if k is None else k
                row[f"{pool}__{name}__{kname}"] = dsc_native(topk(s, kk), gt)
    return row if got else None


def run_pair(args) -> pd.DataFrame:
    source, target, pools = args
    scores = pd.read_parquet(INDEX / f"scores_{source}__{target}.parquet")
    pairs = (scores[scores["condition"] == "oracle"][["image", "mask"]]
             .drop_duplicates().to_dict(orient="records"))
    rows = [r for r in (per_image(target, str(p["image"]), str(p["mask"]), pools)
                        for p in pairs) if r is not None]
    for r in rows:
        r["source"] = source
    print(f"{source}->{target}: {len(rows)} images", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pools", default="p3,p3bare,p9,p15,p2ends")
    ap.add_argument("--out", default="prompt_ensemble.parquet")
    args = ap.parse_args()
    pools = {k: POOLS[k] for k in args.pools.split(",")}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        frames = [f for f in ex.map(run_pair, [(s, t, pools) for s, t in PAIRS])
                  if len(f)]
    df = pd.concat(frames, ignore_index=True)
    out = INDEX / args.out
    df.to_parquet(out, index=False)
    print(f"\nwrote {out} ({len(df)} rows)\n")

    combos = list(combine(np.zeros((2, 4, 4), np.float32)).keys())
    ks = ("half", "memmean", "memmed", "vote", "null")
    for pool in pools:
        if f"{pool}__mean__half" not in df:
            continue
        print(f"\n##### pool {pool}: {', '.join(pools[pool])}")
        print(f"{'pair':18s} {'null':>7s} {'oracle':>7s} | " +
              " ".join(f"{c[:6]+'.'+k[:4]:>12s}" for c in combos for k in ks))
        for (src, tgt), g in df.groupby(["source", "dataset"]):
            cells = [f"{g[f'{pool}__{c}__{k}'].mean()*100:12.2f}"
                     if f"{pool}__{c}__{k}" in g else f"{'-':>12s}"
                     for c in combos for k in ks]
            print(f"{src}->{tgt:11s} {g['dsc__null'].mean()*100:7.2f} "
                  f"{g['dsc__oracle'].mean()*100:7.2f} | " + " ".join(cells))
        print(f"{'-- ranking ceilings':18s} {'bnull':>7s} {'borac':>7s} | " +
              " ".join(f"{c[:10]:>12s}" for c in combos))
        for (src, tgt), g in df.groupby(["source", "dataset"]):
            print(f"{src}->{tgt:11s} {g['best__null'].mean()*100:7.2f} "
                  f"{g['best__oracle'].mean()*100:7.2f} | " + " ".join(
                      f"{g[f'{pool}__{c}__best'].mean()*100:12.2f}" for c in combos))

    summary = {}
    for (src, tgt), g in df.groupby(["source", "dataset"]):
        d = {"n": int(len(g))}
        for c in REFS:
            for pre in ("dsc", "best"):
                if f"{pre}__{c}" in g:
                    d[f"{pre}.{c}"] = float(g[f"{pre}__{c}"].mean())
        for pool in pools:
            for c in combos:
                for k in ks + ("best",):
                    col = f"{pool}__{c}__{k}"
                    if col in g:
                        d[f"{pool}.{c}.{k}"] = float(g[col].mean())
        summary[f"{src}->{tgt}"] = d
    (INDEX / f"{Path(args.out).stem}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
