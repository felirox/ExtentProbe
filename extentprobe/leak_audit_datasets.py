"""How much of the shipped caption is a deterministic function of the mask?

G0-1 measured mutual information between the caption's LOCATION term and the
mask centroid: 1.4-1.9 bits, p = 1e-4, 7/7 datasets. Part A then showed that
location is causally near-inert (0.6-2.0 DSC) while SIZE carries 4.7-19.0, and
inspection of four test splits showed the size word is a hard three-level
quantiser of the ground-truth area fraction with thresholds at 0.08 and 0.30.

This module makes that a measurement rather than an inspection, over every
split of every dataset whose images and masks are on disk -- train included,
because a leak in the training prompts is a different and larger problem than a
leak in the test prompts, and n is 10x larger there.

For each attribute it fits the simplest decoder that could produce the word
from the mask and reports how well that decoder does:

  size      thresholds on area fraction, fitted by exhaustive search over the
            observed area values; reported as accuracy + the fitted cut points
  number    the count word against the number of connected components
  location  the 3x3 cell of the centroid against the location term (G0-1's
            quantity, recomputed here for comparability)
  shape     the shape word against solidity and elongation, via a 2-feature
            decision stump

A caption attribute that a trivial decoder reproduces from the mask at high
accuracy is not a description; it is the label, re-encoded. The number that
matters for the write-up is per-attribute accuracy against the majority-class
baseline for the same split.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.captions import (MEDCLIPSEG_DATA, parse, schema_for)
from extentprobe.masks import cell_of, load_mask, mask_facts
from extentprobe.paths import SCORES

DATA_ROOT = MEDCLIPSEG_DATA
INDEX = SCORES
SPLIT_PROMPT = {"Train": "Train_text", "Val": "Val_text", "Test": "Test_text_original"}


def available() -> list[tuple[str, str]]:
    out = []
    for ds_dir in sorted(DATA_ROOT.iterdir()):
        if not ds_dir.is_dir():
            continue
        for split, stem in SPLIT_PROMPT.items():
            if (ds_dir / f"{split}_Folder" / "img").is_dir() and \
               (MEDCLIPSEG_DATA / ds_dir.name / "Prompts_Folder" / f"{stem}.xlsx").exists():
                out.append((ds_dir.name, split))
    return out


def fit_thresholds(area: np.ndarray, word: np.ndarray, labels: list[str]) -> dict:
    """Best 2-cut monotone rule mapping area -> an ordered size word."""
    order = [w for w in ("small", "medium", "large") if w in labels]
    if len(order) < 2:
        return {"accuracy": None, "cuts": None, "order": order}
    cand = np.unique(np.round(np.sort(area), 6))
    if cand.size > 400:
        cand = np.quantile(cand, np.linspace(0, 1, 400))
    best = (-1.0, None)
    if len(order) == 2:
        for c in cand:
            pred = np.where(area <= c, order[0], order[1])
            acc = float((pred == word).mean())
            if acc > best[0]:
                best = (acc, (float(c),))
    else:
        for c1, c2 in combinations(cand, 2):
            pred = np.where(area <= c1, order[0],
                            np.where(area <= c2, order[1], order[2]))
            acc = float((pred == word).mean())
            if acc > best[0]:
                best = (acc, (float(c1), float(c2)))
    return {"accuracy": best[0], "cuts": best[1], "order": order}


def run(job) -> dict:
    dataset, split = job
    schema = schema_for(dataset)
    df = pd.read_excel(MEDCLIPSEG_DATA / dataset / "Prompts_Folder"
                       / f"{SPLIT_PROMPT[split]}.xlsx")
    rows = []
    for _, r in df.iterrows():
        mask_name = str(r.get("Ground Truth", r["Image"])).strip()
        try:
            m = load_mask(dataset, mask_name, split)
        except FileNotFoundError:
            continue
        f = mask_facts(m)
        a = parse(str(r["Description"]), schema)
        rows.append({
            "area": f.area_frac, "ncomp": f.n_components,
            "cell": (cell_of(*f.centroid_yx, f.height, f.width)
                     if f.centroid_yx else "none"),
            "solidity": f.solidity, "elong": f.elongation,
            "w_size": a.size, "w_count": a.count, "w_loc": a.location,
            "w_shape": a.shape,
        })
    d = pd.DataFrame(rows)
    out: dict = {"dataset": dataset, "split": split, "schema": schema, "n": int(len(d))}
    if not len(d):
        return out

    s = d.dropna(subset=["w_size"])
    if len(s) > 10:
        out["size"] = fit_thresholds(s["area"].to_numpy(), s["w_size"].to_numpy(),
                                     sorted(s["w_size"].unique()))
        out["size"]["n"] = int(len(s))
        out["size"]["majority"] = float(s["w_size"].value_counts(normalize=True).max())

    c = d.dropna(subset=["w_count"])
    if len(c) > 10:
        out["number"] = {
            "n": int(len(c)),
            "accuracy": float((c["w_count"] == c["ncomp"]).mean()),
            "majority": float(c["w_count"].value_counts(normalize=True).max()),
            "accuracy_capped": float(
                (c["w_count"].clip(upper=3) == c["ncomp"].clip(upper=3)).mean()),
        }

    l = d[d["w_loc"].isin([x for x in d["w_loc"].unique() if x not in ("none",)])]
    l = l[l["w_loc"] != "multi"]
    if len(l) > 10:
        out["location"] = {
            "n": int(len(l)),
            "accuracy": float((l["w_loc"] == l["cell"]).mean()),
            "majority": float(l["w_loc"].value_counts(normalize=True).max()),
        }

    sh = d.dropna(subset=["w_shape", "solidity"])
    if len(sh) > 10 and sh["w_shape"].nunique() > 1:
        from sklearn.tree import DecisionTreeClassifier
        X = sh[["solidity", "elong"]].to_numpy()
        y = sh["w_shape"].to_numpy()
        acc = float(DecisionTreeClassifier(max_depth=3, random_state=0)
                    .fit(X, y).score(X, y))
        out["shape"] = {"n": int(len(sh)), "accuracy_depth3": acc,
                        "majority": float(pd.Series(y).value_counts(normalize=True).max())}
    print(f"{dataset}/{split}: n={out['n']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip", nargs="*", default=["Covid19"],
                    help="datasets to skip (Covid19 is 9k images and freeform)")
    args = ap.parse_args()

    jobs = [j for j in available() if j[0] not in args.skip]
    print(f"{len(jobs)} dataset/split pairs: {jobs}")
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(run, jobs))
    (INDEX / "leak_audit_datasets.json").write_text(json.dumps(results, indent=1))

    print(f"\n{'dataset/split':22s} {'n':>5s} | {'size acc':>9s} {'(maj)':>7s} "
          f"{'cuts':>18s} | {'num acc':>8s} {'(maj)':>7s} | {'loc acc':>8s} {'(maj)':>7s}")
    for r in results:
        sz, nu, lo = r.get("size"), r.get("number"), r.get("location")
        cuts = ("[" + ", ".join(f"{c:.3f}" for c in sz["cuts"]) + "]") \
            if sz and sz.get("cuts") else "-"
        print(f"{r['dataset']+'/'+r['split']:22s} {r['n']:5d} | "
              f"{(sz['accuracy'] if sz else float('nan')):9.3f} "
              f"{(sz['majority'] if sz else float('nan')):7.3f} {cuts:>18s} | "
              f"{(nu['accuracy'] if nu else float('nan')):8.3f} "
              f"{(nu['majority'] if nu else float('nan')):7.3f} | "
              f"{(lo['accuracy'] if lo else float('nan')):8.3f} "
              f"{(lo['majority'] if lo else float('nan')):7.3f}")


if __name__ == "__main__":
    main()
