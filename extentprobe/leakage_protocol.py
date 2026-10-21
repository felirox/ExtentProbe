"""The leakage protocol: one table that any text-guided segmenter can be run through.

A text gain is usually reported as "text improves DSC by X" against a null prompt. That
number mixes two things, which this script separates for every model we can run, using
three caption conditions and two ablations:

    null        no caption; the floor the published gain is quoted against
    shuffled    another image's real caption: same distribution and wording,
                no information about this image
    oracle      the released caption for this image

    L = (shuffled - null) / (oracle - null)      the leakage coefficient

L is the fraction of the published gain that any well-formed in-distribution sentence
supplies, i.e. a dataset-level prior rather than language grounding; 1 - L is what the
caption says about this particular image. Of that remainder we ask how much is a single
quantised mask statistic (the size word, or the lobe-extent phrase on QaTa-COV19):

    sufficiency  (extent-only caption - null)  / (oracle - null)
    necessity    (oracle - extent-ablated)     / (oracle - null)

Every figure is a paired bootstrap over images (10 000 resamples, seed 0); ratios
resample numerator and denominator jointly, since the same images index both.

Usage:
    python -m extentprobe.leakage_protocol --models "MedCLIPSeg " RecLMIS
    python -m extentprobe.leakage_protocol --models RecLMIS --md-out -

The first command reproduces data/scores/leakage_protocol.json, which covers the
published checkpoints only (the trailing space in "MedCLIPSeg " excludes the
retrained MedCLIPSeg models). Without --models, retrained models found in data/scores/
are included as well.

Outputs: data/scores/leakage_protocol.{md,json}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
NBOOT = 10000
SEED = 0

# The first condition present is used. Extent is the size word (polyp, breast US) or
# the lobe-extent phrase (chest X-ray); `_lvit` conditions use the wording of RecLMIS's
# own training captions.
SUFFICIENCY = ["x_sizeonly", "x_lobeonly_lvit", "x_lobeonly"]
NECESSITY = ["abl_size", "x_abllobe_lvit", "x_abllobe"]

MEDCLIPSEG_PAIRS = [("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"), ("Kvasir", "CVC300"),
                    ("Kvasir", "BKAI"), ("Kvasir", "ColonDB"), ("BUSI", "BUSI"),
                    ("Covid19", "Covid19")]


def boot_ratio(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(num), (NBOOT, len(num)))
    s = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_mean(d: np.ndarray, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def first_present(w: pd.DataFrame, names: list[str]) -> str | None:
    for n in names:
        if n in w.columns and w[n].notna().any():
            return n
    return None


def profile(w: pd.DataFrame, rng, reference: str = "oracle") -> dict | None:
    """The leakage profile of one model on one split. `w` is images x conditions."""
    if reference not in w or "null" not in w:
        return None
    w = w.dropna(subset=[reference, "null"])
    ref = w[reference].to_numpy() * 100
    nul = w["null"].to_numpy() * 100
    den = ref - nul
    r: dict = {"n": int(len(w)), "reference": reference,
               "null": float(nul.mean()), reference: float(ref.mean())}
    g, glo, ghi = boot_mean(den, rng)
    r["published_gain"] = {"delta": g, "ci": [glo, ghi]}

    if "shuffled" in w:
        sh = w["shuffled"].to_numpy() * 100
        r["shuffled"] = float(sh.mean())
        L, lo, hi = boot_ratio(sh - nul, den, rng)
        r["L"] = {"value": L, "ci": [lo, hi]}

    s_arm = first_present(w, SUFFICIENCY)
    if s_arm:
        v, lo, hi = boot_ratio(w[s_arm].to_numpy() * 100 - nul, den, rng)
        r["extent_sufficiency"] = {"arm": s_arm, "value": v, "ci": [lo, hi],
                                   "dsc": float(w[s_arm].mean()) * 100}
    n_arm = first_present(w, NECESSITY)
    if n_arm:
        v, lo, hi = boot_ratio(ref - w[n_arm].to_numpy() * 100, den, rng)
        r["extent_necessity"] = {"arm": n_arm, "value": v, "ci": [lo, hi],
                                 "dsc": float(w[n_arm].mean()) * 100}
    return r


# ------------------------------------------------------------------ model readers

def medclipseg_released() -> dict[str, pd.DataFrame]:
    out = {}
    for src, tgt in MEDCLIPSEG_PAIRS:
        f = INDEX / f"scores_{src}__{tgt}.parquet"
        if f.exists():
            d = pd.read_parquet(f)
            out[f"MedCLIPSeg {src}->{tgt}"] = d.pivot_table(
                index="image", columns="condition", values="dsc", aggfunc="first")
    return out


def medclipseg_retrained() -> dict[str, pd.DataFrame]:
    """Counterfactually retrained models, pooled over the five polyp targets."""
    tags: dict[str, list[pd.DataFrame]] = {}
    for f in sorted(INDEX.glob("scores_Kvasir__*__rt_*.parquet")):
        tag = f.stem.split("__")[-1]
        d = pd.read_parquet(f)
        d["image"] = f.stem.split("__")[1] + "/" + d["image"].astype(str)
        tags.setdefault(tag, []).append(d)
    return {f"MedCLIPSeg[{t}] Kvasir->polyp(5)":
            pd.concat(v, ignore_index=True).pivot_table(
                index="image", columns="condition", values="dsc", aggfunc="first")
            for t, v in tags.items()}


def reclmis() -> dict[str, pd.DataFrame]:
    d = INDEX / "reclmis_scores"
    if not d.exists():
        return {}
    frames = []
    for f in sorted(d.glob("*.csv")):
        x = pd.read_csv(f)
        x["condition"] = f.stem
        frames.append(x)
    if not frames:
        return {}
    w = pd.concat(frames, ignore_index=True).pivot_table(
        index="image", columns="condition", values="dice", aggfunc="first")
    return {"RecLMIS Covid19->Covid19": w}


def fmt(x: dict | None, pct: bool = True) -> str:
    if x is None:
        return "—"
    v, (lo, hi) = x["value"], x["ci"]
    s = 100 if pct else 1
    return f"{v*s:.1f} [{lo*s:.1f}, {hi*s:.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None,
                    help="substring filter on the model label")
    ap.add_argument("--md-out", default=str(INDEX / "leakage_protocol.md"),
                    help="'-' for stdout only")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    sheets: dict[str, pd.DataFrame] = {}
    sheets.update(medclipseg_released())
    sheets.update(medclipseg_retrained())
    sheets.update(reclmis())
    if args.models:
        sheets = {k: v for k, v in sheets.items()
                  if any(m.lower() in k.lower() for m in args.models)}
    if not sheets:
        raise SystemExit("no scored models found")

    rows, out = [], {}
    for label, w in sheets.items():
        # Each model is measured against captions in the wording it was trained on.
        # RecLMIS was trained on LViT's annotations, so its reference is
        # `x_lvit_original` and `oracle` (MedCLIPSeg's rewrite) is its cross-wording
        # condition. MedCLIPSeg is the mirror case: its reference stays `oracle` even
        # though it also has an `x_lvit_original` column, so the choice is keyed on
        # the model, not on which columns exist.
        ref = ("x_lvit_original" if label.startswith("RecLMIS")
               and "x_lvit_original" in w.columns else "oracle")
        p = profile(w, rng, reference=ref)
        if p is None:
            continue
        out[label] = p
        rows.append({
            "model": label, "n": p["n"], "ref": ref,
            "null": f"{p['null']:.2f}", "shuffled": f"{p.get('shuffled', float('nan')):.2f}",
            "oracle": f"{p[ref]:.2f}",
            "published gain": f"{p['published_gain']['delta']:+.2f}",
            "L (prior %)": fmt(p.get("L")),
            "extent sufficiency %": fmt(p.get("extent_sufficiency")),
            "extent necessity %": fmt(p.get("extent_necessity")),
        })

    t = pd.DataFrame(rows)
    md = ["# Leakage protocol — null / shuffled / oracle triad",
          "",
          "`L` = (shuffled − null) / (oracle − null): the share of the published text",
          "gain that a caption belonging to a *different image* already supplies.",
          "Extent = the size word (polyp, breast US) or the lobe-extent phrase (CXR).",
          "Sufficiency = extent alone vs null; necessity = cost of removing extent.",
          "All figures are % of the published gain, paired bootstrap 10 000, seed 0.",
          "",
          t.to_markdown(index=False)]
    text = "\n".join(md)
    print(text)
    (INDEX / "leakage_protocol.json").write_text(json.dumps(out, indent=1, default=float))
    if args.md_out != "-":
        Path(args.md_out).write_text(text + "\n")
        print(f"\nwrote {args.md_out} and {INDEX / 'leakage_protocol.json'}")


if __name__ == "__main__":
    main()
