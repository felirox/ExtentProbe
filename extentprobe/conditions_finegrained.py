"""Fine-grained extent captions: the size slot with more than three levels.

The released captions encode lesion extent in three levels (small / medium / large,
cut at area fractions 0.08 and 0.30). That is a property of the annotation script,
not of the model: the model learns whatever scale axis its training captions define
(K-ZS1, and the cross-modality negative result), and cutting its own output at the
true area beats the three-level caption on 6/6 targets. The quantiser leaves
resolution unused.

This module writes a sibling prompt folder whose only difference from the released
one is that the size slot carries `--bins` ordered levels (default twenty) instead
of three, taken as quantiles of the source training-split area distribution.
Training on it uses only training masks, which are training labels; at test time
the level comes from the extent estimator, never from the test mask.

Two test-time condition files are written per target, for the target splits the
audit uses (shown for the default `fine20`):

    x_fine20_pred   the level implied by the ridge area regressor's prediction
                    (`area_regressor.parquet`, trained on the source training split)
    x_fine20_true   the level implied by the true area; a ceiling, not a method

The level words are ordinary English scale adjectives in rough ascending order.
Their meaning is not relied on: the axis is learned per checkpoint from the caption
distribution (K-ZS1). What matters is that they are distinct, stable single tokens
in an order fixed before training.

    python -m extentprobe.conditions_finegrained --source Kvasir --dry-run

Writes  <MedCLIPSeg data folder>/<source>/Prompts_cf_fine20/{Train,Val}_text.xlsx
            + Test_text_original.xlsx (released, unchanged)
        data/captions/<target>/x_fine20_{pred,true}.jsonl
        data/scores/finegrained_bins_fine20.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.captions import SIZE_WORDS, read_prompts
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.masks import load_mask
from extentprobe.paths import MEDCLIPSEG_DATA, SCORES

MCS_DATA = MEDCLIPSEG_DATA
INDEX = SCORES
N_BINS = 20

# Twenty distinct, common, single-word scale adjectives in ascending order, fixed
# before any training run. The model learns the order, not the dictionary sense.
LEVEL_WORDS = ["minute", "tiny", "miniature", "small", "little", "modest", "slight",
               "moderate", "medium", "average", "fair", "sizable", "biggish", "large",
               "big", "major", "wide", "broad", "huge", "enormous"]
assert len(LEVEL_WORDS) == N_BINS and len(set(LEVEL_WORDS)) == N_BINS


def words_for(n: int) -> list[str]:
    """`n` level words, spread evenly through the fixed ascending list.

    Conditioning a segmenter on a self-predicted three-level size attribute is
    TGANet's (2022) setting. The question here is what resolution buys, measured as
    a gain-versus-levels curve, so level counts differ only in the number of bins:
    same words, same quantile construction, everything else equal."""
    if n == N_BINS:
        return list(LEVEL_WORDS)
    idx = np.linspace(0, N_BINS - 1, n).round().astype(int)
    out = [LEVEL_WORDS[i] for i in idx]
    assert len(set(out)) == n, f"word collision for n={n}: {out}"
    return out

SIZE_RE = re.compile(r"\b(" + "|".join(SIZE_WORDS) + r")\b", re.I)


def areas(dataset: str, split: str, image_ids: list[str]) -> np.ndarray:
    out = []
    for iid in image_ids:
        m = load_mask(dataset, str(iid), split)
        out.append(float(m.sum()) / float(m.size))
    return np.asarray(out)


def fit_edges(train_area: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Quantile edges of the source training-split area distribution. Empty masks keep bin 0."""
    pos = train_area[train_area > 0]
    qs = np.linspace(0, 100, n_bins + 1)[1:-1]
    return np.percentile(pos, qs)


def level_of(area: float, edges: np.ndarray) -> int:
    return 0 if area <= 0 else int(np.searchsorted(edges, area, side="right"))


def relabel(caption: str, level: int, words: list[str] | None = None) -> str:
    """Replace the size slot only; every other slot is untouched."""
    w = (words or LEVEL_WORDS)[level]
    new, n = SIZE_RE.subn(w, str(caption), count=1)
    return new if n else str(caption)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="Kvasir")
    ap.add_argument("--targets", nargs="*",
                    default=["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"])
    ap.add_argument("--bins", type=int, default=N_BINS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    nb, words = args.bins, words_for(args.bins)
    tag = f"fine{nb}"

    tr = read_prompts(args.source, "Train_text")
    tr_area = areas(args.source, "Train", tr["Image"].astype(str).tolist())
    edges = fit_edges(tr_area, nb)
    tr_lvl = [level_of(a, edges) for a in tr_area]
    print(f"{args.source} train n={len(tr)}  empty={int((tr_area<=0).sum())}  "
          f"bins used={len(set(tr_lvl))}/{nb}")
    print("  edges (area fraction):", np.round(edges, 4).tolist())
    for i in (0, 1, 2):
        print(f"  e.g. {str(tr['Description'].iloc[i]).strip()!r}\n"
              f"    -> {relabel(tr['Description'].iloc[i], tr_lvl[i])!r}  "
              f"(area {tr_area[i]:.4f}, level {tr_lvl[i]})")

    out_dir = MCS_DATA / args.source / f"Prompts_cf_{tag}"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        for split, sheet in (("Train", "Train_text"), ("Val", "Val_text")):
            d = read_prompts(args.source, sheet)
            a = areas(args.source, split, d["Image"].astype(str).tolist())
            d = d.copy()
            d["Description"] = [relabel(c, level_of(x, edges), words)
                                for c, x in zip(d["Description"], a)]
            d.to_excel(out_dir / f"{sheet}.xlsx", index=False)
            print(f"  wrote {out_dir / f'{sheet}.xlsx'} ({len(d)} rows)")
        # The released test text, unchanged; test-time interventions are applied by infer.py.
        read_prompts(args.source, "Test_text_original").to_excel(
            out_dir / "Test_text_original.xlsx", index=False)

    # ---- test-time conditions, per target
    reg_path = INDEX / "area_regressor.parquet"
    reg = pd.read_parquet(reg_path) if reg_path.exists() else None
    summary = {"source": args.source, "n_bins": nb, "level_tag": tag, "edges": edges.tolist(),
               "level_words": words, "targets": {}}
    for tgt in args.targets:
        d = read_prompts(tgt, "Test_text_original")
        ids = d["Image"].astype(str).tolist()
        true_a = areas(tgt, "Test", ids)
        rows_true = [{"Image": i, "Ground Truth": g,
                      "Description": relabel(c, level_of(a, edges), words)}
                     for i, g, c, a in zip(ids, d["Ground Truth"], d["Description"], true_a)]
        written = {f"x_{tag}_true": rows_true}
        if reg is not None:
            sub = reg[reg["dataset"] == tgt] if "dataset" in reg else reg
            col = next((c for c in ("a_hat", "area_pred", "pred_area", "area_hat")
                        if c in sub.columns), None)
            if col and len(sub):
                by = dict(zip(sub["image"].astype(str), sub[col].astype(float)))
                miss = [i for i in ids if i not in by]
                if miss:
                    print(f"  ! {tgt}: regressor covers {len(ids)-len(miss)}/{len(ids)}"
                          f" images; x_{tag}_pred skipped")
                else:
                    written[f"x_{tag}_pred"] = [
                        {"Image": i, "Ground Truth": g,
                         "Description": relabel(c, level_of(by[i], edges), words)}
                        for i, g, c in zip(ids, d["Ground Truth"], d["Description"])]
            else:
                print(f"  ! {tgt}: no predicted-area column in {reg_path.name} "
                      f"({list(sub.columns)[:8]}); x_{tag}_pred skipped")
        summary["targets"][tgt] = {"n": len(ids),
                                   "conditions": sorted(written),
                                   "example": written[f"x_{tag}_true"][0]["Description"]}
        if args.dry_run:
            continue
        for name, rows in written.items():
            p = CAPTION_ROOT / tgt / f"{name}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        print(f"  {tgt:9s} wrote {sorted(written)}")

    if not args.dry_run:
        (INDEX / f"finegrained_bins_{tag}.json").write_text(json.dumps(summary, indent=1))
        print(f"\nwrote {INDEX / f'finegrained_bins_{tag}.json'}")


if __name__ == "__main__":
    main()
