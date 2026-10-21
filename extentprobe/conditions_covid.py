"""Forced-extent and cross-modality scale probes for QaTa-COV19.

On QaTa-COV19 the lobe-involvement clause is the working content of the caption:
ablating it costs 10.57 of the 12.74 DSC of per-image text benefit (83 %), it is
a three-level quantiser of lesion area (median ground-truth pixels
2731 / 7339 / 10416), and it supplies 64 % of the model's area-fixing power.
Count and laterality cost 1.8 % and 1.4 % and are inert.

This module builds the probes the polyp targets already have, so the same
analyses can run on a second modality:

  x_lobe_<k>      the dominant bilateral frame with the lobe clause forced to a
                  phrase naming k lung thirds: an ordered extent ladder
                  (1, 2, 4, 6) in place of the three-level `x_sizeonly_<w>`
                  ladder. k=1 "the lower right lung", k=6 "all left lung and all
                  right lung"; these are the two most common real phrases, so
                  no string here is out of distribution.

  x_cxr_<w>       the same medical frame with the lobe clause replaced by the
                  polyp size vocabulary ("a small portion of the lungs"). Asks
                  whether the lexical scale axis measured on polyps operates
                  inside a chest X-ray caption.

  x_bare_<w>      "a <w> region in the image.", the polyp bare probe verbatim,
                  with no pulmonary vocabulary. If this moves predicted area on
                  CXR in the same direction, the scale axis is shared rather
                  than per-dataset vocabulary. This is the strongest form of the
                  cross-modality claim and the one most likely to fail, so it is
                  used unchanged rather than adapted.

  x_word_<w>      `tiny` / `huge`, outside the training vocabulary of both
                  modalities, in the same bare frame.

  x_gib_1         "a zlorb region in the image.", the nonsense-word control
                  (0.99x the null prompt's area on every polyp target).

  x_neg_large     "a region that is not large in the image.", the negation test
                  on CXR.

All strings were fixed before any Covid19 probe was run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from extentprobe.paths import CAPTIONS

CAPTION_ROOT = CAPTIONS
DATASET = "Covid19"

# The bilateral frame carries 1560/2113 of the real captions; count and
# laterality are measured to be inert, so holding them fixed costs nothing.
FRAME = "Bilateral pulmonary infection involving two regions with involvement of {}"

LOBE = {
    "1": "the lower right lung",
    "2": "the lower left lung and the lower right lung",
    "4": "the middle lower left lung and the middle lower right lung",
    "6": "all left lung and all right lung",
}
CXR_WORD = {
    "small": "a small portion of the lungs",
    "medium": "a medium portion of the lungs",
    "large": "a large portion of the lungs",
}
BARE = {
    "x_bare_small": "a small region in the image.",
    "x_bare_medium": "a medium region in the image.",
    "x_bare_large": "a large region in the image.",
    "x_word_tiny": "a tiny region in the image.",
    "x_word_huge": "a huge region in the image.",
    "x_gib_1": "a zlorb region in the image.",
    "x_neg_large": "a region that is not large in the image.",
    "x_neg_small": "a region that is not small in the image.",
}


def build() -> dict[str, str]:
    """condition name -> the single fixed caption every image receives."""
    conds = {f"x_lobe_{k}": FRAME.format(v) for k, v in LOBE.items()}
    conds |= {f"x_cxr_{w}": FRAME.format(v) for w, v in CXR_WORD.items()}
    conds |= dict(BARE)
    return conds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = CAPTION_ROOT / DATASET
    rows = [json.loads(l) for l in (root / "oracle.jsonl").open()]
    conds = build()
    for name, text in conds.items():
        out = root / f"{name}.jsonl"
        print(f"{name:16s} n={len(rows):5d}  {text}")
        if args.dry_run:
            continue
        with out.open("w") as f:
            for r in rows:
                f.write(json.dumps({**r, "Description": text}) + "\n")
    if not args.dry_run:
        print(f"\nwrote {len(conds)} condition files to {root}")


if __name__ == "__main__":
    main()
