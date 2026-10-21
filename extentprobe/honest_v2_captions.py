"""Image-only describer captions for the released model: `honest_v2` and `honest_B`.

`honest_attrhead` (attr_head.py) is the released checkpoint's three-level
self-described caption, but its image features were extracted with the test caption in
the forward pass, and `estimator_leak_check.py` shows that the caption's size word
reaches the features (3-bin accuracy 90/79/98/90/94 with the caption vs 84/67/97/76/87
without). `honest_attrhead` is therefore caption-assisted. `extent_estimator_v2.py`
removes this for the fine-grained retrained models (`x_fineN_hv2`); this module does
the same for the released model, the one the paper's main comparison (image-only
describer vs the caption written from the test mask) is about.

Nothing here reads an image or a mask. With the default `--from v2` it reads
`data/scores/extent_estimator_v2.parquet` (per test image: `a_selected` from the frozen
vision tower, `loc`, `count`); with `--from b` it reads
`data/scores/honest_describer_b.parquet` (`honest_describer_b.py`: released model,
constant caption, cross-validated count and location heads) and writes `honest_B`.
Either way it renders the released three-level vocabulary small / medium / large with
the same cuts `attr_head.py` used: tertiles of the positive Kvasir training-split areas,
which are exactly the `fine3` edges (`finegrained_bins_fine3.json`;
`fit_edges(n_bins=3)` takes the 33.3 / 66.7 percentiles). Colour and shape are
dropped, as in every describer. Output goes to `data/captions/<target>/<condition>.jsonl`
for the five polyp targets and is scored on the released Kvasir checkpoint with
`infer.py --conditions honest_v2` (or `honest_B`).

The summary is descriptive only: per-target size-word accuracy against the test mask
under the same cuts, and agreement with `honest_attrhead`'s size word.

    python -m extentprobe.honest_v2_captions [--from b]
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.attr_head import SIZE_CLASSES
from extentprobe.captions import schema_for
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.conditions_finegrained import level_of
from extentprobe.describers import render
from extentprobe.paths import SCORES

INDEX = SCORES
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI"]


def main() -> None:
    # `--from b` renders from honest_describer_b.py and writes `honest_B`; the default
    # renders from extent_estimator_v2 and writes `honest_v2`. B exists because v2's
    # count head overfits (it says "two" on 30-80 % of one-polyp test images).
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--from", dest="src", choices=["v2", "b"], default="v2")
    src = ap.parse_args().src
    if src == "b":
        v2 = pd.read_parquet(INDEX / "honest_describer_b.parquet").rename(columns={"a_hat": "a_selected"})
        cond = "honest_B"
    else:
        v2 = pd.read_parquet(INDEX / "extent_estimator_v2.parquet")
        cond = "honest_v2"
    edges = np.array(json.loads((INDEX / "finegrained_bins_fine3.json").read_text())["edges"])
    assert len(edges) == 2, edges
    summ = {"edges": edges.tolist(), "size_words": SIZE_CLASSES, "targets": {}}
    for tgt in TARGETS:
        d = v2[v2["dataset"] == tgt]
        if d.empty:
            print(f"{tgt}: no v2 rows; skipped")
            continue
        schema = schema_for(tgt)
        old = {}
        p_old = CAPTION_ROOT / tgt / "honest_attrhead.jsonl"
        if p_old.exists():
            for line in p_old.read_text().splitlines():
                r = json.loads(line)
                old[str(r["Image"])] = str(r["Description"])
        rows, hit, agree = [], [], []
        for r in d.itertuples(index=False):
            lvl = level_of(float(r.a_selected), edges)
            word = SIZE_CLASSES[min(lvl, 2)]
            true_word = SIZE_CLASSES[min(level_of(float(r.gt_area), edges), 2)]
            hit.append(word == true_word)
            cap = render({"count": int(r.count), "size": word, "location": str(r.loc),
                          "colour": "", "shape": ""}, schema)
            if str(r.image) in old:
                agree.append(any(w in old[str(r.image)].split() for w in [word]))
            rows.append({"Image": str(r.image), "Ground Truth": str(r.image), "Description": cap})
        p = CAPTION_ROOT / tgt / f"{cond}.jsonl"
        with p.open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        s = {"n": len(rows), "size_word_acc": float(np.mean(hit) * 100),
             "size_word_agrees_with_attrhead": float(np.mean(agree) * 100) if agree else None,
             "example": rows[0]["Description"]}
        summ["targets"][tgt] = s
        print(f"{tgt:9s} n={len(rows):3d} size-word acc {s['size_word_acc']:5.1f} %  "
              f"agrees with honest_attrhead {s['size_word_agrees_with_attrhead']}  e.g. {rows[0]['Description']!r}",
              flush=True)
    (INDEX / f"{cond}_captions.json").write_text(json.dumps(summ, indent=1))
    print("wrote", INDEX / f"{cond}_captions.json")


if __name__ == "__main__":
    main()
