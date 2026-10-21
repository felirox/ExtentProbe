"""Caption files for two robustness checks (A4 and A5 in `robustness_checks.py`).

A4  data/captions/<polyp target>/honest_B_eq1.jsonl: the image-only describer's predicted
    area (`data/scores/honest_describer_b.parquet`, column a_hat, unchanged) cut at the
    paper's Eq. (1) thresholds 0.08 / 0.30 instead of the Kvasir training-split terciles.
    Rendering is identical to `honest_v2_captions.py --from b`; the tercile version is
    regenerated in memory and must reproduce `honest_B.jsonl` exactly (renderer check).
A5  data/captions/BUSI/x_sizeword_only.jsonl (primary) and x_sizeonly_noclass.jsonl
    (secondary), from data/captions/BUSI/x_sizeonly.jsonl: delete benign/malignant and
    '<w>-shaped'; the primary also singularises 'tumors'. The 13 'No tumor' rows are left
    as they are.

    python -m extentprobe.robustness_captions
"""
from __future__ import annotations

import json
import re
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
EQ1 = np.array([0.08, 0.30])


def describer_rows(d: pd.DataFrame, edges: np.ndarray, schema: str) -> list[dict]:
    rows = []
    for r in d.itertuples(index=False):
        word = SIZE_CLASSES[min(level_of(float(r.a_hat), edges), 2)]
        cap = render({"count": int(r.count), "size": word, "location": str(r.loc),
                      "colour": "", "shape": ""}, schema)
        rows.append({"Image": str(r.image), "Ground Truth": str(r.image), "Description": cap})
    return rows


def a4() -> dict:
    b = pd.read_parquet(INDEX / "honest_describer_b.parquet")
    terc = np.array(json.loads((INDEX / "finegrained_bins_fine3.json").read_text())["edges"])
    out = {"edges_eq1": EQ1.tolist(), "edges_tercile": terc.tolist(), "targets": {}}
    for tgt in TARGETS:
        d = b[b["dataset"] == tgt]
        schema = schema_for(tgt)
        # Ground Truth (mask file name) is taken from honest_B.jsonl, which names BKAI's
        # .jpeg masks correctly.
        old = [json.loads(l) for l in (CAPTION_ROOT / tgt / "honest_B.jsonl").read_text().splitlines()]
        gtn = {r["Image"]: r["Ground Truth"] for r in old}
        regen = describer_rows(d, terc, schema)
        assert [(r["Image"], r["Description"]) for r in regen] == \
            [(r["Image"], r["Description"]) for r in old], f"{tgt}: renderer does not reproduce honest_B"
        rows = describer_rows(d, EQ1, schema)
        for r in rows:
            r["Ground Truth"] = gtn[r["Image"]]
        with (CAPTION_ROOT / tgt / "honest_B_eq1.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        pos = d["gt_area"].to_numpy() > 0
        w = lambda a, e: np.array([min(level_of(float(x), e), 2) for x in a])
        acc_eq1 = float((w(d.a_hat, EQ1) == w(d.gt_area, EQ1))[pos].mean() * 100)
        acc_ter = float((w(d.a_hat, terc) == w(d.gt_area, terc))[pos].mean() * 100)
        changed = int(sum(a != b_ for a, b_ in zip(w(d.a_hat, EQ1), w(d.a_hat, terc))))
        cnt = np.bincount(w(d.a_hat, EQ1), minlength=3).tolist()
        out["targets"][tgt] = {"n": len(rows), "n_lesion": int(pos.sum()),
                               "size_word_acc_eq1_vs_eq1_truth": acc_eq1,
                               "size_word_acc_tercile_vs_tercile_truth": acc_ter,
                               "n_word_changed_vs_honest_B": changed,
                               "word_counts_eq1_small_medium_large": cnt}
        print(tgt, out["targets"][tgt], flush=True)
    return out


def a5() -> dict:
    src = CAPTION_ROOT / "BUSI" / "x_sizeonly.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines()]
    cls = re.compile(r"\b(benign|malignant)\s+", re.I)
    shp = re.compile(r"\b[\w-]+-shaped\s+", re.I)
    out, n_cls, n_shp, n_pl = {}, 0, 0, 0
    prim, sec = [], []
    for r in rows:
        c = r["Description"]
        n_cls += bool(cls.search(c)); n_shp += bool(shp.search(c))
        s = re.sub(r"\s{2,}", " ", shp.sub("", cls.sub("", c))).strip()
        p = re.sub(r"\btumors\b", "tumor", s)
        n_pl += p != s
        sec.append({**r, "Description": s}); prim.append({**r, "Description": p})
    for name, rr in (("x_sizeword_only", prim), ("x_sizeonly_noclass", sec)):
        with (CAPTION_ROOT / "BUSI" / f"{name}.jsonl").open("w") as fh:
            for r in rr:
                fh.write(json.dumps(r) + "\n")
    from collections import Counter
    out = {"n": len(rows), "n_with_class_word": n_cls, "n_with_shape_word": n_shp,
           "n_plural_singularised": n_pl,
           "primary_vocab": dict(Counter(r["Description"] for r in prim)),
           "secondary_vocab": dict(Counter(r["Description"] for r in sec))}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    res = {"A4_describer_eq1": a4(), "A5_busi_sizeword": a5()}
    (INDEX / "p1fix_captions.json").write_text(json.dumps(res, indent=1))
    print("wrote", INDEX / "p1fix_captions.json")
