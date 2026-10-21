"""Counts and small statistics that the manuscript would otherwise print as typed literals.

Each value is computed from the released caption files, the reference masks or the per-image score tables, and
written to paper/data/counts.json; paper_numbers.py turns them into macros and asserts each against the literal it replaces.

  BUSI: test lesion captions naming the diagnosis (and that the word matches the dataset label in every case);
        training rows with the lesion-free caption (and that they are exactly the empty masks);
        lesion-free test evaluations of the Mismatched (brt_shuffled) models, and those that the matched caption
        turns from an empty prediction into a predicted lesion (per-image text gain -100).
  Quantiser check (Section 3.2, Fig. 2): the selection of paper/scripts/plots.py fig_generation, single-lesion captions
        of the five caption files, against rule (1).
  QaTa-COV19 (Appendix E, post hoc): Spearman rank correlation between the number of named zones and mask area on
        the test split.

    python paper/scripts/counts.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from extentprobe.caption_leak_score import frame
from extentprobe.conditions_paraphrase import qata_parse

PAPER = Path(__file__).resolve().parents[1]
from extentprobe.paths import MEDCLIPSEG_DATA, SCORES as INDEX

QATA = MEDCLIPSEG_DATA / "Covid19"


def busi() -> dict:
    te = frame("BUSI", "Test", "Prompts_Folder", "Test_text_original")
    les = te[te.area > 0]
    word = les.Description.str.extract(r"\b(benign|malignant)\b")[0]
    label = les.Image.str.extract(r"_(benign|malignant|normal)")[0]
    named = word.notna()
    tr = frame("BUSI", "Train", "Prompts_Folder", "Train_text")
    nolesion = tr.Description.str.strip() == "no tumor in the breast ultrasound image."
    ev, pos = 0, 0
    for s in (1, 2, 3):
        d = pd.read_parquet(INDEX / f"scores_BUSI__BUSI__brt_shuffled_s{s}.parquet")
        e = d[d.n_gt == 0].pivot_table(index="image", columns="condition", values="dsc")
        g = (e["oracle"] - e["null"]) * 100
        ev += len(g)
        pos += int((g <= -99.999).sum())
    va = frame("BUSI", "Val", "Prompts_Folder", "Val_text")
    return {"test_n": int(len(te)), "test_lesion_n": int(len(les)), "test_lesionfree_n": int((te.area == 0).sum()),
            "val_lesion_n": int((va.area > 0).sum()),
            "test_lesion_diag_named": int(named.sum()),
            "diag_word_matches_label": bool((word[named] == label[named]).all()),
            "train_n": int(len(tr)), "train_nolesion_caption": int(nolesion.sum()),
            "train_nolesion_is_empty_mask": bool((nolesion == (tr.area == 0)).all()),
            "brt_shuffled_lesionfree_evals": ev, "brt_shuffled_lesionfree_evals_lesion_predicted": pos}


def quantiser() -> dict:
    sets = [("Kvasir", "Train", "Train_text"), ("ClinicDB", "Train", "Train_text"), ("BKAI", "Train", "Train_text"),
            ("BUSI", "Train", "Train_text"), ("ColonDB", "Test", "Test_text_original")]
    rows = []
    for ds, sp, f in sets:
        d = frame(ds, sp, "Prompts_Folder", f)
        d = d[d.Description.str.match(r"(?i)^\s*one\b") & (d.area > 0)].copy()
        d["w"] = d.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        rows.append(d[["area", "w"]])
    d = pd.concat(rows)
    rule = np.where(d.area < 0.08, "small", np.where(d.area < 0.30, "medium", "large"))
    ok = d.w.to_numpy() == rule
    off = d[~ok]
    dist = np.minimum((off.area - 0.08).abs(), (off.area - 0.30).abs())
    return {"files": [f"{ds}/{f}" for ds, _, f in sets], "single_lesion_captions": int(len(d)),
            "follow_rule": int(ok.sum()), "off_rule": int(len(off)),
            "off_rule_max_distance": float(dist.max()),
            "off_rule_max_distance_ceil3": math.ceil(float(dist.max()) * 1000) / 1000}


def qata_spearman() -> dict:
    caps = pd.read_excel(QATA / "Prompts_Folder/Test_text_original.xlsx")
    nz, area = [], []
    for img, desc in zip(caps["Image"], caps["Description"]):
        p = qata_parse(desc)
        nz.append(sum(len(v) for v in p["lungs"].values()))
        area.append(float((np.array(Image.open(QATA / "Test_Folder/label" / img)) > 0).mean()))
    nz, area = np.array(nz), np.array(area)
    r = spearmanr(nz, area).statistic
    return {"n": int(len(nz)), "spearman_nzones_vs_area": float(r)}


def main() -> None:
    out = {"busi": busi(), "quantiser": quantiser(), "qata": qata_spearman()}
    (PAPER / "data" / "counts.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
