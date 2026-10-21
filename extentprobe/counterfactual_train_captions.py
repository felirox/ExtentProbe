"""Counterfactual training caption sets for the retraining test (K-RT criteria).

Writes, for one MedCLIPSeg dataset, a sibling of `Prompts_Folder` per training arm
under the MedCLIPSeg data folder, so that MedCLIPSeg's `train.py` can be pointed at
it with `DATASET.TEXT_PROMPT_PATH`:

  Prompts_cf_orig/      identical copy of the released Train/Val captions (reproduction)
  Prompts_cf_nosize/    size word blanked in every training caption (same `ablate` as at inference)
  Prompts_cf_sizeonly/  every slot blanked except size (same `only` as at inference)
  Prompts_cf_shuffled/  captions permuted across images (seed 0), so text carries only the dataset prior
  Prompts_cf_null/      the constant "a medical image", a text-free reference
  Prompts_cf_nolobe/    (Covid19 / QaTa only) every extent word removed (laterality, region
                        count, lobe span) by a whitelist that keeps "pulmonary infection".
                        A whitelist rather than a blacklist because the shipped captions carry
                        about 40 typo variants of the extent words (lowe, midlle, uppper,
                        leflung, ...). On QaTa nothing but extent is left, so every nolobe
                        caption is the same string.

The released `Prompts_Folder` is not modified. The release ships the generated sets in
data/train_captions/, and scripts/setup_medclipseg.sh links them into place.

    python -m extentprobe.counterfactual_train_captions --dataset Kvasir
"""
from __future__ import annotations
import argparse, random, re, shutil
from pathlib import Path
import pandas as pd
from extentprobe.conditions import ablate, NULL_CAPTION
from extentprobe.conditions_only import only
from extentprobe.paths import MEDCLIPSEG_DATA

ROOT = MEDCLIPSEG_DATA
SCHEMA = {"Kvasir": "polyp", "ClinicDB": "polyp", "CVC300": "polyp", "ColonDB": "polyp",
          "BKAI": "polyp", "BUSI": "busi", "Covid19": "qata"}
NOLOBE_KEEP = ("pulmonary", "infection")

def transform(df: pd.DataFrame, arm: str, schema: str, seed: int) -> pd.DataFrame:
    out = df.copy()
    caps = [str(c).strip() for c in out["Description"]]
    if arm == "orig":
        new = caps
    elif arm == "nosize":
        new = [ablate(c, "size", schema) for c in caps]
    elif arm == "sizeonly":
        new = [only(c, "size", schema) for c in caps]
    elif arm == "shuffled":
        rng = random.Random(seed)
        idx = list(range(len(caps)))
        # derangement: no caption stays with its own image
        while True:
            rng.shuffle(idx)
            if all(i != j for i, j in enumerate(idx)):
                break
        new = [caps[j] for j in idx]
    elif arm == "nolobe":
        if schema != "qata":
            raise ValueError("nolobe is defined for the QaTa (Covid19) caption schema only")
        new = [" ".join(w for w in re.findall(r"[a-z]+", c.lower()) if w in NOLOBE_KEEP) or "pulmonary infection"
               for c in caps]
    elif arm == "null":
        new = [NULL_CAPTION] * len(caps)
    else:
        raise ValueError(arm)
    out["Description"] = new
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Kvasir")
    ap.add_argument("--arms", nargs="+", default=["orig", "nosize", "sizeonly", "shuffled", "null"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src = ROOT / a.dataset / "Prompts_Folder"
    schema = SCHEMA[a.dataset]
    for arm in a.arms:
        dst = ROOT / a.dataset / f"Prompts_cf_{arm}"
        dst.mkdir(exist_ok=True)
        for split in ("Train", "Val"):
            df = pd.read_excel(src / f"{split}_text.xlsx")
            t = transform(df, arm, schema, a.seed)
            t.to_excel(dst / f"{split}_text.xlsx", index=False)
            changed = int((t["Description"].str.strip() != df["Description"].astype(str).str.strip()).sum())
            print(f"{a.dataset:8s} {arm:9s} {split:5s} n={len(t):4d} changed={changed:4d}  e.g. {t['Description'].iloc[0]!r}")
        # Test-time captions come from the condition files in data/captions/, not from here.
        shutil.copy(src / "Test_text_original.xlsx", dst / "Test_text_original.xlsx")

if __name__ == "__main__":
    main()
