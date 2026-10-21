"""Run the caption conditions through RecLMIS, a second segmentation architecture.

RecLMIS is a CNN-transformer hybrid with cross-modal conditioned reconstruction rather
than a CLIPSeg-style decoder on a CLIP backbone. It is MIT-licensed with released
weights, and its text interface is a per-image caption read from an xlsx keyed by mask
filename, so each caption condition is a column swap in that file.

RecLMIS was trained on LViT's released QaTa-COV19 annotations; MedCLIPSeg was trained on
a paraphrase of the same annotations (0/2113 identical strings, 2113/2113 identical
content signatures). The two released models therefore saw the same content in two
wordings, which gives a 2x2 of training wording x test wording:

    train wording         test wording         condition
    LViT original         LViT original        RecLMIS oracle (its own captions)
    LViT original         MedCLIPSeg rewrite   RecLMIS cross-wording
    MedCLIPSeg rewrite    MedCLIPSeg rewrite   MedCLIPSeg oracle (its own captions)
    MedCLIPSeg rewrite    LViT original        MedCLIPSeg cross-wording

RecLMIS on LViT's original text must reproduce the published QaTa-COV19 number before
any other condition is read.

The script runs RecLMIS's test_model.py in the patched checkout at $RECLMIS_REPO (set up
by scripts/setup_reclmis.sh, test session "released"). The patch has two edits, neither
of which changes the model's outputs:
  - nets/transformer/mutihead_attention.py imported fairseq.utils.softmax; fairseq is
    not in RecLMIS's requirements.txt and does not build on recent Python, so that one
    call is inlined (numerically identical).
  - test_model.py optionally writes per-image Dice and IoU to the CSV named by the
    EXTENTPROBE_SCORES_CSV environment variable.
RecLMIS derives the image name by stripping the mask_ prefix that MedCLIPSeg's copy of
QaTa-COV19 keeps on its images; setup_reclmis.sh handles this with links, not a patch.

Usage: python -m extentprobe.reclmis_run --conditions <condition> [...]
Output: data/scores/reclmis_probe.json and per-image CSVs in data/scores/reclmis_scores/
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
from extentprobe.paths import CAPTIONS, RECLMIS_REPO, SCORES as INDEX
from extentprobe.paths import ROOT as REPO_ROOT

ROOT = RECLMIS_REPO
TEST_XLSX = ROOT / "datasets/Covid19/Test_Folder/Test_text.xlsx"
CAPS = CAPTIONS / "Covid19"
OUT = INDEX / "reclmis_probe.json"
PY_BIN = sys.executable

DICE_RE = re.compile(r"dice_pred\s+([0-9.]+)")
IOU_RE = re.compile(r"iou_pred\s+([0-9.]+)")


def write_xlsx(condition: str) -> int:
    rows = [json.loads(l) for l in (CAPS / f"{condition}.jsonl").open()]
    df = pd.DataFrame({"Image": [r["Image"] for r in rows],
                       "Description": [r["Description"] for r in rows]})
    df.to_excel(TEST_XLSX, index=False)
    return len(df)


SCORES = INDEX / "reclmis_scores"


def run_once(condition: str, session: str) -> dict:
    n = write_xlsx(condition)
    SCORES.mkdir(parents=True, exist_ok=True)
    csv = SCORES / f"{condition}.csv"
    import os
    env = {**os.environ, "EXTENTPROBE_SCORES_CSV": str(csv)}
    p = subprocess.run(
        [PY_BIN, "test_model.py", "--cfg_path", "Config_covid19",
         "--test_session", session, "--gpu", "0"],
        cwd=ROOT, capture_output=True, text=True, env=env)
    tail = p.stdout[-4000:] + p.stderr[-2000:]
    dice = DICE_RE.search(tail)
    iou = IOU_RE.search(tail)
    return {"condition": condition, "n": n, "scores_csv": str(csv.relative_to(REPO_ROOT)) if csv.is_relative_to(REPO_ROOT) else str(csv),
            "dice": float(dice.group(1)) * 100 if dice else None,
            "iou": float(iou.group(1)) * 100 if iou else None,
            "returncode": p.returncode,
            "error": None if dice else tail[-800:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--session", default="released")
    args = ap.parse_args()

    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for c in args.conditions:
        r = run_once(c, args.session)
        results[c] = r
        OUT.write_text(json.dumps(results, indent=1))
        print(f"{c:24s} n={r['n']:5d} DSC={r['dice'] if r['dice'] is None else round(r['dice'],2)}"
              f"  IoU={r['iou'] if r['iou'] is None else round(r['iou'],2)}", flush=True)
        if r["error"]:
            print("   ERROR:", r["error"][-300:], flush=True)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
