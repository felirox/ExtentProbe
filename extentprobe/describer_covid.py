"""The annotation-free describer for QaTa-COV19.

Needs a GPU and the trained Covid19 MedCLIPSeg checkpoint (it extracts UniMedCLIP features).

The polyp and breast-ultrasound targets use the attribute-head describer
(`attr_head.py`): linear heads on frozen UniMedCLIP patch tokens, trained on the
source training split's annotations and rendered back into the dataset's caption
template, never reading a test mask. QaTa needs its own version because its
captions name anatomical thirds of each lung rather than a size word.

The lobe clause is an extent quantiser (median ground-truth area 2731 / 7339 /
10416 px across the levels) and the model's response to it is monotone (median
predicted area / null = 1.486, 1.538, 1.736, 3.039 for 1, 2, 4 and 6 involved
thirds). The describer therefore predicts the level, i.e. how many lung thirds the
caption would claim, and renders the canonical phrase for that level inside the
same frame the `x_lobe_k` conditions use:

    Bilateral pulmonary infection involving two regions with involvement of <phrase>

Laterality and count are held at the frame's fixed values because both are inert
on this dataset (1.4 % and 1.8 % of the text benefit), and holding them fixed makes
this condition directly comparable with the `x_lobe_k` ladder, from which it
differs in exactly one slot.

Supervision is the training split's released captions, parsed with the parser in
`conditions_paraphrase.py` (2113/2113 coverage on test). These captions are
themselves derived from the training masks, so this is the same standing as the
polyp describer's training masks; no test-split annotation of any kind is read.

    python -m extentprobe.describer_covid

Writes  data/captions/Covid19/honest_attrhead.jsonl
        data/scores/describer_covid.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from extentprobe.common.gpu_lease import gpu_lease
from extentprobe.common.manifest import RunManifest, proj_dir
from extentprobe.attr_head import CKPT_ROOT, extract_features
from extentprobe.captions import read_prompts
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.conditions_covid import FRAME, LOBE
from extentprobe.conditions_paraphrase import qata_parse
from extentprobe.masks import split_dir
from extentprobe.mcs import build_model, load_config

PROJECT = "honestseg"
DATASET = "Covid19"
LEVELS = [1, 2, 4, 6]            # the four canonical phrases of `conditions_covid`


def level_of(caption: str) -> int:
    """How many lung thirds the released caption claims, snapped to a canonical level."""
    c = qata_parse(caption)
    n = sum(len(v) for v in c["lungs"].values())
    return min(LEVELS, key=lambda k: abs(k - n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    index = proj_dir(PROJECT, "index")
    man = RunManifest(stage="describer_covid", project=PROJECT, out_dir=str(index),
                      seeds={"train": args.seed}, params={"dataset": DATASET})
    ckpt = (CKPT_ROOT / DATASET / "trained_models" / "seed666" /
            "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth")

    with gpu_lease("honestseg.describer_covid") as smi:
        man.params["gpu_at_start"] = smi
        cfg = load_config(DATASET, output_dir="", seed=666, data_percentage=100,
                          source_dataset=DATASET, prompt_design="original")
        model = build_model(cfg, ckpt)

        tr_rows = read_prompts(DATASET, "Train_text").to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(DATASET, "Train")) + "/"
        tr_feats, tr_names = extract_features(model, cfg, tr_rows)
        by_name = {str(r["Image"]): str(r["Description"]) for r in tr_rows}
        y_tr = np.array([LEVELS.index(level_of(by_name[n])) for n in tr_names])

        te_rows = read_prompts(DATASET, "Test_text_original").to_dict(orient="records")
        cfg.DATASET.TEST_PATH = str(split_dir(DATASET, "Test")) + "/"
        te_feats, te_names = extract_features(model, cfg, te_rows)

    mu, sd = tr_feats.mean(0), tr_feats.std(0) + 1e-6
    Xtr = torch.tensor((tr_feats - mu) / sd, dtype=torch.float32)
    Xte = torch.tensor((te_feats - mu) / sd, dtype=torch.float32)
    head = nn.Linear(Xtr.shape[1], len(LEVELS))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    yt = torch.tensor(y_tr)
    for _ in range(args.epochs):
        opt.zero_grad()
        loss = lossf(head(Xtr), yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        tr_acc = float((head(Xtr).argmax(1) == yt).float().mean())
        pred = head(Xte).argmax(1).numpy()

    te_by_name = {str(r["Image"]): r for r in te_rows}
    truth = np.array([LEVELS.index(level_of(str(te_by_name[n]["Description"])))
                      for n in te_names])
    te_acc = float((pred == truth).mean())

    out = CAPTION_ROOT / DATASET / "honest_attrhead.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for n, p in zip(te_names, pred):
            r = te_by_name[n]
            fh.write(json.dumps({"Image": r["Image"], "Ground Truth": r["Ground Truth"],
                                 "Description": FRAME.format(LOBE[str(LEVELS[p])])}) + "\n")

    dist = {LEVELS[i]: int((pred == i).sum()) for i in range(len(LEVELS))}
    truth_dist = {LEVELS[i]: int((truth == i).sum()) for i in range(len(LEVELS))}
    summary = {"dataset": DATASET, "n_train": len(tr_names), "n_test": len(te_names),
               "train_accuracy": tr_acc, "test_level_accuracy": te_acc,
               "predicted_levels": dist, "true_levels": truth_dist,
               "captions": str(out)}
    print(f"train acc {tr_acc:.3f}   test level accuracy {te_acc:.3f}")
    print(f"predicted levels {dist}   true {truth_dist}")
    print(f"wrote {out}")
    (index / "describer_covid.json").write_text(json.dumps(summary, indent=1))
    man.params["result"] = summary
    man.write()


if __name__ == "__main__":
    main()
