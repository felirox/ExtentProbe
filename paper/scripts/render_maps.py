"""Render probability maps of retrained models for a few test images, on CPU.

The retrained models were scored without saving maps, so the qualitative retraining
figure needs its own forward passes. Same code path as extentprobe.infer (the MedCLIPSeg
dataloader, 30 stochastic passes, fixed MC seed per image).

Needs the retrained checkpoints ($EXTENTPROBE_CHECKPOINTS/retrain/<run>/...), the patched
MedCLIPSeg checkout ($MEDCLIPSEG_REPO) and its data folder ($MEDCLIPSEG_DATA). Writes
data/maps/retrained/<run>/<target>/<condition>/.

    python paper/scripts/render_maps.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

from extentprobe.conditions import CAPTION_ROOT
from extentprobe.mcs import build_loader, build_model, load_config, mc_forward

from extentprobe.paths import CHECKPOINTS, MAPS, MEDCLIPSEG_DATA  # noqa: E402

RT = CHECKPOINTS / "retrain"
OUT = MAPS / "retrained"
IMAGES = [("ColonDB", "95.png"), ("ColonDB", "310.png")]          # the two Fig. 9 examples
MODELS = ["rt_orig_s1", "rt_sizeonly_s1", "rt_nosize_s1", "rt_null_s1"]
CONDS = ["null", "x_size_small", "x_size_medium", "x_size_large"]
torch.set_num_threads(8)


def caption(target, cond, name):
    for line in open(CAPTION_ROOT / target / f"{cond}.jsonl"):
        r = json.loads(line)
        if r["Image"] == name:
            return r
    raise KeyError(name)


def main():
    for tag in MODELS:
        ck = RT / tag / "Kvasir" / "trained_models" / f"seed{tag[-1]}" / "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth"
        model = None
        for target in sorted({t for t, _ in IMAGES}):
            cfg = load_config(target, output_dir="", seed=666, data_percentage=100,
                              source_dataset="Kvasir", prompt_design="original")
            cfg.MODEL.DEVICE = "cpu"
            cfg.DATASET.TEST_PATH = f"{MEDCLIPSEG_DATA}/{target}/Test_Folder/"
            if model is None:
                model = build_model(cfg, ck)
            for cond in CONDS:
                rows = [caption(target, cond, n) for t, n in IMAGES if t == target]
                loader = build_loader(cfg, rows, batch_size=len(rows))
                for batch in loader:
                    mc = mc_forward(model, batch["image"], list(batch["text_prompt"]),
                                    num_samples=30, seed=20260921)
                    for i, n in enumerate(batch["image_name"]):
                        d = OUT / tag / target / cond
                        d.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(d / f"{Path(str(n)).stem}.npz", p_bar=mc.mean_prob[i].astype(np.float16))
                print(tag, target, cond, flush=True)


if __name__ == "__main__":
    main()
