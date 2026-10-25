"""Render ExtentSeg probability maps for a few test images, on CPU.

The ExtentSeg seeds were scored with --no-save-maps, so the architecture figure needs its
own forward pass. Same code path as extentprobe.infer --extent pred (the MedCLIPSeg
dataloader, 30 stochastic passes, the model's own extent estimate).

Needs the ExtentSeg checkpoint ($EXTENTPROBE_CHECKPOINTS/retrain/xs2f_s1/...), the patched
MedCLIPSeg checkout ($MEDCLIPSEG_REPO) and its data folder ($MEDCLIPSEG_DATA). Writes
data/maps/retrained/xs2f_s1/<target>/xs2_pred/, read by fig4_thumbs.py and fig4_tikz.py.

    python paper/scripts/render_xs.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

from extentprobe.infer import extent_bins_of
from extentprobe.mcs import build_loader, build_model, load_config, mc_forward
from render_maps import caption

from extentprobe.paths import CHECKPOINTS, MAPS, MEDCLIPSEG_DATA  # noqa: E402

RT = CHECKPOINTS / "retrain"
OUT = MAPS / "retrained"
IMAGES = [("ClinicDB", "64.png")]                     # the Fig. 4 example
TAG, CONF, SEED = "xs2f_s1", "Kvasir_xs2f", 1
torch.set_num_threads(8)


def main():
    ck = RT / TAG / "Kvasir" / "trained_models" / f"seed{SEED}" / "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth"
    for target in sorted({t for t, _ in IMAGES}):
        cfg = load_config(CONF, output_dir="", seed=666, data_percentage=100,
                          source_dataset="Kvasir", prompt_design="original")
        cfg.DATASET.NAME = target
        cfg.MODEL.DEVICE = "cpu"
        cfg.DATASET.TEST_PATH = f"{MEDCLIPSEG_DATA}/{target}/Test_Folder/"
        model = build_model(cfg, ck)
        rows = [caption(target, "oracle", n) for t, n in IMAGES if t == target]
        for batch in build_loader(cfg, rows, batch_size=len(rows)):
            kb = extent_bins_of(batch["ground_truth_mask"], model.extent_edges.cpu().numpy())
            mc = mc_forward(model, batch["image"], list(batch["text_prompt"]), num_samples=30,
                            seed=20260921, extent_bin=kb, extent_mode="pred")
            p_hat = model.last_p_hat.cpu().numpy()
            for i, n in enumerate(batch["image_name"]):
                d = OUT / TAG / target / "xs2_pred"
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{Path(str(n)).stem}.npz", p_bar=mc.mean_prob[i].astype(np.float16),
                                    p_hat=p_hat[i].astype(np.float32), true_bin=int(kb[i]))
        print(TAG, target, flush=True)


if __name__ == "__main__":
    main()
