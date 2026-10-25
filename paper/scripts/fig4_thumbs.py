"""Thumbnails for the architecture diagram (Fig. 4): one CVC-ClinicDB test image, the
published MedCLIPSeg prediction with its matched caption, and the ExtentSeg prediction
with its own extent estimate (render_xs.py), in the paper's overlay convention."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from viz import dice, gt, image, outline_overlay, pmap  # noqa: E402

FIGS = Path(__file__).parent.parent / "figs"
T, N = "ClinicDB", "64.png"                     # the example of Figs. 3 and 5; no scanner text


def save(a, name):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(FIGS / name)


g = gt(T, N)
im = image(T, N, side=224)
save(image(T, N, side=448), "thumb4_image.png")
for cond, tag, name in (("oracle", None, "thumb4_published.png"), ("xs2_pred", "xs2f_s1", "thumb4_extentseg.png")):
    p = pmap(T, N, cond, tag) > 0.5
    save(outline_overlay(im, p, g), name)
    print(name, f"Dice {dice(p, g):.1f}")
