"""Image-level helpers for the qualitative figures: loading test images, masks and cached
probability maps, and drawing error-coded overlays.

Overlay code, used in every qualitative panel:
    true positive = yellow, false positive = vermillion, false negative = blue
    (Okabe-Ito; separable under deutan/protan/tritan simulation), reference boundary = white.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from extentprobe.paths import MAPS as _MAPS, MEDCLIPSEG_DATA as IMG

MC = _MAPS / "mc"
MAPS = _MAPS / "retrained"      # retrained-model maps from render_maps.py and render_xs.py
SIDE = 224

TP = np.array([240, 228, 66]) / 255
FP = np.array([213, 94, 0]) / 255
FN = np.array([0, 114, 178]) / 255


# Burned-in scanner text (examination date and time, endoscope model and serial, patient-field
# labels, processor settings) is covered by a flat grey box at render time, in the native pixel
# coordinates of the source frame (x0, y0, x1, y1; inclusive-exclusive), before any resizing.
# The source files are not modified. Boxes cover each text block with a margin of about 2% of the
# frame width, checked by viewing 3x crops of the native frame. Anatomical and
# projection labels (BUSI "LT AXILLA"; QaTa-COV19 "D", "AP" and side markers) are not identifiers and
# are left uncovered.
OVERLAY_GREY = (128, 128, 128)          # #808080
OVERLAY_BOXES = {
    # BKAI-IGH (1280 x 959): date and time (top left); scope mode, model EC-760R-V/I and serial
    # (bottom left); shutter and enhancement settings (top right, bottom right)
    "BKAI/fe9959a80703003d2cbbcfa4baf38662.png": [(0, 0, 145, 75), (0, 740, 205, 959),
                                                  (1120, 22, 1280, 110), (1165, 790, 1280, 925)],
    # Kvasir-SEG (622 x 529): date, elapsed time, CVP, G and A fields
    "Kvasir/cju1c8ffau5770835g0g343o8.png": [(0, 136, 150, 245)],
    # Kvasir-SEG (621 x 529): date, elapsed time, CVP, G and A fields
    "Kvasir/cju2rqo702wpx0855fn7d5cxh.png": [(0, 136, 150, 245)],
    # Kvasir-SEG (626 x 547): empty Name/Sex fields, date, time, elapsed time, frame counter
    "Kvasir/cju1cyjb5qtie0993njqne9m3.png": [(0, 80, 125, 368)],
}


def raw_image(target: str, name: str) -> Image.Image:
    """The test frame at native resolution, with burned-in scanner text covered (OVERLAY_BOXES)."""
    im = Image.open(IMG / target / "Test_Folder" / "img" / name).convert("RGB")
    boxes = OVERLAY_BOXES.get(f"{target}/{name}")
    if boxes:
        a = np.array(im)
        for x0, y0, x1, y1 in boxes:
            a[y0:y1, x0:x1] = OVERLAY_GREY
        im = Image.fromarray(a)
    return im


def image(target: str, name: str, side: int = SIDE) -> np.ndarray:
    im = raw_image(target, name).resize((side, side), Image.BILINEAR)
    return np.asarray(im).astype(float) / 255


def gt(target: str, name: str) -> np.ndarray:
    return np.load(MC / target / "medclipseg" / "oracle" / f"{Path(name).stem}.npz")["gt224"] > 0.5


def pmap(target: str, name: str, cond: str, tag: str | None = None) -> np.ndarray:
    root = (MAPS / tag / target) if tag else (MC / target / "medclipseg")
    return np.load(root / cond / f"{Path(name).stem}.npz")["p_bar"].astype(np.float32)


def dice(pred: np.ndarray, g: np.ndarray) -> float:
    s = pred.sum() + g.sum()
    return 100.0 if s == 0 else 200.0 * float((pred & g).sum()) / float(s)


def boundary(m: np.ndarray) -> np.ndarray:
    import cv2
    m8 = m.astype(np.uint8)
    return (cv2.dilate(m8, np.ones((3, 3), np.uint8)) - cv2.erode(m8, np.ones((3, 3), np.uint8))) > 0


PRED = np.array([0, 229, 255]) / 255     # prediction: cyan fill + edge (contrasts with red tissue and grey scans)
REF = np.array([255, 214, 0]) / 255      # reference: yellow contour


def thick_boundary(m: np.ndarray, w: int = 2) -> np.ndarray:
    import cv2
    m8 = m.astype(np.uint8)
    k = np.ones((2 * w + 1, 2 * w + 1), np.uint8)
    return (m8 - cv2.erode(m8, k)) > 0


def outline_overlay(img, pred, g, alpha=0.38, side=448):
    """Prediction as translucent cyan with a solid edge; reference as a yellow contour.
    Upsampled to `side` px so that contours stay crisp at print size."""
    import cv2
    im = cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC)
    P = cv2.resize(pred.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0 if pred is not None else None
    G = cv2.resize(g.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0
    import cv2
    out = np.clip(im, 0, 1).copy()
    halo = lambda b: cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if P is not None:
        out[P] = (1 - alpha) * out[P] + alpha * PRED
        bp = thick_boundary(P, 2)
        out[halo(bp) & ~bp] = 0.55 * out[halo(bp) & ~bp]
        out[bp] = PRED
    bg = thick_boundary(G, 2)
    out[halo(bg) & ~bg] = 0.0
    out[bg] = REF
    return np.clip(out, 0, 1)


def overlay(img: np.ndarray, pred: np.ndarray | None, g: np.ndarray, alpha: float = 0.66,
            gt_line: bool = True) -> np.ndarray:
    out = img.copy()
    if pred is not None:
        for m, c in ((pred & g, TP), (pred & ~g, FP), (~pred & g, FN)):
            out[m] = (1 - alpha) * out[m] + alpha * c
    if gt_line:
        out[boundary(g)] = [1, 1, 1]
    return np.clip(out, 0, 1)


def gt_fill(img: np.ndarray, g: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Reference mask: neutral white wash plus boundary, so it cannot be read as a prediction."""
    out = img.copy()
    out[g] = (1 - alpha) * out[g] + alpha * np.array([1.0, 1.0, 1.0])
    out[boundary(g)] = [1, 1, 1]
    return out


def clean_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def badge(ax, text, loc="br", fs=7.0, color="white", bg="black"):
    x, ha = (0.965, "right") if loc[1] == "r" else (0.035, "left")
    y, va = (0.035, "bottom") if loc[0] == "b" else (0.965, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, color=color,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc=bg, alpha=0.72, lw=0))
