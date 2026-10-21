"""Mask-side quantities for the leakage audit.

Everything here is computed from the ground-truth mask alone, so that the caption
side (`captions.py`) and the mask side can be compared without either having seen
the other. The location cell uses the same 3x3 grid and the same multi-component
rule as `captions.primary_location`, which is what makes the caption-mask mutual
information interpretable.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from extentprobe.captions import CELLS
from extentprobe.paths import MEDCLIPSEG_DATA

DATA_ROOT = MEDCLIPSEG_DATA

# Components below this fraction of the image area are treated as speckle and
# ignored when counting lesions. Fixed before looking at any result.
MIN_COMPONENT_FRAC = 1e-4


def split_dir(dataset: str, split: str = "Test") -> Path:
    return DATA_ROOT / dataset / f"{split}_Folder"


def load_mask(dataset: str, image_id: str, split: str = "Test") -> np.ndarray:
    """Binary ground-truth mask as bool[H, W].

    `image_id` is the *image* filename. Most MedCLIPSeg datasets name the label
    identically, but BKAI ships `img/<id>.png` against `label/<id>.jpeg` (which is
    why its prompts file carries separate `Image` and `Ground Truth` columns), so
    fall back to resolving by stem rather than assuming the extension matches.
    """
    label_dir = split_dir(dataset, split) / "label"
    path = label_dir / image_id
    if not path.exists():
        matches = sorted(label_dir.glob(Path(image_id).stem + ".*"))
        if not matches:
            raise FileNotFoundError(
                f"no label for image {image_id!r} in {label_dir} "
                f"(tried the exact name and stem {Path(image_id).stem!r}.*)")
        path = matches[0]
    arr = np.array(Image.open(path).convert("L"))
    return arr > 127


def cell_of(cy: float, cx: float, h: int, w: int) -> str:
    """3x3 cell of a centroid, by thirds of the image."""
    row = min(2, int(cy / h * 3))
    col = min(2, int(cx / w * 3))
    return CELLS[row * 3 + col]


@dataclass
class MaskFacts:
    """What the mask says, in the same vocabulary the caption uses."""

    image_id: str
    height: int
    width: int
    area_frac: float
    n_components: int
    cell: str                  # 'none' if empty, 'multi' if components disagree
    cell_of_largest: str
    centroid_yx: tuple[float, float] | None
    elongation: float | None   # sqrt(lambda_max / lambda_min) of the largest component
    solidity: float | None     # area / convex-hull area of the largest component


def mask_facts(mask: np.ndarray, image_id: str = "") -> MaskFacts:
    h, w = mask.shape
    lab, n = ndimage.label(mask)
    if n == 0 or mask.sum() == 0:
        return MaskFacts(image_id, h, w, 0.0, 0, "none", "none", None, None, None)

    sizes = ndimage.sum_labels(mask, lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= MIN_COMPONENT_FRAC * h * w) + 1
    if keep.size == 0:
        keep = np.array([int(np.argmax(sizes)) + 1])

    cents = ndimage.center_of_mass(mask, lab, index=keep)
    cells = [cell_of(cy, cx, h, w) for cy, cx in cents]
    distinct = set(cells)
    cell = cells[0] if len(distinct) == 1 else "multi"

    biggest = int(keep[int(np.argmax(sizes[keep - 1]))])
    big = lab == biggest
    cy, cx = ndimage.center_of_mass(big)

    ys, xs = np.nonzero(big)
    coords = np.stack([ys - ys.mean(), xs - xs.mean()])
    cov = coords @ coords.T / max(1, coords.shape[1])
    ev = np.linalg.eigvalsh(cov)
    elong = float(np.sqrt(max(ev[-1], 1e-9) / max(ev[0], 1e-9)))

    try:
        from skimage.morphology import convex_hull_image
        hull = convex_hull_image(big)
        solidity = float(big.sum() / max(1, hull.sum()))
    except Exception:
        solidity = None

    return MaskFacts(
        image_id=image_id, height=h, width=w,
        area_frac=float(mask.sum() / (h * w)),
        n_components=int(keep.size),
        cell=cell,
        cell_of_largest=cell_of(cy, cx, h, w),
        centroid_yx=(float(cy), float(cx)),
        elongation=elong,
        solidity=solidity,
    )
