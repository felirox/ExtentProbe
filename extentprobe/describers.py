"""Annotation-free describers: caption sources that never see the ground-truth mask
at test time (condition (iii) in `conditions.py`).

The attribute head is the cheapest such describer: linear heads on the frozen
UniMedCLIP patch tokens, trained on training-split masks only, predicting the same
slots Algorithm 1 fills. At test time it sees the image and nothing else, and its
predictions are rendered back into the dataset's own caption template, so the only
difference between condition (i) and condition (iii) is where the attribute values
came from.

The head is supervised by training masks, which is the standard setting for any
supervised model; test masks are never read. A describer with no mask supervision
at all (a multimodal LLM) would be the fully mask-free alternative and is not part
of this module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from extentprobe.captions import CELLS, schema_for
from extentprobe.masks import cell_of, mask_facts

ATTRS = ("location", "size", "shape", "colour", "count")


@dataclass
class AttrVocab:
    """The label space each head predicts, taken from the dataset's own captions."""

    location: list[str]
    size: list[str]
    shape: list[str]
    colour: list[str]
    count: list[int]

    def as_dict(self) -> dict[str, list]:
        return {a: getattr(self, a) for a in ATTRS}


class AttributeHead(nn.Module):
    """Linear heads over mean-pooled frozen patch tokens, one per attribute."""

    def __init__(self, dim: int, sizes: dict[str, int]):
        super().__init__()
        self.heads = nn.ModuleDict({a: nn.Linear(dim, n) for a, n in sizes.items()})

    def forward(self, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        return {a: h(feats) for a, h in self.heads.items()}


def mask_labels(dataset: str, image_id: str, split: str, vocab: AttrVocab) -> dict[str, int]:
    """Training labels for `location` and `count`, derived from the training mask.

    `size` is the mask's area bucket. `shape` and `colour` have no mask-based
    definition (the caption's shape vocabulary has 13 words), so the describer has
    no head for them and leaves both slots empty when rendering.
    """
    from extentprobe.masks import load_mask
    mf = mask_facts(load_mask(dataset, image_id, split), image_id)
    loc = mf.cell if mf.cell in vocab.location else (
        "center" if "center" in vocab.location else vocab.location[0])
    cnt = min(mf.n_components, max(vocab.count)) if vocab.count else 1
    return {"location": vocab.location.index(loc),
            "count": vocab.count.index(cnt) if cnt in vocab.count else 0}


_TEMPLATES = {
    "polyp": "{count} {size} {colour} {shape} polyp, located in {location} of the image",
    "busi": "One {size} {shape}-shaped tumor at the {location} in the breast ultrasound image.",
    "freeform": "A lesion in the {location} region.",
}
_COUNT_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
               6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


# What each dataset's own captions say when the mask is empty. BUSI's test set
# has 13 of 78 such images and its released caption for them is this exact
# string, so a describer that cannot emit it is not describing the dataset.
_EMPTY = {"busi": "No tumor in the breast ultrasound image."}


def render(attrs: dict[str, object], schema: str) -> str:
    """Render predicted attributes back into the dataset's caption template."""
    if int(attrs.get("count", 1) or 0) == 0 and schema in _EMPTY:
        return _EMPTY[schema]
    tpl = _TEMPLATES[schema]
    if not (attrs.get("shape") or ""):
        # The describer has no shape head (the caption's 13-word shape vocabulary
        # has no mask-based definition), so the slot comes back empty. Formatting
        # it anyway would give "One large -shaped tumor", a string no caption in
        # the corpus contains, so the fragment is dropped.
        tpl = tpl.replace(" {shape}-shaped", "").replace("{shape}-shaped ", "")
    filled = {
        "count": _COUNT_WORD.get(int(attrs.get("count", 1) or 1), "one"),
        "size": attrs.get("size", "medium") or "medium",
        "colour": attrs.get("colour", "") or "",
        "shape": attrs.get("shape", "") or "",
        "location": attrs.get("location", "center") or "center",
    }
    return re.sub(r"\s{2,}", " ", tpl.format(**filled)).strip()


def location_accuracy(pred: list[str], true: list[str]) -> float:
    """The mediation analysis's `alpha_d`: the describer's location-cell accuracy."""
    if not pred:
        return float("nan")
    return float(np.mean([p == t for p, t in zip(pred, true)]))
