"""Caption parsing and attribute ablation for the MedCLIPSeg / LViT prompt files.

MedCLIPSeg's Appendix-C Algorithm 1 fills a template from the ground-truth mask.
This module reads the shipped `Prompts_Folder/*.xlsx`, recovers the attribute slots
the template exposes, and canonicalises the location slot onto the same 3x3 grid
the mask centroid is assigned to, so the two can be compared directly.

Three caption schemas appear in the release and are handled separately:

`polyp`   Kvasir, ColonDB, ClinicDB, CVC300, BKAI, ISIC
          "one small pink circle polyp, located in right of the image"
          slots: count word, size, colour, shape, location (one term per component)
`busi`    BUSI
          "One medium triangular-shaped irregular tumor at the right in the breast
           ultrasound image."
`freeform` BRISC, BTMRI, BUID, BUSBRA, BUSUC, UDIAT, UWaterlooSkinCancer, EUS, Covid19
          location words appear in prose; only the location lexicon is applied.

Nothing here reads the ground-truth mask; the mask side of the comparison is in `masks.py`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from extentprobe.paths import MEDCLIPSEG_DATA

# --- canonical 3x3 grid ----------------------------------------------------
CELLS = ("top left", "top", "top right",
         "left", "center", "right",
         "bottom left", "bottom", "bottom right")

NUMBER_WORDS = {
    "no": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

SIZE_WORDS = ("small", "medium", "large")
COLOUR_WORDS = ("pink", "white", "orange", "tan", "yellow", "brown", "red",
                "black", "green", "peach", "purple", "grey", "gray", "blue")
SHAPE_WORDS = ("circle", "round", "oval", "ovoid", "triangular", "triangle",
               "heart", "rectangle", "octagon", "square", "thumb", "mouth",
               "kidney", "irregular", "regular")

# Vertical and horizontal location words, in the wording each schema uses.
_VERT = {"top": "top", "upper": "top", "above": "top",
         "bottom": "bottom", "lower": "bottom", "below": "bottom"}
_HORZ = {"left": "left", "right": "right"}
_CENTRE = ("center", "centre", "middle", "central")

_LOC_TOKEN = re.compile(
    r"\b(top[-\s]?left|top[-\s]?right|bottom[-\s]?left|bottom[-\s]?right|"
    r"upper[-\s]?left|upper[-\s]?right|lower[-\s]?left|lower[-\s]?right|"
    r"top|bottom|upper|lower|left|right|center|centre|middle|central)\b",
    re.IGNORECASE,
)

_POLYP_LOC_SLOT = re.compile(r"located\s+in\s+(.*?)\s+of the image", re.IGNORECASE)
_BUSI_LOC_SLOT = re.compile(r"\bat the\s+(.*?)\s+in the", re.IGNORECASE)

POLYP_DATASETS = ("Kvasir", "ColonDB", "ClinicDB", "CVC300", "BKAI", "ISIC", "ETIS")  # ETIS: held-out set, ships with empty captions
BUSI_DATASETS = ("BUSI", "BUSIVal")  # BUSIVal: the BUSI validation split scored as its own target


def canonical_cell(term: str) -> str | None:
    """Map one location term onto the 3x3 grid; `None` if it is not a location."""
    t = re.sub(r"[-_]", " ", term.strip().lower())
    if not t:
        return None
    words = t.split()
    vert = next((_VERT[w] for w in words if w in _VERT), None)
    horz = next((_HORZ[w] for w in words if w in _HORZ), None)
    centre = any(w in _CENTRE for w in words)
    if vert and horz:
        return f"{vert} {horz}"
    if vert:
        return vert
    if horz:
        return horz
    if centre:
        return "center"
    return None


def location_terms(caption: str, schema: str) -> list[str]:
    """Every location term in the caption, in order, canonicalised to the 3x3 grid."""
    if schema == "polyp":
        m = _POLYP_LOC_SLOT.search(caption)
        source = m.group(1) if m else ""
    elif schema == "busi":
        m = _BUSI_LOC_SLOT.search(caption)
        source = m.group(1) if m else ""
    else:
        source = caption
    out = []
    for tok in _LOC_TOKEN.findall(source):
        cell = canonical_cell(tok)
        if cell:
            out.append(cell)
    return out


def primary_location(caption: str, schema: str) -> str:
    """The single location label used for the mutual-information test.

    Captions list one term per connected component. The primary label is the
    *first* term when the caption names exactly one distinct cell, and the
    literal string `multi` when it names more than one, so that a
    multi-component caption is never silently collapsed onto one cell.
    `none` when no location term is present.
    """
    terms = location_terms(caption, schema)
    if not terms:
        return "none"
    distinct = set(terms)
    return terms[0] if len(distinct) == 1 else "multi"


def _slot(caption: str, vocab: Iterable[str]) -> str | None:
    low = caption.lower()
    for w in vocab:
        if re.search(rf"\b{re.escape(w)}\b", low):
            return w
    return None


def count_word(caption: str) -> int | None:
    """The lesion-count word (`one`, `two`, …) as an integer, if the caption has one."""
    low = caption.strip().lower()
    m = re.match(r"^\s*(\w+)\b", low)
    if m and m.group(1) in NUMBER_WORDS:
        return NUMBER_WORDS[m.group(1)]
    for w, v in NUMBER_WORDS.items():
        if re.search(rf"\b{w}\s+(infected\s+)?(regions?|areas?|lesions?|tumou?rs?)\b", low):
            return v
    return None


@dataclass
class Attributes:
    """The attribute slots recovered from one caption."""

    caption: str
    schema: str
    location: str = "none"
    location_terms: list[str] = field(default_factory=list)
    count: int | None = None
    size: str | None = None
    colour: str | None = None
    shape: str | None = None

    @property
    def has_location(self) -> bool:
        return self.location != "none"


def parse(caption: str, schema: str) -> Attributes:
    caption = str(caption).strip()
    terms = location_terms(caption, schema)
    return Attributes(
        caption=caption,
        schema=schema,
        location=primary_location(caption, schema),
        location_terms=terms,
        count=count_word(caption),
        size=_slot(caption, SIZE_WORDS),
        colour=_slot(caption, COLOUR_WORDS),
        shape=_slot(caption, SHAPE_WORDS),
    )


def schema_for(dataset: str) -> str:
    if dataset in POLYP_DATASETS:
        return "polyp"
    if dataset in BUSI_DATASETS:
        return "busi"
    return "freeform"


def read_prompts(dataset: str, split_file: str = "Test_text_original",
                 root: Path = MEDCLIPSEG_DATA) -> pd.DataFrame:
    """Read one shipped prompt file; columns `Image`, `Description`, `Ground Truth`."""
    path = root / dataset / "Prompts_Folder" / f"{split_file}.xlsx"
    df = pd.read_excel(path)
    df["Description"] = df["Description"].astype(str).str.strip()
    df["Image"] = df["Image"].astype(str).str.strip()
    df.attrs["path"] = str(path)
    return df


def parse_frame(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Attach parsed attribute columns to a prompt frame."""
    schema = schema_for(dataset)
    rows = [parse(c, schema) for c in df["Description"]]
    out = df.copy()
    out["schema"] = schema
    out["loc"] = [r.location for r in rows]
    out["n_loc_terms"] = [len(r.location_terms) for r in rows]
    out["count"] = [r.count for r in rows]
    out["size"] = [r.size for r in rows]
    out["colour"] = [r.colour for r in rows]
    out["shape"] = [r.shape for r in rows]
    return out
