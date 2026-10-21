"""Test-time caption conditions (i)-(v), plus synthetic describers that corrupt
attributes at a controlled rate, which turn the ablation into a dose-response.

Every condition is emitted in MedCLIPSeg's own row schema (`Image`,
`Ground Truth`, `Description`), so it can be fed to their dataloader unchanged;
the only thing that differs between conditions is the `Description` string.

  (i)   oracle          the shipped `Test_text_original.xlsx`
  (ii)  abl_<attr>      one attribute slot emptied, following the authors' own
                        `Test_text_missing_location.xlsx` convention (the slot is
                        blanked, the sentence frame is kept)
  (iii) honest_<d>      an annotation-free describer that never sees the mask
                        (built by separate modules)
  (iv)  shuffled        another test image's oracle caption
  (v)   null            a fixed, content-free caption

  corrupt_<rho>         each attribute independently replaced by a random value
                        from the dataset's own vocabulary with probability rho;
                        rho = 0 is the oracle and rho = 1 is a chance describer.

The ablator is validated against the authors' shipped `missing_location` file
(`validate_against_authors`), and the disagreement rate is reported.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from extentprobe.captions import (COLOUR_WORDS, NUMBER_WORDS, SHAPE_WORDS,
                                    SIZE_WORDS, read_prompts, schema_for)
from extentprobe.paths import CAPTIONS

CAPTION_ROOT = CAPTIONS
NULL_CAPTION = "a medical image"

# Slot patterns per schema. Each maps an attribute to (regex, replacement)
# where the replacement blanks the slot but keeps the sentence frame.
_POLYP_SLOTS = {
    "location": (re.compile(r"(located in )(.*?)( of the image)", re.I), r"\1\3"),
    "number": (re.compile(r"^\s*(" + "|".join(NUMBER_WORDS) + r")\s+", re.I), ""),
    "shape": (re.compile(r"\s*\b(" + "|".join(SHAPE_WORDS) + r")\b", re.I), ""),
    "colour": (re.compile(r"\s*\b(" + "|".join(COLOUR_WORDS) + r")\b", re.I), ""),
    "size": (re.compile(r"\s*\b(" + "|".join(SIZE_WORDS) + r")\b", re.I), ""),
}
_BUSI_SLOTS = {
    "location": (re.compile(r"(\bat the )(.*?)( in the)", re.I), r" \3"),
    "number": (re.compile(r"^\s*(" + "|".join(NUMBER_WORDS) + r")\s+", re.I), ""),
    "shape": (re.compile(r"\s*\b(" + "|".join(SHAPE_WORDS) + r")(-shaped)?\b", re.I), ""),
    "size": (re.compile(r"\s*\b(" + "|".join(SIZE_WORDS) + r")\b", re.I), ""),
}
_FREEFORM_LOC = re.compile(
    r"\b(top[-\s]?left|top[-\s]?right|bottom[-\s]?left|bottom[-\s]?right|"
    r"upper[-\s]?left|upper[-\s]?right|lower[-\s]?left|lower[-\s]?right|"
    r"top|bottom|upper|lower|left|right|center|centre|middle|central)\b", re.I)

ABLATABLE = {
    "polyp": ("location", "number", "shape", "colour", "size"),
    "busi": ("location", "number", "shape", "size"),
    "freeform": ("location",),
}


def ablate(caption: str, attribute: str, schema: str) -> str:
    """Blank one attribute slot, keeping the sentence frame."""
    if schema == "polyp" and attribute in _POLYP_SLOTS:
        pat, rep = _POLYP_SLOTS[attribute]
    elif schema == "busi" and attribute in _BUSI_SLOTS:
        pat, rep = _BUSI_SLOTS[attribute]
    elif attribute == "location":
        pat, rep = _FREEFORM_LOC, ""
    else:
        return caption
    return re.sub(r"[ ]{2,}", " ", pat.sub(rep, caption)).strip()


def _vocab(frame: pd.DataFrame, schema: str) -> dict[str, list[str]]:
    """The dataset's own attribute vocabulary, used by the corruption describers."""
    out: dict[str, list[str]] = {}
    if schema in ("polyp", "busi"):
        out["size"] = list(SIZE_WORDS)
        out["shape"] = [w for w in SHAPE_WORDS
                        if frame["Description"].str.contains(rf"\b{w}\b", case=False).any()]
        out["colour"] = [w for w in COLOUR_WORDS
                         if frame["Description"].str.contains(rf"\b{w}\b", case=False).any()]
    locs = set()
    for c in frame["Description"]:
        if schema == "polyp":
            m = re.search(r"located in (.*?) of the image", c, re.I)
        elif schema == "busi":
            m = re.search(r"\bat the (.*?) in the", c, re.I)
        else:
            m = None
        if m and m.group(1).strip():
            locs.add(m.group(1).strip())
    out["location"] = sorted(locs)
    return out


def corrupt(caption: str, schema: str, vocab: dict[str, list[str]],
            rho: float, rng: random.Random) -> str:
    """Replace each attribute by a random value from the vocabulary w.p. `rho`."""
    out = caption
    for attr, values in vocab.items():
        if not values or rng.random() >= rho:
            continue
        replacement = rng.choice(values)
        if schema == "polyp" and attr == "location":
            out = re.sub(r"(located in )(.*?)( of the image)",
                         lambda m: m.group(1) + replacement + m.group(3), out, flags=re.I)
        elif schema == "busi" and attr == "location":
            out = re.sub(r"(\bat the )(.*?)( in the)",
                         lambda m: m.group(1) + replacement + m.group(3), out, flags=re.I)
        elif attr in ("shape", "colour", "size"):
            words = {"shape": SHAPE_WORDS, "colour": COLOUR_WORDS, "size": SIZE_WORDS}[attr]
            pat = re.compile(r"\b(" + "|".join(words) + r")\b", re.I)
            out = pat.sub(replacement, out, count=1)
    return out


@dataclass
class ConditionSet:
    dataset: str
    schema: str
    conditions: dict[str, list[dict]]   # condition name -> MedCLIPSeg rows


def build(dataset: str, seed: int = 0,
          rhos: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> ConditionSet:
    """All mask-free-to-construct conditions for one dataset's test split."""
    schema = schema_for(dataset)
    df = read_prompts(dataset, "Test_text_original")
    rows = df.to_dict(orient="records")
    vocab = _vocab(df, schema)
    rng = random.Random(seed)

    conds: dict[str, list[dict]] = {"oracle": [dict(r) for r in rows]}

    for attr in ABLATABLE[schema]:
        conds[f"abl_{attr}"] = [
            {**r, "Description": ablate(str(r["Description"]), attr, schema)} for r in rows
        ]

    # (iv) shuffled: a derangement, so no image keeps its own caption
    order = list(range(len(rows)))
    shuffler = random.Random(seed + 1)
    for _ in range(1000):
        shuffler.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            break
    conds["shuffled"] = [{**rows[i], "Description": str(rows[j]["Description"])}
                         for i, j in enumerate(order)]

    conds["null"] = [{**r, "Description": NULL_CAPTION} for r in rows]

    for rho in rhos:
        r_rng = random.Random(seed + int(rho * 1000) + 7)
        conds[f"corrupt_{rho:.2f}"] = [
            {**r, "Description": corrupt(str(r["Description"]), schema, vocab, rho, r_rng)}
            for r in rows
        ]

    # (iii) annotation-free describers. Separate modules that never see the mask
    # write these under CAPTION_ROOT/<dataset>/ (e.g. `attr_head.py` ->
    # `honest_attrhead.jsonl`). Whatever is present is picked up here so that
    # `infer` can resolve them like any other condition.
    #
    # `x_*.jsonl` are the size-channel probes of `conditions_size.py`, picked up the
    # same way. Not all of them are mask-free (`x_numeric` reads the mask by
    # construction); the prefix only means "built by another module", and that
    # module's docstring says which conditions read the mask.
    honest_dir = CAPTION_ROOT / dataset
    if honest_dir.is_dir():
        by_image = {str(r.get("Image")): r for r in rows}
        extra = sorted(honest_dir.glob("honest_*.jsonl")) + sorted(honest_dir.glob("x_*.jsonl"))
        for hp in extra:
            hrows = read_jsonl(hp)
            merged, missing = [], 0
            for h in hrows:
                base = by_image.get(str(h.get("Image")))
                if base is None:
                    missing += 1
                    continue
                merged.append({**base, "Description": str(h["Description"])})
            if merged and missing == 0 and len(merged) == len(rows):
                conds[hp.stem] = merged
            elif merged:
                # Partial coverage would silently change the evaluated image set and
                # make deltas non-comparable across conditions, so refuse it loudly.
                raise ValueError(
                    f"{hp} covers {len(merged)}/{len(rows)} test images for {dataset} "
                    f"({missing} unmatched). Every condition must span the same images "
                    f"or the paired deltas are not comparable. Regenerate it.")

    return ConditionSet(dataset=dataset, schema=schema, conditions=conds)


def validate_against_authors(dataset: str) -> dict:
    """Compare our location ablator with the authors' shipped `missing_location`."""
    try:
        theirs = read_prompts(dataset, "Test_text_missing_location")
    except FileNotFoundError:
        return {"dataset": dataset, "available": False}
    ours = build(dataset).conditions["abl_location"]
    ours_map = {str(r["Image"]).strip(): str(r["Description"]).strip() for r in ours}
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
    agree = n = 0
    examples = []
    for _, r in theirs.iterrows():
        img = str(r["Image"]).strip()
        if img not in ours_map:
            continue
        n += 1
        if norm(ours_map[img]) == norm(str(r["Description"])):
            agree += 1
        elif len(examples) < 3:
            examples.append({"image": img, "ours": ours_map[img],
                             "theirs": str(r["Description"]).strip()})
    return {"dataset": dataset, "available": True, "n_compared": n,
            "agreement": agree / n if n else None, "disagreement_examples": examples}


def write_jsonl(cset: ConditionSet, root: Path = CAPTION_ROOT) -> dict[str, str]:
    """Write one `.jsonl` per condition; returns condition -> path."""
    out_dir = root / cset.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in cset.conditions.items():
        p = out_dir / f"{name}.jsonl"
        with open(p, "w") as fh:
            for r in rows:
                fh.write(json.dumps({"Image": str(r["Image"]).strip(),
                                     "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
                                     "Description": str(r["Description"]).strip()}) + "\n")
        paths[name] = str(p)
    return paths


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
