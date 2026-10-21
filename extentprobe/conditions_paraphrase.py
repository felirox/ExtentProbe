"""Surface-form probes: does the caption channel carry meaning, or a template?

The other probes vary the word inside a fixed frame (`x_sizeonly_*`, `x_lobe_*`,
`x_word_tiny`, `x_gib_1`). These vary the frame while holding the content, which
separates two readings:

  (A) the model reads extent semantics. Then any sentence that names the same
      extent should score the same, whatever its surface form.
  (B) the model matches the training template, whose one varying slot happens
      to quantise mask area. Then restating the same extent in an unseen frame
      should lose most of the benefit.

The released QaTa-COV19 text is already a mixture of two surface forms with the
same content: LViT's terse original (366/2113 test, 1197/5716 train) and a
paraphrase into `involving N regions with involvement of ...` (1670/2113 test,
4486/5716 train). The model has seen both frames, and a third and fourth it has
never seen can be rendered from the same content.

Content is held fixed. Each caption is parsed to a canonical content tuple and
re-rendered; nothing is added or dropped. For QaTa that tuple is
(laterality, count, {lung: set of thirds}), which is the extent quantiser
itself; for polyp/BUSI it is the slot set defined in `captions.py`.

Conditions, per dataset:

  *_terse     the terse register (LViT's original form on QaTa)
  *_verbose   the paraphrase register (MedCLIPSeg's dominant form on QaTa)
  *_clinical  an unseen report register, same content, same nouns
  *_list      an unseen degenerate register: slot values only, no sentence
  *_frame     each unseen frame with the content slots emptied; the control
              for what the frame alone is worth

Prediction under reading (A), fixed before the runs: all four content-preserving
restyles land within 1 DSC of `oracle`, and the two `_frame` controls land at
`x_abllobe` / `abl_size`. Under reading (B) the two unseen registers fall toward
`shuffled`. The decision criterion (K-PARA) was registered before the first run.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from extentprobe.captions import parse as parse_attrs, schema_for

from extentprobe.paths import CAPTIONS as CAPTION_ROOT

NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
WORD = {0: "zero", **{v: k for k, v in NUM.items()}}
THIRDS = ("upper", "middle", "lower")

# Typos in the released QaTa annotations, normalised before parsing so that no
# image is dropped.
QATA_TYPOS = {"rught": "right", "midlle": "middle", "mille": "middle",
              "lowerright": "lower right", "lowerleft": "lower left",
              "oneinfected": "one infected"}
LOBE_RE = re.compile(
    r"\b((?:all\s+|(?:upper\s+)?(?:middle\s+)?(?:lower\s+)?))(left|right)\s+lung\b", re.I)


# ---------------------------------------------------------------- QaTa-COV19

def qata_parse(caption: str) -> dict:
    s = str(caption).lower()
    for a, b in QATA_TYPOS.items():
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    lat = "bilateral" if s.startswith("bilateral") else (
        "unilateral" if s.startswith("unilateral") else "bilateral")
    m = re.search(r"\b(one|two|three|four|five|six)\b", s)
    n = NUM.get(m.group(1), 1) if m else 1
    lungs: dict[str, frozenset[str]] = {}
    for mods, side in LOBE_RE.findall(s):
        mods = mods.strip()
        th = frozenset(THIRDS) if mods in ("all", "") else frozenset(
            t for t in THIRDS if t in mods)
        lungs[side] = lungs.get(side, frozenset()) | (th or frozenset(THIRDS))
    return {"lat": lat, "n": n, "lungs": lungs}


def _lobe_phrase(side: str, thirds: frozenset[str], article: bool) -> str:
    if thirds == frozenset(THIRDS):
        return f"all {side} lung"
    mods = " ".join(t for t in THIRDS if t in thirds)
    return f"{'the ' if article else ''}{mods} {side} lung"


def _lobes(c: dict, article: bool) -> list[str]:
    return [_lobe_phrase(s, c["lungs"][s], article) for s in ("left", "right") if s in c["lungs"]]


def qata_render(c: dict, style: str) -> str:
    lobes = _lobes(c, article=(style == "verbose"))
    n, lat = c["n"], c["lat"]
    if style == "terse":                       # LViT's released register
        unit = "infected area" if n == 1 else "infected areas"
        return f"{lat.capitalize()} pulmonary infection, {WORD.get(n, n)} {unit}, " + " and ".join(lobes)
    if style == "verbose":                     # MedCLIPSeg's dominant register
        return (f"{lat.capitalize()} pulmonary infection involving {WORD.get(n, n)} regions "
                f"with involvement of " + " and ".join(lobes))
    if style == "clinical":                    # unseen register, same nouns
        return (f"Findings: infection of " + " and ".join(lobes) +
                f". {lat.capitalize()}, {WORD.get(n, n)} {'focus' if n == 1 else 'foci'}.")
    if style == "list":                        # unseen degenerate register
        return "; ".join(lobes)
    if style == "list_noun":
        # `list` names only the lobes, so on QaTa it also drops the disease noun,
        # while the polyp/BUSI `list` keeps `polyp`/`tumor`. That asymmetry would
        # confound "no sentence" with "no disease mentioned", so this condition
        # restores the noun and nothing else.
        return "infection; " + "; ".join(lobes)
    if style == "clinical_frame":              # content emptied, frame kept
        return f"Findings: infection. {lat.capitalize()}, {WORD.get(n, n)} {'focus' if n == 1 else 'foci'}."
    if style == "list_frame":
        return "lung"
    raise ValueError(style)


# ------------------------------------------------------------- polyp / BUSI

def _attr_bits(a) -> dict:
    return {"count": a.count, "size": a.size, "colour": a.colour,
            "shape": a.shape, "location": a.location}


def lesion_render(a, schema: str, style: str) -> str:
    noun = "polyp" if schema == "polyp" else "tumor"
    organ = "the image" if schema == "polyp" else "the breast ultrasound image"
    b = _attr_bits(a)
    n = b["count"]
    nw = WORD.get(n, "one") if n is not None else "one"
    size, colour, shape, loc = b["size"], b["colour"], b["shape"], b["location"]
    if n == 0:                       # BUSI's empty-mask caption must survive restyling
        return {"terse": f"No {noun} in {organ}.",
                "verbose": f"No {noun} in {organ}.",
                "clinical": f"Findings: no {noun}.",
                "list": f"{noun}; count zero",
                "clinical_frame": f"Findings: {nw} {noun}.",
                "list_frame": f"{noun}; count {nw}"}[style]
    if style == "terse":
        parts = [p for p in (nw, size, colour, shape) if p]
        head = " ".join(parts) + f" {noun}"
        return head + (f", located in {loc} of {organ}" if loc != "none" else "")
    if style == "verbose":
        parts = [p for p in (size, colour, shape) if p]
        return (f"There {'is' if n == 1 else 'are'} {nw} " + " ".join(parts) +
                f" {noun}{'' if n == 1 else 's'}" +
                (f" situated in the {loc} region of {organ}." if loc != "none" else f" in {organ}."))
    if style == "clinical":
        desc = ", ".join(f"{k} {v}" for k, v in
                         (("size", size), ("colour", colour), ("shape", shape)) if v)
        return (f"Findings: {nw} {noun}" + (f" ({desc})" if desc else "") +
                (f", {loc}." if loc != "none" else "."))
    if style == "list":
        bits = [noun, f"count {nw}"]
        bits += [f"{k} {v}" for k, v in (("size", size), ("colour", colour),
                                         ("shape", shape)) if v]
        if loc != "none":
            bits.append(f"location {loc}")
        return "; ".join(bits)
    if style == "clinical_frame":
        return f"Findings: {nw} {noun}."
    if style == "list_frame":
        return f"{noun}; count {nw}"
    raise ValueError(style)


STYLES = ("terse", "verbose", "clinical", "list", "clinical_frame", "list_frame")
QATA_EXTRA = ("list_noun",)   # Covid19 only; see qata_render


def build(dataset: str) -> dict[str, str]:
    """condition name -> {image stem: caption}, from that dataset's oracle file."""
    root = CAPTION_ROOT / dataset
    rows = [json.loads(l) for l in (root / "oracle.jsonl").open()]
    schema = schema_for(dataset)
    styles = STYLES + (QATA_EXTRA if dataset == "Covid19" else ())
    out: dict[str, list[dict]] = {f"x_para_{s}": [] for s in styles}
    for r in rows:
        cap = r["Description"]
        for s in styles:
            if dataset == "Covid19":
                text = qata_render(qata_parse(cap), s)
            else:
                text = lesion_render(parse_attrs(cap, schema), schema, s)
            out[f"x_para_{s}"].append({**r, "Description": text})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for ds in args.datasets:
        conds = build(ds)
        root = CAPTION_ROOT / ds
        print(f"\n=== {ds} ({len(next(iter(conds.values())))} images) ===")
        for name, rows in conds.items():
            print(f"{name:22s} {rows[0]['Description']}")
            if args.dry_run:
                continue
            with (root / f"{name}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        if not args.dry_run:
            print(f"wrote {len(conds)} condition files to {root}")


if __name__ == "__main__":
    main()
