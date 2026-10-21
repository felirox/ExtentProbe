"""Is the size token a continuous scale variable, or a memorised token?

The ranking-ceiling decomposition (`area_channel.py`) shows that removing the
size word costs 12.6 DSC of ranking on BKAI even when both conditions get their
own best threshold, so the loss is not an operating-point shift. The size word
is not a threshold knob; it re-orders pixels. The natural mechanistic
hypothesis is that it sets a scale for the decoder.

A scale variable and a memorised token behave differently, and these conditions
separate them. All use the bare frame ("a <X> region in the image"), so no other
attribute is present and nothing is read from the mask.

  x_pct_<k>      "occupying k percent of the image", k in a 9-point log sweep.
                 A scale variable gives a monotone, smooth predicted-area
                 response over k. A memorised token gives a step or nothing.
  x_word_<w>     size words outside the training vocabulary (tiny, huge,
                 enormous, minuscule). Extrapolation beyond {small, medium,
                 large} is only available to a model reading the word's meaning.
  x_gib_<n>      a nonsense adjective of comparable length. Controls for
                 "any adjective sharpens the prompt": if the gibberish condition
                 matches `x_bare_medium`, the size words are doing nothing a
                 well-formed prompt would not.
  x_neg_<w>      "a region that is not <w>". Negation is the standard failure of
                 CLIP-family text encoders; if `not small` behaves like `small`,
                 the encoder is bag-of-words over the size token.
  x_comp_<w>     comparatives ("a smaller than usual region").

Nothing here reads a mask, so every condition is annotation-free and usable at
test time; whichever works best is a deployable prompt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from extentprobe.captions import read_prompts, schema_for
from extentprobe.conditions import CAPTION_ROOT
from extentprobe.paths import SCORES

PCT_SWEEP = (1, 2, 3, 5, 8, 12, 20, 30, 45)
OOV_WORDS = ("tiny", "huge", "enormous", "minuscule")
GIBBERISH = ("zlorb", "fenwick")
NEGATED = ("small", "large")
COMPARATIVE = ("smaller", "larger")


def frame(body: str, schema: str, suffix: bool = True) -> str:
    """Wrap a caption body in the dataset's sentence frame.

    `suffix=False` for bodies that already name the image ("occupying k percent
    of the image"), which would otherwise read "... of the image in the image."
    """
    tail = (" in the breast ultrasound image" if schema == "busi"
            else " in the image") if suffix else ""
    body = f"{body[0].upper()}{body[1:]}" if schema == "busi" else body
    return f"{body}{tail}."


def article(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def build(dataset: str) -> dict[str, str]:
    """condition name -> the single constant caption it applies to every image."""
    schema = schema_for(dataset)
    out: dict[str, str] = {}
    noun = "tumor" if schema == "busi" else "polyp"
    what = "breast ultrasound image" if schema == "busi" else "image"
    for k in PCT_SWEEP:
        out[f"x_pct_{k:02d}"] = frame(
            f"one {noun} occupying {k} percent of the {what}", schema, suffix=False)
    for w in OOV_WORDS:
        out[f"x_word_{w}"] = frame(f"{article(w)} {w} region", schema)
    for i, g in enumerate(GIBBERISH, 1):
        out[f"x_gib_{i}"] = frame(f"{article(g)} {g} region", schema)
    for w in NEGATED:
        out[f"x_neg_{w}"] = frame(f"a region that is not {w}", schema)
    for w in COMPARATIVE:
        out[f"x_comp_{w}"] = frame(f"{article(w)} {w} than usual region", schema)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+",
                    default=["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB", "BUSI"])
    args = ap.parse_args()

    stats = {}
    for ds in args.datasets:
        rows = read_prompts(ds, "Test_text_original").to_dict(orient="records")
        caps = build(ds)
        out_dir = CAPTION_ROOT / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in caps.items():
            with open(out_dir / f"{name}.jsonl", "w") as fh:
                for r in rows:
                    fh.write(json.dumps({
                        "Image": str(r["Image"]).strip(),
                        "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
                        "Description": text}) + "\n")
        stats[ds] = caps
        print(f"{ds}: {len(caps)} constant-caption conditions, {len(rows)} rows")
    for k, v in list(stats.values())[0].items():
        print(f"   {k:16s} {v!r}")
    p = SCORES / "conditions_scale.json"
    p.write_text(json.dumps(stats, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
