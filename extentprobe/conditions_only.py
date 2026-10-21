"""Sufficiency probes for every caption attribute, not just size.

`conditions_size.py` builds `x_sizeonly` (every slot ablated except size). The
`abl_*` conditions measure the other attributes by ablation, which answers a
different question:

    ablation   -> necessity: what does removing this slot cost?
    only       -> sufficiency: what does this slot alone deliver?

The two diverge whenever slots are redundant. On BUSI and Kvasir, ablating size
costs about a third to a half of the text benefit, while the size word alone
recovers most of it. Both numbers are therefore reported for every slot, and
per modality: location, for example, is not inert on breast ultrasound
(`abl_location` on BUSI has a confidence interval that excludes zero).

Conditions, one per attribute the schema has:

  x_locationonly  every slot ablated except location
  x_shapeonly     ... except shape
  x_countonly     ... except number
  x_colouronly    ... except colour (polyp only; BUSI captions have no colour)

Each is the exact complement of the matching `abl_*`, built with the same
`ablate()` used by every other condition, so the two are directly comparable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from extentprobe.captions import read_prompts, schema_for
from extentprobe.conditions import ablate
from extentprobe.paths import CAPTIONS

CAPTION_ROOT = CAPTIONS

# every attribute slot each schema has; `size` already has x_sizeonly
SLOTS = {"polyp": ("size", "number", "shape", "colour", "location"),
         "busi": ("size", "number", "shape", "location")}
NAME = {"number": "count", "colour": "colour", "shape": "shape",
        "location": "location", "size": "size"}


def only(caption: str, keep: str, schema: str) -> str:
    """Ablate every slot except `keep`."""
    out = caption
    for a in SLOTS[schema]:
        if a != keep:
            out = ablate(out, a, schema)
    return out


def build(dataset: str) -> dict[str, list[dict]]:
    schema = schema_for(dataset)
    if schema not in SLOTS:
        raise ValueError(f"{dataset}: schema {schema} has no declared slot set")
    rows = read_prompts(dataset, "Test_text_original").to_dict(orient="records")
    out = {}
    for a in SLOTS[schema]:
        if a == "size":
            continue          # x_sizeonly is built by conditions_size.py
        out[f"x_{NAME[a]}only"] = [
            {"Image": str(r["Image"]).strip(),
             "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
             "Description": only(str(r["Description"]), a, schema)}
            for r in rows]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        conds = build(ds)
        root = CAPTION_ROOT / ds
        print(f"\n=== {ds} ===")
        for name, rows in conds.items():
            print(f"{name:18s} {rows[0]['Description']!r}")
            if args.dry_run:
                continue
            with (root / f"{name}.jsonl").open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        if not args.dry_run:
            print(f"wrote {len(conds)} files to {root}")


if __name__ == "__main__":
    main()
