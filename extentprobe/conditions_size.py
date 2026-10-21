"""Text-side probes of the size channel.

In the attribute ablation the `size` slot carries far more Dice than `location`.
The shipped prompt files show why: the size word is a hard three-level quantiser
of the ground-truth area fraction, with thresholds at 0.08 and 0.30 that hold
exactly across Kvasir, BKAI, ColonDB and BUSI. MedCLIPSeg's Appendix-C
Algorithm 1 reads that number off the mask.

These conditions test what the model actually uses from the caption:

  x_sizeonly            every slot ablated except size: is one word the whole
                        caption?
  x_size_<w>            the true caption with the size slot forced to <w>;
                        a dose-response on predicted area with everything else
                        held at its true value
  x_sizeonly_<w>        the bare frame with size forced (the purest scalar probe)
  x_bare_<w>            "a <w> region", with no lesion noun: does the model
                        need to be told what it is looking for?
  x_noun_<n>            the true caption with the lesion noun swapped for an
                        out-of-domain one (rock, coin). If Dice survives, the text
                        encoder is not contributing medical semantics.
  x_numeric             "... occupying N percent of the image" with the true
                        percent; a finer area code than the three-level word, so
                        it measures the headroom of the area channel itself.
                        Reads the mask.
  x_numeric_shuffled    the same sentence carrying another image's percent, the
                        matched control for x_numeric.

Coverage rule: a forced-size condition leaves a caption unchanged when it has
no size slot to force (BKAI 3/100, BUSI 13/78; the BUSI cases are the
"No tumor" empty-mask images). The unchanged count is written to the stats
file because those rows still enter the paired deltas.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from extentprobe.captions import SIZE_WORDS, read_prompts, schema_for
from extentprobe.conditions import CAPTION_ROOT, ablate
from extentprobe.masks import load_mask
from extentprobe.paths import SCORES

SIZE_RE = re.compile(r"\b(" + "|".join(SIZE_WORDS) + r")\b", re.I)
NOUN_RE = re.compile(r"\b(polyps?|tumou?rs?|lesions?)\b", re.I)
OUT_OF_DOMAIN_NOUNS = ("rock", "coin")

# Non-size slots, per schema, in the order they are stripped for the bare frame.
_STRIP = {"polyp": ("number", "shape", "colour", "location"),
          "busi": ("number", "shape", "location")}


def size_only(caption: str, schema: str) -> str:
    out = caption
    for a in _STRIP.get(schema, ()):
        out = ablate(out, a, schema)
    return out


def force_size(caption: str, word: str) -> tuple[str, bool]:
    """Replace every size word with `word`. Returns (caption, changed)."""
    if not SIZE_RE.search(caption):
        return caption, False
    return SIZE_RE.sub(word, caption), True


def swap_noun(caption: str, noun: str) -> tuple[str, bool]:
    if not NOUN_RE.search(caption):
        return caption, False
    return NOUN_RE.sub(noun, caption), True


def bare(word: str, schema: str) -> str:
    return (f"a {word} region in the image." if schema == "polyp"
            else f"A {word} region in the breast ultrasound image.")


def numeric(caption: str, pct: float, schema: str) -> str:
    """The bare frame carrying an explicit area percentage."""
    p = int(round(pct))
    if schema == "polyp":
        return f"one polyp occupying {p} percent of the image."
    return f"One tumor occupying {p} percent of the breast ultrasound image."


def build(dataset: str, seed: int = 0) -> tuple[dict[str, list[dict]], dict]:
    schema = schema_for(dataset)
    df = read_prompts(dataset, "Test_text_original")
    rows = df.to_dict(orient="records")

    conds: dict[str, list[dict]] = {}
    stats: dict[str, object] = {"dataset": dataset, "schema": schema, "n": len(rows)}

    conds["x_sizeonly"] = [{**r, "Description": size_only(str(r["Description"]), schema)}
                           for r in rows]

    for w in SIZE_WORDS:
        forced = [force_size(str(r["Description"]), w) for r in rows]
        conds[f"x_size_{w}"] = [{**r, "Description": c} for r, (c, _) in zip(rows, forced)]
        stats[f"x_size_{w}_unchanged"] = int(sum(1 for _, ch in forced if not ch))

        conds[f"x_sizeonly_{w}"] = [
            {**r, "Description": force_size(size_only(str(r["Description"]), schema), w)[0]}
            for r in rows]
        conds[f"x_bare_{w}"] = [{**r, "Description": bare(w, schema)} for r in rows]

    for n in OUT_OF_DOMAIN_NOUNS:
        swapped = [swap_noun(str(r["Description"]), n) for r in rows]
        conds[f"x_noun_{n}"] = [{**r, "Description": c} for r, (c, _) in zip(rows, swapped)]
        stats[f"x_noun_{n}_unchanged"] = int(sum(1 for _, ch in swapped if not ch))

    # The numeric area code reads the mask, so it is an oracle condition by
    # construction and is reported as one.
    pcts = []
    for r in rows:
        mask_name = str(r.get("Ground Truth", r["Image"])).strip()
        pcts.append(float(load_mask(dataset, mask_name, "Test").mean()) * 100.0)
    conds["x_numeric"] = [{**r, "Description": numeric(str(r["Description"]), p, schema)}
                          for r, p in zip(rows, pcts)]

    rng = np.random.default_rng(seed + 11)
    order = rng.permutation(len(rows))
    for _ in range(1000):
        if all(i != j for i, j in enumerate(order)):
            break
        order = rng.permutation(len(rows))
    conds["x_numeric_shuffled"] = [
        {**r, "Description": numeric(str(r["Description"]), pcts[j], schema)}
        for r, j in zip(rows, order)]

    stats["pct_mean"] = float(np.mean(pcts))
    stats["conditions"] = sorted(conds)
    return conds, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+",
                    default=["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB", "BUSI"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    all_stats = {}
    for ds in args.datasets:
        conds, stats = build(ds, seed=args.seed)
        out_dir = CAPTION_ROOT / ds
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in conds.items():
            with open(out_dir / f"{name}.jsonl", "w") as fh:
                for r in rows:
                    fh.write(json.dumps({
                        "Image": str(r["Image"]).strip(),
                        "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
                        "Description": str(r["Description"]).strip()}) + "\n")
        all_stats[ds] = stats
        print(f"{ds}: {len(conds)} conditions, {stats['n']} rows -> {out_dir}")
        print(f"   sizeonly   : {conds['x_sizeonly'][0]['Description']!r}")
        print(f"   size_large : {conds['x_size_large'][0]['Description']!r}")
        print(f"   bare_small : {conds['x_bare_small'][0]['Description']!r}")
        print(f"   noun_rock  : {conds['x_noun_rock'][0]['Description']!r}")
        print(f"   numeric    : {conds['x_numeric'][0]['Description']!r}")

    p = SCORES / "conditions_size.json"
    p.write_text(json.dumps(all_stats, indent=1))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
