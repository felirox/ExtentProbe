"""`x_lobeonly`: the extent-sufficiency condition for QaTa-COV19 in MedCLIPSeg's register.

The leakage protocol asks two complementary questions of every model: what the
extent slot alone buys (sufficiency), and what removing it costs (necessity). On
the polyp and breast-ultrasound targets these are `x_sizeonly` and `abl_size`. On
QaTa, `x_abllobe` keeps laterality and count and drops the lobe clause; this module
builds its complement. Sufficiency is the sharper of the two, because a necessity
figure also measures whatever the remaining slots can stand in for.

RecLMIS has both conditions in its own (LViT) register (`x_lobeonly_lvit`). This is
the MedCLIPSeg-register counterpart, so the two architectures are compared on the
same quantity rather than across caption registers.

Construction: parse each released caption to its content tuple with the parser in
`conditions_paraphrase.py` (2113/2113 coverage), then render the dominant
MedCLIPSeg frame with laterality and count removed and the lobe clause untouched:

    oracle       Bilateral pulmonary infection involving two regions with
                 involvement of all left lung and all right lung
    x_abllobe    Bilateral pulmonary infection involving two regions
    x_lobeonly   Pulmonary infection with involvement of all left lung and
                 all right lung

Nothing is added to any caption and no mask is read.

    python -m extentprobe.conditions_lobeonly --dry-run
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from extentprobe.conditions_paraphrase import CAPTION_ROOT, _lobes, qata_parse

DATASET = "Covid19"
NAME = "x_lobeonly"


def render(caption: str) -> str:
    c = qata_parse(caption)
    lobes = _lobes(c, article=True)          # the verbose register takes the article
    if not lobes:                            # no lobe named: nothing to keep
        return "Pulmonary infection"
    return "Pulmonary infection with involvement of " + " and ".join(lobes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = CAPTION_ROOT / DATASET
    rows = [json.loads(l) for l in (root / "oracle.jsonl").open()]
    out = [{**r, "Description": render(r["Description"])} for r in rows]

    for r, o in list(zip(rows, out))[:3]:
        print(f"  oracle     {r['Description']}\n  {NAME}  {o['Description']}\n")
    print(f"{len(out)} captions; {len(set(o['Description'] for o in out))} distinct")
    if args.dry_run:
        return
    with (root / f"{NAME}.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"wrote {root / f'{NAME}.jsonl'}")


if __name__ == "__main__":
    main()
