"""Per-attribute sufficiency beside necessity: the two halves of "what is the caption for?".

Necessity blanks one slot of the released caption and measures what the model loses
(`abl_<attr>`). It understates any slot the others can stand in for, and overstates
none. Sufficiency is the complement: give the model that slot and nothing else
(`x_<attr>only`) and measure what it gains over no caption.

    sufficiency(attr) = (x_<attr>only - null) / (oracle - null)
    necessity(attr)   = (oracle - abl_<attr>) / (oracle - null)

Both are shares of the same published gain, so they are directly comparable, and the
gap between them is slot redundancy. Either one alone misleads in a known direction,
so the table always prints the pair.

Pooled polyp (n=681) and BUSI (n=78) are kept apart throughout: BUSI's `shuffled`
sits below its `null`, so its decomposition is atypical and is not pooled into the
polyp figure.

Usage: python -m extentprobe.sufficiency_table
Outputs: data/scores/sufficiency_table.{md,json}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
NBOOT = 10000
SEED = 0

POLYP = [("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"), ("Kvasir", "CVC300"),
         ("Kvasir", "BKAI"), ("Kvasir", "ColonDB")]
BUSI = [("BUSI", "BUSI")]
QATA = [("Covid19", "Covid19")]

# attribute -> (sufficiency arm, necessity arm). The caption generators name the
# same slot `count` on the "only" side and `number` on the ablation side.
ATTRS = {
    "extent (size / lobe)": ("x_sizeonly", "abl_size"),
    "location": ("x_locationonly", "abl_location"),
    "count": ("x_countonly", "abl_number"),
    "shape": ("x_shapeonly", "abl_shape"),
    "colour": ("x_colouronly", "abl_colour"),
}
QATA_ATTRS = {
    "extent (size / lobe)": ("x_lobeonly", "x_abllobe"),
    "location": (None, "abl_location"),
    "count": (None, "x_ablcount"),
    "laterality": (None, "x_abllat"),
}


def sheet(pairs: list[tuple[str, str]]) -> pd.DataFrame | None:
    frames = []
    for src, tgt in pairs:
        f = INDEX / f"scores_{src}__{tgt}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d["image"] = tgt + "/" + d["image"].astype(str)
        frames.append(d)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).pivot_table(
        index="image", columns="condition", values="dsc", aggfunc="first")


def ratio(num: np.ndarray, den: np.ndarray, rng) -> dict:
    idx = rng.integers(0, len(num), (NBOOT, len(num)))
    s = num[idx].mean(1) / den[idx].mean(1)
    return {"value": float(num.mean() / den.mean()) * 100,
            "ci": [float(np.percentile(s, 2.5)) * 100, float(np.percentile(s, 97.5)) * 100],
            "delta": float(num.mean())}


def block(name: str, w: pd.DataFrame | None, attrs: dict, rng,
          out: dict, rows: list[dict]) -> None:
    if w is None or not {"oracle", "null"} <= set(w.columns):
        print(f"{name}: not scored yet")
        return
    w = w.dropna(subset=["oracle", "null"])
    ref = w["oracle"].to_numpy() * 100
    nul = w["null"].to_numpy() * 100
    den = ref - nul
    print(f"\n=== {name} (n={len(w)}) — published gain {den.mean():+.2f} DSC ===")
    print(f"{'attribute':22s} {'sufficiency %':>28s} {'necessity %':>28s}   redundancy")
    out[name] = {"n": int(len(w)), "gain": float(den.mean()), "attrs": {}}
    def arm(name: str, kind: str) -> dict | None:
        """Pair within the images this condition covers, so that a partly scored
        condition does not change the denominator of the others."""
        if name not in w:
            return None
        sub = w.dropna(subset=[name])
        if len(sub) < 10:
            return None
        r, nl = sub["oracle"].to_numpy() * 100, sub["null"].to_numpy() * 100
        a = sub[name].to_numpy() * 100
        res = ratio((a - nl) if kind == "suff" else (r - a), r - nl, rng)
        res["n"] = int(len(sub))
        return res

    for attr, (s_arm, n_arm) in attrs.items():
        s, n = arm(s_arm, "suff"), arm(n_arm, "nec")
        f = lambda x: (f"{x['value']:6.1f} [{x['ci'][0]:6.1f},{x['ci'][1]:6.1f}] n={x['n']:4d}"
                       if x else f"{'not scored':>28s}")
        gap = (f"{s['value'] - n['value']:+6.1f} pts" if s and n else "—")
        print(f"{attr:22s} {f(s):>28s} {f(n):>28s}   {gap}")
        out[name]["attrs"][attr] = {"sufficiency": s, "necessity": n,
                                    "arms": [s_arm, n_arm]}
        rows.append({"split": name, "attribute": attr,
                     "sufficiency %": f"{s['value']:.1f} [{s['ci'][0]:.1f}, {s['ci'][1]:.1f}]" if s else "—",
                     "necessity %": f"{n['value']:.1f} [{n['ci'][0]:.1f}, {n['ci'][1]:.1f}]" if n else "—",
                     "redundancy (pts)": f"{s['value'] - n['value']:+.1f}" if s and n else "—"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-out", default=str(INDEX / "sufficiency_table.md"))
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    out: dict = {"n_boot": NBOOT, "seed": SEED}
    rows: list[dict] = []

    block("polyp pooled (5 targets)", sheet(POLYP), ATTRS, rng, out, rows)
    block("BUSI", sheet(BUSI), ATTRS, rng, out, rows)
    block("QaTa-COV19", sheet(QATA), QATA_ATTRS, rng, out, rows)
    for src, tgt in POLYP:
        block(f"  {tgt}", sheet([(src, tgt)]), ATTRS, rng, out, rows)

    (INDEX / "sufficiency_table.json").write_text(json.dumps(out, indent=1, default=float))
    md = ["# Per-attribute sufficiency vs necessity",
          "",
          "Both are shares of the same published gain (`oracle` − `null`).",
          "Sufficiency = that slot alone vs no caption. Necessity = cost of blanking it.",
          "Redundancy = sufficiency − necessity: how much of the slot's content the",
          "other slots can stand in for. Paired bootstrap 10 000, seed 0.",
          "",
          pd.DataFrame(rows).to_markdown(index=False)]
    Path(args.md_out).write_text("\n".join(md) + "\n")
    print(f"\nwrote {args.md_out} and {INDEX / 'sufficiency_table.json'}")


if __name__ == "__main__":
    main()
