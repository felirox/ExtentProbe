"""Colour-vision check of the figure palettes.

    python paper/scripts/cvd_check.py

Every colour group below is a set of colours that appear together in one figure and must be told apart.
Each colour is simulated for deuteranopia and protanopia (severity 1.0) with the matrices of
Machado, Oliveira and Fernandes (2009), "A physiologically-based model for simulation of color vision
deficiency", IEEE TVCG 15(6):1291-1298, as implemented in daltonlens (Simulator_Machado2009). Pairwise
distances are CIEDE2000 (skimage.color.deltaE_ciede2000) in CIELAB (D65). A pair below THRESH under normal
vision or either simulation is flagged; `cue` records the non-colour cue that separates the pair in the
figure (marker, line style, text label, position), so a flagged pair with a cue is acceptable.

Writes paper/data/cvd_check.json.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from daltonlens import simulate
from skimage.color import deltaE_ciede2000, rgb2lab

PAPER = Path(__file__).resolve().parent.parent
THRESH = 20.0

# colour constants as defined in plots.py, viz.py, plots_v2.py (C_ATTR, fig_leak shades) and fig4_tikz.py
GROUPS = {
    "concept palette (plots.py: attributes, decomposition, axis, ladder, retraining, leak (d))": {
        "MASK D55E00": "#D55E00", "SIZEONLY E69F00": "#E69F00", "IMAGE 0072B2": "#0072B2",
        "PRIOR 999999": "#999999", "TEXTFREE 009E73": "#009E73"},
    "error overlay (viz.py: TP/FP/FN on images)": {
        "TP F0E442": "#F0E442", "FP D55E00": "#D55E00", "FN 0072B2": "#0072B2"},
    "outline overlay (viz.py: prediction / reference)": {
        "PRED 00E5FF": "#00E5FF", "REF FFD600": "#FFD600"},
    "size-word shades (plots_v2.fig_leak (a)-(c))": {
        "small F6C7A6": "#F6C7A6", "medium E88A4A": "#E88A4A", "large D55E00": "#D55E00",
        "no size word 0072B2": "#0072B2"},
    "caption-attribute colours (plots_v2.C_ATTR, fig_attributes)": {
        "count 6A3D9A": "#6A3D9A", "size D55E00": "#D55E00", "colour 8C6D31": "#8C6D31",
        "shape 1B7F6B": "#1B7F6B", "location 0072B2": "#0072B2"},
    "architecture diagram (fig4_tikz.py)": {
        "leak B8332A": "#B8332A", "img 2B6A9E": "#2B6A9E", "okgreen 00795A": "#00795A"},
}

# non-colour cues that separate a pair in its figure (checked by viewing every rendered figure;
# pairs that never meet in one figure are not listed)
LABELLED = "every arm or method carries a text label (row labels, tick labels or direct labels)"
CUES = {
    ("MASK D55E00", "SIZEONLY E69F00"): LABELLED + "; fig_leak (d) with BUSI/QaTa-COV19 draws extent-only "
                                        "arms with open markers",
    ("MASK D55E00", "TEXTFREE 009E73"): LABELLED,
    ("SIZEONLY E69F00", "TEXTFREE 009E73"): LABELLED,
    ("PRIOR 999999", "TEXTFREE 009E73"): LABELLED + "; fig_leak (d) with BUSI/QaTa-COV19 draws Text-free arms "
                                         "with open markers",
    ("small F6C7A6", "medium E88A4A"): "ordinal shades of one hue; the size band is also read off the x position "
                                       "(true area), and the key names each shade",
    ("medium E88A4A", "large D55E00"): "as for small/medium",
    ("count 6A3D9A", "location 0072B2"): "fig_attributes: each column header names its attribute in text; the "
                                         "'extent only' and 'colour only' lines spell out the kept word",
    ("size D55E00", "colour 8C6D31"): "fig_attributes: column headers name the attribute in text",
    ("size D55E00", "shape 1B7F6B"): "fig_attributes: column headers name the attribute in text",
    ("colour 8C6D31", "shape 1B7F6B"): "fig_attributes: column headers name the attribute in text",
    ("leak B8332A", "okgreen 00795A"): "fig_extentseg: trained blocks carry a flame icon and the key names both; "
                                       "the mask-derived caption is labelled 'written from the mask'",
}

SIMS = {"deuteranopia": simulate.Deficiency.DEUTAN, "protanopia": simulate.Deficiency.PROTAN}


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def simulate_rgb(c, deficiency):
    sim = simulate.Simulator_Machado2009()
    return sim.simulate_cvd(c.reshape(1, 1, 3), deficiency, severity=1.0).reshape(3)


def lab(c):
    return rgb2lab(c.reshape(1, 1, 3).astype(float) / 255).reshape(3)


def main():
    out = {"method": "Machado et al. 2009 (daltonlens), severity 1.0; CIEDE2000; threshold " + str(THRESH),
           "groups": {}}
    flagged = []
    for g, cols in GROUPS.items():
        rows = []
        for (na, ha), (nb, hb) in itertools.combinations(cols.items(), 2):
            a, b = rgb(ha), rgb(hb)
            d = {"normal": float(deltaE_ciede2000(lab(a), lab(b)))}
            for s, dfc in SIMS.items():
                d[s] = float(deltaE_ciede2000(lab(simulate_rgb(a, dfc)), lab(simulate_rgb(b, dfc))))
            low = min(d.values()) < THRESH
            cue = CUES.get((na, nb)) or CUES.get((nb, na))
            rows.append({"a": na, "b": nb, **{k: round(v, 1) for k, v in d.items()}, "below_threshold": low,
                         "cue": cue if low else None})
            if low:
                flagged.append((g, na, nb, round(min(d.values()), 1), cue))
        out["groups"][g] = rows
    out["flagged"] = [{"group": g, "a": a, "b": b, "min_dE": m, "cue": c} for g, a, b, m, c in flagged]
    out["flagged_without_cue"] = [f for f in out["flagged"] if not f["cue"]]
    (PAPER / "data" / "cvd_check.json").write_text(json.dumps(out, indent=1))
    for g, a, b, m, c in flagged:
        print(f"[{g[:28]}] {a} vs {b}: min dE {m}  cue: {c or 'NONE'}")
    print(f"wrote data/cvd_check.json ({len(flagged)} pairs below {THRESH}, "
          f"{len(out['flagged_without_cue'])} without a non-colour cue)")


if __name__ == "__main__":
    main()
