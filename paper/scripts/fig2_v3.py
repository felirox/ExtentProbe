"""Fig. 2: how a benchmark caption is written.

    python paper/scripts/fig2_v3.py

(a) One colonoscopy image with the mask measurements drawn on it (grid, centroid). The table gives each
attribute of the caption template, its source (count, size and location from the reference mask; colour
and shape from VQA queries on the image, Poudel et al. 2024), and the word it produces.
(b) The size word against the true area for every single-lesion caption, with the 8 % / 30 % cuts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).parent))
from plots import FULL, INK, MASK, save                  # noqa: E402
from viz import REF, clean_ax, gt, image, thick_boundary  # noqa: E402

FH = 2.32
C_COUNT, C_SIZE, C_COLOUR, C_SHAPE, C_LOC = "#6A3D9A", MASK, "#8C6D31", "#1B7F6B", "#0072B2"
GREY = "#6b6b6b"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def inch(fig):
    return Affine2D().scale(1 / FULL, 1 / FH) + fig.transFigure


def size_frame() -> pd.DataFrame:
    from extentprobe.caption_leak_score import frame as cap_frame
    sets = [("Kvasir", "Train", "Train_text"), ("ClinicDB", "Train", "Train_text"), ("BKAI", "Train", "Train_text"),
            ("BUSI", "Train", "Train_text"), ("ColonDB", "Test", "Test_text_original")]
    d = []
    for ds, sp, f in sets:
        x = cap_frame(ds, sp, "Prompts_Folder", f)
        x = x[x.Description.str.match(r"(?i)^\s*one\b") & (x.area > 0)]
        x["w"] = x.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        d.append(x[["area", "w"]])
    return pd.concat(d)


def fig_generation():
    t, n = ("ColonDB", "11.png")
    im, g = image(t, n, side=448), None
    g = cv2.resize(gt(t, n).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST) > 0
    S = 448
    fig = plt.figure(figsize=(FULL, FH), layout=None, dpi=600)
    T = inch(fig)

    # ---------------- (a) the image with the measurements, and the table they fill
    IX, IY, IW = 0.05, 0.22, 1.72
    ax = fig.add_axes([IX / FULL, IY / FH, IW / FULL, IW / FH])
    clean_ax(ax)
    shown = im.copy()
    shown[thick_boundary(g, 2)] = REF
    ax.imshow(np.clip(shown, 0, 1))
    ax.set_xlim(0, S - 1); ax.set_ylim(S - 1, 0)
    yy, xx = np.nonzero(g); cy, cx = yy.mean(), xx.mean()
    for k in (1, 2):
        ax.plot([S * k / 3] * 2, [0, S], color="white", lw=0.5, alpha=0.7)
        ax.plot([0, S], [S * k / 3] * 2, color="white", lw=0.5, alpha=0.7)
    ax.plot(cx, cy, marker="+", ms=7, mew=1.2, color="white")
    area = g.mean() * 100
    fig.text(0.0, FH - 0.04, "(a)", transform=T, fontsize=8, fontweight="bold", va="top")
    fig.text(0.24, FH - 0.04, "how the caption is written: mask measurements and image queries", transform=T, fontsize=7.2, va="top")
    # table
    X1, X2, X3, XE = 1.98, 2.6, 4.3, 4.85          # column starts and right edge (inches)
    top, rh = 1.9, 0.235
    rule = lambda y, lw: fig.add_artist(plt.Line2D([X1, XE], [y, y], transform=T, color=INK, lw=lw))
    rule(top, 0.8)
    for x, h in ((X1, "attribute"), (X2, "source"), (X3, "word")):
        fig.text(x, top - 0.13, h, transform=T, fontsize=6.9, va="center", color=INK)
    rule(top - 0.26, 0.5)
    rows = [("count", "mask: 1 connected region", "one"),
            ("size", f"mask: {area:.0f}% of the image (8\u201330%)", "medium"),
            ("colour", "VQA query on the image", "white"),
            ("shape", "VQA query on the image", "circle"),
            ("location", "mask: centroid (+), right cell of 3\u00d73", "right")]
    y = top - 0.26 - rh / 2 - 0.03
    for a, m, wd in rows:
        fig.text(X1, y, a, transform=T, fontsize=6.9, va="center", color=INK)
        fig.text(X2, y, m, transform=T, fontsize=6.9, va="center", color=INK)
        fig.text(X3, y, wd, transform=T, fontsize=6.9, va="center", color=INK, style="italic")
        y -= rh
    rule(y + rh / 2 - 0.02, 0.8)
    fig.text(X1, y - 0.12, "caption:", transform=T, fontsize=6.9, va="center", color=GREY)
    fig.text(X1 + 0.5, y - 0.12, "\u201cone medium white circle polyp, located in right of the image\u201d",
             transform=T, fontsize=6.9, va="center", color=INK, style="italic")

    # ---------------- (b) size word vs true area
    d = size_frame()
    a3 = fig.add_axes([5.72 / FULL, 0.5 / FH, 1.4 / FULL, 1.5 / FH])
    rs = np.random.default_rng(0)
    for i, w in enumerate(("small", "medium", "large")):
        v = d[d.w == w].area.values * 100
        a3.scatter(v, i + rs.uniform(-0.28, 0.28, len(v)), s=1.3, color="#444",
                   alpha=0.32, lw=0)
    for th in (8, 30):
        a3.axvline(th, color=C_SIZE, lw=0.9)
        a3.text(th, 2.6, f"{th}%", color=C_SIZE, fontsize=6.6, ha="center", va="bottom")
    a3.set_xscale("log"); a3.set_xlim(0.1, 100)
    a3.set_xticks([0.1, 1, 10, 100]); a3.set_xticklabels(["0.1", "1", "10", "100"])
    ns = [int((d.w == w).sum()) for w in ("small", "medium", "large")]
    a3.set_yticks([0, 1, 2]); a3.set_yticklabels([f"{w}\n(n = {k})" for w, k in zip(("small", "medium", "large"), ns)],
                                                 fontsize=6.8, linespacing=1.0); a3.set_ylim(-0.55, 2.55)
    a3.tick_params(axis="y", length=0)
    a3.set_xlabel("true lesion area (% of image)", fontsize=6.9)
    ok = int(((d.w == "small") & (d.area < .08) | (d.w == "medium") & (d.area >= .08) & (d.area <= .3)
              | (d.w == "large") & (d.area > .3)).sum())
    a3.text(0.13, 2.2, f"{ok} of {len(d)}\ncaptions fall\nin their band", fontsize=6.5, color=GREY,
            va="center", ha="left", linespacing=1.1)
    fig.text(5.05, FH - 0.04, "(b)", transform=T, fontsize=8, fontweight="bold", va="top")
    fig.text(5.29, FH - 0.04, "size word against true area", transform=T, fontsize=7.2, va="top")
    save(fig, "fig_generation")


if __name__ == "__main__":
    fig_generation()
