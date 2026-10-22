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
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

sys.path.insert(0, str(Path(__file__).parent))
from plots import FULL, IMAGE, INK, MASK, MASK_L, advance, save                  # noqa: E402
from viz import REF, clean_ax, gt, image, thick_boundary  # noqa: E402

FH = 2.0
C_SIZE = C_MASK = MASK
C_IMG = IMAGE
C_MASK_L = MASK_L
C_MASK_RGB = [int(MASK[i:i + 2], 16) / 255 for i in (1, 3, 5)]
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


def rich_line(fig, T, x, y, parts, fs):
    """Draw [(text, colour, bold)] on one line at (x, y) inches with the font's own spacing.
    Returns {word: (x0, x1)} in inches for the coloured parts."""
    sp = advance(" ", fs, italic=True)
    out = {}
    for w, col, bold in parts:
        fig.text(x, y, w, transform=T, fontsize=fs, color=col, style="italic",
                 fontweight="bold" if bold else "normal", va="baseline")
        ww = advance(w, fs, bold, italic=True)
        if col != INK:
            out[w.strip("\u201c\u201d,")] = (x, x + ww)
        x += ww + sp
    return out


def spread(centres, width, lo, hi):
    """Move panel centres apart until neighbours are `width` apart, staying inside [lo, hi]."""
    c = list(centres)
    for _ in range(50):
        for i in range(1, len(c)):
            if c[i] - c[i - 1] < width:
                d = (width - (c[i] - c[i - 1])) / 2
                c[i - 1] -= d; c[i] += d
        shift = max(0, lo - c[0]) - max(0, c[-1] - hi)
        c = [v + shift for v in c]
    return c


def fig_generation():
    t, n = ("ColonDB", "11.png")
    im = image(t, n, side=448)
    g = cv2.resize(gt(t, n).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST) > 0
    S = 448
    fig = plt.figure(figsize=(FULL, FH), layout=None, dpi=600)
    T = inch(fig)
    yy, xx = np.nonzero(g); cy, cx = yy.mean(), xx.mean()
    area = g.mean() * 100
    col_c, row_c = int(cx // (S / 3)), int(cy // (S / 3))

    # ---------------- (a) the image and the caption it receives; each word linked to where it comes from
    fig.text(0.0, FH - 0.04, "(a)", transform=T, fontsize=8, fontweight="bold", va="top")
    fig.text(0.24, FH - 0.04, "how a caption is written", transform=T, fontsize=7.5, va="top")
    IX, IY, IW = 0.0, 0.12, 1.6
    ax = fig.add_axes([IX / FULL, IY / FH, IW / FULL, IW / FH])
    clean_ax(ax)
    shown = im.copy()
    shown[thick_boundary(g, 2)] = REF
    ax.imshow(np.clip(shown, 0, 1))
    ax.set_xlim(0, S - 1); ax.set_ylim(S - 1, 0)

    # caption sentence, coloured by source
    fs = 8.5
    parts = [("\u201cone", C_MASK, True), ("medium", C_MASK, True), ("white", C_IMG, True), ("circle", C_IMG, True),
             ("polyp, located in", INK, False), ("right", C_MASK, True), ("of the image\u201d", INK, False)]
    CY = IY + IW - 0.2
    pos = rich_line(fig, T, 1.86, CY, parts, fs)

    # one small panel per attribute, under its word
    PW, PY = 0.62, IY + 0.36
    groups = [("one",), ("medium",), ("white", "circle"), ("right",)]
    centres = spread([(pos[g_[0]][0] + pos[g_[-1]][1]) / 2 for g_ in groups], PW + 0.12, 1.86 + PW / 2, 4.95 - PW / 2)
    y0, x0m, y1, x1m = yy.min(), xx.min(), yy.max(), xx.max()
    pad = 40
    crop = (slice(max(0, y0 - pad), min(S, y1 + pad)), slice(max(0, x0m - pad), min(S, x1m + pad)))
    labels = ["1 region", f"area {area:.0f}%", "\u201ccolour?\u201d \u201cshape?\u201d", "centroid cell"]
    for k, (grp, xc) in enumerate(zip(groups, centres)):
        pa = fig.add_axes([(xc - PW / 2) / FULL, PY / FH, PW / FULL, PW / FH])
        clean_ax(pa)
        colr = C_IMG if k == 2 else C_MASK
        for sp_ in pa.spines.values():
            sp_.set_visible(True); sp_.set_color(colr); sp_.set_linewidth(0.9)
        if k == 0:                                   # count: the connected region of the mask
            m = g[crop]
            pa.imshow(np.where(m[..., None], np.array(C_MASK_RGB), 1.0) * np.ones(3), interpolation="nearest")
            yy2, xx2 = np.nonzero(m)
            pa.text(xx2.mean(), yy2.mean(), "1", ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        elif k == 1:                                 # size: three equal bands, cut at the 8% and 30% thresholds
            pa.set_xlim(0, 1); pa.set_ylim(0, 1)
            B = [(0.1, 8, "S", "#f4f4f4"), (8, 30, "M", C_MASK_L), (30, 100, "L", "#f4f4f4")]
            bx = lambda i: 0.08 + 0.84 * i / 3
            for i, (lo, hi, wd, shade) in enumerate(B):
                pa.add_patch(Rectangle((bx(i), 0.42), bx(i + 1) - bx(i), 0.22, fc=shade, ec="#999", lw=0.4))
                pa.text((bx(i) + bx(i + 1)) / 2, 0.25, wd, ha="center", va="center", fontsize=7,
                        color=C_MASK if wd == "M" else GREY)
            i = next(j for j, b in enumerate(B) if b[0] <= area < b[1])           # marker placed by log area within its band
            ax_ = bx(i) + (bx(i + 1) - bx(i)) * (np.log10(area) - np.log10(B[i][0])) / (np.log10(B[i][1]) - np.log10(B[i][0]))
            pa.plot([ax_] * 2, [0.40, 0.66], color=INK, lw=1.1)
            pa.plot(ax_, 0.74, marker="v", ms=3.5, color=INK)
        elif k == 2:                                 # colour and shape: questions asked of the image
            fov = im.max(axis=2) > 0.08                  # crop square inside the endoscope's field of view
            side = max(y1 - y0, x1m - x0m) + 2 * pad
            r = int(cy); cols = np.nonzero(fov[r])[0]; xr = cols.max() - 4 if cols.size else S
            cx0 = int(min(max(0, cx - side / 2), xr - side)); cy0 = int(min(max(0, cy - side / 2), S - side))
            pa.imshow(np.clip(im[cy0:cy0 + side, max(0, cx0):cx0 + side], 0, 1))
        else:                                        # location: centroid on the 3x3 grid
            pa.imshow(np.where(g[..., None], np.array([0.78, 0.78, 0.78]), 1.0) * np.ones(3))
            pa.add_patch(Rectangle((col_c * S / 3, row_c * S / 3), S / 3, S / 3, fc=C_MASK, alpha=0.25, ec="none"))
            for q in (1, 2):
                pa.axvline(S * q / 3, color="#888", lw=0.5); pa.axhline(S * q / 3, color="#888", lw=0.5)
            pa.plot(cx, cy, marker="+", color=INK, ms=6, mew=1.2)
            pa.set_xlim(0, S - 1); pa.set_ylim(S - 1, 0)
        fig.text(xc, PY - 0.05, labels[k], transform=T, ha="center", va="top", fontsize=7, color=colr)
        for j, key in enumerate(grp):                # leader from each word down to its panel
            wx0, wx1 = pos[key]
            tx = xc + (j - (len(grp) - 1) / 2) * 0.22
            fig.add_artist(matplotlib.patches.FancyArrowPatch(((wx0 + wx1) / 2, CY - 0.05), (tx, PY + PW + 0.03),
                           transform=T, arrowstyle="-|>", mutation_scale=6, color=colr, lw=0.7, shrinkA=0, shrinkB=0))
    # key, bottom
    fig.text(1.86, 0.02, "\u25A0", transform=T, fontsize=7, color=C_MASK, va="bottom")
    fig.text(1.98, 0.02, "measured on the reference mask", transform=T, fontsize=7, color=INK, va="bottom")
    fig.text(3.62, 0.02, "\u25A0", transform=T, fontsize=7, color=C_IMG, va="bottom")
    fig.text(3.74, 0.02, "answered from the image by a VQA model", transform=T, fontsize=7, color=INK, va="bottom")

    # ---------------- (b) size word vs true area
    d = size_frame()
    a3 = fig.add_axes([5.72 / FULL, 0.42 / FH, 1.4 / FULL, 1.3 / FH])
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
    a3.set_xlabel("lesion area (% of image)", fontsize=7)
    ok = int(((d.w == "small") & (d.area < .08) | (d.w == "medium") & (d.area >= .08) & (d.area <= .3)
              | (d.w == "large") & (d.area > .3)).sum())
    a3.text(0.12, 2.25, f"{ok} of {len(d)}\nin their band", fontsize=7, color=GREY,
            va="center", ha="left", linespacing=1.1)
    fig.text(5.05, FH - 0.04, "(b)", transform=T, fontsize=8, fontweight="bold", va="top")
    fig.text(5.29, FH - 0.04, "size word against lesion area", transform=T, fontsize=7.5, va="top")
    save(fig, "fig_generation")


if __name__ == "__main__":
    fig_generation()
