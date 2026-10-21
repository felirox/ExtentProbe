"""Compact versions of the data figures, drawn in the house style of plots.py.

    python paper/scripts/plots_v2.py [names]

Design rules: black labels outside the images, no explanatory text inside panels (that lives in the
LaTeX caption), one accent colour (MASK) for anything derived from the reference mask, Dice values as
small corner numerals, reference boundary drawn on every overlay so no separate reference panel is
needed.
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
import plots as P                                                       # noqa: E402  (style, data, colours)
from plots import (COL, FULL, IMAGE, INK, MASK, MASK_L, N, PRIOR, SIZEONLY, TEXTFREE, ARM, ARM_NAME,
                   BKAI_S, CXR_BIG, CXR_SMALL, PAIRS, save, letter)       # noqa: E402
from common import scores                                               # noqa: E402
from viz import FN, FP, TP, PRED, REF, clean_ax, dice, gt, gt_fill, image, outline_overlay, overlay, pmap  # noqa: E402

GREY = "#6b6b6b"
STROKE = [pe.withStroke(linewidth=1.6, foreground="black")]
KEY = [Patch(fc=(*PRED, 0.45), ec=PRED, lw=1.2, label="model prediction"),
       Line2D([], [], color=REF, lw=1.8, path_effects=[pe.withStroke(linewidth=3.2, foreground="black")],
              label="reference mask")]


def num(ax, v, fs=6.8):
    ax.text(0.95, 0.05, f"{v:.0f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=fs,
            color="white", fontweight="bold", path_effects=STROKE)


def tile(ax, t, n, cond, tag=None, show=True, reference=False):
    im, g = image(t, n), gt(t, n)
    clean_ax(ax)
    if reference:
        ax.imshow(outline_overlay(im, None, g)); return None
    p = pmap(t, n, cond, tag) > 0.5
    ax.imshow(outline_overlay(im, p, g))
    d = dice(p, g)
    if show:
        num(ax, d)
    return d


def axin(fig, x, y, w, h):
    """add_axes in inches from the bottom-left corner of the figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def outline(ax, color=MASK, lw=1.5):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(lw)


def key_legend(fig, anchor, ncol=None, extra=(), fs=6.8, loc="upper center"):
    """The one image key used in every qualitative figure."""
    h = list(KEY) + list(extra)
    leg = fig.legend(handles=h, loc=loc, bbox_to_anchor=anchor, ncol=ncol or len(h), fontsize=6.8,
                     frameon=False, handlelength=1.4, handleheight=0.9, columnspacing=1.4, handletextpad=0.5)
    return leg


def words_layout(ax, x0, y0, parts, width, fs, line_h):
    """Place [(text, colour, style)] word by word, wrapping at `width` (axes fraction).
    style: "" | "b" (bold) | "s" (struck through). Returns the list of word extents."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    x, y = x0, y0
    sp = None
    out = []
    for text, col, st in parts:
        for k, w in enumerate(text.split(" ")):
            if w == "":
                continue
            o = ax.text(x, y, w, fontsize=fs, color=col, fontweight="bold" if "b" in st else "normal",
                        transform=ax.transAxes, ha="left", va="baseline")
            ex = o.get_window_extent(renderer=rend)
            (ax0, ay0), (ax1, ay1) = inv.transform([(ex.x0, ex.y0), (ex.x1, ex.y1)])
            if sp is None:
                s_o = ax.text(0, 0, "a a", fontsize=fs, transform=ax.transAxes)
                e1 = s_o.get_window_extent(renderer=rend).width; s_o.remove()
                s_o = ax.text(0, 0, "aa", fontsize=fs, transform=ax.transAxes)
                e2 = s_o.get_window_extent(renderer=rend).width; s_o.remove()
                sp = 1.25 * (e1 - e2) / ax.get_window_extent(renderer=rend).width
            wdt = ax1 - ax0
            if x + wdt > x0 + width and x > x0:
                x, y = x0, y - line_h
                o.set_position((x, y))
                ax0, ax1 = x, x + wdt
            if "s" in st:
                ax.plot([x, x + wdt], [y + line_h * 0.28] * 2, color=col, lw=0.8, transform=ax.transAxes, clip_on=False)
            out.append((w, x, x + wdt, y))
            x += wdt + sp
    return out


# ======================================================================== Fig. 1
def fig_teaser():
    fig = plt.figure(figsize=(COL, 2.55), layout=None)
    rows = [(BKAI_S, "Colonoscopy", [("empty caption", "null"), ("“small”", "x_size_small"), ("“large”", "x_size_large")]),
            (CXR_BIG, "Chest X-ray", [("empty caption", "null"), ("“the lower right lung”", "x_lobe_1"),
                                      ("“all left lung and\nall right lung”", "x_lobe_6")])]
    L, W, G, H = 0.075, 0.298, 0.012, 0.36
    ys = [0.555, 0.105]
    for r, ((t, n), lab, cols) in enumerate(rows):
        for c, (h, cond) in enumerate(cols):
            ax = fig.add_axes([L + c * (W + G), ys[r], W, H])
            tile(ax, t, n, cond)
            ax.set_title(h, fontsize=6.3 if "\n" in h else 6.8, pad=2, color=INK, linespacing=0.95,
                         fontweight="bold" if c else "normal")
        fig.text(0.035, ys[r] + H / 2, lab, rotation=90, ha="center", va="center", fontsize=7)
    key_legend(fig, (0.54, 0.075))
    save(fig, "fig_teaser_col")


# ======================================================================== Fig. 2
def fig_generation():
    import cv2
    from extentprobe.caption_leak_score import frame as cap_frame
    t, n = ("ColonDB", "11.png")
    im, g = image(t, n), gt(t, n)
    FH = 2.25
    fig = plt.figure(figsize=(FULL, FH), layout=None)
    # (a) image with reference
    a = axin(fig, 0.0, 0.42, 1.45, 1.45)
    clean_ax(a); a.imshow(outline_overlay(im, None, g))
    fig.text(0.0, (FH - 0.12) / FH, "(a)", fontsize=8, fontweight="bold", va="top")
    fig.text(0.28 / FULL, (FH - 0.12) / FH, "image and reference mask", fontsize=7.2, va="top")
    # (b) five measurements, each drawn from the mask
    area = g.mean()
    yy, xx = np.nonzero(g)
    cy, cx = yy.mean(), xx.mean()
    ncomp = cv2.connectedComponents(g.astype(np.uint8))[0] - 1
    col = im[g].mean(0)
    x0, w_, gap = 1.72, 0.66, 0.1
    words = []
    for k in range(5):
        ax = axin(fig, x0 + k * (w_ + gap), 0.72, w_, w_)
        clean_ax(ax)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#bbbbbb"); sp.set_linewidth(0.6)
        if k == 0:        # count: connected components
            ax.imshow(np.where(g[..., None], np.array([0.25, 0.25, 0.25]), 1.0) * np.ones(3))
            ax.text(cx, cy, "1", color="white", ha="center", va="center", fontsize=9, fontweight="bold")
            head, word = f"components: {ncomp}", "one"
        elif k == 1:      # size: area on a scale with the two thresholds
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.add_patch(Rectangle((0.08, 0.42), 0.84, 0.16, fc="#eeeeee", ec="none"))
            lx = lambda v: 0.08 + 0.84 * (np.log10(v) + 3) / 3      # 0.1%..100% on log scale
            ax.add_patch(Rectangle((lx(0.08), 0.42), lx(0.30) - lx(0.08), 0.16, fc=MASK_L, ec="none"))
            for th in (0.08, 0.30):
                ax.plot([lx(th)] * 2, [0.36, 0.64], color=MASK, lw=0.8)
            ax.plot(lx(area), 0.5, marker="v", color=INK, ms=5, transform=ax.transData)
            ax.text(lx(area), 0.72, f"{area*100:.0f}%", ha="center", fontsize=6.6)
            ax.text(lx(0.08) - 0.02, 0.22, "8%", ha="right", fontsize=6.3, color=MASK)
            ax.text(lx(0.30) + 0.02, 0.22, "30%", ha="left", fontsize=6.3, color=MASK)
            head, word = "area of the mask", "medium"
        elif k == 2:      # colour: mean colour inside the mask
            crop = np.where(g[..., None], im, 1.0)
            ax.imshow(crop)
            ax.add_patch(Rectangle((150, 150), 60, 60, fc=col, ec="white", lw=0.8))
            head, word = "colour inside", "white"
        elif k == 3:      # shape: outline and fitted circle
            ax.imshow(np.ones((224, 224, 3)))
            cnt, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = max(cnt, key=cv2.contourArea)[:, 0, :]
            ax.plot(c[:, 0], c[:, 1], color=INK, lw=1.0)
            (ex, ey), rad = cv2.minEnclosingCircle(c)
            ax.add_patch(matplotlib.patches.Circle((ex, ey), rad, fc="none", ec=MASK, lw=0.8, ls="--"))
            ax.set_xlim(0, 223); ax.set_ylim(223, 0)
            head, word = "outline", "circle"
        else:             # location: centroid on a 3x3 grid
            ax.imshow(np.where(g[..., None], np.array([0.8, 0.8, 0.8]), 1.0) * np.ones(3))
            for q in (1, 2):
                ax.axvline(224 * q / 3, color="#888", lw=0.6); ax.axhline(224 * q / 3, color="#888", lw=0.6)
            ax.add_patch(Rectangle((224 * 2 / 3, 224 / 3), 224 / 3, 224 / 3, fc=IMAGE, alpha=0.18, ec="none"))
            ax.plot(cx, cy, marker="+", color=IMAGE, ms=8, mew=1.5)
            ax.set_xlim(0, 223); ax.set_ylim(223, 0)
            head, word = "centroid cell", "right"
        ax.set_title(head, fontsize=6.7, pad=2)
        xc = (x0 + k * (w_ + gap) + w_ / 2) / FULL
        fig.add_artist(matplotlib.patches.FancyArrowPatch((xc, 0.7 / FH), (xc, 0.52 / FH), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=7, color="#777", lw=0.7))
        fig.text(xc, 0.42 / FH, word, ha="center", va="center", fontsize=7.6, fontweight="bold",
                 color=MASK if k == 1 else INK)
    fig.text(x0 / FULL, (FH - 0.12) / FH, "(b)", fontsize=8, fontweight="bold", va="top")
    fig.text((x0 + 0.28) / FULL, (FH - 0.12) / FH, "each word of the caption is a measurement on the mask", fontsize=7.2, va="top")
    fig.text((x0 + 2.5 * (w_ + gap) - gap / 2) / FULL, 0.13 / FH,
             "“one medium white circle polyp, located in right of the image”", ha="center", va="center",
             fontsize=7.3, style="italic")
    # (c) size word vs true area
    a3 = axin(fig, 5.95, 0.42, 1.18, 1.45)
    rs = np.random.default_rng(0)
    sets = [("Kvasir", "Train", "Train_text"), ("ClinicDB", "Train", "Train_text"), ("BKAI", "Train", "Train_text"),
            ("BUSI", "Train", "Train_text"), ("ColonDB", "Test", "Test_text_original")]
    d = []
    for ds, sp, f in sets:
        x = cap_frame(ds, sp, "Prompts_Folder", f)
        x = x[x.Description.str.match(r"(?i)^\s*one\b") & (x.area > 0)]
        x["w"] = x.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        d.append(x[["area", "w"]])
    d = pd.concat(d)
    for i, w in enumerate(("small", "medium", "large")):
        x = d[d.w == w].area.values * 100
        a3.scatter(x, i + rs.uniform(-0.28, 0.28, len(x)), s=1.2, color=MASK if w == "medium" else INK,
                   alpha=0.3, lw=0)
    for th in (8, 30):
        a3.axvline(th, color=MASK, lw=0.8)
    a3.set_xscale("log"); a3.set_xlim(0.1, 100)
    a3.set_xticks([0.1, 1, 10, 100]); a3.set_xticklabels(["0.1", "1", "10", "100"])
    a3.set_yticks([0, 1, 2]); a3.set_yticklabels(["small", "medium", "large"]); a3.set_ylim(-0.55, 2.55)
    a3.tick_params(axis="y", length=0)
    a3.set_xlabel("true area (% of image)", fontsize=6.9)
    fig.text(5.5 / FULL, (FH - 0.12) / FH, "(c)", fontsize=8, fontweight="bold", va="top")
    fig.text(5.78 / FULL, (FH - 0.12) / FH, "size word vs. area", fontsize=7.2, va="top")
    save(fig, "fig_generation")


# ======================================================================== Fig. 3
def fig_protocol():
    t, n = ("Kvasir", "cju1c8ffau5770835g0g343o8.png")
    LEAK = "#B8332A"
    q = ("\u201c", "\u201d")
    cols = [("reference", None, [("(caption not used)", GREY, "")]),
            ("matched", "oracle", [(q[0] + "one small white triangular polyp, located in bottom of the image" + q[1], INK, "")]),
            ("empty", "null", [(q[0] + "a medical image" + q[1], INK, "")]),
            ("mismatched", "shuffled", [(q[0] + "one", INK, ""), ("medium", LEAK, "b"), ("white", INK, ""), ("oval", LEAK, ""),
                                        ("polyp, located in", INK, ""), ("center", LEAK, ""), ("of the image" + q[1], INK, "")]),
            ("size removed", "abl_size", [(q[0] + "one", INK, ""), ("small", LEAK, "s"),
                                          ("white triangular polyp, located in bottom of the image" + q[1], INK, "")]),
            ("size only", "x_sizeonly", [(q[0] + "small", LEAK, "b"), ("polyp, located in of the image" + q[1], INK, "")]),
            ("size forced to large", "x_size_large", [(q[0] + "one", INK, ""), ("large", LEAK, "b"),
                                                     ("white triangular polyp, located in bottom of the image" + q[1], INK, "")])]
    FH = 1.98
    fig = plt.figure(figsize=(FULL, FH), layout=None, dpi=600)
    W, G, Y0 = 0.94, 0.08, 0.53           # tile side, gap, tile bottom (inches)
    xs = []
    for c, (h, cond, words) in enumerate(cols):
        x0 = c * (W + G) + (0.09 if c else 0)
        xs.append(x0)
        ax = axin(fig, x0, Y0, W, W)
        tile(ax, t, n, cond, reference=cond is None)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#b5b5b5"); sp.set_linewidth(0.6)
        ax.set_title(h, fontsize=6.9, pad=2.5, fontweight="bold" if c else "normal")
        # the caption the model received, set in the tile's own column
        ct = axin(fig, x0, 0.02, W, Y0 - 0.07); ct.axis("off")
        words_layout(ct, 0.0, 0.84, words, 1.0, 6.2, 0.215)
    xd = xs[1] - 0.09
    fig.add_artist(Line2D([xd / FULL] * 2, [0.04 / FH, (Y0 + W) / FH], transform=fig.transFigure, color="#9a9a9a",
                          lw=0.6, ls=(0, (2, 2))))
    yb = (Y0 + W + 0.21) / FH
    x1, x2 = xs[1] / FULL, (xs[-1] + W) / FULL
    fig.add_artist(Line2D([x1, x1, x2, x2], [yb - 0.03, yb, yb, yb - 0.03], transform=fig.transFigure, color="#666", lw=0.6))
    fig.text((x1 + x2) / 2, yb + 0.015, "the same model and image, given six different captions",
             ha="center", va="bottom", fontsize=6.9, color="#444")
    key_legend(fig, ((xs[0] + W / 2) / FULL, yb - 0.04), ncol=1, loc="lower center")
    save(fig, "fig_protocol")


# ======================================================================== Fig. 5
def fig_decomposition():
    """(a) the three captions for one test image and what P and G mean there; (b) P and G per benchmark."""
    lp, cis = N["protocol"], N["decomp_ci"]
    FH = 4.8
    fig = plt.figure(figsize=(COL, FH), layout=None, dpi=600)
    T = matplotlib.transforms.Affine2D().scale(1 / COL, 1 / FH) + fig.transFigure
    PG = "#8a8a8a"                      # darker grey for text about the prior
    t, n = "Kvasir", "cju2rqo702wpx0855fn7d5cxh.png"
    w = P.wide(scores("Kvasir", t, None)).loc[f"{t}/{n}"]
    dn, ds, do = (round(float(w[c]), 1) for c in ("null", "shuffled", "oracle"))
    fig.text(0.0, FH - 0.03, "(a)", transform=T, fontsize=7.6, fontweight="bold", va="top")
    fig.text(0.24, FH - 0.03, "one test image under three captions", transform=T, fontsize=7.2, va="top")
    q = ("\u201c", "\u201d")
    cols = [("empty", "a fixed caption", INK, "null", dn, q[0] + "a medical image" + q[1]),
            ("mismatched", "another test image\u2019s caption", PG, "shuffled", ds,
             q[0] + "one medium orange round polyp, located in center of the image" + q[1]),
            ("matched", "this image\u2019s own caption", IMAGE, "oracle", do,
             q[0] + "one small pink circle polyp, located in right of the image" + q[1])]
    TW, TG, TX = 0.98, 0.2, 0.09
    ty = FH - 0.8 - TW
    for c, (name, sub, colr, cond, d, cap) in enumerate(cols):
        x = TX + c * (TW + TG)
        ax = axin(fig, x, ty, TW, TW)
        tile(ax, t, n, cond, show=False)
        num(ax, d)                               # the scored Dice, as on the line below
        fig.text(x + TW / 2, ty + TW + 0.17, name, transform=T, fontsize=7, color=colr, fontweight="bold",
                 ha="center", va="bottom")
        fig.text(x + TW / 2, ty + TW + 0.04, sub, transform=T, fontsize=6.0, color=colr, ha="center", va="bottom")
        ct = axin(fig, x, ty - 0.47, TW, 0.43); ct.axis("off")
        words_layout(ct, 0.0, 0.82, [(cap, INK, "")], 1.0, 6.0, 0.25)
    key_legend(fig, (0.5, (FH - 0.17) / FH), ncol=2)
    # Dice of the three captions on one line, with P and G - P marked
    yb = ty - 0.72
    D0, D1, XL, XR = 45, 100, 0.3, 3.15
    xd = lambda d: XL + (d - D0) / (D1 - D0) * (XR - XL)
    fig.add_artist(Line2D([XL, XR], [yb, yb], transform=T, color="#999", lw=0.6))
    for d in (50, 60, 70, 80, 90, 100):
        fig.add_artist(Line2D([xd(d)] * 2, [yb, yb - 0.04], transform=T, color="#999", lw=0.5))
        fig.text(xd(d), yb - 0.06, f"{d}", transform=T, fontsize=6.0, ha="center", va="top", color=GREY)
    for d, c in ((dn, INK), (ds, PG), (do, IMAGE)):
        fig.add_artist(Line2D([xd(d)], [yb], transform=T, marker="o", ms=4.5, color=c, mec="white", mew=0.5))
    def brace(a, b, y, txt, c, above=True):
        dy = 0.05 if above else -0.05
        fig.add_artist(Line2D([xd(a), xd(a), xd(b), xd(b)], [y - dy, y, y, y - dy], transform=T, color=c, lw=0.7))
        fig.text((xd(a) + xd(b)) / 2, y + (0.03 if above else -0.03), txt, transform=T, fontsize=6.4, color=c,
                 ha="center", va="bottom" if above else "top", fontweight="bold")
    brace(dn, ds, yb + 0.12, f"$P$ = {ds - dn:.1f}", PG)
    brace(ds, do, yb + 0.12, f"$G-P$ = {do - ds:.1f}", IMAGE)
    brace(dn, do, yb - 0.24, f"$G$ = {do - dn:.1f}", INK, above=False)
    fig.text(XR + 0.02, yb, "Dice", transform=T, fontsize=6.2, color=GREY, va="center", ha="left")
    ysep = yb - 0.5
    fig.add_artist(Line2D([0.0, COL - 0.04], [ysep, ysep], transform=T, color="#d0d0d0", lw=0.5))
    # (b) per benchmark
    fig.text(0.0, ysep - 0.07, "(b)", transform=T, fontsize=7.6, fontweight="bold", va="top")
    fig.text(0.24, ysep - 0.07, "mean over the test set of each published model", transform=T, fontsize=7.2, va="top")
    ax = axin(fig, 1.22, 0.36, 1.92, ysep - 0.36 - 0.36)
    ypos = [9, 8, 7, 6, 5, 3.4, 1.8, 0.8]
    for yi, (k, lab, _) in zip(ypos, PAIRS):
        Pv, Gv = cis[k]["P"], cis[k]["G"]
        p, g = Pv["est"], Gv["est"]
        ax.barh(yi, g - p, left=p, height=0.62, color=IMAGE, lw=0)
        if p >= 0:
            ax.barh(yi, p, height=0.62, color=PRIOR, lw=0)
        else:
            ax.barh(yi, p, height=0.62, fc="none", hatch="////", edgecolor=PRIOR, lw=0)
        ax.plot([Gv["lo"], Gv["hi"]], [yi, yi], color=INK, lw=0.7)
        ax.plot([g, g], [yi - 0.31, yi + 0.31], color=INK, lw=1.2)
        pi = lp[k]["L"]["value"] * 100
        ax.text(1.12, yi, f"{pi:.1f}".replace("-", "\u2212"), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.8, color=PG)
    ax.text(1.12, 9.75, r"$\pi=P/G$ (%)", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6.5,
            color=PG)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(ypos); ax.set_yticklabels([lab.replace("QaTa-COV19, RecLMIS", "QaTa-COV19 (RecLMIS)") for _, lab, _ in PAIRS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-15, 31); ax.set_ylim(0.2, 9.9)
    ax.set_xlabel("gain over the empty caption (Dice points)")
    ax.spines["left"].set_visible(False)
    save(fig, "fig_decomposition")


# ======================================================================== Fig. 6
# attribute colours, shared with Fig. 2
C_ATTR = {"count": "#6A3D9A", "extent": MASK, "colour": "#8C6D31", "shape": "#1B7F6B", "location": "#0072B2"}


def place_words(fig, T, x, y, words, fs, center=True):
    """[(text, colour, bold)] typeset word by word at (x, y) inches; centred on x if `center`."""
    fig.canvas.draw(); rend = fig.canvas.get_renderer()

    def wid(txt, b):
        o = fig.text(0, 0, txt, fontsize=fs, fontweight="bold" if b else "normal")
        w = o.get_window_extent(renderer=rend).width / fig.dpi; o.remove(); return w
    sp = wid("x x", False) - wid("xx", False)
    ws = [wid(w, b) for w, _, b in words]
    x0 = x - (sum(ws) + sp * (len(ws) - 1)) / 2 if center else x
    for (w, c, b), wd in zip(words, ws):
        fig.text(x0, y, w, transform=T, color=c, fontsize=fs, fontweight="bold" if b else "normal", va="baseline")
        x0 += wd + sp
    return x0


def fig_attributes():
    import cmcrameri.cm as cmc
    sf, lp = N["sufficiency"], N["protocol"]
    rows = [("  Kvasir", "MedCLIPSeg Kvasir->Kvasir", "Kvasir-SEG"), ("  ClinicDB", "MedCLIPSeg Kvasir->ClinicDB", "CVC-ClinicDB"),
            ("  CVC300", "MedCLIPSeg Kvasir->CVC300", "CVC-300"), ("  BKAI", "MedCLIPSeg Kvasir->BKAI", "BKAI-IGH"),
            ("  ColonDB", "MedCLIPSeg Kvasir->ColonDB", "CVC-ColonDB"), ("BUSI", "MedCLIPSeg BUSI->BUSI", "BUSI"),
            (None, "MedCLIPSeg Covid19->Covid19", "QaTa-COV19"), (None, "RecLMIS Covid19->Covid19", "QaTa-COV19 (RecLMIS)")]
    attrs = [("extent", "small"), ("location", "right"), ("count", "one"), ("shape", "circle"), ("colour", "pink")]
    M = np.full((len(rows), len(attrs)), np.nan)
    for i, (sk, pk, _) in enumerate(rows):
        M[i, 0] = lp[pk]["extent_sufficiency"]["value"] * 100
        if sk:
            for j, (a, _) in enumerate(attrs[1:], 1):
                v = sf[sk]["attrs"].get(a, {})
                if isinstance(v, dict) and isinstance(v.get("sufficiency"), dict):
                    M[i, j] = v["sufficiency"]["value"]
    # BUSI: the 65 images with a lesion (the 13 lesion-free images score 100 under every caption);
    # extent = size word alone (x_sizeonly_strict), other attributes as isolated by the template
    bl, bs = N["busi_lesion_attrs"], N["amend1"]["BUSI_rescored"]["lesion65"]["x_sizeonly_strict"]["S_ext"]
    ib = [r[2] for r in rows].index("BUSI")
    M[ib, 0] = bs["est"]
    for j, (a, _) in enumerate(attrs[1:], 1):
        if a in bl:
            M[ib, j] = bl[a]["est"] * 100
    ext_ci = {pk: (lp[pk]["extent_sufficiency"]["value"] * 100, [x * 100 for x in lp[pk]["extent_sufficiency"]["ci"]])
              for _, pk, _ in rows}
    ext_ci["MedCLIPSeg BUSI->BUSI"] = (bs["est"], bs["ci"])
    FH = 3.42
    fig = plt.figure(figsize=(COL, FH), layout=None, dpi=600)
    T = matplotlib.transforms.Affine2D().scale(1 / COL, 1 / FH) + fig.transFigure
    HX, HW, HY, HH = 1.12, 1.74, 0.62, 1.62         # heatmap box, inches
    # ---- the caption the columns are cut from
    fig.text(0.0, FH - 0.03, "(a)", transform=T, fontsize=7.6, fontweight="bold", va="top")
    fig.text(0.24, FH - 0.03, "keep one attribute of the caption, delete the rest", transform=T, fontsize=7.2, va="top")
    cap = [("\u201cone", C_ATTR["count"], True), ("small", C_ATTR["extent"], True), ("pink", C_ATTR["colour"], True),
           ("circle", C_ATTR["shape"], True), ("polyp,", INK, False), ("located", INK, False), ("in", INK, False),
           ("right", C_ATTR["location"], True), ("of", INK, False), ("the", INK, False), ("image\u201d", INK, False)]
    fig.text(0.06, FH - 0.34, "caption", transform=T, fontsize=6.5, color=GREY, va="baseline")
    place_words(fig, T, 0.62, FH - 0.34, cap, 6.9, center=False)
    fig.text(0.06, FH - 0.5, "extent only", transform=T, fontsize=6.5, color=GREY, va="baseline")
    place_words(fig, T, 0.62, FH - 0.5, [("\u201csmall", C_ATTR["extent"], True), ("polyp,", INK, False),
                                        ("located", INK, False), ("in", INK, False), ("of", INK, False),
                                        ("the", INK, False), ("image\u201d", INK, False)], 6.9, center=False)
    fig.text(0.06, FH - 0.66, "colour only", transform=T, fontsize=6.5, color=GREY, va="baseline")
    place_words(fig, T, 0.62, FH - 0.66, [("\u201cpink", C_ATTR["colour"], True), ("polyp,", INK, False),
                                        ("located", INK, False), ("in", INK, False), ("of", INK, False),
                                        ("the", INK, False), ("image\u201d", INK, False)], 6.9, center=False)
    # ---- column headers: the kept word, in its colour, over the attribute name
    cw = HW / len(attrs)
    for j, (a, w) in enumerate(attrs):
        xc = HX + (j + 0.5) * cw
        fig.text(xc, HY + HH + 0.07, a, transform=T, fontsize=6.5, color=C_ATTR[a], fontweight="bold",
                 ha="center", va="baseline")
    fig.text(HX + HW / 2, HY + HH + 0.22, "attribute kept", transform=T, fontsize=6.5, color=GREY, ha="center", va="baseline")
    # ---- heatmap
    a1 = axin(fig, HX, HY, HW, HH)
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-60, vcenter=0, vmax=100)
    im = a1.imshow(M, cmap=cmc.vik, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                a1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#f4f4f4", ec="white", lw=0.8))
                a1.text(j, i, "\u2013", ha="center", va="center", fontsize=6.2, color="#aaaaaa")
            else:
                dark = abs(norm(M[i, j]) - 0.5) > 0.3
                a1.text(j, i, f"{M[i, j]:.0f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.8,
                        color="white" if dark else INK, fontweight="bold" if j == 0 else "normal")
    a1.add_patch(Rectangle((-0.5, -0.5), 1, len(rows), fc="none", ec=INK, lw=1.2, clip_on=False))
    a1.set_xticks([]); a1.tick_params(length=0)
    a1.set_yticks(range(len(rows))); a1.set_yticklabels([r[2] for r in rows], fontsize=6.8)
    for sp in a1.spines.values():
        sp.set_visible(False)
    for yb in (4.5, 5.5):
        a1.axhline(yb, color="white", lw=2.2)
    # ---- colour key, with its meaning written on it
    ca = axin(fig, HX, 0.3, HW, 0.07)
    cb = fig.colorbar(im, cax=ca, orientation="horizontal", ticks=[-50, 0, 50, 100])
    cb.ax.tick_params(labelsize=6.5, length=2); cb.outline.set_linewidth(0.4)
    fig.text(HX, 0.06, "worse than empty", transform=T, fontsize=6.3, color="#555", ha="left")
    fig.text(HX + HW, 0.06, "whole caption", transform=T, fontsize=6.3, color="#555", ha="right")
    fig.text(HX - 0.06, 0.33, "% of the\ntext gain", transform=T, fontsize=6.3, color="#555", ha="right", va="center",
             linespacing=1.0)
    # ---- (b) the extent column with its confidence interval
    a2 = axin(fig, 2.92, HY, 0.5, HH)
    XL = 58
    for i, (_, pk, _) in enumerate(rows):
        val, (lo, hi) = ext_ci[pk]
        if val >= XL:
            a2.plot([lo, hi], [i, i], color=MASK, lw=1.1)
            a2.scatter(val, i, s=14, color=MASK, zorder=3)
        else:                                       # off the axis: arrow at the edge, value written
            if hi > XL:
                a2.plot([XL, hi], [i, i], color=MASK, lw=1.1, clip_on=False)
            a2.scatter(XL, i, s=14, marker="<", color=MASK, zorder=3, clip_on=False)
            a2.text(XL + 3, i - 0.32, f"{val:.0f}", fontsize=6.0, color=MASK, va="center")
    a2.axvline(100, color=INK, lw=0.6, ls=":")
    a2.set_ylim(len(rows) - 0.5, -0.5); a2.set_yticks([])
    a2.set_xlim(XL, 108); a2.set_xticks([60, 80, 100]); a2.tick_params(labelsize=6.5)
    a2.spines["left"].set_visible(False)
    # no x-label: the colour bar of (a) already reads "% of the text gain"
    fig.text(2.84, HY + HH + 0.34, "(b)", transform=T, fontsize=7.6, fontweight="bold", va="baseline")
    fig.text(2.92, HY + HH + 0.2, "extent only", transform=T, fontsize=6.6, color=MASK, fontweight="bold",
             va="baseline")
    fig.text(2.92, HY + HH + 0.07, "95% CI", transform=T, fontsize=6.3, color=GREY, va="baseline")
    save(fig, "fig_attributes")


# ======================================================================== Fig. 7
def fig_steering():
    polyps = [(("BKAI", "fe9959a80703003d2cbbcfa4baf38662.png"), "small", "BKAI-IGH"),
              (("BUSI", "293_benign.png"), "small", "BUSI"),
              (("ColonDB", "11.png"), "medium", "CVC-ColonDB"),
              (("Kvasir", "cju1cyjb5qtie0993njqne9m3.png"), "large", "Kvasir-SEG")]
    FH = 3.36
    fig = plt.figure(figsize=(FULL, FH), layout=None)
    t_, g_ = 0.64, 0.022
    x0, ytop = 0.66, FH - 0.38
    heads = ["empty caption", "“small”", "“medium”", "“large”"]
    conds = ["null", "x_size_small", "x_size_medium", "x_size_large"]
    for r, ((t, n), w, lab) in enumerate(polyps):
        g = gt(t, n)
        yb = ytop - (r + 1) * t_ - r * g_
        for c, cond in enumerate(conds):
            ax = axin(fig, x0 + c * (t_ + g_), yb, t_, t_)
            tile(ax, t, n, cond)
            if cond == f"x_size_{w}":
                outline(ax)
            if r == 0:
                ax.set_title(heads[c], fontsize=6.9, pad=2, fontweight="bold" if c else "normal")
        fig.text((x0 - 0.05) / FULL, (yb + t_ / 2) / FH, f"{lab}\n{g.mean()*100:.0f}% of\nimage", ha="right",
                 va="center", fontsize=6.6, linespacing=1.1)
    fig.text(0.0, (FH - 0.12) / FH, "(a)", fontsize=8, fontweight="bold", va="top")
    tx, gx, x1 = 0.5, 0.025, 4.25
    zh = ["empty caption", "1 zone", "2 zones", "4 zones", "6 zones"]
    zc = ["null", "x_lobe_1", "x_lobe_2", "x_lobe_4", "x_lobe_6"]
    for r, ((t, n), lab, best) in enumerate(((CXR_SMALL, "small\ninfection", 1), (CXR_BIG, "extensive\ninfection", 4))):
        yb = ytop - (r + 1) * tx - r * gx
        for c, cond in enumerate(zc):
            ax = axin(fig, x1 + c * (tx + gx), yb, tx, tx)
            tile(ax, t, n, cond, show=True)
            if c == best:
                outline(ax)
            if r == 0:
                ax.set_title(zh[c], fontsize=6.7, pad=2, fontweight="bold" if c else "normal")
        fig.text((x1 - 0.05) / FULL, (yb + tx / 2) / FH, lab, ha="right", va="center", fontsize=6.6, linespacing=1.1)
    fig.text(3.8 / FULL, (FH - 0.12) / FH, "(b)", fontsize=8, fontweight="bold", va="top")
    key_legend(fig, ((x1 + 1.35) / FULL, (ytop - 2 * tx - 0.04) / FH), ncol=2,
               extra=[Patch(fc="none", ec=MASK, lw=1.5, label="extent phrase of the caption")])
    # (c) the same effect over all 681 colonoscopy test images, with a fixed caption frame
    ax_ = N["area_axis"]
    ac = axin(fig, x1 + 0.02, 0.46, 2.32, 0.8)
    items = [("minuscule", "x_word_minuscule", "out"), ("tiny", "x_word_tiny", "out"),
             ("small", "x_bare_small", "in"), ("medium", "x_bare_medium", "in"), ("large", "x_bare_large", "in"),
             ("huge", "x_word_huge", "out"), ("enormous", "x_word_enormous", "out"), ("zlorb", "x_gib_1", "gib")]
    colr = {"in": MASK, "out": MASK_L, "gib": "#BDBDBD"}
    xx = np.arange(len(items))
    ac.bar(xx, [ax_[c] * 100 for _, c, _ in items], 0.62, color=[colr[k] for *_, k in items], lw=0)
    ac.axhline(ax_["null"] * 100, color=INK, lw=0.7, ls="--")
    ac.text(7.75, ax_["null"] * 100, "empty\ncaption", va="center", ha="left", fontsize=6.5, linespacing=0.95)
    ac.set_xticks(xx); ac.set_xticklabels([w for w, *_ in items], rotation=35, ha="right", fontsize=6.6)
    ac.set_xlim(-0.6, 7.6); ac.set_ylim(0, 39); ac.set_yticks([0, 10, 20, 30])  # headroom keeps the key clear of the bars
    ac.set_ylabel("predicted\narea (%)", fontsize=6.9)
    ac.legend(handles=[Patch(color=MASK, label="word used in training"),
                       Patch(color=MASK_L, label="word never seen in training"),
                       Patch(color="#BDBDBD", label="pseudoword (not a word)")],
              loc="upper left", fontsize=6.3, frameon=False, handlelength=1.0, handleheight=0.7, borderaxespad=0.1,
              labelspacing=0.25)
    fig.text(3.8 / FULL, 1.5 / FH, "(c)", fontsize=8, fontweight="bold", va="top")
    fig.text((x1 + 0.02) / FULL, 1.5 / FH, "all 681 colonoscopy images, caption \u201ca ___ region in the image.\u201d",
             fontsize=6.7, va="top")
    save(fig, "fig_steering")


# ======================================================================== Fig. 8
def fig_axis():
    dec, edges = N["deciles"], N["decile_edges"]
    fig, a2 = plt.subplots(figsize=(COL, 1.9))
    for lo_, hi_, lab, c in ((1.0, 8, "“small”", "#F7E1D2"), (8, 30, "“medium”", "#FBEFE6"), (30, 60, "“large”", "#FDF7F2")):
        a2.axvspan(lo_, hi_, color=c, lw=0, zorder=0)
        a2.text(np.sqrt(lo_ * hi_), 28.5, lab, ha="center", va="top", fontsize=6.7, color=MASK)
    e = np.array([0.5] + [v * 100 for v in edges] + [70.0])
    mid = np.sqrt(e[:-1] * e[1:])
    g = np.array([dec[str(i)]["gain"] for i in range(1, 11)])
    lo = np.array([dec[str(i)]["ci"][0] for i in range(1, 11)])
    hi = np.array([dec[str(i)]["ci"][1] for i in range(1, 11)])
    a2.fill_between(mid, lo, hi, color=MASK, alpha=0.2, lw=0)
    a2.plot(mid, g, color=MASK, lw=1.4, marker="o", ms=3.2)
    a2.axhline(0, color=INK, lw=0.6)
    a2.set_xscale("log"); a2.set_xlim(1.0, 60)
    a2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50]))
    a2.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["1", "2", "5", "10", "20", "50"]))
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_ylim(-7, 30)
    a2.set_xlabel("true lesion area (% of image)")
    a2.set_ylabel("text gain (Dice points)")
    save(fig, "fig_axis")


# ======================================================================== Fig. 9
def fig_retraining():
    """Left: retrained models on two test images with the size word forced. Right: three questions
    answered for every retrained model (dots = seeds, bar = mean), sharing one axis of models."""
    m = N["krt_models"]
    FH = 2.92
    fig = plt.figure(figsize=(FULL, FH), layout=None, dpi=600)
    T = matplotlib.transforms.Affine2D().scale(1 / FULL, 1 / FH) + fig.transFigure
    models = [("rt_orig_s1", "orig", "released captions"), ("rt_sizeonly_s1", "sizeonly", "size word only"),
              ("rt_nosize_s1", "nosize", "size word deleted"), ("rt_null_s1", "null", "no text")]
    imgs = [(BKAI_S, "polyp covering 2% of the image", "small"),
            (("Kvasir", "cju1cyjb5qtie0993njqne9m3.png"), "polyp covering 51% of the image", "large")]
    conds = [("empty", "null"), ("\u201csmall\u201d", "x_size_small"), ("\u201cmedium\u201d", "x_size_medium"),
             ("\u201clarge\u201d", "x_size_large")]
    t_, g_, x0 = 0.44, 0.015, 1.22
    ytop = FH - 0.36
    for j, ((t, n), title, true_w) in enumerate(imgs):
        xb = x0 + j * (4 * t_ + 3 * g_ + 0.12)
        fig.text(xb + 2 * t_ + 1.5 * g_, FH - 0.03, title, transform=T, ha="center", va="top", fontsize=6.7)
        for r, (tag, arm, _) in enumerate(models):
            yb = ytop - (r + 1) * t_ - r * g_
            for c, (h, cond) in enumerate(conds):
                ax = axin(fig, xb + c * (t_ + g_), yb, t_, t_)
                tile(ax, t, n, cond, tag=tag, show=False)
                d = dice(pmap(t, n, cond, tag) > 0.5, gt(t, n))
                num(ax, d, fs=5.8)
                if cond == f"x_size_{true_w}":
                    outline(ax, lw=1.2)
                if r == 0:
                    ax.set_title(h, fontsize=6.2, pad=1.5, fontweight="bold" if c else "normal")
    for r, (tag, arm, what) in enumerate(models):
        yb = ytop - (r + 1) * t_ - r * g_
        fig.add_artist(Rectangle((x0 - 0.06, yb), 0.03, t_, color=ARM[arm], transform=T))
        fig.text(x0 - 0.1, yb + t_ / 2 + 0.06, ARM_NAME[arm], transform=T, ha="right", va="center", fontsize=6.6,
                 fontweight="bold")
        fig.text(x0 - 0.1, yb + t_ / 2 - 0.07, what, transform=T, ha="right", va="center", fontsize=6.0, color=GREY)
    for (r0, r1), lab in (((0, 1), "with the size word"), ((2, 3), "without it")):
        yt = ytop - r0 * (t_ + g_) - 0.03
        ybm = ytop - (r1 + 1) * t_ - r1 * g_ + 0.03
        fig.add_artist(Line2D([0.2, 0.17, 0.17, 0.2], [yt, yt, ybm, ybm], transform=T, color="#888", lw=0.6))
        fig.text(0.09, (yt + ybm) / 2, lab, transform=T, rotation=90, ha="center", va="center", fontsize=6.0,
                 color="#555", linespacing=1.0)
    gal_right = x0 + 2 * (4 * t_ + 3 * g_) + 0.12
    ykey = ytop - 4 * t_ - 3 * g_ - 0.04
    key_legend(fig, ((x0 + gal_right) / 2 / FULL, ykey / FH), ncol=3,
               extra=[Patch(fc="none", ec=MASK, lw=1.2, label="size word of the benchmark caption")])
    # ---- right: three questions, all five retrained models, one shared axis
    arms = ["orig", "sizeonly", "nosize", "shuffled", "null"]
    AX, AW, AH = 5.72, 1.38, 0.5
    ys = [2.08, 1.26, 0.44]
    axs = [axin(fig, AX, y, AW, AH) for y in ys]

    def dots(ax, key):
        means = {}
        ax.axvspan(-0.5, 1.5, color=MASK_L, alpha=0.22, lw=0, zorder=0)
        for i, arm in enumerate(arms):
            v = [key(r) for r in m.values() if r["arm"] == arm]
            jit = np.linspace(-0.13, 0.13, len(v)) if len(v) > 1 else [0]
            ax.scatter(i + np.asarray(jit), v, s=8, color=ARM[arm], zorder=3, lw=0)
            if len(v) > 1:
                ax.plot([i - 0.26, i + 0.26], [np.mean(v)] * 2, color=INK, lw=0.8, zorder=4)
            means[arm] = np.mean(v)
        ax.set_xlim(-0.6, len(arms) - 0.4)
        ax.set_xticks(range(len(arms)))
        ax.tick_params(labelsize=6.2, length=2)
        return means

    qs = [("(a)", "Does it follow the size word?"), ("(b)", "How much does the caption help?"),
          ("(c)", "How well does it segment the image alone?")]
    for y, (lt, q) in zip(ys, qs):
        fig.text(5.08, y + AH + 0.06, lt, transform=T, fontsize=7.4, fontweight="bold", va="bottom")
        fig.text(5.32, y + AH + 0.06, q, transform=T, fontsize=6.6, va="bottom")
    dots(axs[0], lambda r: r["span"] * 100); axs[0].axhline(0, color=INK, lw=0.5)
    axs[0].set_ylabel("\u0394 area (pp)", fontsize=6.2); axs[0].set_ylim(-2, 16); axs[0].set_yticks([0, 10])
    dots(axs[1], lambda r: r["dsc"]["oracle"] - r["dsc"]["null"]); axs[1].axhline(0, color=INK, lw=0.5)
    axs[1].set_ylabel("\u0394 Dice", fontsize=6.2); axs[1].set_ylim(-1.5, 8.5); axs[1].set_yticks([0, 4, 8])
    mn = dots(axs[2], lambda r: r["dsc"]["null"])
    axs[2].set_ylabel("Dice", fontsize=6.2); axs[2].set_ylim(68.5, 75.2); axs[2].set_yticks([70, 72, 74])
    for a in axs[:2]:
        a.set_xticklabels([])
    axs[2].set_xticklabels([ARM_NAME[a] for a in arms], rotation=30, ha="right", fontsize=6.2)
    rl = N["reliance"]["nosize"]["delta"]
    yb = 74.1
    axs[2].plot([0, 0, 2, 2], [mn["orig"] + 0.4, yb, yb, mn["nosize"] + 0.5], color=INK, lw=0.6)
    axs[2].text(0.45, yb + 0.1, f"+{rl['est']:.2f} [{rl['lo']:+.2f}, {rl['hi']:+.2f}]", fontsize=5.8, ha="left",
                va="bottom")
    save(fig, "fig_retraining")


# ======================================================================== Fig. 10
def fig_leak():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from extentprobe.caption_leak_score import frame as cap_frame
    full_d = leak_rt_ready()                 # panel (d) with BUSI and QaTa-COV19 needs room for its key
    DY = 0.3 if full_d else 0.0
    FH = 2.12 + DY
    fig = plt.figure(figsize=(FULL, FH), layout=None)
    shades = {"small": "#F6C7A6", "medium": "#E88A4A", "large": MASK}
    W, H, Y = 1.15, 1.15, 0.6 + DY
    xs = [0.5, 2.1, 3.7]
    specs = (("Kvasir", "Train", "Train_text", "Kvasir-SEG, training"), ("BUSI", "Train", "Train_text", "BUSI, training"),
             ("Covid19", "Test", "Test_text_original", "QaTa-COV19, test"))
    for k, (x0, (ds, sp, f, title)) in enumerate(zip(xs, specs)):
        ax = axin(fig, x0, Y, W, H)
        d = cap_frame(ds, sp, "Prompts_Folder", f)
        d = d[d.area > 0]
        y = np.log(d.area.values)
        pipe = make_pipeline(CountVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"), RidgeCV(alphas=np.logspace(-2, 3, 12)))
        pr = cross_val_predict(pipe, d.Description.tolist(), y, cv=KFold(5, shuffle=True, random_state=0))
        r2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        w = d.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        c = [shades.get(x, IMAGE) for x in w]
        ax.scatter(np.exp(y) * 100, np.exp(pr) * 100, s=2.4, c=c, alpha=0.55, lw=0)
        ax.plot([0.1, 100], [0.1, 100], color=INK, lw=0.6, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 100); ax.set_ylim(0.1, 100)
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 1, 10, 100]))
            a.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.1", "1", "10", "100"]))
            a.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("true area (%)", fontsize=6.9)
        if k == 0:
            ax.set_ylabel("area predicted from\ncaption text only (%)", fontsize=6.9)
        ax.text(0.04, 0.96, f"$R^2_{{\\mathrm{{cap}}}}$ = {r2:.2f}", transform=ax.transAxes, va="top", fontsize=6.9)
        fig.text((x0 - 0.02) / FULL, (Y + H + 0.08) / FH, "(" + "abc"[k] + ")", fontsize=8, fontweight="bold", va="bottom")
        fig.text((x0 + 0.22) / FULL, (Y + H + 0.08) / FH, title, fontsize=7.1, va="bottom")
        if k == 2:
            ax.text(0.96, 0.05, "no size word;\nlung-zone phrases", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.5, color=IMAGE)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=shades[k], label=f"caption says “{k}”", ms=4) for k in shades],
               loc="lower left", bbox_to_anchor=(0.5 / FULL, DY / FH), ncol=3, fontsize=6.6, frameon=False, handletextpad=0.2,
               columnspacing=1.0)
    if full_d:
        leak_panel_all(fig, Y, H, FH)
    else:   # fallback: the Kvasir-SEG arms only (numbers.json lacks the BUSI / QaTa-COV19 blocks)
        print("fig_leak: numbers.json has no 'leak_rt' and 'text_benefit_rt' blocks; panel (d) shows Kvasir-SEG only")
        leak_panel_kvasir(fig, Y, H, FH)
    save(fig, "fig_leak")



# ---- fig_leak panel (d): caption-only leakage score of each training-caption set vs the text gain
# of the models retrained on it. Kvasir-SEG values: N["leak"]["kvasir_cf"] (R^2) and N["text_benefit"]
# (gain). BUSI and QaTa-COV19 use two blocks written by paper_numbers.py:
#   N["leak_rt"]          = data/scores/rtgen_caption_leak.json (from extentprobe.retrain_caption_leak)
#   N["text_benefit_rt"]  = {"BUSI": {arm: {"benefit": {"est", "lo", "hi"}, "population": str, "n": int}},
#                            "Covid19": {...}}  (same estimator as N["text_benefit"]: per-image seed-mean
#                            oracle - null, paired image bootstrap, 10 000 resamples, default_rng(0))
# Without both blocks the panel falls back to the Kvasir-SEG arms only.
RT_ARMS = {"Kvasir": ["orig", "sizeonly", "nosize", "shuffled", "null"],
           "BUSI": ["orig", "sizeonly", "nosize", "shuffled", "null"],
           "Covid19": ["orig", "zoneonly", "zoneblind", "null"]}
RT_ROLE = {"zoneonly": "sizeonly", "zoneblind": "nosize"}          # QaTa arms take the role colour
RT_MARK = {"Kvasir": "o", "BUSI": "s", "Covid19": "^"}
RT_HOLLOW = {"sizeonly", "null"}   # open markers: separates Original/extent-only and Mismatched/Text-free,
                                   # the two pairs closest under deutan/protan simulation (paper/data/cvd_check.json)


def leak_rt_ready():
    tb = N.get("text_benefit_rt", {})
    lr = N.get("leak_rt", {})
    return all(f"{ds}/{a}/Train" in lr and a in tb.get(ds, {}) for ds in ("BUSI", "Covid19") for a in RT_ARMS[ds])


def leak_panel_kvasir(fig, Y, H, FH):
    ax = axin(fig, 5.6, Y, 1.4, H)
    cf, tb = N["leak"]["kvasir_cf"], N["text_benefit"]
    for arm in ("orig", "sizeonly", "nosize", "shuffled", "null"):
        r2 = cf[f"{arm}/Train"]["ridge"]["r2"]; b = tb[arm]["benefit"]
        ax.errorbar(r2, b["est"], yerr=[[b["est"] - b["lo"]], [b["hi"] - b["est"]]], fmt="o", color=ARM[arm], ms=4.2,
                    lw=0.8, capsize=0, mec="white", mew=0.4)
        dx, ha = (-0.06, "right") if arm in ("orig", "sizeonly") else (0.05, "left")
        dy = {"sizeonly": -0.35, "orig": 0.35, "null": 0.6, "shuffled": -0.6, "nosize": 0.0}[arm]
        ax.text(r2 + dx, b["est"] + dy, ARM_NAME[arm], fontsize=6.6, ha=ha, va="center", color=ARM[arm] if arm != "shuffled" else "#666")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlim(-0.1, 0.9); ax.set_ylim(-1.5, 7.6); ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("$R^2_{\\mathrm{cap}}$ of training captions", fontsize=6.9)
    ax.set_ylabel("text gain after\nretraining (points)", fontsize=6.9)
    fig.text(5.25 / FULL, (Y + H + 0.08) / FH, "(d)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(5.5 / FULL, (Y + H + 0.08) / FH, "the five retraining sets", fontsize=7.1, va="bottom")


def leak_panel_all(fig, Y, H, FH):
    ax = axin(fig, 5.55, Y, 1.45, H)
    pts = []
    for ds in ("Kvasir", "BUSI", "Covid19"):
        for arm in RT_ARMS[ds]:
            if ds == "Kvasir":
                r2, b = N["leak"]["kvasir_cf"][f"{arm}/Train"]["ridge"]["r2"], N["text_benefit"][arm]["benefit"]
            else:
                r2, b = N["leak_rt"][f"{ds}/{arm}/Train"]["ridge"]["r2"], N["text_benefit_rt"][ds][arm]["benefit"]
            role = RT_ROLE.get(arm, arm)
            pts.append((b["est"], b["lo"], b["hi"], r2))
            hollow = role in RT_HOLLOW
            # Mismatched and Text-free both sit at R^2 ~ 0 and gain ~ 0: draw the (smaller, filled) Mismatched
            # markers on top of the open Text-free ones so that both stay visible
            shuf = role == "shuffled"
            ax.errorbar(r2, b["est"], yerr=[[b["est"] - b["lo"]], [b["hi"] - b["est"]]], fmt=RT_MARK[ds],
                        color=ARM[role], ms=(4.0 if ds != "Covid19" else 4.6) * (0.7 if shuf else 1.0), lw=0.8,
                        capsize=0, mfc="white" if hollow else ARM[role], mec=ARM[role] if hollow else "white",
                        mew=0.9 if hollow else (0.2 if shuf else 0.4), zorder=4 if shuf else (3 if hollow else 2))
    ax.axhline(0, color=INK, lw=0.5)
    lo = min(p[1] for p in pts); hi = max(p[2] for p in pts)
    ax.set_xlim(-0.1, 0.9); ax.set_ylim(min(-2.0, lo - 1.0), hi + 1.5); ax.set_xticks([0, 0.4, 0.8])
    ax.set_xlabel("$R^2_{\\mathrm{cap}}$ of training captions", fontsize=7)
    ax.set_ylabel("text gain after\nretraining (points)", fontsize=7)
    fig.text(5.2 / FULL, (Y + H + 0.08) / FH, "(d)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(5.45 / FULL, (Y + H + 0.08) / FH, "the retraining sets", fontsize=7.1, va="bottom")
    role_h = [Line2D([], [], marker="o", ls="", color=ARM[a], ms=4, label=l,
                     mfc="white" if a in RT_HOLLOW else ARM[a], mew=0.9) for a, l in
              (("orig", "Original"), ("sizeonly", "extent only"), ("nosize", "extent removed"),
               ("shuffled", "Mismatched"), ("null", "Text-free"))]
    ds_h = [Line2D([], [], marker=RT_MARK[d], ls="", color=INK, ms=4, label=l) for d, l in   # filled INK, so not confused with the grey Mismatched key
            (("Kvasir", "Kvasir-SEG"), ("BUSI", "BUSI"), ("Covid19", "QaTa-COV19"))]
    fig.legend(handles=role_h + ds_h, loc="lower left", bbox_to_anchor=(4.45 / FULL, 0.0), ncol=3, fontsize=7,
               frameon=False, handletextpad=0.1, columnspacing=0.5, labelspacing=0.3, borderaxespad=0.1)


# rows of the gap chart: key in N["honest"]["all"], label, colour
LADDER_FREE = [("released, empty caption", "Published, empty caption", PRIOR),
               ("edge-aligned cut", "Edge-aligned threshold", IMAGE),
               ("released + image-only describer", "Image-only describer", IMAGE),
               ("text-free training", "Text-free (trained without text)", TEXTFREE),
               ("ExtentSeg architecture, no extent input", "ExtentSeg, extent input removed", IMAGE),
               ("ExtentSeg, no area loss", "ExtentSeg without area loss", IMAGE),
               ("ExtentSeg", "ExtentSeg", IMAGE)]
LADDER_MASK = [("ExtentSeg, true extent", "ExtentSeg, true extent", MASK),
               ("retrained, leaked caption", "Retrained, matched caption", MASK)]


# ======================================================================== Fig. 11
def fig_ladder():
    """Gap chart: every method's Dice on the five colonoscopy test sets, drawn as its distance to the
    published result, with the 95% CI of the paired difference; grouped by access to the test mask."""
    Ha = N["honest"]["all"]
    free, mask = LADDER_FREE, LADDER_MASK
    la = Ha["released, leaked caption"]["dsc"]
    FH = 3.05
    fig = plt.figure(figsize=(COL, FH), layout=None)
    T = matplotlib.transforms.Affine2D().scale(1 / COL, 1 / FH) + fig.transFigure
    AX, AY, AW, AH = 1.46, 0.42, 1.36, 2.2
    ax = axin(fig, AX, AY, AW, AH)
    ys_free = [11 - k for k in range(len(free))]          # 11 .. 5
    ys_mask = [2.2, 1.2]
    y_hdr = {"free": 12.1, "mask": 3.35}
    ax.axhspan(0.55, 3.85, color="#FBE7DA", zorder=0, lw=0)
    for (k, lab, c), y in list(zip(free, ys_free)) + list(zip(mask, ys_mask)):
        r = Ha[k]; d = r["dsc"]; lo, hi = la + r["vs_leaked"]["lo"], la + r["vs_leaked"]["hi"]
        best = k == "ExtentSeg"
        ax.plot([d, la], [y, y], color=c, lw=0.6, alpha=0.45, zorder=1)
        ax.plot([lo, hi], [y, y], color=c, lw=2.6, alpha=0.35, solid_capstyle="butt", zorder=2)
        ax.scatter(d, y, s=26 if best else 20, color=c, zorder=3, marker="D" if c == MASK else "o",
                   edgecolor="white", lw=0.5)
        yt = AY + (y - ax.get_ylim()[0]) / 1 * 0              # unused
        ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.6,
                fontweight="bold" if best else "normal")
        ax.text(1.04, y, f"{d:.1f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.6)
        ax.text(1.30, y, f"{r['vs_leaked']['est']:+.1f}".replace("-", "\u2212"), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=6.6, color=c if c != PRIOR else "#777",
                fontweight="bold" if best else "normal")
    ax.text(-0.02, y_hdr["free"], "without the test mask", transform=ax.get_yaxis_transform(), ha="right",
            va="center", fontsize=6.7, fontweight="bold", color=IMAGE)
    ax.text(-0.02, y_hdr["mask"], "with the test mask", transform=ax.get_yaxis_transform(), ha="right",
            va="center", fontsize=6.7, fontweight="bold", color=MASK)
    ax.text(1.04, 12.1, "Dice", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5,
            color=GREY)
    ax.text(1.30, 12.1, "gap", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.5,
            color=GREY)
    # the published result, which reads the mask through its caption
    ax.axvline(la, color=MASK, lw=1.2, zorder=2)
    ax.text(la, 13.0, f"published result, {la:.1f}\n(caption written from the mask)", ha="center", va="bottom",
            fontsize=6.4, color=MASK, linespacing=1.0)
    # how far the best annotation-free method stays below it
    xs_ = Ha["ExtentSeg"]["dsc"]
    ax.annotate("", xy=(xs_, 4.4), xytext=(la, 4.4),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.6, shrinkA=0, shrinkB=0))
    ax.text(xs_ - 0.3, 4.4, f"best without the mask: {la - xs_:.1f} points short", ha="right", va="center",
            fontsize=6.3, color=INK)
    ax.set_ylim(0.55, 12.6); ax.set_xlim(60, 79)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([60, 65, 70, 75])
    ax.set_xlabel("Dice, five colonoscopy test sets (n = 681)", fontsize=6.8)
    save(fig, "fig_ladder")


if __name__ == "__main__":
    which = sys.argv[1:] or ["teaser", "protocol", "decomposition", "attributes", "steering", "axis", "retraining", "leak", "ladder"]
    for w in which:
        globals()[f"fig_{w}"]()
