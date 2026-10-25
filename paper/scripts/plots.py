"""Data figures of the manuscript and the shared house style (plots_v2.py builds on it).

    python paper/scripts/plots.py [names]

House style:
  * drawn at print width (column 3.5 in, page 7.16 in), constrained layout, no text below 6.5 pt;
  * panel letters are left titles, never free text near the axes;
  * one concept palette for plots (MASK, IMAGE, PRIOR, TEXTFREE, SIZEONLY) and one overlay palette
    for images (viz.TP/FP/FN, Okabe-Ito, checked with daltonlens);
  * full dataset names; "published checkpoint"; badges carry bare Dice values.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import transforms
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from common import DG, INDEX, PAPER, POLYP, polyp, scores, wide          # noqa: E402
from viz import FN, FP, TP, clean_ax, dice, gt, gt_fill, image, overlay, pmap  # noqa: E402

N = json.loads((PAPER / "data" / "numbers.json").read_text())
FIGS = PAPER / "figs"
COL, FULL = 3.5, 7.16

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
    "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
})

# Minimum printed text size (pt). Every figure is drawn at its printed width, so a font size here is
# the size on the printed page; nothing is set below this floor.
FONT_FLOOR = float(__import__("os").environ.get("FIG_FONT_FLOOR", 7.0))
_set_fontsize = matplotlib.text.Text.set_fontsize


def _floored_fontsize(self, fontsize=None):
    if isinstance(fontsize, (int, float)) and fontsize < FONT_FLOOR:
        fontsize = FONT_FLOOR
    return _set_fontsize(self, fontsize)


matplotlib.text.Text.set_fontsize = _floored_fontsize
matplotlib.text.Text.set_size = _floored_fontsize

# Legends and other artists build their text from a FontProperties object without calling
# Text.set_fontsize, so the floor is applied there too (mathtext sub- and superscripts keep their
# usual 70% scale of the floored base size).
_fp_set_size = matplotlib.font_manager.FontProperties.set_size


def _floored_fp_size(self, size):
    if isinstance(size, (int, float)) and size < FONT_FLOOR:
        size = FONT_FLOOR
    return _fp_set_size(self, size)


matplotlib.font_manager.FontProperties.set_size = _floored_fp_size

# concept palette (plots only)
MASK = "#D55E00"       # derived from the reference mask: extent attribute, Original captions, mask-using methods
MASK_L = "#F2B38A"
IMAGE = "#0072B2"      # image-specific / annotation-free
PRIOR = "#999999"      # dataset-level prior, mismatched captions
TEXTFREE = "#009E73"
SIZEONLY = "#E69F00"
INK = "#222222"
ARM = {"orig": MASK, "sizeonly": SIZEONLY, "nosize": IMAGE, "shuffled": PRIOR, "null": TEXTFREE}
ARM_NAME = {"orig": "Original", "sizeonly": "Size-only", "nosize": "Size-blind",
            "shuffled": "Mismatched", "null": "Text-free"}
NAME = {"Kvasir": "Kvasir-SEG", "ClinicDB": "CVC-ClinicDB", "CVC300": "CVC-300", "BKAI": "BKAI-IGH",
        "ColonDB": "CVC-ColonDB", "BUSI": "BUSI", "Covid19": "QaTa-COV19"}
PAIRS = [("MedCLIPSeg Kvasir->Kvasir", "Kvasir-SEG", "c"), ("MedCLIPSeg Kvasir->ClinicDB", "CVC-ClinicDB", "c"),
         ("MedCLIPSeg Kvasir->CVC300", "CVC-300", "c"), ("MedCLIPSeg Kvasir->BKAI", "BKAI-IGH", "c"),
         ("MedCLIPSeg Kvasir->ColonDB", "CVC-ColonDB", "c"), ("MedCLIPSeg BUSI->BUSI", "BUSI", "u"),
         ("MedCLIPSeg Covid19->Covid19", "QaTa-COV19", "x"), ("RecLMIS Covid19->Covid19", "QaTa-COV19, RecLMIS", "x")]
POLYP_S = ("ColonDB", "95.png")          # small polyp of Figs. 1 and 9 and the graphical abstract; no scanner text
CXR_BIG = ("Covid19", "mask_sub-S09875_ses-E23130_run-1_bp-chest_vp-ap_dx.png")
CXR_SMALL = ("Covid19", "mask_sub-S09468_ses-E19517_run-1_bp-chest_vp-ap_dx.png")
OVERLAY_KEY = [Patch(color=TP, label="correct"), Patch(color=FP, label="false positive"),
               Patch(color=FN, label="false negative"),
               Line2D([], [], color="white", lw=1.4, label="reference boundary")]


def advance(txt, fs, bold=False, italic=False):
    """Typographic width of `txt` in inches (glyph advances plus kerning), as the font lays it out."""
    from matplotlib._text_helpers import layout
    from matplotlib.font_manager import FontProperties, findfont, get_font
    fp = FontProperties(family=plt.rcParams["font.serif"][0], size=fs,
                        weight="bold" if bold else "normal", style="italic" if italic else "normal")
    font = get_font(findfont(fp))
    font.set_size(fs, 72)
    w = 0.0
    for it in layout(txt, font):
        w = it.x + it.ft_object.load_glyph(it.glyph_index).linearHoriAdvance / 65536
    return w / 72


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    # dpi=600: photographic tiles are resampled to 600 ppi inside the PDF, so they stay >= 300 ppi at
    # print size even after the ~1% upscale to the full text width (184 mm). Vector content is unaffected.
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight", pad_inches=0.015, dpi=600)
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", pad_inches=0.015, dpi=220)
    plt.close(fig)
    print("wrote", name)


def letter(ax, s, title=None):
    ax.set_title(f"({s})", loc="left", fontweight="bold", fontsize=8)
    if title:
        ax.set_title(title, fontsize=7.5)


def overlay_legend(fig, dark=True, extra=(), loc="outside lower center", ncol=None):
    h = list(OVERLAY_KEY) + list(extra)
    leg = fig.legend(handles=h, loc=loc, ncol=ncol or len(h), fontsize=6.8, frameon=True,
                     handlelength=1.3, columnspacing=1.1, borderpad=0.35)
    leg.get_frame().set_facecolor("#3a3a3a" if dark else "white")
    leg.get_frame().set_edgecolor("none")
    for t in leg.get_texts():
        t.set_color("white" if dark else INK)
    return leg


def badge(ax, v, fs=6.8):
    ax.text(0.965, 0.035, f"{v:.0f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=fs,
            color="white", fontweight="bold", bbox=dict(boxstyle="round,pad=0.16", fc="black", alpha=0.72, lw=0))


def tile(ax, target, name, cond=None, tag=None, show_dice=True):
    im, g = image(target, name), gt(target, name)
    clean_ax(ax)
    if cond is None:
        ax.imshow(gt_fill(im, g))
        return None
    p = pmap(target, name, cond, tag) > 0.5
    ax.imshow(overlay(im, p, g))
    d = dice(p, g)
    if show_dice:
        badge(ax, d)
    return d


def frame(ax, color=MASK, lw=1.8):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(color); s.set_linewidth(lw)


def rich(ax, x, y, parts, fs=6.8, transform=None, va="center"):
    """Draw [(text, colour, style)] left to right; style in {"", "b", "s"} (bold, struck out)."""
    fig = ax.figure
    t = transform or ax.transAxes
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for s, c, st in parts:
        o = ax.text(x, y, s, color=c, fontsize=fs, fontweight="bold" if "b" in st else "normal",
                    transform=t, ha="left", va=va)
        ex = o.get_window_extent(renderer=rend)
        if "s" in st:
            inv = ax.transAxes.inverted()
            (x0, y0), (x1, y1) = inv.transform([(ex.x0, ex.y0), (ex.x1, ex.y1)])
            ax.plot([x0, x1], [(y0 + y1) / 2] * 2, color=c, lw=0.9, transform=ax.transAxes, clip_on=False)
        t = transforms.offset_copy(o.get_transform(), fig=fig, x=ex.width * 72.0 / fig.dpi, units="points")


# ======================================================================== Fig. 1
def fig_teaser():
    fig = plt.figure(figsize=(COL, 2.95), layout=None)
    rows = [(POLYP_S, [("reference", None), ("empty caption", "null"), ("“small”", "x_size_small"),
                      ("“large”", "x_size_large")],
             [("“one ", INK, ""), ("small", MASK, "b"), (" pink circle polyp, located in center of the image”", INK, "")],
             "mask covers 2% of the image, so the generator writes “small” (< 8%)"),
            (CXR_BIG, [("reference", None), ("empty caption", "null"), ("“the lower right lung”", "x_lobe_1"),
                       ("“all left lung and\nall right lung”", "x_lobe_6")],
             [("“… with involvement of", INK, ""), (" all left lung and all right lung”", MASK, "b")],
             "lung zones listed in the caption are read from the mask")]
    W, top = 0.235, [0.555, 0.08]
    for r, ((t, n), cols, capt, note) in enumerate(rows):
        yb = top[r]
        axc = fig.add_axes([0.0, yb + 0.325, 1.0, 0.075]); axc.axis("off")
        rich(axc, 0.0, 0.85, capt, fs=6.6)
        axc.text(0.0, 0.05, note, fontsize=6.5, color="#666666", transform=axc.transAxes, va="center", style="italic")
        for c, (title, cond) in enumerate(cols):
            ax = fig.add_axes([c * (W + 0.02), yb, W, 0.25])
            tile(ax, t, n, cond)
            ax.set_title(title, fontsize=6.6, pad=1.6, color=MASK if c >= 2 else INK,
                         fontweight="bold" if c >= 2 else "normal", linespacing=0.95)
    leg = fig.legend(handles=OVERLAY_KEY, loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=4,
                     fontsize=6.5, frameon=True, handlelength=1.1, columnspacing=0.9, borderpad=0.3)
    leg.get_frame().set_facecolor("#3a3a3a"); leg.get_frame().set_edgecolor("none")
    for tx in leg.get_texts():
        tx.set_color("white")
    save(fig, "fig_teaser_col")


# ======================================================================== Fig. 2
def fig_generation():
    from extentprobe.caption_leak_score import frame as cap_frame
    t, n = ("ColonDB", "11.png")
    im, g = image(t, n), gt(t, n)
    fig = plt.figure(figsize=(FULL, 2.45))
    a1, a2, a3 = fig.subplots(1, 3, width_ratios=[1.0, 1.35, 1.55])
    clean_ax(a1)
    a1.imshow(gt_fill(im, g, 0.4))
    for k in (1, 2):
        a1.axvline(224 * k / 3, color="white", lw=0.8, alpha=0.6)
        a1.axhline(224 * k / 3, color="white", lw=0.8, alpha=0.6)
    yy, xx = np.nonzero(g)
    a1.plot(xx.mean(), yy.mean(), marker="+", ms=10, mew=1.8, color="#FFD400")
    a = g.mean()
    a1.text(0.03, 0.04, f"area {a*100:.0f}% of image\ncentroid in cell “right”\none connected component",
            transform=a1.transAxes, fontsize=6.6, color="white", va="bottom",
            bbox=dict(fc="black", alpha=0.6, lw=0, boxstyle="round,pad=0.25"))
    letter(a1, "a", "reference mask")
    a2.axis("off")
    letter(a2, "b", "template slots filled from the mask")
    items = [("count", "connected components: 1", "one", "#5a3d8a"), ("size", f"area {a*100:.0f}% → eq. (1)", "medium", MASK),
             ("colour", "pixels inside the mask", "white", "#7a5c2e"), ("shape", "outline of the mask", "circle", "#1f6f6f"),
             ("location", "centroid cell (3×3 grid)", "right", IMAGE)]
    for i, (slot, how, val, c) in enumerate(items):
        yv = 0.86 - i * 0.15
        a2.text(0.0, yv, slot, fontsize=7, fontweight="bold", color=c, transform=a2.transAxes, va="center")
        a2.text(0.25, yv, how, fontsize=6.6, color="#444", transform=a2.transAxes, va="center")
        a2.annotate("", xy=(0.85, yv), xytext=(0.77, yv), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8))
        a2.text(0.87, yv, val, fontsize=7, color=c, fontweight="bold", transform=a2.transAxes, va="center")
    rich(a2, 0.0, 0.06, [("“", INK, ""), ("one ", "#5a3d8a", "b"), ("medium ", MASK, "b"), ("white ", "#7a5c2e", "b"),
                         ("circle ", "#1f6f6f", "b"), ("polyp, located in ", INK, ""), ("right", IMAGE, "b"),
                         (" of the image”", INK, "")], fs=6.7)
    rs = np.random.default_rng(0)
    sets = [("Kvasir", "Train", "Train_text"), ("ClinicDB", "Train", "Train_text"), ("BKAI", "Train", "Train_text"),
            ("BUSI", "Train", "Train_text"), ("ColonDB", "Test", "Test_text_original")]
    allr = []
    for ds, sp, f in sets:
        d = cap_frame(ds, sp, "Prompts_Folder", f)
        d = d[d.Description.str.match(r"(?i)^\s*one\b") & (d.area > 0)]
        d["w"] = d.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        allr.append(d[["area", "w"]])
    d = pd.concat(allr)
    shades = {"small": "#F6C7A6", "medium": "#E88A4A", "large": MASK}
    for i, w in enumerate(("small", "medium", "large")):
        x = d[d.w == w].area.values * 100
        a3.scatter(x, i + rs.uniform(-0.3, 0.3, len(x)), s=2.4, color=shades[w], alpha=0.7, lw=0, rasterized=True)
        xl = {"small": 0.12, "medium": 7.3, "large": 27.5}[w]
        a3.text(xl, i, f"“{w}”\nn = {len(x)}", ha="left" if w == "small" else "right", va="center", fontsize=6.8,
                color=MASK if w != "small" else "#C4712F", fontweight="bold", linespacing=1.0)
    for th in (8, 30):
        a3.axvline(th, color=INK, lw=0.8, ls="--")
        a3.text(th, 2.62, f"{th}%", ha="center", va="bottom", fontsize=6.6)
    a3.set_xscale("log"); a3.set_xlim(0.1, 100)
    a3.set_xticks([0.1, 1, 10, 100]); a3.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    a3.set_yticks([]); a3.spines["left"].set_visible(False); a3.set_ylim(-0.7, 3.0)
    a3.set_xlabel("true lesion area (fraction of the image)")
    letter(a3, "c", "size word against true area (2617 of 2633 follow eq. (1))")

    save(fig, "fig_generation")


# ======================================================================== Fig. 3
def fig_protocol():
    t, n = ("Kvasir", "cju7fd6yt2p740987wkr8exo1.png")
    d = scores("Kvasir", t)
    cap = {c: d[(d.image == n) & (d.condition == c)]["caption"].iloc[0].strip() for c in
           ("oracle", "null", "shuffled", "abl_size", "x_sizeonly", "x_size_large")}
    orig = cap["oracle"]
    w0 = next(w for w in ("small", "medium", "large") if f" {w} " in f" {orig} ")
    pre, post = orig.split(f"{w0} ", 1)
    rows = [("Matched", "the image's own caption", [(f"“{orig}”", INK, "")], "oracle"),
            ("Empty", "a fixed caption with no content", [(f"“{cap['null']}”", INK, "")], "null"),
            ("Mismatched", "the caption of another test image", [(f"“{cap['shuffled']}”", INK, "")], "shuffled"),
            ("Ablated", "one attribute deleted", [(f"“{pre}", INK, ""), (w0, MASK, "s"), (f" {post}”", INK, "")], "abl_size"),
            ("Isolated", "all attributes but one deleted", [(f"“{cap['x_sizeonly'].split(' ', 1)[0].replace(w0, '')}", INK, ""),
                                                             (w0, MASK, "b"), (f" {cap['x_sizeonly'].split(' ', 1)[1]}”", INK, "")], "x_sizeonly"),
            ("Forced", "one attribute overwritten", [(f"“{pre}", INK, ""), ("large", MASK, "b"), (f" {post}”", INK, "")], "x_size_large")]
    fig = plt.figure(figsize=(FULL, 3.55), layout=None)
    ax0 = fig.add_axes([0.0, 0.3, 0.2, 0.52])
    tile(ax0, t, n, None)
    ax0.set_title("test image and reference", fontsize=7, pad=3)
    h = 0.132
    fig.text(0.225, 0.965, "caption given to the model", fontsize=7.5, fontweight="bold")
    fig.text(0.815, 0.965, "prediction", fontsize=7.5, fontweight="bold", ha="center")
    fig.text(0.915, 0.965, "Dice", fontsize=7.5, fontweight="bold", ha="center")
    vals = {}
    for i, (nm, what, parts, cond) in enumerate(rows):
        yc = 0.885 - i * h
        axt = fig.add_axes([0.225, yc - h / 2 + 0.01, 0.53, h - 0.02]); axt.axis("off")
        axt.text(0, 0.78, nm, fontsize=7.2, fontweight="bold", color=INK, transform=axt.transAxes, va="center")
        axt.text(0.2, 0.78, what, fontsize=6.7, color="#666", transform=axt.transAxes, style="italic", va="center")
        rich(axt, 0.0, 0.3, parts, fs=6.9)
        axp = fig.add_axes([0.765, yc - h / 2 + 0.004, 0.1, h - 0.008])
        vals[cond] = tile(axp, t, n, cond, show_dice=False)
        fig.text(0.915, yc, f"{vals[cond]:.1f}", fontsize=7.5, va="center", ha="center")
    G = vals["oracle"] - vals["null"]
    fig.text(0.0, 0.095, (f"On this image: text gain {G:+.1f}; prior gain {vals['shuffled'] - vals['null']:+.1f}; "
                         f"size sufficiency {(vals['x_sizeonly'] - vals['null']) / G * 100:.0f}%; "
                         f"size necessity {(vals['oracle'] - vals['abl_size']) / G * 100:.0f}% (Section IV-B)."),
             fontsize=6.8, color="#444")
    overlay_legend(fig, loc="upper left")
    fig.legends[-1].set_bbox_to_anchor((0.0, 0.075))
    save(fig, "fig_protocol")


# ======================================================================== Fig. 5
def fig_decomposition():
    lp, cis = N["protocol"], N["decomp_ci"]
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    y = np.arange(len(PAIRS))[::-1]
    for yi, (k, lab, _) in zip(y, PAIRS):
        P, G = cis[k]["P"], cis[k]["G"]
        ax.plot([0, P["est"]], [yi, yi], color=PRIOR, lw=2.2, solid_capstyle="butt")
        ax.plot([P["est"], G["est"]], [yi, yi], color=IMAGE, lw=2.2, solid_capstyle="butt")
        ax.plot([P["lo"], P["hi"]], [yi - 0.2] * 2, color=PRIOR, lw=0.7)
        ax.plot([G["lo"], G["hi"]], [yi + 0.2] * 2, color=INK, lw=0.7)
        ax.scatter(P["est"], yi, s=20, facecolor="white", edgecolor=PRIOR, lw=1.1, zorder=3)
        ax.scatter(G["est"], yi, s=20, color=INK, zorder=3)
        pi = lp[k]["L"]["value"] * 100
        ax.text(33.5, yi, f"{pi:.0f}%".replace("-0%", "0%").replace("-", "−"), va="center", ha="right", fontsize=6.8)
    ax.text(33.5, len(PAIRS) - 0.35, "π", ha="right", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([lab for _, lab, _ in PAIRS])
    ax.set_xlabel("Dice improvement over the empty caption (points)")
    ax.set_xlim(-16, 34); ax.set_ylim(-0.6, len(PAIRS) - 0.2)
    fig.legend(handles=[Line2D([], [], color=PRIOR, lw=2.2, marker="o", mfc="white", mec=PRIOR, label="prior gain P (another image's caption)"),
                       Line2D([], [], color=IMAGE, lw=2.2, label="image-specific part G − P"),
                       Line2D([], [], color=INK, marker="o", lw=0, label="text gain G, with 95% CI")],
              loc="outside upper center", ncol=1, fontsize=6.6, handlelength=1.8)
    save(fig, "fig_decomposition")


# ======================================================================== Fig. 6
def fig_attributes():
    import cmcrameri.cm as cmc
    s = N["sufficiency"]
    rows = [("polyp pooled (5 targets)", "colonoscopy, pooled"), ("  Kvasir", "Kvasir-SEG"), ("  ClinicDB", "CVC-ClinicDB"),
            ("  CVC300", "CVC-300"), ("  BKAI", "BKAI-IGH"), ("  ColonDB", "CVC-ColonDB"), ("BUSI", "BUSI")]
    attrs = [("extent (size / lobe)", "size"), ("location", "location"), ("count", "count"), ("shape", "shape"), ("colour", "colour")]
    M = np.full((len(rows), len(attrs)), np.nan); Nn = M.copy()
    for i, (k, _) in enumerate(rows):
        for j, (a, _) in enumerate(attrs):
            v = s[k]["attrs"].get(a, {})
            if isinstance(v, dict) and "sufficiency" in v and isinstance(v["sufficiency"], dict):
                M[i, j] = v["sufficiency"]["value"]; Nn[i, j] = v["necessity"]["value"]
    fig = plt.figure(figsize=(COL, 4.55))
    a1, a2 = fig.subplots(2, 1, height_ratios=[1.0, 1.0])
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-60, vcenter=0, vmax=100)
    im = a1.imshow(M, cmap=cmc.vik, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                a1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#eeeeee", ec="white", lw=0.5))
                a1.text(j, i, "n/a", ha="center", va="center", fontsize=6.5, color="#888")
                continue
            dark = abs(norm(M[i, j]) - 0.5) > 0.3
            a1.text(j, i - 0.12, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, fontweight="bold",
                    color="white" if dark else INK)
            a1.text(j, i + 0.27, f"N {Nn[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else "#555")
    a1.set_xticks(range(len(attrs))); a1.set_xticklabels([b for _, b in attrs])
    a1.set_yticks(range(len(rows))); a1.set_yticklabels([b for _, b in rows])
    a1.tick_params(length=0); a1.xaxis.tick_top()
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.axhline(0.5, color="white", lw=1.5)
    cb = fig.colorbar(im, ax=a1, shrink=0.9, pad=0.02, aspect=18)
    cb.set_label("sufficiency (%)", fontsize=6.8); cb.ax.tick_params(labelsize=6.5)
    a1.set_title("(a)", loc="left", fontweight="bold", fontsize=8, pad=14)
    # (b) extent sufficiency across all model/benchmark pairs
    lp = N["protocol"]
    marks = {"c": "o", "u": "s", "x": "D"}
    y = np.arange(len(PAIRS))[::-1]
    for yi, (k, lab, mod) in zip(y, PAIRS):
        v = lp[k]["extent_sufficiency"]
        val, lo, hi = v["value"] * 100, v["ci"][0] * 100, v["ci"][1] * 100
        a2.plot([lo, hi], [yi, yi], color=MASK, lw=1.2)
        a2.scatter(val, yi, s=22, marker=marks[mod], color=MASK, zorder=3, edgecolor="white", lw=0.4)
        a2.text(108, yi, f"{val:.0f}%", va="center", ha="left", fontsize=6.8)
    a2.axvline(100, color=INK, lw=0.6, ls=":")
    a2.set_yticks(y); a2.set_yticklabels([lab for _, lab, _ in PAIRS])
    a2.set_xlim(55, 116); a2.set_xticks([60, 70, 80, 90, 100])
    a2.set_xlabel("share of the text gain recovered by the extent attribute alone (%)")
    a2.legend(handles=[Line2D([], [], marker=m, ls="", color=MASK, label=l, ms=4.5) for m, l in
                       (("o", "colonoscopy"), ("s", "ultrasound"), ("D", "chest X-ray"))],
              loc="lower left", fontsize=6.6, handletextpad=0.3, borderaxespad=0.2)
    letter(a2, "b")
    save(fig, "fig_attributes")


# ======================================================================== Fig. 7
def fig_steering():
    polyps = [(("BKAI", "fe9959a80703003d2cbbcfa4baf38662.png"), "small", "BKAI-IGH polyp"),
              (("BUSI", "293_benign.png"), "small", "BUSI lesion"),
              (("ColonDB", "11.png"), "medium", "CVC-ColonDB polyp"),
              (("ColonDB", "310.png"), "large", "CVC-ColonDB polyp")]
    fig = plt.figure(figsize=(FULL, 6.2))
    sfA, sfB = fig.subfigures(2, 1, height_ratios=[4.0, 2.05], hspace=0.02)
    sfA.suptitle("Colonoscopy and ultrasound: own caption, only the size word changed", fontsize=7.8, fontweight="bold")
    axs = sfA.subplots(len(polyps), 5, gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    heads = ["reference", "empty caption", "“small”", "“medium”", "“large”"]
    conds = [None, "null", "x_size_small", "x_size_medium", "x_size_large"]
    for r, ((t, n), w, lab) in enumerate(polyps):
        g = gt(t, n)
        for c, cond in enumerate(conds):
            ax = axs[r, c]
            tile(ax, t, n, cond)
            if cond == f"x_size_{w}":
                frame(ax)
            if r == 0:
                ax.set_title(heads[c], fontsize=7.2, color=MASK if c >= 2 else INK, fontweight="bold" if c >= 2 else "normal")
        axs[r, 0].set_ylabel(f"{lab}\n{g.mean()*100:.0f}% of image", fontsize=6.8, labelpad=3)
    sfB.suptitle("Chest X-ray: fixed caption frame, only the list of involved lung zones changed", fontsize=7.8, fontweight="bold")
    bxs = sfB.subplots(2, 6, gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    zh = ["reference", "empty caption", "1 zone", "2 zones", "4 zones", "6 zones (both lungs)"]
    zc = [None, "null", "x_lobe_1", "x_lobe_2", "x_lobe_4", "x_lobe_6"]
    for r, ((t, n), lab) in enumerate(((CXR_SMALL, "small infection,\none lung"), (CXR_BIG, "extensive infection,\nboth lungs"))):
        for c, cond in enumerate(zc):
            tile(bxs[r, c], t, n, cond)
            if r == 0:
                bxs[r, c].set_title(zh[c], fontsize=7.2, color=MASK if c >= 2 else INK, fontweight="bold" if c >= 2 else "normal")
        bxs[r, 0].set_ylabel(lab, fontsize=6.8, labelpad=3)
    frame(bxs[0, 2]); frame(bxs[1, 5])
    overlay_legend(fig, extra=[Patch(fc="none", ec=MASK, lw=1.6, label="word the generator writes")],
                   loc="upper center")
    fig.legends[-1].set_bbox_to_anchor((0.5, 0.0))
    save(fig, "fig_steering")


# ======================================================================== Fig. 8
def fig_axis():
    ax_ = N["area_axis"]
    fig = plt.figure(figsize=(COL, 4.35))
    a1, a2 = fig.subplots(2, 1)
    items = [("minuscule", "x_word_minuscule", "out"), ("tiny", "x_word_tiny", "out"),
             ("small", "x_bare_small", "in"), ("medium", "x_bare_medium", "in"), ("large", "x_bare_large", "in"),
             ("huge", "x_word_huge", "out"), ("enormous", "x_word_enormous", "out"), ("zlorb", "x_gib_1", "gib")]
    cmap = {"in": MASK, "out": MASK_L, "gib": PRIOR}
    x = np.arange(len(items))
    a1.bar(x, [ax_[c] * 100 for _, c, _ in items], 0.64, color=[cmap[k] for *_, k in items])
    a1.axhline(ax_["null"] * 100, color=INK, lw=0.8, ls="--")
    a1.text(7.45, ax_["null"] * 100 + 0.3, "empty caption", ha="right", va="bottom", fontsize=6.6)
    a1.axhline(N["area_axis_gt"] * 100, color=INK, lw=0.8, ls=":")
    a1.text(7.45, N["area_axis_gt"] * 100 - 0.3, "true mean area", ha="right", va="top", fontsize=6.6)
    a1.set_xticks(x); a1.set_xticklabels([f"“{w}”" for w, *_ in items], rotation=30, ha="right")
    for tl, (_, _, k) in zip(a1.get_xticklabels(), items):
        tl.set_color({"in": MASK, "out": "#C4712F", "gib": "#777"}[k])
    a1.set_ylim(0, 22); a1.set_ylabel("mean predicted area (%)")
    letter(a1, "a", "caption “a ___ region in the image.”")
    dec, edges = N["deciles"], N["decile_edges"]
    q = np.arange(1, 11)
    g = np.array([dec[str(i)]["gain"] for i in q])
    lo = np.array([dec[str(i)]["ci"][0] for i in q]); hi = np.array([dec[str(i)]["ci"][1] for i in q])
    a2.bar(q, g, 0.66, color=MASK)
    a2.errorbar(q, g, yerr=[g - lo, hi - g], fmt="none", ecolor=INK, lw=0.7, capsize=0)
    a2.axhline(0, color=INK, lw=0.6)
    e = [0] + [v * 100 for v in edges] + [None]
    labs = [f"<{e[1]:.1f}" if i == 0 else (f">{e[i]:.0f}" if i == 9 else f"{e[i]:.1f}-{e[i+1]:.1f}".replace(".0-", "-"))
            for i in range(10)]
    a2.set_xticks(q); a2.set_xticklabels([f"{l} ({dec[str(qq)]['n']})" for l, qq in zip(labs, q)], fontsize=6.5,
                                         rotation=40, ha="right", rotation_mode="anchor")
    a2.set_ylim(-7.5, 27)
    a2.set_xlabel("true lesion area, % of image (number of test images)")
    a2.set_ylabel("text gain (points)")
    letter(a2, "b", "text gain by lesion size, with 95% CI")
    save(fig, "fig_axis")


# ======================================================================== Fig. 9
def fig_retraining():
    m, rel = N["krt_models"], N["krt_released"]["dsc"]
    fig = plt.figure(figsize=(FULL, 6.05))
    top, bot = fig.subfigures(2, 1, height_ratios=[3.45, 2.3], hspace=0.03)
    models = [("rt_orig_s1", "Original"), ("rt_sizeonly_s1", "Size-only"), ("rt_nosize_s1", "Size-blind"), ("rt_null_s1", "Text-free")]
    col = [MASK, SIZEONLY, IMAGE, TEXTFREE]
    imgs = [(POLYP_S, "polyp covering 2% of the image (true word “small”)"),
            (("ColonDB", "310.png"), "polyp covering 63% of the image (true word “large”)")]
    conds = [("empty", "null"), ("“small”", "x_size_small"), ("“medium”", "x_size_medium"), ("“large”", "x_size_large")]
    halves = top.subfigures(1, 2, wspace=0.04)
    for j, (((t, n), title), sf) in enumerate(zip(imgs, halves)):
        sf.suptitle(title, fontsize=7.4, fontweight="bold")
        axs = sf.subplots(4, 4, gridspec_kw={"wspace": 0.03, "hspace": 0.04})
        for r, (tag, lab) in enumerate(models):
            for c, (h, cond) in enumerate(conds):
                tile(axs[r, c], t, n, cond, tag=tag)
                if r == 0:
                    axs[r, c].set_title(h, fontsize=7, color=MASK if c else INK, fontweight="bold" if c else "normal")
            if j == 0:
                axs[r, 0].set_ylabel(lab, fontsize=7, color=col[r], fontweight="bold", labelpad=3)
    arms = ["orig", "sizeonly", "nosize", "shuffled", "null"]
    b1, b2, b3 = bot.subplots(1, 3)

    def dots(ax, key):
        means = {}
        for i, arm in enumerate(arms):
            v = [key(r) for tg, r in m.items() if r["arm"] == arm]
            jit = np.linspace(-0.13, 0.13, len(v)) if len(v) > 1 else [0]
            ax.scatter(i + np.asarray(jit), v, s=16, color=ARM[arm], zorder=3, edgecolor="white", lw=0.4)
            if len(v) > 1:
                ax.plot([i - 0.26, i + 0.26], [np.mean(v)] * 2, color=INK, lw=1.0, zorder=4)
            else:
                ax.annotate("1 seed", (i, v[0]), xytext=(0, 6), textcoords="offset points", fontsize=6.5,
                            color="#666", ha="center", va="bottom")
            means[arm] = np.mean(v)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([ARM_NAME[a] for a in arms], rotation=30, ha="right")
        for tl, a in zip(ax.get_xticklabels(), arms):
            tl.set_color(ARM[a] if a != "shuffled" else "#666")
        ax.set_xlim(-0.6, len(arms) - 0.3)
        return means

    dots(b1, lambda r: r["span"] * 100); b1.axhline(0, color=INK, lw=0.5)
    b1.set_ylabel("predicted area, “large” − “small” (pp)")
    letter(b1, "a", "response to the size word")
    dots(b2, lambda r: r["dsc"]["oracle"] - r["dsc"]["null"]); b2.axhline(0, color=INK, lw=0.5)
    b2.set_ylabel("text gain (points)")
    letter(b2, "b", "benefit of the caption")
    mn = dots(b3, lambda r: r["dsc"]["null"])
    b3.set_ylim(68.4, 74.4)
    b3.set_ylabel("Dice, empty caption")
    letter(b3, "c", "segmentation without a caption")
    rl = N["reliance"]["nosize"]["delta"]
    yb = 73.75
    b3.plot([0, 0, 2, 2], [mn["orig"] + 0.25, yb, yb, mn["nosize"] + 0.25], color=INK, lw=0.7)
    b3.text(1, yb + 0.08, f"ρ = {rl['est']:+.2f} [{rl['lo']:+.2f}, {rl['hi']:+.2f}]", ha="center", va="bottom", fontsize=6.6)
    b3.text(0.02, 0.02, f"published checkpoint: {rel['null']:.1f} (off scale)", transform=b3.transAxes, fontsize=6.5, color="#666")
    save(fig, "fig_retraining")


# ======================================================================== Fig. 10
def fig_leak():
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from extentprobe.caption_leak_score import frame as cap_frame
    fig = plt.figure(figsize=(FULL, 2.3))
    axs = fig.subplots(1, 4, width_ratios=[1, 1, 1, 1.05])
    shades = {"small": "#F6C7A6", "medium": "#E88A4A", "large": MASK}
    for ax, L, (ds, sp, f, title) in zip(axs[:3], "abc", (("Kvasir", "Train", "Train_text", "Kvasir-SEG, training captions"),
                                                        ("BUSI", "Train", "Train_text", "BUSI, training captions"),
                                                        ("Covid19", "Test", "Test_text_original", "QaTa-COV19, test captions"))):
        d = cap_frame(ds, sp, "Prompts_Folder", f)
        d = d[d.area > 0]
        y = np.log(d.area.values)
        pipe = make_pipeline(CountVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b"), RidgeCV(alphas=np.logspace(-2, 3, 12)))
        pr = cross_val_predict(pipe, d.Description.tolist(), y, cv=KFold(5, shuffle=True, random_state=0))
        r2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        w = d.Description.str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        c = [shades.get(x, IMAGE) for x in w]
        ax.scatter(np.exp(y) * 100, np.exp(pr) * 100, s=2.6, c=c, alpha=0.55, lw=0, rasterized=True)
        ax.plot([0.1, 100], [0.1, 100], color=INK, lw=0.6, ls="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 100); ax.set_ylim(0.1, 100)
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_xlabel("true lesion area")
        letter(ax, L)
        ax.set_title(f"{title}\n$R^2_{{\\mathrm{{cap}}}}$ = {r2:.2f}", fontsize=7)
    axs[0].set_ylabel("area predicted from the caption")
    axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color=shades[k], label=f"“{k}”", ms=4) for k in shades],
                  loc="upper left", fontsize=6.6, handletextpad=0.2)
    axs[2].text(0.04, 0.96, "no size word:\nlung-zone phrases", transform=axs[2].transAxes, fontsize=6.6, va="top", color=IMAGE)
    ax = axs[3]
    cf, tb = N["leak"]["kvasir_cf"], N["text_benefit"]
    for arm in ("orig", "sizeonly", "nosize", "shuffled", "null"):
        r2 = cf[f"{arm}/Train"]["ridge"]["r2"]; b = tb[arm]["benefit"]
        ax.errorbar(r2, b["est"], yerr=[[b["est"] - b["lo"]], [b["hi"] - b["est"]]], fmt="o", color=ARM[arm], ms=4.5,
                    lw=0.8, capsize=0, mec="white", mew=0.4)
        dx, ha = (-0.03, "right") if arm in ("orig",) else (0.03, "left")
        dy = {"sizeonly": -0.7, "orig": 0.55, "null": 0.55, "shuffled": -0.6}.get(arm, 0.0)
        ax.text(r2 + dx, b["est"] + dy, ARM_NAME[arm], fontsize=6.6, ha=ha, va="center", color=ARM[arm] if arm != "shuffled" else "#666")
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlim(-0.08, 0.92); ax.set_ylim(-1.4, 7.6)
    ax.set_xlabel("$R^2_{\\mathrm{cap}}$ of the training captions")
    ax.set_ylabel("text gain after retraining (points)")
    letter(ax, "d")
    ax.set_title("training captions:\nscore vs. learned gain", fontsize=7)
    save(fig, "fig_leak")


# ======================================================================== Fig. 11
def fig_ladder():
    Ha, Hd = N["honest"]["all"], N["honest"]["dg"]
    rows = [("released, empty caption", "Published, empty caption", PRIOR, False),
            ("edge-aligned cut", "Edge-aligned threshold", IMAGE, False),
            ("released + image-only describer", "Image-only describer", IMAGE, False),
            ("text-free training", "Text-free training", TEXTFREE, False),
            ("ExtentSeg, no area loss", "ExtentSeg, no area loss", IMAGE, False),
            ("ExtentSeg", "ExtentSeg", IMAGE, False),
            ("ExtentSeg, true extent", "ExtentSeg, true extent", MASK, True),
            ("retrained, leaked caption", "Original, matched caption", MASK, True),
            ("released, leaked caption", "Published, matched caption", MASK, True)]
    fig, ax = plt.subplots(figsize=(COL, 2.75))
    la, ld = Ha["released, leaked caption"]["dsc"], Hd["released, leaked caption"]["dsc"]
    for i, (k, lab, c, mk) in enumerate(rows):
        y = len(rows) - 1 - i
        r, rd = Ha[k], Hd[k]
        if k != "released, leaked caption":
            ax.plot([la + r["vs_leaked"]["lo"], la + r["vs_leaked"]["hi"]], [y, y], color=c, lw=1.5, solid_capstyle="round")
        ax.scatter(r["dsc"], y, s=24, color=c, zorder=3, marker="D" if mk else "o", edgecolor="white", lw=0.5)
        ax.scatter(rd["dsc"], y, s=20, facecolor="white", edgecolor=c, zorder=3, marker="D" if mk else "o", lw=1.0)
        ax.text(80.6, y, f"{r['dsc']:.1f}", fontsize=6.8, ha="right", va="center")
        ax.text(84.4, y, f"{rd['dsc']:.1f}", fontsize=6.8, ha="right", va="center", color="#555")
    ax.text(79.5, len(rows) - 0.35, "all", fontsize=6.8, ha="center", va="bottom", fontweight="bold")
    ax.text(83.3, len(rows) - 0.35, "unseen", fontsize=6.8, ha="center", va="bottom", fontweight="bold", color="#555")
    ax.axvline(la, color=MASK, lw=0.6, ls=":")
    ax.axhspan(-0.5, 2.5, color="#FBE7DA", zorder=0, lw=0)
    ax.text(57.6, 0.35, "uses the test mask", fontsize=6.6, color=MASK)
    ax.set_xlim(57.3, 84.6); ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xticks([60, 65, 70, 75]); ax.spines["bottom"].set_bounds(57.3, 78.5)
    ax.set_yticks(range(len(rows))[::-1]); ax.set_yticklabels([l for _, l, _, _ in rows])
    ax.set_xlabel("Dice (● all colonoscopy test sets, ○ unseen centres)")
    save(fig, "fig_ladder")


if __name__ == "__main__":
    which = sys.argv[1:] or ["teaser", "generation", "protocol", "decomposition", "attributes", "steering", "axis",
                             "retraining", "leak", "ladder"]
    for w in which:
        globals()[f"fig_{w}"]()
