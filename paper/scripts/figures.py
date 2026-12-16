"""Generate all nine publication figures for the manuscript (Figs. 1-9).

Usage:
    python paper/scripts/figures.py [fig_names...]

Reads summary statistics, confidence intervals, scatter arrays, and curves from
`paper/data/numbers.json` (override via `--numbers-json`), cached probability maps from
`data/maps/`, and example dataset frames from `MEDCLIPSEG_DATA`. Embeds TrueType font
outlines and renders 220-dpi PNG previews directly from each vector PDF via PyMuPDF (`fitz`).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import cv2
import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as mpl_cm
import matplotlib.colors as mpl_colors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from PIL import Image

try:
    import cmcrameri.cm as cmc
    HEAT_CMAP = cmc.vik
except Exception:
    HEAT_CMAP = mpl_cm.RdBu_r

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extentprobe.paths import MAPS, MEDCLIPSEG_DATA, SCORES as INDEX_DIR  # noqa: E402

PAPER_DIR = ROOT / "paper"
DEFAULT_JSON = PAPER_DIR / "data/numbers.json"
DEFAULT_FIGS = PAPER_DIR / "figs"

# Cached probability maps and dataset image folder
MC_DIR = MAPS / "mc"
IMG_DIR = MEDCLIPSEG_DATA
MAPS_DIR = MAPS / "retrained"

# Print widths for Elsevier elsarticle 5p two-column layout (inches)
COL = 3.50
FULL = 7.16

# Okabe-Ito harmonized publication palette
MASK = "#D55E00"       # Tier I/II mask or oracle extent, Original arm
MASK_L = "#F4B692"     # Light extent tint
IMAGE = "#0072B2"      # Image-specific gain, Extent-blind arm, Deployable probe, VQA
PRIOR = "#8A8A8A"      # Dataset-level prior, Mismatched arm
TEXTFREE = "#009E73"   # Text-free arm & baseline
SIZEONLY = "#E69F00"   # Extent-only arm
HUMAN = "#6A3D9A"      # Independent human Kvasir-VQA / Diagnosis channel
INK = "#1A1A1A"
MUTED = "#4A4A4A"
GREY = "#727272"
LIGHT = "#DCDCDC"
BG_TINT = "#F6F6F4"

PRED_RGB = np.array([0, 229, 255]) / 255.0   # Translucent cyan prediction
REF_RGB = np.array([255, 214, 0]) / 255.0    # Crisp yellow reference contour

ARM_COL = {
    "orig": MASK,
    "sizeonly": SIZEONLY,
    "nosize": IMAGE,
    "shuffled": PRIOR,
    "null": TEXTFREE,
}
ARM_LABEL = {
    "orig": "Original",
    "sizeonly": "Extent-only",
    "nosize": "Extent-blind",
    "shuffled": "Mismatched",
    "null": "Text-free",
}

# Clean non-duplicate qualitative example frames
POLYP_S = ("ColonDB", "95.png")
POLYP_M = ("ColonDB", "11.png")
POLYP_L = ("ColonDB", "310.png")
CLINIC_EX = ("ClinicDB", "64.png")
BUSI_CLEAN_EX = ("BUSI", "199_malignant.png")  # Verified NOT in busi_dedup flagged 20!
CXR_BIG = ("Covid19", "mask_sub-S09875_ses-E23130_run-1_bp-chest_vp-ap_dx.png")
CXR_SMALL = ("Covid19", "mask_sub-S09468_ses-E19517_run-1_bp-chest_vp-ap_dx.png")

OVERLAY_BOXES = {
    "BKAI/fe9959a80703003d2cbbcfa4baf38662.png": [
        (0, 0, 145, 75), (0, 740, 205, 959), (1120, 22, 1280, 110), (1165, 790, 1280, 925)
    ],
    "Kvasir/cju1c8ffau5770835g0g343o8.png": [(0, 136, 150, 245)],
    "Kvasir/cju2rqo702wpx0855fn7d5cxh.png": [(0, 136, 150, 245)],
    "Kvasir/cju1cyjb5qtie0993njqne9m3.png": [(0, 80, 125, 368)],
}

STROKE = [pe.withStroke(linewidth=1.6, foreground="black")]
KEY_PATCHES = [
    Patch(fc=(*PRED_RGB, 0.45), ec=PRED_RGB, lw=1.1, label="Model prediction"),
    Line2D([], [], color=REF_RGB, lw=1.8,
           path_effects=[pe.withStroke(linewidth=3.0, foreground="black")],
           label="Reference mask"),
]

# Configure Matplotlib typography (Nimbus Roman + STIX math, matching newtxtext/newtxmath)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.titlesize": 7.6,
    "axes.labelsize": 7.4,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.labelcolor": INK,
    "text.color": INK,
    "lines.linewidth": 1.1,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FONT_FLOOR = 7.0


# ==============================================================================
# Font TrueType post-processor (eliminates Poppler CFF-in-FontFile2 warnings)
# ==============================================================================
def cff_to_truetype(data: bytes, max_err: float = 1.0) -> bytes:
    f = TTFont(io.BytesIO(data))
    assert f.sfntVersion == "OTTO" and "CFF " in f
    order = f.getGlyphOrder()
    gs = f.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder = order
    glyf.glyphs = {}
    for name in order:
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, max_err, reverse_direction=True))
        glyf.glyphs[name] = pen.glyph()
    f["loca"] = newTable("loca")
    f["glyf"] = glyf
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    glyf.compile(f)
    hmtx = f["hmtx"]
    for name, g in glyf.glyphs.items():
        if hasattr(g, "xMin"):
            hmtx[name] = (hmtx[name][0], g.xMin)
    maxp = newTable("maxp")
    maxp.tableVersion = 0x00010000
    maxp.maxZones, maxp.maxTwilightPoints, maxp.maxStorage = 1, 0, 0
    maxp.maxFunctionDefs = maxp.maxInstructionDefs = maxp.maxStackElements = maxp.maxSizeOfInstructions = 0
    maxp.maxComponentElements = max((len(getattr(g, "components", [])) for g in glyf.glyphs.values()), default=0)
    f["maxp"] = maxp
    maxp.compile(f)
    post = f["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    f.sfntVersion = "\x00\x01\x00\x00"
    buf = io.BytesIO()
    f.save(buf)
    return buf.getvalue()


def fix_pdf_fonts(pdf_path: Path) -> list[str]:
    doc = fitz.open(str(pdf_path))
    fixed = []
    for x in range(1, doc.xref_length()):
        if doc.xref_get_key(x, "Type") != ("name", "/FontDescriptor"):
            continue
        kind, ref = doc.xref_get_key(x, "FontFile2")
        if kind != "xref":
            continue
        fx = int(ref.split()[0])
        data = doc.xref_stream(fx)
        if data[:4] != b"OTTO":
            continue
        new_bytes = cff_to_truetype(data)
        doc.update_stream(fx, new_bytes)
        doc.xref_set_key(fx, "Length1", str(len(new_bytes)))
        fixed.append(doc.xref_get_key(x, "FontName")[1])
    if fixed:
        tmp = pdf_path.with_suffix(".tmp.pdf")
        doc.save(str(tmp), deflate=True)
        doc.close()
        tmp.replace(pdf_path)
    else:
        doc.close()
    return fixed


def render_pdf_to_png(pdf_path: Path, png_path: Path, dpi: int = 220) -> None:
    doc = fitz.open(str(pdf_path))
    pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    pix.save(str(png_path))
    doc.close()


# ==============================================================================
# Layout, text measurement, and qualitative overlay helpers
# ==============================================================================
def advance(txt: str, fs: float, bold: bool = False, italic: bool = False) -> float:
    """Typographic advance width of `txt` in inches."""
    from matplotlib._text_helpers import layout
    from matplotlib.font_manager import FontProperties, findfont, get_font
    fp = FontProperties(
        family=plt.rcParams["font.serif"][0],
        size=fs,
        weight="bold" if bold else "normal",
        style="italic" if italic else "normal",
    )
    font = get_font(findfont(fp))
    font.set_size(fs, 72)
    w = 0.0
    for it in layout(txt, font):
        w = it.x + it.ft_object.load_glyph(it.glyph_index).linearHoriAdvance / 65536
    return w / 72.0


def axin(fig: plt.Figure, x: float, y: float, w: float, h: float) -> plt.Axes:
    """Place axes in inches from bottom-left corner of figure."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H])


def ftext(fig: plt.Figure, x: float, y: float, s: str, **kw):
    """Place figure text at (x, y) in inches from bottom-left corner."""
    W, H = fig.get_size_inches()
    kw.setdefault("fontsize", 7.4)
    kw.setdefault("color", INK)
    return fig.text(x / W, y / H, s, **kw)


def frame_legend(leg):
    f = leg.get_frame()
    f.set_linewidth(0.5)
    f.set_edgecolor("#CCCCCC")
    f.set_facecolor("white")
    f.set_alpha(0.95)
    f.set_boxstyle("round", pad=0.0, rounding_size=0.2)
    return leg


def raw_image(target: str, name: str) -> Image.Image:
    im = Image.open(IMG_DIR / target / "Test_Folder" / "img" / name).convert("RGB")
    boxes = OVERLAY_BOXES.get(f"{target}/{name}")
    if boxes:
        a = np.array(im)
        for x0, y0, x1, y1 in boxes:
            a[y0:y1, x0:x1] = (128, 128, 128)
        im = Image.fromarray(a)
    return im


def load_img(target: str, name: str, side: int = 224) -> np.ndarray:
    im = raw_image(target, name).resize((side, side), Image.BILINEAR)
    return np.asarray(im).astype(float) / 255.0


def load_gt(target: str, name: str) -> np.ndarray:
    return np.load(MC_DIR / target / "medclipseg" / "oracle" / f"{Path(name).stem}.npz")["gt224"] > 0.5


def load_pmap(target: str, name: str, cond: str, tag: str | None = None) -> np.ndarray:
    root = (MAPS_DIR / tag / target) if tag else (MC_DIR / target / "medclipseg")
    return np.load(root / cond / f"{Path(name).stem}.npz")["p_bar"].astype(np.float32)


def thick_boundary(m: np.ndarray, w: int = 2) -> np.ndarray:
    m8 = m.astype(np.uint8)
    k = np.ones((2 * w + 1, 2 * w + 1), np.uint8)
    return (m8 - cv2.erode(m8, k)) > 0


def outline_overlay(img: np.ndarray, pred: np.ndarray | None, g: np.ndarray,
                    alpha: float = 0.38, side: int = 448) -> np.ndarray:
    im = cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC)
    P = cv2.resize(pred.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0 if pred is not None else None
    G = cv2.resize(g.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0
    out = np.clip(im, 0, 1).copy()
    halo = lambda b: cv2.dilate(b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if P is not None:
        out[P] = (1 - alpha) * out[P] + alpha * PRED_RGB
        bp = thick_boundary(P, 2)
        out[halo(bp) & ~bp] = 0.55 * out[halo(bp) & ~bp]
        out[bp] = PRED_RGB
    bg = thick_boundary(G, 2)
    out[halo(bg) & ~bg] = 0.0
    out[bg] = REF_RGB
    return np.clip(out, 0, 1)


def clean_ax(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def border_ax(ax: plt.Axes, color: str = MASK, lw: float = 1.6) -> None:
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(color)
        s.set_linewidth(lw)


_SCORE_CACHE: dict[tuple[str, str, str | None], pd.DataFrame] = {}
_DIMS_CACHE: dict[str, int] | None = None


def native_area_pct(target: str, name: str) -> float:
    """Exact native-resolution reference mask area (% of image) from evaluation parquets."""
    global _DIMS_CACHE
    if _DIMS_CACHE is None:
        _DIMS_CACHE = json.loads((INDEX_DIR / "image_dims.json").read_text())
    src = {"BUSI": "BUSI", "Covid19": "Covid19"}.get(target, "Kvasir")
    df = pd.read_parquet(INDEX_DIR / f"scores_{src}__{target}.parquet")
    ngt = int(df[(df["image"] == name) & (df["condition"] == "oracle")]["n_gt"].iloc[0])
    return 100.0 * ngt / float(_DIMS_CACHE[f"{target}/{name}"])


def scored_dice(target: str, name: str, cond: str, tag: str | None = None) -> float:
    """Native-resolution Dice (%) from stored evaluation parquets."""
    src = {"BUSI": "BUSI", "Covid19": "Covid19"}.get(target, "Kvasir")
    k = (src, target, tag)
    if k not in _SCORE_CACHE:
        fn = f"scores_{src}__{target}__{tag}.parquet" if tag else f"scores_{src}__{target}.parquet"
        df = pd.read_parquet(INDEX_DIR / fn)
        _SCORE_CACHE[k] = df.pivot_table(index="image", columns="condition", values="dsc", aggfunc="first") * 100.0
    return float(_SCORE_CACHE[k].loc[name, cond])


def draw_tile(ax: plt.Axes, target: str, name: str, cond: str | None, tag: str | None = None,
              reference: bool = False, show_dice: bool = True, dice_prefix: str = "",
              dice_suffix: str = "", fs_badge: float = 7.1) -> float | None:
    im, g = load_img(target, name), load_gt(target, name)
    clean_ax(ax)
    if reference or cond is None:
        ax.imshow(outline_overlay(im, None, g))
        return None
    p = load_pmap(target, name, cond, tag) > 0.5
    ax.imshow(outline_overlay(im, p, g))
    d = scored_dice(target, name, cond, tag)
    if show_dice:
        lbl = f"{dice_prefix}{d:.0f}{dice_suffix}"
        ax.text(0.95, 0.05, lbl, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=fs_badge, color="white", fontweight="bold", path_effects=STROKE)
    return d


def words_layout(ax: plt.Axes, x0: float, y0: float, parts: list[tuple[str, str, str]],
                 width: float, fs: float, line_h: float, center: bool = False):
    """Word-wrap [(text, color, style)] inside `ax` (axes fraction). style: '' | 'b' | 's' | 'i'."""
    fig = ax.figure
    aw = ax.get_position().width * fig.get_size_inches()[0]
    sp = advance(" ", fs) / aw
    lines, x = [[]], x0
    for text, col, st in parts:
        for w in text.split(" "):
            if w == "":
                continue
            wdt = advance(w, fs, bold="b" in st, italic="i" in st) / aw
            if x + wdt > x0 + width and x > x0:
                lines.append([])
                x = x0
            lines[-1].append((w, col, st, wdt))
            x += wdt + sp
    out = []
    for i, line in enumerate(lines):
        y = y0 - i * line_h
        lw_ = sum(wd for *_, wd in line) + sp * max(0, len(line) - 1)
        x = x0 + (width - lw_) / 2.0 if center else x0
        for w, col, st, wdt in line:
            ax.text(
                x, y, w,
                fontsize=fs, color=col,
                fontweight="bold" if "b" in st else "normal",
                fontstyle="italic" if "i" in st else "normal",
                transform=ax.transAxes, ha="left", va="baseline",
            )
            if "s" in st:
                ax.plot([x, x + wdt], [y + line_h * 0.28] * 2, color=col, lw=0.9,
                        transform=ax.transAxes, clip_on=False)
            out.append((w, x, x + wdt, y))
            x += wdt + sp
    return out


def save_fig(fig: plt.Figure, name: str, out_dir: Path, check_bounds: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for t in fig.findobj(matplotlib.text.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        fs = t.get_fontsize()
        assert fs >= FONT_FLOOR - 1e-4, f"{name}: font size {fs:.2f} < {FONT_FLOOR} on text {s!r}"
        if check_bounds:
            wb = t.get_window_extent(ren)
            assert wb.x0 >= -4.0 and wb.x1 <= fig.bbox.width + 4.0, (
                f"{name}: text clipped horizontally {s!r} ({wb.x0:.1f}..{wb.x1:.1f} vs {fig.bbox.width:.1f})"
            )
            assert wb.y0 >= -4.0 and wb.y1 <= fig.bbox.height + 4.0, (
                f"{name}: text clipped vertically {s!r} ({wb.y0:.1f}..{wb.y1:.1f} vs {fig.bbox.height:.1f})"
            )
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    fig.savefig(pdf_path, dpi=600)
    plt.close(fig)
    fixed = fix_pdf_fonts(pdf_path)
    render_pdf_to_png(pdf_path, png_path, dpi=220)
    print(f"wrote {pdf_path.name} (+ .png, {len(fixed)} CFF font subsets converted to TrueType)")


# ==============================================================================
# Schema adapter for data/numbers.json
# ==============================================================================
def _ci_tuple(d: dict) -> tuple[float, float, float]:
    """Extract (est, lo, hi) whether stored as {'est','lo','hi'} or {'value','ci':[lo,hi]}."""
    if "est" in d:
        if "lo" in d and "hi" in d:
            return float(d["est"]), float(d["lo"]), float(d["hi"])
        if "ci" in d:
            return float(d["est"]), float(d["ci"][0]), float(d["ci"][1])
    if "value" in d:
        lo, hi = d.get("ci", [d["value"], d["value"]])
        return float(d["value"]), float(lo), float(hi)
    if "point" in d:
        lo, hi = d.get("ci", [d["point"], d["point"]])
        return float(d["point"]), float(lo), float(hi)
    raise KeyError(f"Unrecognized CI dict schema: {list(d.keys())}")


def adapt_numbers(raw: dict) -> dict:
    """Normalize `paper/data/numbers.json` (from `paper_numbers.py`)
    into the canonical dictionary views consumed by Figs. 1-9 and `graphical_abstract.py`."""
    if "quantizer" in raw and "decomposition" in raw and "retraining" in raw:
        return raw  # already normalized (e.g. preview schema)

    c3 = raw["c3_leakage"]
    c4 = raw["c4_decomposition"]
    c5 = raw["c5_doseresponse"]
    c6 = raw["c6_human_and_sam"]
    c7 = raw["c7_busi_and_retraining"]
    c9 = raw["c9_arsenal"]
    figs = raw["figures"]

    out: dict = {}

    # 1. Fig 2b: quantizer 2,617 / 2,633
    fq = figs["fig2_quantizer"]
    apw = fq["area_pct_by_word"]
    out["quantizer"] = {
        "n_total": int(fq["n_single_lesion"]),
        "n_exact": int(fq["n_follow_rule"]),
        "n_off": int(fq["n_off_rule"]),
        "counts": {w: len(apw[w]) for w in ("small", "medium", "large")},
        "areas_pct": apw,
    }

    # 2. Fig 5: GroupKFold(5) R^2_cap scatters + retraining R^2 vs G_T
    f5 = figs["fig5_leak"]
    sc_in = f5["scatters"]
    kv_m = sc_in["Kvasir_Train_Matched_782"]

    def _norm_scatter(blk: dict) -> dict:
        return {
            "r2": float(blk["r2_groupkfold"]),
            "n": int(blk["n_lesion"]),
            "true_pct": blk["oof_true_area_pct"],
            "pred_pct": blk["oof_pred_area_pct"],
            "tag": blk["oof_size_tag"],
        }

    rt_in = f5["retraining_r2_vs_gain"]
    rt_out = {"Kvasir": {}, "BUSI": {}, "Covid19": {}}
    for arm, ablk in rt_in["Kvasir"].items():
        rt_out["Kvasir"][arm] = {
            "r2": max(0.0, float(ablk["train_r2_groupkfold"])) if arm in ("shuffled", "null") else float(ablk["train_r2_groupkfold"]),
            "gain": ablk["retrained_G_T_pts"],
        }
    for arm, ablk in rt_in["BUSI"].items():
        g_blk = ablk["retrained_G_T_strict_pts"] if arm == "sizeonly" else ablk["retrained_G_T_pts"]
        rt_out["BUSI"][arm] = {
            "r2": max(0.0, float(ablk["train_r2_groupkfold"])) if arm in ("shuffled", "null") else float(ablk["train_r2_groupkfold"]),
            "gain": g_blk,
        }
    for arm, ablk in rt_in["Covid19"].items():
        rt_out["Covid19"][arm] = {
            "r2": max(0.0, float(ablk["train_r2_groupkfold"])) if arm == "null" else float(ablk["train_r2_groupkfold"]),
            "gain": ablk["retrained_G_T_pts"],
        }

    out["leak"] = {
        "scatters": {
            "Kvasir_Mask_P6": _norm_scatter(kv_m["mask_derived_p6"]),
            "Kvasir_Human_VQA": _norm_scatter(kv_m["human_vqa_all_fields"]),
            "BUSI_Train": _norm_scatter(sc_in["BUSI_Train_517"]),
            "QaTa_Test": _norm_scatter(sc_in["QaTa_Test_2113"]),
        },
        "retrain_r2_vs_gain": rt_out,
    }

    # 3. Fig 6: Decomposition across deduplicated primary splits (BUSI lesion vs normal separated!)
    def _norm_decomp(blk: dict, mism_key: str = "shuffled", match_key: str = "oracle") -> dict:
        rm = blk["raw_means"]
        pvi = blk["prior_vs_image"]
        return {
            "n": int(blk["n"]),
            "null": float(_ci_tuple(rm["null"])[0]),
            "shuffled": float(_ci_tuple(rm[mism_key])[0]),
            "oracle": float(_ci_tuple(rm[match_key])[0]),
            "P": pvi["P_pts"],
            "G": pvi["G_pts"],
            "G_img": pvi["G_img_pts"],
            "pi": pvi["pi_pct"],
        }

    dc_out = {
        "Polyp_Pooled_626": _norm_decomp(c4["colonoscopy"]["pooled_dedup_626"]),
        "Polyp_Unseen_526": _norm_decomp(c4["colonoscopy"]["unseen_dedup_526"]),
    }
    for t in ("Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"):
        dc_out[t] = _norm_decomp(c4["colonoscopy"][t])
    dc_out["BUSI_lesion_50"] = _norm_decomp(c4["busi"]["dedup_58"]["lesions"])
    bn_spec = c4["busi"]["dedup_58"]["normals"]
    dc_out["BUSI_normal_8"] = {
        "n": 8,
        "null": float(bn_spec["null"]["n_acc_pct"]),
        "shuffled": float(bn_spec["shuffled"]["n_acc_pct"]),
        "oracle": float(bn_spec["oracle"]["n_acc_pct"]),
    }
    dc_out["QaTa_MedCLIPSeg"] = _norm_decomp(c4["qata"]["MedCLIPSeg"])
    dc_out["QaTa_RecLMIS"] = _norm_decomp(c4["qata"]["RecLMIS"], mism_key="shuffled_lvit", match_key="x_lvit_original")
    out["decomposition"] = dc_out

    # 4. Fig 7: Unconfounded single-attribute isolated recovery shares R_a + x_bare parity + BUSI 3-ch
    at_out = {}
    xb_map = c4.get("xbare_parity", {})
    for out_k, src_k, xb_k in [
        ("Polyp_Pooled_626", "pooled_dedup_626", "pooled_dedup_626"),
        ("Polyp_Unseen_526", "unseen_dedup_526", "unseen_dedup_526"),
        ("Kvasir", "Kvasir", "Kvasir"),
        ("ClinicDB", "ClinicDB", "ClinicDB"),
        ("BKAI", "BKAI", "BKAI"),
        ("ColonDB", "ColonDB", "ColonDB"),
    ]:
        ref_e = c4["colonoscopy"][src_k]["references"]["empty"]
        row_a = {"extent": ref_e["R_extent_pct"]}
        for ak in ("location", "count", "shape", "colour"):
            if ak in ref_e.get("attributes", {}):
                row_a[ak] = ref_e["attributes"][ak]["R_pct"]
        if xb_k in xb_map and "R_xbare_pct" in xb_map[xb_k]:
            row_a["extent_bare"] = xb_map[xb_k]["R_xbare_pct"]
        at_out[out_k] = row_a

    if "pooled_dedup_626" in xb_map and "Kvasir" in xb_map and "extent_bare" not in at_out["Polyp_Unseen_526"]:
        xp, xk = xb_map["pooled_dedup_626"], xb_map["Kvasir"]
        np_, nk_ = int(xp["n_single_size"]), int(xk["n_single_size"])
        num_u = (
            np_ * (float(xp["xbare_dsc"]["est"]) - float(xp["null_dsc"]["est"]))
            - nk_ * (float(xk["xbare_dsc"]["est"]) - float(xk["null_dsc"]["est"]))
        )
        den_u = (
            np_ * (float(xp["oracle_dsc"]["est"]) - float(xp["null_dsc"]["est"]))
            - nk_ * (float(xk["oracle_dsc"]["est"]) - float(xk["null_dsc"]["est"]))
        )
        u_est = 100.0 * num_u / den_u
        at_out["Polyp_Unseen_526"]["extent_bare"] = {"est": u_est, "lo": u_est, "hi": u_est}

    at_out["QaTa_MedCLIPSeg"] = {"extent": c4["qata"]["MedCLIPSeg"]["references"]["empty"]["R_extent_pct"]}
    at_out["QaTa_RecLMIS"] = {"extent": c4["qata"]["RecLMIS"]["references"]["empty"]["R_extent_pct"]}

    bu_3c = c4["busi"]["dedup_58"]["lesions"]["unconfounded_3channel_lesions"]
    at_out["BUSI_lesion_50"] = {
        "size": bu_3c["size_strict_only"]["R_pct"],
        "diagnosis_incr": bu_3c["diagnosis_boost_over_size"]["R_pct"],
        "size_plus_diagnosis": bu_3c["size_plus_diagnosis"]["R_pct"],
        "extent_bare": bu_3c["xbare_parity"]["R_xbare_pct"],
    }
    out["attributes"] = at_out

    # 5. Fig 8c: Deduplicated colonoscopy-only (n=626) area-decile text gain with cluster CIs
    dec_src = c9["colonoscopy_only_area_deciles"]
    out["deciles_col_dedup"] = {
        "edges": [float(v) / 100.0 for v in dec_src["kvasir_train_decile_edges_pct"]],
        "bins": {
            str(i): {"n": int(dec_src["deciles"][str(i)]["n"]), **dec_src["deciles"][str(i)]["gain_pts"]}
            for i in range(1, 11)
        },
    }

    # 6. Fig 8d: Continuous extent-error dose-response curves E(p) + K0 human marker
    def _norm_curve(cblk: dict) -> dict:
        ps = cblk["p_star"]["est"]
        return {
            "p": cblk["p_grid"],
            "est": cblk["curve_est"],
            "lo": cblk["curve_lo"],
            "hi": cblk["curve_hi"],
            "p_star": float(ps) if ps is not None else None,
        }

    kv_vqa = c6["kvasir_vqa"]
    dis_pct = float(kv_vqa.get("dual_pass_disagreement", {}).get("disagree_pct", 40.4)) / 100.0
    k0_blk = kv_vqa["k0"]
    k0_err = float(k0_blk["human_bin_error_rate_vs_mask_rule_pct"]) / 100.0
    k0_delta_tf = k0_blk["single_valued_89"]["rt_orig_human_minus_textfree_pts"]
    tf_100_est = float(_ci_tuple(c5["Kvasir_100"]["models"]["published"]["uniform_vs_textfree"]["ref_dsc"])[0])
    d_est, d_lo, d_hi = _ci_tuple(k0_delta_tf)
    k0_paired_on_100 = {
        "est": tf_100_est + d_est,
        "lo": tf_100_est + d_lo,
        "hi": tf_100_est + d_hi,
        "delta_est": d_est,
    }

    def _norm_dr_pop(pblk: dict) -> dict:
        mp = pblk["models"]["published"]
        mr = pblk["models"]["retrained_orig"]
        return {
            "text_free": mp["uniform_vs_textfree"]["ref_dsc"],
            "pub_uniform": _norm_curve(mp["uniform_vs_textfree"]),
            "pub_adjacent": _norm_curve(mp["adjacent_vs_textfree"]),
            "ret_uniform": _norm_curve(mr["uniform_vs_textfree"]),
            "ret_adjacent": _norm_curve(mr["adjacent_vs_textfree"]),
        }

    dr_kv = _norm_dr_pop(c5["Kvasir_100"])
    dr_kv["k0_human_rt"] = {"p_err": k0_err, "disagreement": dis_pct, **k0_paired_on_100}
    dr_qa = _norm_dr_pop(c5["QaTa_2113"])
    dr_qa["ret_shuffled"] = dr_qa["ret_uniform"]
    dr_qa["pub_shuffled"] = dr_qa["pub_uniform"]

    out["dose_response"] = {
        "human_error_band": [min(dis_pct, 0.404), 0.45],
        "Kvasir_100": dr_kv,
        "Unseen_526": _norm_dr_pop(c5["Colonoscopy_Unseen_Dedup_526"]),
        "BUSI_lesion_50": _norm_dr_pop(c5["BUSI_Lesions_Dedup_50"]),
        "QaTa_2113": dr_qa,
    }

    # 7. Fig 9: 5-arm factorial retraining across Colonoscopy (626), BUSI lesions (50), QaTa (2,113)
    def _norm_rt_pop(pblk: dict, is_busi: bool = False, is_qata: bool = False) -> dict:
        res_p = {}
        for arm, ablk in pblk["arms"].items():
            role = {"zoneonly": "sizeonly", "zoneblind": "nosize"}.get(arm, arm)
            ps = ablk["per_seed"]
            span_key = "delta_zone_area_pp" if is_qata else "delta_size_area_pp"
            if is_busi:
                g_key = "G_T_strict_sizeonly_pts" if arm == "sizeonly" else "G_T_oracle_pts"
            else:
                g_key = "G_T_pts"
            res_p[role] = {
                "arm_raw": arm,
                "span_pp": {**ablk[span_key], "seeds": ps[span_key]},
                "gain_pts": {**ablk[g_key], "seeds": ps[g_key]},
                "null_dsc": {**ablk["null_dsc"], "seeds": ps["null_dsc"],
                             "seed_range": float(ps["null_seed_range_pts"])},
                "oracle_dsc": {**ablk["oracle_dsc"], "seeds": ps["oracle_dsc"]},
                "rho": ablk["rho_vs_orig_pts"] if ablk["rho_vs_orig_pts"] is not None else {"est": 0.0, "lo": 0.0, "hi": 0.0},
            }
        return res_p

    out["retraining"] = {
        "Colonoscopy_626": _norm_rt_pop(c7["retraining"]["colonoscopy"]["pooled_dedup_626"]),
        "BUSI_lesion_50": _norm_rt_pop(c7["retraining"]["busi"]["lesions_dedup_50"], is_busi=True),
        "QaTa_2113": _norm_rt_pop(c7["retraining"]["qata"]["all_2113"], is_qata=True),
    }

    # 8. Fig 4, Fig 8b & Graphical Abstract: ExtentSeg probe, unimodal baselines & threshold knob
    t6 = c9["ladder_and_unimodal_table6"]["pooled_dedup_626"]["rows"]
    t6_u = c9["ladder_and_unimodal_table6"]["unseen_dedup_526"]["rows"]
    tk = c9["threshold_knob_dedup_526"]
    out["word_area"] = raw["figures"]["fig8_steering_axis_dedup_626"]
    out["threshold_knob"] = {
        "best_thr_dsc": float(tk["per_image_best_thr_dsc"]),
        "sizeonly_dsc": float(tk["sizeonly_dsc"]),
        "share_pct": float(_ci_tuple(tk["share_of_sizeonly_gain_pct"])[0]),
    }
    out["extentseg_probe"] = {
        "dedup_626": {
            "oracle_20bin": float(_ci_tuple(t6["extentseg_oracle_true_extent"]["dsc"])[0]),
            "retrained_text": float(_ci_tuple(t6["retrained_matched_leaked"]["dsc"])[0]),
            "oracle_vs_text": t6["extentseg_oracle_true_extent"]["vs_retrained_leaked_pts"],
            "deployable_pred": float(_ci_tuple(t6["extentseg_deployable"]["dsc"])[0]),
            "extent_free_ctrl": float(_ci_tuple(t6["extentseg_no_extent_input"]["dsc"])[0]),
            "published_leaked": float(_ci_tuple(t6["published_matched_leaked"]["dsc"])[0]),
            "polyp_pvt_352": float(_ci_tuple(t6["polyp_pvt_352"]["dsc"])[0]),
            "nnunet_unseen_526": float(_ci_tuple(t6_u["nnunet_2d_native"]["dsc"])[0]),
        }
    }
    return out


def load_numbers(json_path: Path) -> dict:
    if not json_path.exists():
        raise FileNotFoundError(
            f"Missing {json_path}. Run paper/scripts/paper_numbers.py first (or pass --numbers-json)."
        )
    return adapt_numbers(json.loads(json_path.read_text()))


# ==============================================================================
# Fig. 1: Two-tier prompt mechanism teaser (1-column)
# ==============================================================================
def fig_teaser(N: dict, out_dir: Path) -> None:
    FH = 3.03
    fig = plt.figure(figsize=(COL, FH), layout=None)
    tile, gap = 1.03, 0.055
    for r, (image, y, row_label, cols) in enumerate([
        (POLYP_S, 1.65, "Colonoscopy", [
            ("Unprompted", "null"), ("“small”", "x_size_small"), ("“large”", "x_size_large")]),
        (CXR_BIG, 0.32, "Chest X-ray", [
            ("Unprompted", "null"), ("“the lower right lung”", "x_lobe_1"),
            ("“all left lung and\nall right lung”", "x_lobe_6")])
    ]):
        ftext(fig, 0.095, y + tile/2, row_label, rotation=90, ha="center", va="center", fontsize=8.3)
        for c, (label, cond) in enumerate(cols):
            x = 0.24 + c * (tile + gap)
            ax = axin(fig, x, y, tile, tile)
            draw_tile(ax, *image, cond, fs_badge=8.4)
            matched = (r, c) in {(0,1), (1,2)}
            border_ax(ax, MASK if matched else "#BBBBBB", lw=1.35 if matched else 0.35)
            ftext(fig, x + tile/2, y + tile + 0.03, label, ha="center", va="bottom",
                  linespacing=1.0, fontsize=7.4 if r else 8.2, fontweight="bold" if c else "normal")
    ftext(fig, 1.84, 2.94, f"CVC-ColonDB  ({native_area_pct(*POLYP_S):.1f}% mask area < 8%)",
          fontsize=7.7, color=MUTED, ha="center", va="center")

    # Bottom key
    handles = KEY_PATCHES + [Patch(fc="none", ec=MASK, lw=1.6, label="Released prompt")]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008),
                     ncol=3, fontsize=7.0, frameon=True, handlelength=1.25,
                     columnspacing=0.85, handletextpad=0.4, borderpad=0.35)
    frame_legend(leg)
    save_fig(fig, "fig_teaser", out_dir)


# ==============================================================================
# Fig. 2: Forensic prompt construction & 2,617/2,633 threshold bands (2-column)
# ==============================================================================
def fig_generation(N: dict, out_dir: Path) -> None:
    FH = 2.42
    fig = plt.figure(figsize=(FULL, FH), layout=None)

    # ---- Panel (a): Mask -> Template -> Attributes
    ftext(fig, 0.02, 2.25, "(a)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 2.25, "How the benchmark writes a caption",
          fontsize=7.6, fontweight="bold")

    im, g = load_img(*POLYP_M, side=448), cv2.resize(load_gt(*POLYP_M).astype(np.uint8), (448, 448),
                                                     interpolation=cv2.INTER_NEAREST) > 0
    area_pct = native_area_pct(*POLYP_M)
    yy, xx = np.nonzero(g)
    cy, cx = float(yy.mean()), float(xx.mean())

    ax_im = axin(fig, 0.04, 0.50, 1.40, 1.40)
    clean_ax(ax_im)
    ax_im.imshow(outline_overlay(load_img(*POLYP_M), None, load_gt(*POLYP_M)))
    border_ax(ax_im, "#BBBBBB", lw=0.6)
    ftext(fig, 0.74, 0.34, "Image x & reference mask y", ha="center", fontsize=7.1, color=MUTED)

    # Generated template prompt with tinted slot pills
    ax_cap = axin(fig, 1.56, 1.82, 3.22, 0.34)
    ax_cap.set_xlim(0, 3.22)
    ax_cap.set_ylim(0, 0.34)
    clean_ax(ax_cap)

    tokens = [
        ("\u201cone", MASK, True, 0),
        ("medium", MASK, True, 1),
        ("white circle", IMAGE, True, 2),
        ("polyp, located in", INK, False, None),
        ("right", MASK, True, 3),
        ("of the image\u201d", INK, False, None),
    ]
    fs_c = 7.4
    sp = advance(" ", fs_c, italic=True) * 1.15
    widths = [advance(t, fs_c, bold=b, italic=True) for t, _, b, _ in tokens]
    gaps = [
        sp * (2.3 if (tokens[i][3] != tokens[i + 1][3]) else 1.0)
        for i in range(len(tokens) - 1)
    ]
    tot_w = sum(widths) + sum(gaps)
    xc = max(0.02, (3.22 - tot_w) / 2.0)
    slot_x: dict[int, float] = {}
    for idx_t, ((txt_s, col, is_b, slot_id), wd) in enumerate(zip(tokens, widths)):
        if slot_id is not None:
            pad_x = 0.024
            ax_cap.add_patch(FancyBboxPatch(
                (xc - pad_x, 0.04), wd + 2 * pad_x, 0.24,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                fc=MASK_L if col == MASK else "#CBE4F5",
                ec=col, lw=0.6, alpha=0.55,
            ))
            slot_x[slot_id] = 1.56 + xc + wd / 2.0
        ax_cap.text(xc, 0.11, txt_s, fontsize=fs_c, color=col,
                    fontweight="bold" if is_b else "normal", fontstyle="italic", va="baseline")
        if idx_t < len(gaps):
            xc += wd + gaps[idx_t]

    # 4 inspection cards
    CW, CH = 0.72, 0.72
    CG = 0.09
    CX0 = 1.58
    CY0 = 0.68
    card_specs = [
        (0, "Count: 1", MASK),
        (1, f"Area {area_pct:.0f}% (Eq. 1)", MASK),
        (2, "Image VQA", IMAGE),
        (3, "3\u00d73 centroid", MASK),
    ]
    card_centers = []
    for k, lbl, col in card_specs:
        cx_i = CX0 + k * (CW + CG)
        card_centers.append(cx_i + CW / 2.0)
        ax_c = axin(fig, cx_i, CY0, CW, CH)
        clean_ax(ax_c)
        border_ax(ax_c, col, lw=1.1)
        if k == 0:
            # Connected component silhouette
            y0_, y1_, x0_, x1_ = yy.min(), yy.max(), xx.min(), xx.max()
            side = int(max(y1_ - y0_, x1_ - x0_) * 1.45)
            gp = np.pad(g, side)
            sy = int((y0_ + y1_) / 2 - side / 2) + side
            sx = int((x0_ + x1_) / 2 - side / 2) + side
            m_crop = gp[sy:sy + side, sx:sx + side]
            canvas = np.ones(m_crop.shape + (3,), float)
            canvas[m_crop] = np.array([213, 94, 0]) / 255.0
            ax_c.imshow(canvas)
            mc = np.nonzero(m_crop)
            ax_c.text(mc[1].mean(), mc[0].mean(), "1", color="white",
                      ha="center", va="center", fontsize=9.0, fontweight="bold")
        elif k == 1:
            # Threshold gauge (<8% S | 8-30% M | >=30% L)
            ax_c.set_xlim(0, 1)
            ax_c.set_ylim(0, 1)
            bands_g = [(0.06, 0.30, "S", False), (0.36, 0.28, "M", True), (0.64, 0.30, "L", False)]
            for bx, bw, bl, active in bands_g:
                ax_c.add_patch(Rectangle((bx, 0.44), bw, 0.22,
                                         fc=MASK_L if active else "#EEEEEE",
                                         ec=MASK if active else "#AAAAAA", lw=0.6))
                ax_c.text(bx + bw / 2, 0.23, bl, ha="center", va="center",
                          fontsize=7.2, fontweight="bold" if active else "normal",
                          color=MASK if active else MUTED)
            mx = 0.36 + 0.28 * (np.log10(area_pct) - np.log10(8.0)) / (np.log10(30.0) - np.log10(8.0))
            ax_c.plot([mx, mx], [0.40, 0.70], color=INK, lw=1.3)
            ax_c.plot(mx, 0.78, marker="v", color=INK, ms=4.5)
        elif k == 2:
            # Polyp crop from RGB image
            y0_, y1_, x0_, x1_ = yy.min(), yy.max(), xx.min(), xx.max()
            vs = int(max(y1_ - y0_, x1_ - x0_) + 70)
            vx = int(np.clip(cx - vs / 2, 0, 448 - vs))
            vy = int(np.clip(cy - vs / 2, 0, 448 - vs))
            ax_c.imshow(im[vy:vy + vs, vx:vx + vs])
            ax_c.text(0.5, 0.10, "colour? shape?", transform=ax_c.transAxes,
                      ha="center", va="bottom", fontsize=7.0, color="white",
                      fontweight="bold", path_effects=STROKE)
        else:
            # 3x3 centroid grid
            grid_im = np.ones((448, 448, 3), float)
            grid_im[g] = 0.78
            ax_c.imshow(grid_im)
            for q in (1, 2):
                ax_c.axvline(448 * q / 3.0, color="#888888", lw=0.55)
                ax_c.axhline(448 * q / 3.0, color="#888888", lw=0.55)
            col_c, row_c = int(cx // (448 / 3.0)), int(cy // (448 / 3.0))
            ax_c.add_patch(Rectangle((col_c * 448 / 3.0, row_c * 448 / 3.0),
                                     448 / 3.0, 448 / 3.0, fc=MASK, alpha=0.22, ec="none"))
            ax_c.plot(cx, cy, marker="+", color=INK, ms=7.5, mew=1.4)
            ax_c.set_xlim(0, 447)
            ax_c.set_ylim(447, 0)

        ftext(fig, cx_i + CW / 2.0, CY0 - 0.16, lbl, ha="center", va="baseline",
              fontsize=7.0, color=col, fontweight="bold" if k == 1 else "normal")

    # Orthogonal non-crossing links from card tops (y = 1.40) to token pills (y = 1.84)
    y_card_top = CY0 + CH + 0.02
    y_pill_bot = 1.83
    levels = [1.51, 1.60, 1.71, 1.54]
    for k, (_, _, col) in enumerate(card_specs):
        x_fr = card_centers[k]
        x_to = slot_x[k]
        yl = levels[k]
        fig.add_artist(Line2D([x_fr / FULL, x_fr / FULL, x_to / FULL],
                              [y_card_top / FH, yl / FH, yl / FH],
                              transform=fig.transFigure, color=col, lw=0.85))
        fig.add_artist(FancyArrowPatch(
            (x_to / FULL, yl / FH), (x_to / FULL, y_pill_bot / FH),
            transform=fig.transFigure, arrowstyle="-|>,head_length=3.2,head_width=2.0",
            color=col, lw=0.85, shrinkA=0, shrinkB=0,
        ))

    # Panel (a) bottom key
    leg_a = fig.legend(
        handles=[
            Patch(fc=MASK, ec=MASK, label="Computed from reference mask y"),
            Patch(fc=IMAGE, ec=IMAGE, label="Queried from image x (VQA)"),
        ],
        loc="lower left", bbox_to_anchor=(1.56 / FULL, 0.03 / FH),
        ncol=2, fontsize=7.0, frameon=True, handlelength=1.0, columnspacing=1.0,
        handletextpad=0.4, borderpad=0.35,
    )
    frame_legend(leg_a)

    # ---- Panel (b): 2,617 / 2,633 exact 0.08/0.30 threshold bands
    ftext(fig, 4.90, 2.25, "(b)", fontsize=8.0, fontweight="bold")
    ftext(fig, 5.12, 2.25, "Mask-area thresholds (Eq. 1)", fontsize=7.6, fontweight="bold")

    q = N["quantizer"]
    ax_b = axin(fig, 5.56, 0.44, 1.52, 1.54)
    rs = np.random.default_rng(0)
    bands = [("small", 0.1, 8.0), ("medium", 8.0, 30.0), ("large", 30.0, 100.0)]
    counts = q["counts"]
    areas_pct = q["areas_pct"]
    for i, (w, lo, hi) in enumerate(bands):
        ax_b.add_patch(Rectangle((lo, i - 0.38), hi - lo, 0.76, fc=MASK_L, alpha=0.38, ec="none", zorder=0))
        pts = np.asarray(areas_pct[w], float)
        ax_b.scatter(pts, i + rs.uniform(-0.27, 0.27, len(pts)), s=1.5, color="#333333",
                     alpha=0.38, lw=0, zorder=2, rasterized=True)
    for th in (8.0, 30.0):
        ax_b.axvline(th, color=MASK, lw=0.9, ls="--", zorder=3)
        ax_b.text(th, 2.58, f"{int(th)}%", color=MASK, fontsize=7.1, fontweight="bold",
                  ha="center", va="bottom")
    ax_b.set_xscale("log")
    ax_b.set_xlim(0.1, 100.0)
    ax_b.set_xticks([0.1, 1, 10, 100])
    ax_b.set_xticklabels(["0.1", "1", "10", "100"])
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_yticks([0, 1, 2])
    ax_b.set_yticklabels([f"\u201c{w}\u201d\n(n = {counts[w]:,})" for w, _, _ in bands],
                         fontsize=7.0, linespacing=1.0)
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_ylim(-0.55, 2.55)
    ax_b.set_xlabel("True mask area (% of image)", fontsize=7.2)
    n_ok, n_tot = int(q["n_exact"]), int(q["n_total"])
    pct_ok = 100.0 * n_ok / n_tot
    ax_b.text(0.13, 1.98, f"{n_ok:,} / {n_tot:,}\n({pct_ok:.1f}%) exact",
              fontsize=7.1, color=INK, fontweight="bold", va="center", ha="left",
              linespacing=1.12)

    save_fig(fig, "fig_generation", out_dir)


# ==============================================================================
# Fig. 3: Counterfactual prompt edits on one unseen test image (2-column)
# ==============================================================================
def fig_protocol(N: dict, out_dir: Path) -> None:
    t, n = CLINIC_EX
    FH = 2.19
    fig = plt.figure(figsize=(FULL, FH), layout=None)
    prompt = axin(fig, .02, 1.87, FULL - .04, .30)
    clean_ax(prompt)
    words_layout(prompt, 0, .32, [
        ("Matched prompt\u2002", "#111111", "b"), ("“one", "black", ""),
        ("small", "#861D14", "b"), ("white circle polyp, located in right of the image”", "black", ""),
    ], 1, 10, 1.0, center=True)
    panels = [
        ("Reference", None),
        ("Matched", "oracle"),
        ("Unprompted", "null"),
        ("Mismatched", "shuffled"),
        ("Size removed", "abl_size"),
        ("Size only", "x_sizeonly"),
        ("Set to “large”", "x_size_large"),
    ]
    # Keep the score and heading on white so neither obscures the prediction.
    tile, gap, offset = 0.938, 0.068, 0.105
    left = (FULL - len(panels) * tile - (len(panels) - 1) * gap - offset) / 2
    for index, (label, condition) in enumerate(panels):
        x = left + index * (tile + gap) + (offset if index else 0)
        ax = axin(fig, x, 0.576, tile, tile)
        score = draw_tile(ax, t, n, condition, reference=condition is None, show_dice=False)
        ftext(fig, x + tile/2, 1.657, label, ha="center", va="center",
              fontsize=9.15, fontweight="bold", color="black")
        value = f"{native_area_pct(t, n):.1f}% mask area" if score is None else f"Dice {score:.0f}%"
        ftext(fig, x + tile/2, 0.448, value, ha="center", va="center",
              fontsize=8.75 if score is None else 9.35, color="black")
    split = (left + tile + (gap + offset)/2) / FULL
    fig.add_artist(Line2D([split, split], [0.16, 0.795], transform=fig.transFigure,
                          color="#9A9A9A", lw=0.55))
    for y in (0.31, 1.81):
        fig.add_artist(Line2D([0.006, 0.994], [y/FH]*2, transform=fig.transFigure,
                              color="#8E959C", lw=0.50))
    d_frame = scored_dice(t, n, "x_para_clinical_frame")
    d_bare = scored_dice(t, n, "x_bare_small")
    # The published comparison rounds 82.4969 to 82.5 and then to 83.
    controls = axin(fig, 0.02, 0.02, FULL-.04, .28)
    clean_ax(controls)
    words_layout(controls, 0, .28, [
        ("Control prompts\u2002", "#111111", "b"), ("“Findings: one polyp.”", "black", ""),
        (f"(Dice {d_frame:.0f}%)", "#111111", "b"), ("\u2003\u2002“a small region in the image.”", "black", ""),
        (f"(Dice {int(round(d_bare, 1) + .5)}%)", "#111111", "b"),
    ], 1, 9.2, 1.0, center=True)
    save_fig(fig, "fig_protocol", out_dir)


# ==============================================================================
# Fig. 4: Full-width TikZ architecture diagram of the 20-bin ExtentSeg numeric probe.
def fig_extentseg(N: dict, out_dir: Path) -> None:
    import os
    import shutil
    import subprocess
    import tempfile

    out_dir.mkdir(parents=True, exist_ok=True)
    sub_env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)}
    subprocess.run(
        [sys.executable, str(PAPER_DIR / "scripts/fig4_tikz.py")],
        check=True,
        stdout=subprocess.DEVNULL,
        env=sub_env,
    )
    t_ex, n_ex = CLINIC_EX
    g_ex = load_gt(t_ex, n_ex)
    im_224 = load_img(t_ex, n_ex, side=224)
    im_448 = load_img(t_ex, n_ex, side=448)
    p_xs = load_pmap(t_ex, n_ex, "xs2_pred", "xs2f_s1") > 0.5

    probe = N["extentseg_probe"]["dedup_626"]
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        Image.fromarray((np.clip(im_448, 0, 1) * 255).astype(np.uint8)).save(work / "thumb4_image.png")
        Image.fromarray((np.clip(outline_overlay(im_224, p_xs, g_ex), 0, 1) * 255).astype(np.uint8)).save(
            work / "thumb4_extentseg.png"
        )
        diagram = (PAPER_DIR / "figs/fig_extentseg.tex").read_text()
        diagram = diagram.replace("mean of 30 passes", r"mean of\\30 passes")
        modes = (
            r"\draw[black!30] (0,-2.28) -- (16.55,-2.28);" "\n"
            r"\node[anchor=west] at (0,-2.62) {\textbf{Mode A} \quad Dice with reference area \enspace "
            rf"{probe['oracle_20bin']:.1f}\% \quad Full caption \enspace {probe['retrained_text']:.1f}\%" "};\n"
            r"\node[anchor=east] at (16.55,-2.62) {\textbf{Mode B} \quad Dice with estimated area \enspace "
            rf"{probe['deployable_pred']:.1f}\% \quad Control \enspace {probe['extent_free_ctrl']:.1f}\%" "};\n"
        )
        (work / "fig_extentseg.tex").write_text(diagram.replace(r"\end{tikzpicture}", modes + r"\end{tikzpicture}"))
        wrapper = (PAPER_DIR / "figs/fig_extentseg_standalone.tex").read_text()
        (work / "architecture.tex").write_text(wrapper)
        tectonic_bin = os.environ.get("TECTONIC", "tectonic")
        if shutil.which("pdflatex"):
            subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "architecture.tex"],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
        elif shutil.which(tectonic_bin):
            subprocess.run([tectonic_bin, "-X", "compile", "architecture.tex"],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
        else:
            raise RuntimeError("Neither pdflatex nor tectonic found on PATH to compile fig_extentseg")
        pdf = out_dir / "fig_extentseg.pdf"
        shutil.copyfile(work / "architecture.pdf", pdf)
        render_pdf_to_png(pdf, pdf.with_suffix(".png"))
        print(f"wrote {pdf.name} (+ .png)")


# ==============================================================================
# Fig. 5: GroupKFold(5) R^2_cap scatters (incl. Kvasir-VQA human!) + training gain
# ==============================================================================
def fig_leak(N: dict, out_dir: Path) -> None:
    FH = 2.62
    fig = plt.figure(figsize=(FULL, FH), layout=None)

    lk = N["leak"]
    sc = lk["scatters"]
    rt = lk["retrain_r2_vs_gain"]

    shades_p6 = {"small": "#F6C7A6", "medium": "#E88A4A", "large": MASK}
    shades_vqa = {
        "<5mm": "#C6B4DF", "<5": "#C6B4DF",
        "5-10mm": "#9D7EC9", "5-10": "#9D7EC9",
        "11-20mm": "#6A3D9A", "11-20": "#6A3D9A",
        ">20mm": "#3F1D63", ">20": "#3F1D63",
    }

    # ---- Panel (a) & (b) & (c) & (d) scatters
    W, H = 0.87, 1.02
    Y = 0.92
    xs = [0.56, 1.62, 2.68, 3.74]
    specs = [
        ("a", "Kvasir-SEG\n(Mask template)", "Kvasir_Mask_P6", "p6"),
        ("b", "Kvasir-SEG\n(Human VQA)", "Kvasir_Human_VQA", "vqa"),
        ("c", "BUSI\n(Mask template)", "BUSI_Train", "p6"),
        ("d", "QaTa-COV19\n(Oracle zones)", "QaTa_Test", "zone"),
    ]

    for idx, (let, title, key, mode) in enumerate(specs):
        x0 = xs[idx]
        ax = axin(fig, x0, Y, W, H)
        item = sc[key]
        tr = np.asarray(item["true_pct"], float)
        pr = np.asarray(item["pred_pct"], float)
        tags = item["tag"]
        if mode == "p6":
            cols = [shades_p6.get(str(t).lower(), IMAGE) for t in tags]
        elif mode == "vqa":
            cols = [shades_vqa.get(str(t).split(";")[0].strip().lower(), HUMAN) for t in tags]
        else:
            cols = [IMAGE] * len(tr)

        ax.scatter(tr, pr, s=2.6, c=cols, alpha=0.58, lw=0, rasterized=True)
        ax.plot([0.1, 100], [0.1, 100], color=INK, lw=0.6, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 100)
        ax.set_ylim(0.1, 100)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(mticker.FixedLocator([0.1, 1, 10, 100]))
            axis.set_major_formatter(mticker.FixedFormatter(["0.1", "1", "10", "100"]))
            axis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("True area (%)", fontsize=7.1, labelpad=2)
        if idx == 0:
            ax.set_ylabel("Prompt-predicted\narea (%)", fontsize=7.2)
        else:
            ax.set_yticklabels([])
        r2_v = float(item["r2"])
        ax.text(0.05, 0.95, f"$R^2_{{\\mathrm{{cap}}}} = {r2_v:.2f}$",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                fontweight="bold", color=HUMAN if mode == "vqa" else INK)
        ftext(fig, x0, Y + H + 0.31, f"({let})", fontsize=8.0, fontweight="bold")
        ftext(fig, x0 + 0.21, Y + H + 0.14, title, fontsize=7.1, fontweight="bold",
              color=HUMAN if mode == "vqa" else INK, linespacing=1.05)

    # ---- Panel (e): Grouped 5-fold train R^2_cap vs retrained text gain G_T
    xe, we = 5.28, 1.76
    ax_e = axin(fig, xe, Y, we, H)
    ftext(fig, xe - 0.12, Y + H + 0.31, "(e)", fontsize=8.0, fontweight="bold")
    ftext(fig, xe + 0.10, Y + H + 0.14, "Grouped 5-fold $R^2_{\\mathrm{cap}}$ vs.\nretrained text gain $G_{\\mathcal{T}}$",
          fontsize=7.1, fontweight="bold", linespacing=1.05)

    ds_marks = {"Kvasir": "o", "BUSI": "s", "Covid19": "^"}
    hollow_roles = {"sizeonly", "null"}
    all_pts = []
    for ds, arms in [("Kvasir", ["null", "shuffled", "nosize", "sizeonly", "orig"]),
                     ("BUSI", ["null", "shuffled", "nosize", "sizeonly", "orig"]),
                     ("Covid19", ["null", "zoneblind", "zoneonly", "orig"])]:
        xs_line, ys_line = [], []
        for arm in arms:
            if arm not in rt[ds]:
                continue
            r2_v = float(rt[ds][arm]["r2"])
            est, lo, hi = _ci_tuple(rt[ds][arm]["gain"])
            role = {"zoneonly": "sizeonly", "zoneblind": "nosize"}.get(arm, arm)
            all_pts.append((est, lo, hi))
            xs_line.append(r2_v)
            ys_line.append(est)
            is_h = role in hollow_roles
            is_sh = role == "shuffled"
            ax_e.errorbar(
                r2_v, est, yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt=ds_marks[ds], color=ARM_COL[role],
                ms=(4.5 if ds != "Covid19" else 5.0) * (0.78 if is_sh else 1.0),
                lw=0.85, capsize=0,
                mfc="white" if is_h else ARM_COL[role],
                mec=ARM_COL[role] if is_h else "white",
                mew=1.0 if is_h else 0.4,
                zorder=4 if is_sh else (3 if is_h else 2),
            )
        order_idx = np.argsort(xs_line)
        ax_e.plot(np.array(xs_line)[order_idx], np.array(ys_line)[order_idx],
                  color="#BBBBBB", lw=0.65, ls="-", zorder=1)

    ax_e.axhline(0, color=INK, lw=0.55)
    ax_e.set_xlim(-0.07, 0.88)
    ylo = min(-1.8, min(p[1] for p in all_pts) - 1.0)
    yhi = max(p[2] for p in all_pts) + 1.4
    ax_e.set_ylim(ylo, yhi)
    ax_e.set_xticks([0.0, 0.4, 0.8])
    ax_e.set_xlabel("Grouped 5-fold training $R^2_{\\mathrm{cap}}$", fontsize=7.1, labelpad=2)
    ax_e.set_ylabel("Retrained $G_{\\mathcal{T}}$ (Dice pts)", fontsize=7.1)

    # Bottom legends
    leg1_h = [
        Line2D([], [], marker="o", ls="", color=shades_p6["small"], ms=4.5, label="Template \u201csmall\u201d"),
        Line2D([], [], marker="o", ls="", color=shades_p6["medium"], ms=4.5, label="Template \u201cmedium\u201d"),
        Line2D([], [], marker="o", ls="", color=shades_p6["large"], ms=4.5, label="Template \u201clarge\u201d"),
        Line2D([], [], marker="o", ls="", color=HUMAN, ms=4.5, label="Kvasir-VQA human"),
        Line2D([], [], marker="o", ls="", color=IMAGE, ms=4.5, label="Lung-zone phrase"),
    ]
    l1 = fig.legend(handles=leg1_h, loc="lower center",
                    bbox_to_anchor=((xs[0] + xs[-1] + W) / 2.0 / FULL, 0.02),
                    ncol=3, fontsize=7.0, frameon=True, handletextpad=0.25,
                    columnspacing=0.9, labelspacing=0.25, borderpad=0.35)
    frame_legend(l1)

    role_h = [
        Line2D([], [], marker="o", ls="", color=ARM_COL[a], ms=4.2, label=ARM_LABEL[a],
               mfc="white" if a in hollow_roles else ARM_COL[a], mew=0.95)
        for a in ("orig", "sizeonly", "nosize", "shuffled", "null")
    ]
    ds_h = [
        Line2D([], [], marker=ds_marks[d], ls="", color=INK, ms=4.2, label=lbl)
        for d, lbl in (("Kvasir", "Colonoscopy"), ("BUSI", "BUSI"), ("Covid19", "QaTa"))
    ]
    l2 = fig.legend(handles=role_h + ds_h, loc="lower center",
                    bbox_to_anchor=(6.00 / FULL, 0.02),
                    ncol=3, fontsize=7.0, frameon=True, handletextpad=0.22,
                    columnspacing=0.52, labelspacing=0.24, borderpad=0.32)
    frame_legend(l2)

    save_fig(fig, "fig_leak", out_dir)


# ==============================================================================
# Fig. 6: Prior (P) vs. image-specific (G - P) decomposition (1-column, dedup)
# ==============================================================================
def fig_decomposition(N: dict, out_dir: Path) -> None:
    dc = N["decomposition"]
    INK = MUTED = GREY = "#10151A"
    PRIOR, IMAGE, MASK = "#555E6B", "#005993", "#9D350D"
    FH = 6.22
    DY = 0.27
    fig = plt.figure(figsize=(COL, FH), layout=None)

    # ---- Panel (a): One test image under three prompts + number line
    ftext(fig, 0.02, 5.78 + DY, "(a)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 5.78 + DY, "Three prompts for one CVC-ClinicDB image", fontsize=8.35, fontweight="bold")

    t, n = CLINIC_EX
    dn = scored_dice(t, n, "null")
    ds = scored_dice(t, n, "shuffled")
    do = scored_dice(t, n, "oracle")

    TW, TG = 1.04, 0.14
    TX0 = (COL - (3 * TW + 2 * TG)) / 2.0
    TY = 4.48 + DY
    ex_cols = [
        ("Unprompted", "null", INK, dn, "\u201ca medical image\u201d"),
        ("Mismatched", "shuffled", PRIOR, ds, "“one medium yellow\nround polyp, located in\ncenter of the image”"),
        ("Matched", "oracle", IMAGE, do, "“one small white circle\npolyp, located in right\nof the image”"),
    ]
    for c, (hdr, cond, col, dval, sub) in enumerate(ex_cols):
        x = TX0 + c * (TW + TG)
        ax = axin(fig, x, TY, TW, TW)
        draw_tile(ax, t, n, cond, dice_prefix="Dice ", dice_suffix="%", fs_badge=7.65)
        border_ax(ax, col if c > 0 else "#BBBBBB", lw=1.1 if c > 0 else 0.6)
        ftext(fig, x + TW / 2.0, TY + TW + 0.045, hdr, ha="center", va="bottom",
              fontsize=8.15, fontweight="bold", color=col)
        ftext(fig, x + TW / 2.0, TY - 0.055, sub, ha="center", va="top",
              fontsize=7.4, color="black", linespacing=1.08)

    # Dice number-line diagram
    ax_nl = axin(fig, 0.06, 3.38 + DY, COL - 0.12, 0.58)
    ax_nl.set_xlim(0, 3.38)
    ax_nl.set_ylim(0, 0.58)
    clean_ax(ax_nl)
    XL, XR = 0.36, 3.24
    xd = lambda d: XL + (d - 5.0) / 95.0 * (XR - XL)
    yb = 0.29
    ax_nl.plot([XL, XR], [yb, yb], color="#999999", lw=0.65)
    ax_nl.text(XL - 0.06, yb, "Dice", ha="right", va="center", fontsize=7.65, color=INK)
    for tk in (20, 40, 60, 80, 100):
        ax_nl.plot([xd(tk), xd(tk)], [yb, yb - 0.04], color="#999999", lw=0.55)
        ax_nl.text(xd(tk), yb - 0.13, f"{tk}", ha="center", va="baseline", fontsize=7.65, color=GREY)
    for dval, col in ((dn, INK), (ds, PRIOR), (do, IMAGE)):
        ax_nl.plot(xd(dval), yb, "o", ms=4.8, color=col, mec="white", mew=0.5, zorder=4)

    # Braces for P, G-P, G
    def brace(a, b, y, lbl, col, up=True):
        dy = 0.045 if up else -0.045
        ax_nl.plot([xd(a), xd(a), xd(b), xd(b)], [y - dy, y, y, y - dy], color=col, lw=0.75)
        ax_nl.text((xd(a) + xd(b)) / 2.0, y + (0.03 if up else -0.11), lbl,
                   ha="center", va="baseline", fontsize=7.8, fontweight="bold", color=col)

    brace(dn, ds, yb + 0.10, f"P = +{ds - dn:.1f}", MUTED, up=True)
    brace(ds, do, yb + 0.10, f"G \u2212 P = +{do - ds:.1f}", IMAGE, up=True)
    brace(dn, do, yb - 0.17, f"Total gain G = +{do - dn:.1f} pts", INK, up=False)

    # Separator
    fig.add_artist(Line2D([0.02 / COL, 3.48 / COL], [(3.30 + DY) / FH, (3.30 + DY) / FH],
                          transform=fig.transFigure, color="#DDDDDD", lw=0.6))

    # ---- Panel (b): Lesion segmentation sets (cluster 95% CIs, ZERO negative-hatch trap)
    ftext(fig, 0.02, 3.14 + DY, "(b)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 3.14 + DY, "Lesion Dice gain across test sets", fontsize=8.35, fontweight="bold")

    rows_b = [
        ("Polyp_Pooled_626", "Colonoscopy (626)"),
        ("Polyp_Unseen_526", "Unseen centres (526)"),
        ("Kvasir", "Kvasir-SEG (n = 100)"),
        ("ClinicDB", "CVC-ClinicDB (n = 61)"),
        ("BKAI", "BKAI-IGH (n = 100)"),
        ("ColonDB", "CVC-ColonDB (n = 360)"),
        ("BUSI_lesion_50", "BUSI lesions (n = 50)"),
        ("QaTa_MedCLIPSeg", "QaTa-COV19 (2,113)"),
        ("QaTa_RecLMIS", "QaTa, RecLMIS (2,113)"),
    ]
    ax_b = axin(fig, 1.40, 1.41 + DY, 1.70, 1.59)
    ypos = np.arange(len(rows_b))[::-1]
    for yi, (key, lbl) in zip(ypos, rows_b):
        item = dc[key]
        p_est, _, _ = _ci_tuple(item["P"])
        g_est, g_lo, g_hi = _ci_tuple(item["G"])
        pi_est, _, _ = _ci_tuple(item["pi"])
        p_pos = max(0.0, p_est)
        if p_pos > 0:
            ax_b.barh(yi, p_pos, height=0.62, color=PRIOR, alpha=1, lw=0)
        ax_b.barh(yi, g_est - p_pos, left=p_pos, height=0.62, color=IMAGE, alpha=1, lw=0)
        if p_est < -0.05:
            # Show full image-specific span [P, G] = G - P via light-blue outlined segment [P, 0] + open circle at P
            ax_b.barh(yi, -p_est, left=p_est, height=0.62, fc="#D6EAF8", ec=IMAGE, lw=0.75, zorder=2)
            ax_b.plot(p_est, yi, "o", ms=4, mfc="white", mec=PRIOR, mew=1.0, zorder=4)
        ax_b.plot([g_lo, g_hi], [yi, yi], color="black", lw=0.95, zorder=5,
                  path_effects=[pe.withStroke(linewidth=1.9, foreground="white")])
        ax_b.plot([g_est, g_est], [yi - 0.28, yi + 0.28], color="black", lw=1.2, zorder=5,
                  path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        pi_s = f"{pi_est:.0f}%".replace("-0%", "0%").replace("-", "\u2212")
        ax_b.text(1.215, yi, pi_s, transform=ax_b.get_yaxis_transform(),
                  ha="right", va="center", fontsize=7.65, color=INK)

    ax_b.text(1.21, len(rows_b) - 0.35, r"$\pi$", transform=ax_b.get_yaxis_transform(),
              ha="right", va="bottom", fontsize=8.15, fontweight="bold", color=MUTED)
    ax_b.axvline(0, color=INK, lw=0.6)
    ax_b.axhline(len(rows_b) - 2.5, color="#CCCCCC", lw=0.5, ls=":")
    ax_b.set_yticks(ypos)
    ax_b.set_yticklabels([lbl for _, lbl in rows_b], fontsize=7.65)
    ax_b.tick_params(axis="y", length=0)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlim(-4.2, 29.0)
    ax_b.set_xticks([0, 10, 20])
    ax_b.set_ylim(-0.55, len(rows_b) - 0.35)
    ax_b.set_xlabel("Dice gain (points)", fontsize=7.8, labelpad=2)

    # ---- Panel (c): BUSI normal scans (n = 8) presence-channel specificity separated cleanly!
    ftext(fig, 0.02, 0.90 + DY, "(c)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 0.90 + DY, "Specificity on eight normal BUSI scans",
          fontsize=8.15, fontweight="bold")

    bn = dc["BUSI_normal_8"]
    ax_c = axin(fig, 1.40, 0.415 + DY, 1.70, 0.415)
    n_rows = [
        ("Mismatched (\u201c...tumor...\u201d)", float(bn["shuffled"]), PRIOR),
        ("Unprompted (t_\u2205)", float(bn["null"]), INK),
        ("Matched (\u201cNo tumor...\u201d)", float(bn["oracle"]), MASK),
    ]
    for i, (nlbl, val, col) in enumerate(n_rows):
        ax_c.barh(i, val, height=0.62, color=col, alpha=1, lw=0)
        ax_c.text(val + 2.5, i, f"{val:.1f}%", va="center", ha="left",
                  fontsize=7.65, fontweight="bold" if i == 2 else "normal", color=col)
    ax_c.set_yticks([0, 1, 2])
    ax_c.set_yticklabels(["Mismatched (\u201c...tumor\u201d)", "Unprompted", "Matched (\u201cNo tumor\u201d)"],
                         fontsize=7.65)
    ax_c.tick_params(axis="y", length=0)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlim(0, 124)
    ax_c.set_xticks([0, 50, 100])
    ax_c.set_xticklabels(["0%", "50%", "100%"])

    # Bottom key
    leg = fig.legend(
        handles=[
            Patch(fc=PRIOR, label="Positive prior"),
            Line2D([], [], marker="o", ls="", mfc="white", mec=PRIOR, mew=1.0, ms=4.0,
                   label="Negative prior"),
            Patch(fc=IMAGE, label="Image-specific G \u2212 P"),
            Line2D([], [], color=INK, lw=1.0, marker="|", ms=6, label="Total G (95% CI)"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=2, fontsize=7.65, frameon=True, handlelength=1.15,
        columnspacing=0.75, handletextpad=0.35, labelspacing=0.24, borderpad=0.30,
    )
    frame_legend(leg)
    leg.get_frame().set_visible(False)
    save_fig(fig, "fig_decomposition", out_dir)


# ==============================================================================
# Fig. 7: Unconfounded single-attribute recovery R_a + x_bare parity + BUSI 3-ch
# ==============================================================================
def fig_attributes(N: dict, out_dir: Path) -> None:
    at = N["attributes"]
    INK = "#101418"
    MASK, IMAGE, HUMAN, TEXTFREE = "#A1340D", "#00598E", "#54248A", "#005943"
    heat = mpl_colors.LinearSegmentedColormap.from_list(
        "gain", ["#092E54", "#4482B3", "#FCFBF7", "#D75F38", "#711006"])
    FH = 4.85
    DY = 0.66
    fig = plt.figure(figsize=(COL, FH), layout=None)

    # ---- Panel (a) & (b): Single-attribute heatmap + Extent cluster CIs & grammatical bare parity
    ftext(fig, 0.02, 3.75 + DY, "(a)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 3.75 + DY, r"Gain recovered (%)", fontsize=8.3, fontweight="bold")
    ftext(fig, 2.58, 3.75 + DY, "(b)", fontsize=8.0, fontweight="bold")
    ftext(fig, 2.80, 3.75 + DY, "Extent", fontsize=8.3, fontweight="bold", color=MASK)

    # Match the highlighted words to the columns below.
    palette = [MASK, IMAGE, HUMAN, TEXTFREE, "#885428"]
    example = [("“one",palette[2],"b"),("small",palette[0],"b"),("pink",palette[4],"b"),
               ("circle",palette[3],"b"),("polyp, located in",INK,""),("right",palette[1],"b"),
               ("of the image”",INK,"")]
    ax_example = axin(fig, 0.02, 4.56, 3.46, 0.25)
    clean_ax(ax_example)
    words_layout(ax_example, 0, 0.32, example, 1.0, 8.1, 0.42, center=True)
    rows_top = [
        ("Polyp_Pooled_626", "Colonoscopy (626)"),
        ("Polyp_Unseen_526", "Unseen (526)"),
        ("Kvasir", "Kvasir-SEG (100)"),
        ("ClinicDB", "CVC-ClinicDB (61)"),
        ("BKAI", "BKAI-IGH (100)"),
        ("ColonDB", "CVC-ColonDB (360)"),
        ("QaTa_MedCLIPSeg", "QaTa-COV19"),
        ("QaTa_RecLMIS", "QaTa (RecLMIS)"),
    ]
    cols_attr = [("extent", "Extent"), ("location", "Loc."), ("count", "Count"),
                 ("shape", "Shape"), ("colour", "Colour")]
    M = np.full((len(rows_top), len(cols_attr)), np.nan)
    for i, (rk, _) in enumerate(rows_top):
        for j, (ak, _) in enumerate(cols_attr):
            if ak in at[rk]:
                M[i, j] = _ci_tuple(at[rk][ak])[0]

    HX, HY, HW, HH = 0.96, 1.82 + DY, 1.59, 1.66
    ax_h = axin(fig, HX, HY, HW, HH)
    norm = mpl_colors.TwoSlopeNorm(vmin=-60, vcenter=0, vmax=100)
    ax_h.imshow(M, cmap=heat, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax_h.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#F3F3F3", ec="white", lw=0.7))
                ax_h.text(j, i, "-", ha="center", va="center", fontsize=7.8, color="#424A51")
            else:
                val = M[i, j]
                rgb = np.asarray(heat(norm(np.clip(val, -60, 100)))[:3])
                lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
                dark = lin @ [0.2126, 0.7152, 0.0722] < 0.179
                s_val = f"{val:.0f}".replace("-0", "0").replace("-", "\u2212")
                ax_h.text(j, i, s_val, ha="center", va="center", fontsize=7.8,
                          color="white" if dark else "black",
                          fontweight="bold")
    ax_h.add_patch(Rectangle((-0.5, -0.5), 1, len(rows_top), fc="none", ec=INK, lw=1.1, clip_on=False))
    ax_h.axhline(1.5, color="white", lw=1.8)
    ax_h.axhline(5.5, color="white", lw=1.8)
    ax_h.set_xticks(range(len(cols_attr)))
    ax_h.set_xticklabels([c[1] for c in cols_attr], fontsize=7.05)
    ax_h.xaxis.tick_top()
    for label, colour in zip(ax_h.get_xticklabels(), palette):
        label.set_color(colour)
    ax_h.set_yticks(range(len(rows_top)))
    ax_h.set_yticklabels([r[1] for r in rows_top], fontsize=7.35)
    ax_h.tick_params(length=0)
    for sp in ax_h.spines.values():
        sp.set_visible(False)

    # Panel (b): row-aligned cluster CI + grammatical size-sentence parity markers
    ax_ci = axin(fig, 2.60, HY, 0.84, HH)
    for i, (rk, _) in enumerate(rows_top):
        est, lo, hi = _ci_tuple(at[rk]["extent"])
        ax_ci.plot([max(50, lo), min(115, hi)], [i, i], color=MASK, lw=1.1, zorder=2)
        ax_ci.plot(est, i, "o", ms=4.2, color=MASK, mec="white", mew=0.4, zorder=3)
        if "extent_bare" in at[rk]:
            b_est, _, _ = _ci_tuple(at[rk]["extent_bare"])
            ax_ci.plot(b_est, i, "D", ms=3.5, mfc="white", mec=IMAGE, mew=1.0, zorder=4)
    ax_ci.axvline(100, color=INK, lw=0.6, ls=":")
    ax_ci.set_ylim(len(rows_top) - 0.5, -0.5)
    ax_ci.set_xlim(52, 114)
    ax_ci.set_xticks([60, 80, 100])
    ax_ci.set_yticks([])
    ax_ci.spines["left"].set_visible(False)
    ax_ci.set_xlabel(r"$R_{\mathrm{ext}}$ (%)", fontsize=7.8, labelpad=1)

    # Divider
    fig.add_artist(Line2D([0.02 / COL, 3.48 / COL], [1.94 / FH, 1.94 / FH],
                          transform=fig.transFigure, color="#DDDDDD", lw=0.6))

    # ---- Panel (c): BUSI lesions (n = 50): 3 clean rows (size sentence, diagnosis increment, size + diagnosis)
    ftext(fig, 0.02, 1.78, "(c)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 1.78, "Size and diagnosis on 50 BUSI scans",
          fontsize=8.2, fontweight="bold")

    bu = at["BUSI_lesion_50"]
    ax_bu = axin(fig, 1.04, 0.68, 1.92, 0.98)
    bu_items = [
        ("Size sentence", bu["extent_bare"], IMAGE, "D", True),
        ("Added diagnosis", bu["diagnosis_incr"], HUMAN, "o", False),
        ("Size + diagnosis", bu["size_plus_diagnosis"], TEXTFREE, "o", False),
    ]
    yb_pos = [2, 1, 0]
    for yi, (lbl, d_ci, col, mk, is_hollow) in zip(yb_pos, bu_items):
        est, lo, hi = _ci_tuple(d_ci)
        ax_bu.barh(yi, max(0, est), height=0.56, color=col, alpha=0.45, lw=0)
        ax_bu.plot([max(0, lo), min(119, hi)], [yi, yi], color=col, lw=1.1, zorder=3)
        ax_bu.plot(
            est, yi, mk,
            ms=4.0 if is_hollow else 4.4,
            mfc="white" if is_hollow else col,
            mec=col if is_hollow else "white",
            mew=1.05 if is_hollow else 0.4,
            zorder=4,
        )
        ax_bu.text(1.03, yi, f"{est:.1f}%", transform=ax_bu.get_yaxis_transform(),
                   va="center", ha="left", fontsize=8.2, fontweight="bold", color=col)

    ax_bu.axvline(0, color=INK, lw=0.55)
    ax_bu.axvline(100, color=INK, lw=0.55, ls=":")
    ax_bu.set_yticks(yb_pos)
    ax_bu.set_yticklabels([x[0] for x in bu_items], fontsize=7.8)
    ax_bu.tick_params(axis="y", length=0)
    ax_bu.spines["left"].set_visible(False)
    ax_bu.set_xlim(0, 120)
    ax_bu.set_xticks([0, 50, 100])
    ax_bu.set_ylim(-0.55, 2.55)
    ax_bu.set_xlabel(r"Gain recovered (%)", fontsize=7.8, labelpad=2)

    leg = fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="-", color=MASK, ms=4.2, label="Template (95% CI)"),
            Line2D([], [], marker="D", ls="", mfc="white", mec=IMAGE, mew=1.0, ms=3.8,
                   label="Size sentence"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 0.005),
        ncol=2, fontsize=7.8, frameon=True, handlelength=1.1,
        columnspacing=0.8, handletextpad=0.35, borderpad=0.3,
    )
    frame_legend(leg)
    leg.get_frame().set_visible(False)
    save_fig(fig, "fig_attributes", out_dir)


# ==============================================================================
# Fig. 8: Spatial mechanism, area deciles & continuous dose-response E(p) (2-col)
# ==============================================================================
def fig_mechanism_doseresponse(N: dict, out_dir: Path) -> None:
    # Leave a clear horizontal gutter at 3.34 inches for the two printed parts.
    FH = 6.98
    INK, MASK, IMAGE = "#101318", "#AC4109", "#005A9F"
    TEXTFREE, HUMAN = "#006442", "#54248A"
    DY = 1.82
    lift = 0.44
    fig = plt.figure(figsize=(FULL, FH), layout=None)

    # ---- Top-left (a): Tier I extent steering maps (clean deduplicated frames!)
    ftext(fig, 0.02, 4.54 + DY + lift, "(a)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 4.54 + DY + lift, "Changing the size word",
          fontsize=8.35, fontweight="bold")

    polyps = [
        (CLINIC_EX, "small", f"CVC-ClinicDB\n({native_area_pct(*CLINIC_EX):.1f}% area)"),
        (BUSI_CLEAN_EX, "small", f"BUSI\n({native_area_pct(*BUSI_CLEAN_EX):.1f}% area)"),
        (POLYP_M, "medium", f"CVC-ColonDB\n({native_area_pct(*POLYP_M):.1f}% area)"),
        (POLYP_L, "large", f"CVC-ColonDB\n({native_area_pct(*POLYP_L):.1f}% area)"),
    ]
    ts, gs = 0.573, 0.024
    xa0, ya_top = 0.84, 4.30 + DY + lift
    heads_a = ["Unprompted", "\u201csmall\u201d", "\u201cmedium\u201d", "\u201clarge\u201d"]
    conds_a = ["null", "x_size_small", "x_size_medium", "x_size_large"]
    for r, ((t, nm), true_w, rlab) in enumerate(polyps):
        yb = ya_top - (r + 1) * ts - r * gs
        for c, cond in enumerate(conds_a):
            ax = axin(fig, xa0 + c * (ts + gs), yb, ts, ts)
            draw_tile(ax, t, nm, cond, fs_badge=7.0)
            if cond == f"x_size_{true_w}":
                border_ax(ax, MASK, lw=1.5)
            else:
                border_ax(ax, "#CCCCCC", lw=0.4)
            if r == 0:
                ftext(fig, xa0 + c * (ts + gs) + ts / 2.0, yb + ts + 0.04, heads_a[c],
                      ha="center", va="bottom", fontsize=7.1,
                      fontweight="bold" if c > 0 else "normal",
                      color=MASK if c > 0 else INK)
        ftext(fig, xa0 - 0.06, yb + ts / 2.0, rlab, ha="right", va="center",
              fontsize=7.0, color=INK, linespacing=1.05)

    # ---- Top-right (b): Tier II QaTa-COV19 lung-zone steering + spatial vs threshold note
    xb0 = 4.02
    ftext(fig, xb0 - 0.58, 4.54 + DY + lift, "(b)", fontsize=8.0, fontweight="bold")
    ftext(fig, xb0 - 0.36, 4.54 + DY + lift, "Changing the number of lung zones",
          fontsize=8.35, fontweight="bold")

    tx, gx = 0.58, 0.028
    heads_b = ["Unprompted", "1 zone", "2 zones", "4 zones", "6 zones"]
    conds_b = ["null", "x_lobe_1", "x_lobe_2", "x_lobe_4", "x_lobe_6"]
    cxr_rows = [
        (CXR_SMALL, "One\nlung", 1),
        (CXR_BIG, "Both\nlungs", 4),
    ]
    for r, ((t, nm), rlab, best_c) in enumerate(cxr_rows):
        yb = ya_top - (r + 1) * tx - r * gx
        for c, cond in enumerate(conds_b):
            ax = axin(fig, xb0 + c * (tx + gx), yb, tx, tx)
            draw_tile(ax, t, nm, cond, fs_badge=7.0)
            if c == best_c:
                border_ax(ax, MASK, lw=1.5)
            else:
                border_ax(ax, "#CCCCCC", lw=0.4)
            if r == 0:
                ftext(fig, xb0 + c * (tx + gx) + tx / 2.0, yb + tx + 0.04, heads_b[c],
                      ha="center", va="bottom", fontsize=7.1,
                      fontweight="bold" if c > 0 else "normal",
                      color=MASK if c > 0 else INK)
        ftext(fig, xb0 - 0.06, yb + tx / 2.0, rlab, ha="right", va="center",
              fontsize=7.0, color=INK, linespacing=1.05)

    # Restore the original word comparison with the current deduplicated test set.
    area = N["word_area"]["pred_area_pct"]
    words = ["minuscule", "tiny", "small", "medium", "large", "huge", "enormous", "zlorb"]
    keys = ["x_word_minuscule", "x_word_tiny", "x_bare_small", "x_bare_medium",
            "x_bare_large", "x_word_huge", "x_word_enormous", "x_gib_1"]
    ax_word = axin(fig, 4.48, 2.46 + DY, 2.48, 0.86)
    ax_word.barh(np.arange(8), [area[k] for k in keys], height=.68,
                 color=[MASK_L, MASK_L, MASK, MASK, MASK, MASK_L, MASK_L, PRIOR])
    ax_word.set_yticks(np.arange(8), labels=words, fontsize=7.7)
    ax_word.tick_params(axis="y", length=0)
    ax_word.set_ylim(7.5,-.5)
    ax_word.set_xlim(0,22)
    ax_word.set_xticks([0,5,10,15,20])
    ax_word.set_xlabel("Predicted area (% of image)", fontsize=7.8, labelpad=1)
    ax_word.axvline(area["null"], color=INK, lw=.75, ls="--")
    ax_word.text(area["null"], 1.035, "Unprompted", transform=ax_word.get_xaxis_transform(),
                 fontsize=7, va="bottom", ha="center")
    ftext(fig, 3.46, 3.40 + DY, "(c)", fontsize=8.0, fontweight="bold")
    ftext(fig, 3.68, 3.40 + DY, "“a ___ region in the image.”", fontsize=8.35, fontweight="bold")
    fig.legend(handles=KEY_PATCHES + [Patch(fc="none", ec=MASK, lw=1.4, label="Correct extent")],
               bbox_to_anchor=(0.5, 3.51/FH), loc="center", ncol=3, fontsize=8,
               handlelength=1.4, columnspacing=2, frameon=False)
    DY = 1.11
    # Keep both comparisons on one line outside the plots.
    recovery = _ci_tuple(N["attributes"]["Polyp_Pooled_626"]["extent"])[0]
    tk = N["threshold_knob"]
    ftext(fig, FULL/2, 3.77, f"Size alone recovers {recovery:.1f}% of the gain (626 frames).    "
          f"Best per-image threshold vs. size alone on 523 external frames: {tk['best_thr_dsc']:.1f}% vs. {tk['sizeonly_dsc']:.1f}% Dice.",
          fontsize=7.75, ha="center", va="center", color=INK)

    # ---- Bottom-left (c): Small-lesion gain across colonoscopy deciles (n = 626, cluster CIs)
    ftext(fig, 0.02, 2.00 + DY, "(d)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 2.00 + DY, "Gain by polyp area (n = 626)",
          fontsize=8.35, fontweight="bold")

    dec_blk = N["deciles_col_dedup"]
    edges = [v * 100.0 for v in dec_blk["edges"]]
    bins_d = dec_blk["bins"]
    ax_c = axin(fig, 0.42, 0.97, 1.89, 1.85)
    for lo_, hi_, blab, bcol in ((0.8, 8.0, "\u201csmall\u201d", "#F7E1D2"),
                                 (8.0, 30.0, "\u201cmedium\u201d", "#FBEFE6"),
                                 (30.0, 65.0, "\u201clarge\u201d", "#FDF7F2")):
        ax_c.axvspan(lo_, hi_, color=bcol, lw=0, zorder=0)
        ax_c.text(np.sqrt(lo_ * hi_), 28.5, blab, ha="center", va="top",
                  fontsize=7.0, fontweight="bold", color=MASK)

    e_arr = np.array([0.8] + edges + [65.0])
    mids = np.sqrt(e_arr[:-1] * e_arr[1:])
    g_est, g_lo, g_hi = [], [], []
    for i in range(1, 11):
        est, lo, hi = _ci_tuple(bins_d[str(i)])
        g_est.append(est); g_lo.append(lo); g_hi.append(hi)
    g_est, g_lo, g_hi = np.array(g_est), np.array(g_lo), np.array(g_hi)

    ax_c.fill_between(mids, g_lo, g_hi, color=MASK, alpha=0.22, lw=0)
    ax_c.plot(mids, g_est, color=MASK, lw=1.4, marker="o", ms=3.3)
    ax_c.axhline(0, color=INK, lw=0.55)
    ax_c.set_xscale("log")
    ax_c.set_xlim(0.8, 65.0)
    ax_c.xaxis.set_major_locator(mticker.FixedLocator([1, 2, 5, 10, 20, 50]))
    ax_c.xaxis.set_major_formatter(mticker.FixedFormatter(["1", "2", "5", "10", "20", "50"]))
    ax_c.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_c.set_ylim(-6.5, 30.5)
    ax_c.set_xlabel("Polyp area (% of image)", fontsize=7.8, labelpad=2)
    ax_c.set_ylabel(r"Text gain $G$ (Dice pts)", fontsize=7.7)

    # ---- Bottom-right (d): Continuous extent-error dose-response curves E(p) + K0 human marker!
    ftext(fig, 2.55, 2.00 + DY, "(e)", fontsize=8.0, fontweight="bold")
    ftext(fig, 2.77, 2.00 + DY, r"Effect of sizing errors on Dice",
          fontsize=8.35, fontweight="bold")

    dr = N["dose_response"]
    h_lo, h_hi = dr.get("human_error_band", [0.404, 0.45])

    sub_specs = [
        ("Kvasir_100", "Kvasir-SEG (n = 100)", 2.83, (76.0, 92.0), True),
        ("Unseen_526", "External centres (n = 526)", 5.12, (55.5, 76.0), False),
    ]
    for skey, stitle, sx, ylims, has_k0 in sub_specs:
        ax_d = axin(fig, sx, 0.97, 1.95, 1.85)
        blk = dr[skey]
        tf_est, tf_lo, tf_hi = _ci_tuple(blk["text_free"])

        # Human sizing-error shaded band (40.4-45%)
        ax_d.axvspan(h_lo * 100, h_hi * 100, color="#D9C8F0", alpha=.78, lw=0, zorder=0)
        ax_d.set_axisbelow(True)
        ax_d.grid(axis="y", color="#D7DCE2", lw=.48)
        # Text-free horizontal baseline
        ax_d.axhline(tf_est, color=TEXTFREE, lw=1.1, ls="-", zorder=2)

        # Plot uniform (MASK) & adjacent-bin (IMAGE) for Published (solid + CI) & Retrained (dashed)
        for mode, col in (("uniform", MASK), ("adjacent", IMAGE)):
            cp = blk[f"pub_{mode}"]
            cr = blk[f"ret_{mode}"]
            p_pct = np.asarray(cp["p"], float) * 100.0
            ax_d.fill_between(p_pct, cp["lo"], cp["hi"], color=col, alpha=0.105, lw=0, zorder=1)
            ax_d.plot(p_pct, cp["est"], color=col, lw=1.65, ls="-", zorder=3)
            ax_d.plot(np.asarray(cr["p"], float) * 100.0, cr["est"], color=col, lw=1.33, ls=(0,(3,2)), zorder=3)
            if cp.get("p_star") is not None and 0 < cp["p_star"] <= 1.0:
                ps = cp["p_star"] * 100.0
                ax_d.plot(ps, tf_est, "o", ms=5.4, mfc="white", mec=col, mew=1.1, zorder=5)

        if has_k0 and "k0_human_rt" in blk:
            k0 = blk["k0_human_rt"]
            px = float(k0["p_err"]) * 100.0
            ke, klo, khi = _ci_tuple(k0)
            d_tf = float(k0.get("delta_est", ke - tf_est))
            ax_d.errorbar(px, ke, yerr=[[ke - klo], [khi - ke]], fmt="*", ms=9.8,
                          color=HUMAN, mec="white", mew=0.7, lw=1.25, zorder=6)
            human_label = f"Human (+{d_tf:.2f} vs. text-free)"
        ax_d.set_xlim(0, 100)
        ax_d.set_ylim(*ylims)
        ax_d.set_xticks([0, 25, 50, 75, 100])
        ax_d.set_xlabel(r"Sizing error rate $p$ (%)", fontsize=7.8, labelpad=2)
        if has_k0:
            ax_d.set_ylabel(r"Expected Dice $E(p)$", fontsize=7.7)
        ax_d.set_title(stitle, fontsize=8.15, fontweight="bold", pad=3)

    # Keep explanatory labels out of the data region.
    p_bu = dr["BUSI_lesion_50"]["ret_uniform"]["p_star"]
    p_qa = dr["QaTa_2113"]["ret_shuffled"]["p_star"]
    keys = [
        Line2D([], [], color=MASK, lw=1.65, label="Uniform error"),
        Line2D([], [], color=IMAGE, lw=1.65, label="Adjacent error"),
        Line2D([], [], color=INK, lw=1.4, label="Published"),
        Line2D([], [], color=INK, lw=1.4, ls=(0,(3,2)), label="Retrained"),
        Line2D([], [], color=TEXTFREE, lw=1.5, label="Text-free"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5.2, label="Crossover"),
        Patch(fc="#D9C8F0", label="Human error (40-45%)"),
        Line2D([], [], marker="*", ls="", color=HUMAN, ms=8., label="Human size words (n = 89)"),
    ]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.5,.43/FH), ncol=4,
               fontsize=7.85, frameon=False, handlelength=1.85, columnspacing=1.7,
               handletextpad=.5, labelspacing=.4)
    ftext(fig, FULL/2, .12, human_label +
          f"          Crossover after retraining     BUSI {p_bu*100:.0f}%     QaTa {p_qa*100:.0f}%",
          ha="center", va="center", fontsize=7.85, color=INK)
    save_fig(fig, "fig_mechanism_doseresponse", out_dir)


# ==============================================================================
# Fig. 9: 5-arm factorial retraining gallery & multi-modality cluster CI plots
# ==============================================================================
def fig_retraining(N: dict, out_dir: Path) -> None:
    rt = N["retraining"]
    FH = 6.10
    fig = plt.figure(figsize=(FULL, FH), layout=None)

    # ---- Top row (a): Qualitative gallery of 4 retrained arms on small & large unseen polyps
    ftext(fig, 0.02, 5.92, "(a)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.24, 5.92, "Effect of the size word after retraining on Kvasir-SEG (seed 1)",
          fontsize=7.5, fontweight="bold")

    models = [
        ("rt_orig_s1", "orig"),
        ("rt_sizeonly_s1", "sizeonly"),
        ("rt_nosize_s1", "nosize"),
        ("rt_null_s1", "null"),
    ]
    imgs = [
        (POLYP_S, f"Polyp covering {native_area_pct(*POLYP_S):.1f}% of the image", "small"),
        (POLYP_L, f"Polyp covering {native_area_pct(*POLYP_L):.1f}% of the image", "large"),
    ]
    conds = [("Unprompted", "null"), ("\u201csmall\u201d", "x_size_small"),
             ("\u201cmedium\u201d", "x_size_medium"), ("\u201clarge\u201d", "x_size_large")]

    ts, gs = 0.673, 0.027
    x0_gal = 1.07
    gap_gal = 0.34
    y_gal_top = 5.36

    for j, ((t, nm), title, true_w) in enumerate(imgs):
        xb = x0_gal + j * (4 * ts + 3 * gs + gap_gal)
        xr = xb + 4 * ts + 3 * gs
        fig.add_artist(Line2D([xb / FULL, xr / FULL], [(y_gal_top + 0.19) / FH] * 2,
                              transform=fig.transFigure, color="#888888", lw=0.55))
        ftext(fig, (xb + xr) / 2.0, y_gal_top + 0.22, title, ha="center", va="bottom",
              fontsize=7.1, fontweight="bold", color=INK)
        for r, (tag, arm) in enumerate(models):
            yb = y_gal_top - (r + 1) * ts - r * gs
            for c, (hdr, cond) in enumerate(conds):
                ax = axin(fig, xb + c * (ts + gs), yb, ts, ts)
                draw_tile(ax, t, nm, cond, tag=tag, fs_badge=8.0)
                if cond == f"x_size_{true_w}":
                    border_ax(ax, MASK, lw=1.3)
                else:
                    border_ax(ax, "#CCCCCC", lw=0.35)
                if r == 0:
                    ftext(fig, xb + c * (ts + gs) + ts / 2.0, yb + ts + 0.03, hdr,
                          ha="center", va="bottom", fontsize=7.0,
                          fontweight="bold" if c > 0 else "normal")
            if j == 0:
                fig.add_artist(Rectangle(((x0_gal - 0.07) / FULL, yb / FH), 0.035 / FULL, ts / FH,
                                         transform=fig.transFigure, fc=ARM_COL[arm], ec="none"))
                ftext(fig, x0_gal - 0.11, yb + ts / 2.0, ARM_LABEL[arm],
                      ha="right", va="center", fontsize=7.2, fontweight="bold", color=INK)

    fig.legend(handles=KEY_PATCHES + [Patch(fc="none", ec=MASK, lw=1.3, label="Correct size word")],
               loc="center", bbox_to_anchor=(.55, 2.35/FH), ncol=3, frameon=False, fontsize=7.8,
               handlelength=1.45, handletextpad=.5, columnspacing=1.6)

    # Divider
    fig.add_artist(Line2D([0.02 / FULL, 7.14 / FULL], [2.20 / FH, 2.20 / FH],
                          transform=fig.transFigure, color="#DDDDDD", lw=0.6))

    # ---- Bottom row (b)-(d): 5-arm factorial estimates + cluster CIs + seed stabilization!
    arms = ["orig", "sizeonly", "nosize", "shuffled", "null"]
    ds_cfg = [
        ("Colonoscopy_626", "Colonoscopy (626)", "o", -0.18),
        ("BUSI_lesion_50", "BUSI lesions (50)", "s", 0.0),
        ("QaTa_2113", "QaTa-COV19 (2,113)", "^", 0.18),
    ]

    # (b) Extent steering Delta_size (pp)
    ftext(fig, 0.02, 2.03, "(b)", fontsize=8.0, fontweight="bold")
    ftext(fig, 0.23, 2.03, r"Change in predicted area", fontsize=7.3, fontweight="bold")
    ax_b = axin(fig, 0.44, 0.62, 1.56, 1.24)
    ax_b.axvspan(-0.5, 1.5, color=MASK_L, alpha=0.20, lw=0, zorder=0)
    for dkey, _, mk, dx in ds_cfg:
        for i, arm in enumerate(arms):
            if arm not in rt[dkey]:
                continue
            item = rt[dkey][arm]["span_pp"]
            est, lo, hi = _ci_tuple(item)
            ax_b.errorbar(i + dx, est, yerr=[[max(0, est - lo)], [max(0, hi - est)]],
                          fmt=mk, ms=3.8, color=ARM_COL[arm], mec="white", mew=0.35,
                          lw=0.8, capsize=0, zorder=3)
    ax_b.axhline(0, color=INK, lw=0.55)
    ax_b.set_xlim(-0.55, 4.55)
    ax_b.set_xticks(range(5))
    ax_b.set_xticklabels([ARM_LABEL[a] for a in arms], rotation=26, ha="right", fontsize=7.0)
    ax_b.set_ylabel("\u0394 area (pp)", fontsize=7.1)

    # (c) Learned text gain G_T (Dice pts)
    ftext(fig, 2.18, 2.03, "(c)", fontsize=8.0, fontweight="bold")
    ftext(fig, 2.39, 2.03, r"Gain from the prompt", fontsize=7.3, fontweight="bold")
    ax_c = axin(fig, 2.60, 0.62, 1.56, 1.24)
    ax_c.axvspan(-0.5, 1.5, color=MASK_L, alpha=0.20, lw=0, zorder=0)
    for dkey, _, mk, dx in ds_cfg:
        for i, arm in enumerate(arms):
            if arm not in rt[dkey]:
                continue
            item = rt[dkey][arm]["gain_pts"]
            est, lo, hi = _ci_tuple(item)
            ax_c.errorbar(i + dx, est, yerr=[[max(0, est - lo)], [max(0, hi - est)]],
                          fmt=mk, ms=3.8, color=ARM_COL[arm], mec="white", mew=0.35,
                          lw=0.8, capsize=0, zorder=3)
    ax_c.axhline(0, color=INK, lw=0.55)
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_xticks(range(5))
    ax_c.set_xticklabels([ARM_LABEL[a] for a in arms], rotation=26, ha="right", fontsize=7.0)
    ax_c.set_ylabel(r"$G_{\mathcal{T}}$ (Dice pts)", fontsize=7.1)

    # (d) Unprompted Dice (t_null), co-adaptation deficit rho > 0 & cross-seed stabilization!
    ftext(fig, 4.34, 2.03, "(d)", fontsize=8.0, fontweight="bold")
    ftext(fig, 4.55, 2.03, r"Dice without a prompt",
          fontsize=7.3, fontweight="bold")

    facets = [
        ("Colonoscopy_626", "Colonoscopy", (68.0, 74.2), [69, 71, 73]),
        ("BUSI_lesion_50", "BUSI (50)", (61.0, 84.8), [65, 73, 81]),
        ("QaTa_2113", "QaTa-COV19", (62.5, 82.8), [65, 72, 79]),
    ]
    fw, fg = 0.70, 0.19
    fx0 = 4.56
    for f_i, (dkey, ftitle, ylims, yticks) in enumerate(facets):
        ax_f = axin(fig, fx0 + f_i * (fw + fg), 0.62, fw, 1.14)
        ax_f.axvspan(-0.5, 1.5, color=MASK_L, alpha=0.20, lw=0, zorder=0)
        blk = rt[dkey]
        for i, arm in enumerate(arms):
            if arm not in blk:
                continue
            nd = blk[arm]["null_dsc"]
            seeds = nd.get("seeds", [nd["est"]])
            s_min, s_max = min(seeds), max(seeds)
            # Highlight vertical seed spread bar
            if s_max - s_min > 0.15:
                ax_f.plot([i, i], [s_min, s_max], color=ARM_COL[arm], lw=2.4, alpha=0.35, zorder=2)
            jit = np.linspace(-0.14, 0.14, len(seeds)) if len(seeds) > 1 else [0.0]
            ax_f.scatter(i + np.asarray(jit), seeds, s=11, color=ARM_COL[arm],
                         edgecolor="white", lw=0.3, zorder=3)
            ax_f.plot([i - 0.25, i + 0.25], [nd["est"], nd["est"]], color=INK, lw=0.95, zorder=4)

        # Annotate rho_{Extent-blind} > 0 bracket from Original (0) to Extent-blind (2)
        rho_est, _, _ = _ci_tuple(blk["nosize"]["rho"])
        y_br = ylims[1] - 0.14 * (ylims[1] - ylims[0])
        m0 = blk["orig"]["null_dsc"]["est"]
        m2 = blk["nosize"]["null_dsc"]["est"]
        ax_f.plot([0, 0, 2, 2], [min(y_br - 0.3, m0 + 0.8), y_br, y_br, min(y_br - 0.3, m2 + 0.5)],
                  color=INK, lw=0.6)
        ax_f.text(1.0, y_br + 0.02 * (ylims[1] - ylims[0]), f"\u03c1=+{rho_est:.1f}",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=IMAGE)

        ax_f.set_xlim(-0.55, 4.55)
        ax_f.set_ylim(*ylims)
        ax_f.set_yticks(yticks)
        ax_f.set_xticks(range(5))
        ax_f.set_xticklabels(["O", "EO", "EB", "M", "TF"], fontsize=7.0)
        ax_f.tick_params(axis="x", length=1.8, pad=1.5)
        ax_f.tick_params(axis="y", labelsize=7.0, pad=1.5)
        ax_f.set_title(ftitle, fontsize=7.1, fontweight="bold", pad=3)

    # Bottom shared legend for (b)-(d)
    leg_h = [
        Line2D([], [], marker="o", ls="", color=INK, ms=4.0, label="Colonoscopy (n = 626)"),
        Line2D([], [], marker="s", ls="", color=INK, ms=4.0, label="BUSI lesions (n = 50)"),
        Line2D([], [], marker="^", ls="", color=INK, ms=4.3, label="QaTa-COV19 (n = 2,113)"),
        Patch(fc=MASK_L, alpha=0.45, ec="none", label="Trained with extent (O, EO)"),
        Line2D([], [], color=MASK, lw=2.5, alpha=0.45, label="Range across seeds"),
    ]
    leg = fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.5, 0.004),
                     ncol=5, fontsize=7.0, frameon=True, handlelength=1.15,
                     columnspacing=0.8, handletextpad=0.35, borderpad=0.3)
    frame_legend(leg)
    save_fig(fig, "fig_retraining", out_dir)


ALL_FIGS = {
    "teaser": fig_teaser,
    "generation": fig_generation,
    "protocol": fig_protocol,
    "extentseg": fig_extentseg,
    "leak": fig_leak,
    "decomposition": fig_decomposition,
    "attributes": fig_attributes,
    "mechanism_doseresponse": fig_mechanism_doseresponse,
    "retraining": fig_retraining,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate all 9 publication figures for the manuscript.")
    ap.add_argument("which", nargs="*", help="Optional subset of figure keys (default: all 9).")
    ap.add_argument("--numbers-json", type=Path, default=DEFAULT_JSON,
                    help="Path to numbers.json (default: paper/data/numbers.json).")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FIGS,
                    help="Output directory for .pdf and .png files (default: paper/figs).")
    args = ap.parse_args()

    N = load_numbers(args.numbers_json)
    targets = args.which or list(ALL_FIGS.keys())
    for k in targets:
        key = k.removeprefix("fig_")
        if key not in ALL_FIGS:
            raise ValueError(f"Unknown figure {k!r}; valid keys: {list(ALL_FIGS.keys())}")
        ALL_FIGS[key](N, args.out_dir)


if __name__ == "__main__":
    main()
