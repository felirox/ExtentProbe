"""Generate the graphical abstract (landscape >= 1328 x 531 px at 300 dpi).

Usage:
    python paper/scripts/graphical_abstract.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from figures import (  # noqa: E402
    BG_TINT, DEFAULT_FIGS, DEFAULT_JSON, HUMAN, IMAGE, INK, MASK, MASK_L, MUTED,
    INK, MASK, MASK_L, MUTED, POLYP_S, PRED_RGB, REF_RGB, STROKE, TEXTFREE,
    _ci_tuple, axin, border_ax, clean_ax, draw_tile, fix_pdf_fonts, frame_legend,
    ftext, load_numbers, native_area_pct, words_layout,
)

CM = 1.0 / 2.54
GW, GH = 15.6 * CM, 5.6 * CM   # 6.142 x 2.205 in -> 1843 x 661 px at 300 dpi
import json  # noqa: E402
from extentprobe.paths import CAPTIONS, MEDCLIPSEG_DATA  # noqa: E402


def get_released_caption(target: str, name: str) -> str:
    jsonl_path = CAPTIONS / target / "oracle.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row["Image"]).strip() == name:
                return str(row["Description"]).strip()
    df = pd.read_excel(MEDCLIPSEG_DATA / target / "Prompts_Folder/Test_text_original.xlsx")
    row = df[df["Image"].astype(str).str.strip() == name]
    if len(row) != 1:
        raise ValueError(f"{target}/{name}: expected 1 row, found {len(row)}")
    return str(row["Description"]).strip()


def build_graphical_abstract(N: dict, out_dir: Path) -> None:
    t, n = POLYP_S
    cap = get_released_caption(t, n)
    m = re.search(r"\b(small|medium|large)\b", cap)
    assert m is not None and m.group(0) == "small", cap
    area_pct = native_area_pct(t, n)
    pre, word, post = cap[:m.start()], m.group(0), cap[m.end():]

    # Pull headline numbers from numbers.json
    r_col, _, _ = _ci_tuple(N["attributes"]["Polyp_Pooled_626"]["extent"])
    r_qat, _, _ = _ci_tuple(N["attributes"]["QaTa_MedCLIPSeg"]["extent"])
    r_rec, _, _ = _ci_tuple(N["attributes"]["QaTa_RecLMIS"]["extent"])
    rho_col, _, _ = _ci_tuple(N["retraining"]["Colonoscopy_626"]["nosize"]["rho"])
    rho_qat, _, _ = _ci_tuple(N["retraining"]["QaTa_2113"]["nosize"]["rho"])
    ep = N["extentseg_probe"]["dedup_626"]
    d_ora, d_txt = float(ep["oracle_20bin"]), float(ep["retrained_text"])
    d_pvt, d_nnu = float(ep["polyp_pvt_352"]), float(ep["nnunet_unseen_526"])

    fig = plt.figure(figsize=(GW, GH), layout=None)

    T = 0.96
    TY = 0.36

    # ---- Column 1: Benchmark test image & reference mask
    X1 = 0.10
    ftext(fig, 0.08, 1.98, "1. Benchmark prompt",
          ha="left", va="baseline", fontsize=7.6, fontweight="bold", color=INK)
    ax1 = axin(fig, X1, TY, T, T)
    draw_tile(ax1, t, n, None, reference=True, show_dice=False)
    border_ax(ax1, "#BBBBBB", lw=0.6)
    ax1.annotate("Reference\nmask y", xy=(0.58, 0.42), xytext=(0.06, 0.88),
                 xycoords="axes fraction", textcoords="axes fraction",
                 fontsize=7.0, color="white", fontweight="bold", va="top",
                 path_effects=STROKE, linespacing=1.02,
                 arrowprops=dict(arrowstyle="-", color="white", lw=0.85, shrinkA=0, shrinkB=1.5))
    ftext(fig, X1 + T / 2.0, 1.72, "CVC-ColonDB test frame",
          ha="center", va="baseline", fontsize=7.0, color=MUTED)
    ftext(fig, X1 + T / 2.0, 1.56, f"Mask area = {area_pct:.1f}% (< 8%)",
          ha="center", va="baseline", fontsize=7.1, fontweight="bold", color=MASK)

    # Arrow from mask to released caption
    ym = TY + T / 2.0
    fig.add_artist(FancyArrowPatch(
        ((X1 + T + 0.04) / GW, ym / GH), ((X1 + T + 0.44) / GW, ym / GH),
        transform=fig.transFigure, arrowstyle="-|>,head_length=3.6,head_width=2.2",
        color=MASK, lw=1.1, shrinkA=0, shrinkB=0,
    ))
    ftext(fig, X1 + T + 0.24, ym + 0.08, "Eq. (1)\nwrites\n\u201csmall\u201d",
          ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=MASK, linespacing=1.05)

    # ---- Column 2: Counterfactual prompt intervention on published MedCLIPSeg
    X2 = 1.54
    G2 = 0.10
    ftext(fig, X2 + T + G2 / 2.0, 1.98, "2. Counterfactual prompt audit (MedCLIPSeg)",
          ha="center", va="baseline", fontsize=7.6, fontweight="bold", color=INK)

    tiles = [
        ("oracle", True, [("\u201c" + pre.strip(), INK, ""), (word, MASK, "b"), (post.strip() + "\u201d", INK, "")]),
        ("x_size_large", False, [("\u201c" + pre.strip(), INK, ""), ("large", "#B8332A", "b"), (post.strip() + "\u201d", INK, "")]),
    ]
    for i, (cond, is_m, parts) in enumerate(tiles):
        xi = X2 + i * (T + G2)
        ax_i = axin(fig, xi, TY, T, T)
        draw_tile(ax_i, t, n, cond, dice_prefix="Dice ", dice_suffix="%", fs_badge=7.1)
        border_ax(ax_i, MASK if is_m else "#BBBBBB", lw=1.5 if is_m else 0.6)
        ax_h = axin(fig, xi - 0.02, TY + T + 0.03, T + 0.04, 0.47)
        clean_ax(ax_h)
        words_layout(ax_h, 0.0, 0.78, parts, 1.0, 7.0, 0.28, center=True)

    # ---- Column 3: Audit synthesis cards
    X3 = 3.64
    W3 = GW - X3 - 0.08
    ftext(fig, X3 + W3 / 2.0, 1.98, "3. Benchmark audit findings",
          ha="center", va="baseline", fontsize=7.6, fontweight="bold", color=INK)

    ax_s = axin(fig, X3, TY, W3, 1.50)
    ax_s.set_xlim(0, W3)
    ax_s.set_ylim(0, 1.50)
    clean_ax(ax_s)

    cards = [
        (1.03, 0.45, "#FDF3EC", MASK,
         "Extent carries text gain",
         f"{r_col:.0f}% Colonoscopy (n = 626);\n{min(r_qat, r_rec):.0f}-{max(r_qat, r_rec):.0f}% QaTa-COV19 (n = 2,113)."),
        (0.515, 0.45, "#EDF5FA", IMAGE,
         "Co-adaptation & human noise",
         f"Unprompted deficit \u03c1 = +{rho_col:.1f} to +{rho_qat:.1f};\ngain lost at 40-45% human error."),
        (0.00, 0.45, "#E7F4EE", "#00795A",
         "Oracle probe & image-only models",
         f"Oracle 20-bin matches text ({d_ora:.1f}% vs. {d_txt:.1f}%);\nPolyp-PVT {d_pvt:.1f}% / nnU-Net {d_nnu:.1f}% beat MedCLIPSeg."),
    ]
    for cy, ch, fc, ec, head_s, body_s in cards:
        ax_s.add_patch(FancyBboxPatch((0.02, cy), W3 - 0.04, ch,
                                      boxstyle="round,pad=0.0,rounding_size=0.05",
                                      fc=fc, ec=ec, lw=0.75))
        ax_s.text(0.09, cy + ch - 0.12, head_s, fontsize=7.1, fontweight="bold", color=ec, va="baseline")
        ax_s.text(0.09, cy + ch - 0.24, body_s, fontsize=7.0, color=INK, va="top", linespacing=1.08)

    # Bottom key under left & middle columns
    leg_h = [
        Patch(fc=(*PRED_RGB, 0.45), ec=PRED_RGB, lw=1.1, label="Model prediction"),
        Line2D([], [], color=REF_RGB, lw=1.8,
               path_effects=[pe.withStroke(linewidth=3.0, foreground="black")],
               label="Reference mask"),
        Patch(fc="none", ec=MASK, lw=1.4, label="Released prompt"),
    ]
    leg = fig.legend(handles=leg_h, loc="lower left", bbox_to_anchor=(X1 / GW, 0.02),
                     ncol=3, fontsize=7.0, frameon=True, handlelength=1.2,
                     columnspacing=0.9, handletextpad=0.4, borderpad=0.3)
    frame_legend(leg)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    for tx_obj in fig.findobj(matplotlib.text.Text):
        s_txt = tx_obj.get_text().strip()
        if not s_txt or not tx_obj.get_visible():
            continue
        assert tx_obj.get_fontsize() >= 7.0 - 1e-4, (s_txt, tx_obj.get_fontsize())
        wb = tx_obj.get_window_extent(ren)
        assert wb.x0 >= -2.0 and wb.x1 <= fig.bbox.width + 2.0, (s_txt, wb.x0, wb.x1, fig.bbox.width)
        assert wb.y0 >= -2.0 and wb.y1 <= fig.bbox.height + 2.0, (s_txt, wb.y0, wb.y1, fig.bbox.height)
    pdf_path = out_dir / "graphical_abstract.pdf"
    png_path = out_dir / "graphical_abstract.png"
    fig.savefig(pdf_path, dpi=600)
    plt.close(fig)
    fixed = fix_pdf_fonts(pdf_path)

    # Render 300-dpi RGB PNG directly from TrueType-embedded vector PDF
    doc = fitz.open(str(pdf_path))
    pix = doc[0].get_pixmap(dpi=300, alpha=False)
    pix.save(str(png_path))
    doc.close()
    im = Image.open(png_path).convert("RGB")
    im.save(png_path, dpi=(300, 300))
    assert im.size[0] >= 1328 and im.size[1] >= 531, f"Graphical abstract too small: {im.size}"
    print(f"wrote graphical_abstract.pdf & .png ({im.size[0]}x{im.size[1]} px @ 300 dpi; "
          f"{len(fixed)} CFF font subsets converted to TrueType)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the graphical abstract.")
    ap.add_argument("--numbers-json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_FIGS)
    args = ap.parse_args()
    N = load_numbers(args.numbers_json)
    build_graphical_abstract(N, args.out_dir)


if __name__ == "__main__":
    main()
