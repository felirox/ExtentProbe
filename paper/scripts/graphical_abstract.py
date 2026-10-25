"""Graphical abstract drawn from the paper\'s numbers and cached example maps.\n\nRun: python paper/scripts/graphical_abstract.py\n\nUses the CVC-ColonDB example of Figure 1 and full-resolution Dice scores.\nEvery reported summary is checked against paper/numbers.tex. Outputs PDF, PNG\nand TIFF to paper/figs/. Dataset images are loaded from MEDCLIPSEG_DATA.\n"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import plots_v2 as V                                                     # noqa: E402
from plots import FIGS, IMAGE, INK, MASK, N, PAPER, PRIOR, SIZEONLY, POLYP_S  # noqa: E402
from viz import gt                                                       # noqa: E402

CM = 1 / 2.54
GW, GH = 13 * CM, 5 * CM                  # inches
FS, FH = 7.0, 8.0                         # body and heading size (pt); plots.py floors text at 7 pt
GREY = "#6b6b6b"
from extentprobe.paths import MEDCLIPSEG_DATA as CAPTIONS


# ------------------------------------------------------------------ numbers: numbers.json, checked against numbers.tex
def tex_macros() -> dict[str, str]:
    txt = (PAPER / "numbers.tex").read_text()
    return {k: v.replace("\\ensuremath{-}", "\u2212")
            for k, v in re.findall(r"^\\newcommand\{\\n([A-Za-z]+)\}\{(.*)\}\s*$", txt, re.M)}


TEX = tex_macros()


def mac(name: str, value: str | None = None) -> str:
    """The printed value of macro \\n<name>; if `value` (formatted from numbers.json) is given, it must match."""
    if name not in TEX:
        raise KeyError(f"\\n{name} not in numbers.tex")
    if value is not None and value != TEX[name]:
        raise ValueError(f"\\n{name}: numbers.json gives {value}, numbers.tex prints {TEX[name]}")
    return TEX[name]


def pct(name: str, ratio: float) -> tuple[float, str]:
    return ratio * 100, mac(name, f"{ratio * 100:.1f}")


def numbers() -> dict:
    pp = N["polyp_pooled"]
    kr, qr, br = N["krt"], N["qrt"]["criteria"]["all"], N["brt"]["criteria"]["test_lesion"]
    lk = N["leak"]["datasets"]
    v = {
        "null": (pp["null"], mac("PolypNull", f"{pp['null']:.2f}")),
        "oracle": (pp["oracle"], mac("PolypOracle", f"{pp['oracle']:.2f}")),
        "sext": (mac("SextLoInt"), mac("SextHiInt")),
        # share of the Original models' text gain kept after retraining (Table 3, R2 and R3)
        "R2": pct("Rtwo", kr["K-RT2"]["ratio"]), "R3": pct("Rthree", kr["K-RT3"]["ratio"]),
        "QR2": pct("QRtwo", qr["Q-R2"]["ratio"]["est"]), "QR3": pct("QRthree", qr["Q-R3"]["ratio"]["est"]),
        "BR2": pct("BRtwo", br["B-R2"]["ratio"]["est"]), "BR3": pct("BRthree", br["B-R3"]["ratio"]["est"]),
    }
    rows = [("Kvasir", "Kvasir-SEG", "RcapTeKvasir"), ("ClinicDB", "CVC-ClinicDB", "RcapTeClinic"),
            ("ColonDB", "CVC-ColonDB", "RcapTeColon"), ("CVC300", "CVC-300", "RcapTeCvcThree"),
            ("BKAI", "BKAI-IGH", "RcapTeBkai"), ("BUSI", "BUSI", "RcapTeBusi"), ("Covid19", "QaTa-COV19", "RcapTeQata")]
    v["rcap"] = [(lab, lk[f"{ds}/Test"]["ridge"]["r2"], mac(m, f"{lk[ds + '/Test']['ridge']['r2']:.2f}"))
                 for ds, lab, m in rows]
    return v


def caption(t: str, n: str) -> str:
    d = pd.read_excel(CAPTIONS / t / "Prompts_Folder" / "Test_text_original.xlsx")
    row = d[d["Image"].astype(str).str.strip() == n]
    if len(row) != 1:
        raise ValueError(f"{n}: {len(row)} caption rows")
    return str(row["Description"].iloc[0]).strip()


# ------------------------------------------------------------------ drawing helpers (inches from bottom left)
def ftext(fig, x, y, s, **kw):
    kw.setdefault("fontsize", FS); kw.setdefault("color", INK)
    return fig.text(x / GW, y / GH, s, **kw)


def heading(fig, x, y, k, s):
    ftext(fig, x, y, k, fontsize=FH, fontweight="bold", color="white", va="top", ha="center",
          bbox=dict(boxstyle="circle,pad=0.12", fc=INK, lw=0))
    ftext(fig, x + 0.1, y + 0.012, s, fontsize=FH, fontweight="bold", va="top", ha="left", linespacing=1.0)


def arrow(fig, x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0 / GW, y / GH), (x1 / GW, y / GH), transform=fig.transFigure,
                                   arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=1.4, color=GREY))


def hbars(ax, ys, vals, cols, labels, xmax, fmt=None, h=0.62):
    ax.barh(ys, vals, height=h, color=cols, lw=0)
    for y, v, c, s in zip(ys, vals, cols, labels):
        ax.text(v + xmax * 0.025, y, s, va="center", ha="left", fontsize=FS, color=c, fontweight="bold")
    ax.set_xlim(0, xmax)


def main():
    v = numbers()
    t, n = POLYP_S
    cap = caption(t, n)
    m = re.search(r"\b(small|medium|large)\b", cap)
    area = 100 * gt(t, n).mean()                      # 224-px reference mask, as drawn
    fig = plt.figure(figsize=(GW, GH), dpi=600)
    fig.set_layout_engine("none")
    TOP = GH - 0.06                                    # top of the headings
    X1, X2, X3, X4 = 0.06, 1.36, 2.86, 4.06          # column left edges (inches)
    W1, W2, W3 = 1.12, 1.30, 1.02
    YA = 1.20                                          # height of the step arrows

    # ---- 1  the caption is computed from the mask
    heading(fig, X1 + 0.07, TOP, "1", "Size word computed\nfrom the mask")
    S1 = 0.80
    ax = V.axin(fig, X1, 0.80, S1, S1)
    V.tile(ax, t, n, None, reference=True)
    ftext(fig, X1 + S1 + 0.04, 0.80, f"mask:\n{area:.0f}% of\nimage", va="bottom", color=GREY, linespacing=1.05)
    tx = V.axin(fig, X1, 0.04, W1, 0.52); tx.axis("off")
    pre, word, post = cap[:m.start()], m.group(0), cap[m.end():]
    parts = [("\u201c" + pre.strip(), INK, ""), (word, MASK, "b"), (post.strip() + "\u201d", INK, "")]
    out = V.words_layout(tx, 0.0, 0.66, parts, 1.0, FS, 0.27)
    x0, x1, y = next((a, b, c) for w, a, b, c in out if w == word)
    tx.plot([x0, x1], [y - 0.05] * 2, color=MASK, lw=0.9, transform=tx.transAxes, clip_on=False)   # underline
    tx.text(x0, y + 0.245, "extent phrase", transform=tx.transAxes, ha="left", va="bottom", fontsize=FS,
            color=MASK, fontweight="bold")

    # ---- 2  the published model reads it
    heading(fig, X2 + 0.07, TOP, "2", "The model reads it")
    S2 = 0.62
    for c, (lab, cond, col) in enumerate((("empty caption", "null", GREY), ("its caption", "oracle", MASK))):
        ax = V.axin(fig, X2 + c * (S2 + 0.06), 0.90, S2, S2)
        V.tile(ax, t, n, cond, show=True)
        ax.set_title(lab, fontsize=FS, pad=1.5, color=col, fontweight="bold" if c else "normal")
    ax = V.axin(fig, X2, 0.47, W2 - 0.30, 0.36)
    hbars(ax, [1, 0], [v["null"][0], v["oracle"][0]], [PRIOR, MASK], [v["null"][1], v["oracle"][1]], 100, None)
    ax.set_yticks([]); ax.set_xticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-0.5, 1.5)
    ftext(fig, X2, 0.45, "Dice, five colonoscopy sets", va="top", color=GREY)
    ftext(fig, X2, 0.26, f"extent phrase alone recovers\n{v['sext'][0]}-{v['sext'][1]}% of the text gain",
          va="top", color=MASK, linespacing=1.05)

    # ---- 3  counterfactual retraining: the captions create it
    heading(fig, X3 + 0.07, TOP, "3", "Retraining:\ncaptions create it")
    ax = V.axin(fig, X3, 0.47, W3, 1.12)
    ys, vals, cols, labs = [], [], [], []
    for g, (gname, k) in enumerate((("colonoscopy", ""), ("chest X-ray", "Q"), ("breast ultrasound", "B"))):
        base = (2 - g) * 1.9
        ax.text(0, base + 1.42, gname, fontsize=FS, color=INK, va="center", ha="left")
        for dy, arm, col in ((0.88, "R3", SIZEONLY), (0.3, "R2", IMAGE)):
            ys.append(base + dy); vals.append(v[k + arm][0]); cols.append(col); labs.append(v[k + arm][1] + "%")
    hbars(ax, ys, vals, cols, labs, 130, None, h=0.47)
    ax.axis("off")
    ax.set_ylim(-0.05, 2 * 1.9 + 1.62)
    ftext(fig, X3, 0.45, "share of the text gain kept", va="top", color=GREY)
    ftext(fig, X3, 0.32, "\u25A0", va="top", color=SIZEONLY)
    ftext(fig, X3 + 0.10, 0.32, "trained on extent only", va="top", color=INK)
    ftext(fig, X3, 0.17, "\u25A0", va="top", color=IMAGE)
    ftext(fig, X3 + 0.10, 0.17, "trained without extent", va="top", color=INK)

    # ---- 4  a caption-only score detects it
    heading(fig, X4 + 0.07, TOP, "4", "Captions alone\npredict area")
    AX4, AW4 = X4 + 0.70, 0.29
    ax = V.axin(fig, AX4, 0.44, AW4, 1.04)
    rc = v["rcap"]
    ys = np.arange(len(rc))[::-1]
    for y, (lab, r, s) in zip(ys, rc):
        ax.plot([0, r], [y, y], color=MASK, lw=0.8, alpha=0.5, solid_capstyle="butt")
        ax.scatter(r, y, s=10, color=MASK, zorder=3, lw=0)
        ax.text(-0.08, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1); ax.set_xticks([0, 1]); ax.tick_params(labelsize=FS, length=2, pad=1)
    ax.set_ylim(-0.6, len(rc) - 0.4)
    ftext(fig, AX4 + AW4, 0.25, "R\u00b2 of lesion area\nfrom the test caption", va="top", ha="right", color=GREY,
          linespacing=1.05)

    for xa, xb in ((X1 + W1 + 0.01, X2 - 0.03), (X2 + W2 + 0.01, X3 - 0.03), (X3 + W3 + 0.01, X4 - 0.02)):
        arrow(fig, xa, xb, YA)

    for d in (FIGS,):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "graphical_abstract.pdf", dpi=600)
        fig.savefig(d / "graphical_abstract.png", dpi=600)
        Image.open(d / "graphical_abstract.png").convert("RGB").save(d / "graphical_abstract.png", dpi=(600, 600))
        Image.open(d / "graphical_abstract.png").convert("RGB").resize(
            (round(GW * 300), round(GH * 300)), Image.LANCZOS).save(
            d / "graphical_abstract.tif", compression="tiff_lzw", dpi=(300, 300))
    plt.close(fig)
    im = Image.open(FIGS / "graphical_abstract.png")
    print("wrote graphical_abstract (pdf, png, tif) to paper/figs/;", "png", im.size,
          "tif", Image.open(FIGS / "graphical_abstract.tif").size)


if __name__ == "__main__":
    main()
