"""Fig. 2: how a benchmark caption is written.

    python paper/scripts/fig2_v3.py

(a) One CVC-ColonDB test image and its caption. Each word that the template fills in is tinted by its source
and joined to a card that shows how it was obtained: count, size and location measured on the reference mask;
colour and shape answered from the image by visual-question-answering queries (Poudel et al. 2024).
(b) The size word against the true area for every single-lesion caption, each word's band shaded.

Writes the image assets and panel (b) with matplotlib, panel (a) as TikZ (figs/fig_generation.tex), and
compiles figs/fig_generation_standalone.tex into figs/fig_generation.pdf with Tectonic.
"""
from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from plots import INK, MASK, MASK_L, advance                  # noqa: E402
from viz import REF, gt, image, thick_boundary                  # noqa: E402

PAPER = Path(__file__).resolve().parent.parent
FIGS = PAPER / "figs"
TECTONIC = os.environ.get("TECTONIC", "tectonic")
T, N = "ColonDB", "11.png"
S = 448                                    # side of the rendered image (px)
CM = 2.54
GREY = "#6b6b6b"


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


def png(a, name):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(FIGS / name)
    return name


# ---------------------------------------------------------------- image assets
def assets():
    im = image(T, N, side=S)
    g = cv2.resize(gt(T, N).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
    yy, xx = np.nonzero(g)
    cy, cx = yy.mean(), xx.mean()
    shown = im.copy()
    shown[thick_boundary(g, 2)] = REF
    png(shown, "fig2_image.png")
    # count: the connected region of the mask, cropped square around it
    y0, y1, x0, x1 = yy.min(), yy.max(), xx.min(), xx.max()
    side = int(max(y1 - y0, x1 - x0) * 1.35)
    gp = np.pad(g, side)
    sy = int((y0 + y1) / 2 - side / 2) + side; sx = int((x0 + x1) / 2 - side / 2) + side
    m = gp[sy:sy + side, sx:sx + side]
    rgba = np.zeros(m.shape + (4,), np.uint8)
    rgba[m] = [int(MASK[i:i + 2], 16) for i in (1, 3, 5)] + [255]
    Image.fromarray(rgba).save(FIGS / "fig2_count.png")
    mc = np.nonzero(m)
    count_xy = (mc[1].mean() / side, 1 - mc[0].mean() / side)
    # colour and shape: the polyp in the image, cropped square inside the endoscope's field of view
    fov = im.max(axis=2) > 0.08
    r = int(cy); cols = np.nonzero(fov[r])[0]; xr = cols.max() - 4 if cols.size else S
    vs = int(max(y1 - y0, x1 - x0) + 80)
    vx = int(min(max(0, cx - vs / 2), xr - vs)); vy = int(min(max(0, cy - vs / 2), S - vs))
    png(im[vy:vy + vs, vx:vx + vs], "fig2_crop.png")
    # location: the whole mask in light grey, for the 3 x 3 grid
    grid = np.ones((S, S, 3)); grid[g] = [0.80, 0.80, 0.80]
    png(grid, "fig2_mask.png")
    return dict(area=g.mean() * 100, cxy=(cx / S, 1 - cy / S), cell=(int(cx // (S / 3)), int(cy // (S / 3))),
                count_xy=count_xy)


# ---------------------------------------------------------------- panel (b), matplotlib
def panel_b(w_in, h_in):
    d = size_frame()
    fig = plt.figure(figsize=(w_in, h_in), layout=None)
    ax = fig.add_axes([0.25, 0.2, 0.68, 0.70])
    rs = np.random.default_rng(0)
    bands = {"small": (0.1, 8), "medium": (8, 30), "large": (30, 100)}
    for i, w in enumerate(("small", "medium", "large")):
        lo, hi = bands[w]
        ax.add_patch(Rectangle((lo, i - 0.4), hi - lo, 0.8, fc=MASK_L, alpha=0.35, ec="none", zorder=0))
        v = d[d.w == w].area.values * 100
        ax.scatter(v, i + rs.uniform(-0.3, 0.3, len(v)), s=1.2, color="#3a3a3a", alpha=0.35, lw=0, zorder=2)
    for th in (8, 30):
        ax.axvline(th, color=MASK, lw=0.7, zorder=1)
        ax.text(th, 2.62, f"{th}%", color=MASK, fontsize=6.6, ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_xlim(0.1, 100)
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.tick_params(labelsize=6.8, length=2)
    ns = [int((d.w == w).sum()) for w in ("small", "medium", "large")]
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([f"{w}\n(n = {k})" for w, k in zip(("small", "medium", "large"), ns)], fontsize=6.8, linespacing=1.0)
    ax.set_ylim(-0.55, 2.55)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("lesion area (% of image)", fontsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ok = int(((d.w == "small") & (d.area < .08) | (d.w == "medium") & (d.area >= .08) & (d.area <= .3)
              | (d.w == "large") & (d.area > .3)).sum())
    ax.text(0.13, 2.0, f"{ok} of {len(d)}\nin their band", fontsize=6.8, color=GREY, va="center", ha="left",
            linespacing=1.1)
    fig.savefig(FIGS / "fig_generation_b.pdf", transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------- panel (a), TikZ
def tikz(a, B_X, B_W, B_H):
    FS = 9.0                                         # caption size (pt), \small
    pt = lambda v: v / 72 * CM                       # points -> cm
    words = [("\u201cone", "m"), ("medium", "m"), ("white", "v"), ("circle", "v"), ("polyp, located in", ""),
             ("right", "m"), ("of the image\u201d", "")]
    sp = pt(advance(" ", FS, italic=True) * 72)
    X0, YC = 4.05, 4.62                              # caption start (cm), baseline
    group = [0, 1, 2, 2, None, 3, None]              # tint group of each word (None: template text)
    xs = []
    x = X0
    for k, (wd, src) in enumerate(words):
        wdt = pt(advance(wd, FS, bold=bool(src), italic=True) * 72)
        xs.append((x, x + wdt))
        nxt = group[k + 1] if k + 1 < len(words) else None
        wide = group[k] != nxt and (group[k] is not None or nxt is not None)
        x += wdt + sp * (2.0 if wide else 1.0)        # wider gaps where two tints (or a tint and text) meet
    # one card per filled slot; "white circle" share the VQA card
    slots = [([0], "m"), ([1], "m"), ([2, 3], "v"), ([5], "m")]
    centre = [(xs[i[0]][0] + xs[i[-1]][1]) / 2 for i, _ in slots]
    CW, CH, CY0 = 1.78, 1.62, 1.22                   # card width, height, bottom (cm)
    lo, hi, gap = X0 + CW / 2, 12.35 - CW / 2, 0.3
    cc = list(centre)
    for _ in range(60):                              # push cards apart until they no longer overlap
        for i in range(1, len(cc)):
            if cc[i] - cc[i - 1] < CW + gap:
                dlt = (CW + gap - (cc[i] - cc[i - 1])) / 2; cc[i - 1] -= dlt; cc[i] += dlt
        sh = max(0, lo - cc[0]) - max(0, cc[-1] - hi); cc = [v + sh for v in cc]
    # link heights: a link whose card lies right of its word rises above the links to its left (and the
    # mirror for left-shifted links), so that no horizontal run crosses another link
    tw = [(xs[i[0]][0] + xs[i[-1]][1]) / 2 for i, _ in slots]
    span = [(min(cc[k], tw[k]), max(cc[k], tw[k])) for k in range(len(slots))]
    rank = [0] * len(slots)
    for k in range(1, len(slots)):                   # rightward links: climb over an overlapping left neighbour
        if cc[k] >= tw[k] and cc[k - 1] >= tw[k - 1] and span[k][0] < span[k - 1][1]:
            rank[k] = rank[k - 1] + 1
    for k in reversed(range(len(slots) - 1)):        # leftward links: the mirror image
        if cc[k] < tw[k] and cc[k + 1] < tw[k + 1] and span[k][1] > span[k + 1][0]:
            rank[k] = rank[k + 1] + 1
    LEV = [0.32 + 0.3 * r for r in rank]
    out = []
    w = out.append
    w("% Fig. 2, written by scripts/fig2_v3.py -- edit the generator, not this file.\n")
    w("\\begin{tikzpicture}[x=1cm, y=1cm, font=\\footnotesize, line width=0.5pt,\n"
      "  >={Stealth[length=1.4mm, width=1.1mm]},\n"
      "  card/.style={draw=#1, line width=0.8pt, rounded corners=2pt, minimum width=%.2fcm, minimum height=%.2fcm, inner sep=0pt},\n"
      "  lab/.style={text=#1, anchor=north, inner sep=1pt},\n"
      "  link/.style={draw=#1, line width=0.6pt, ->, rounded corners=1.5pt}]\n" % (CW, CH))
    # titles
    w("\\node[anchor=north west, inner sep=0pt] at (0,5.55) {\\textbf{(a)}\\hspace{0.8em}how a caption is written};\n")
    w(f"\\node[anchor=north west, inner sep=0pt] at ({B_X - 0.1:.2f},5.55) {{\\textbf{{(b)}}\\hspace{{0.8em}}size word against lesion area}};\n")
    # the image, reference mask outlined
    w("\\node[anchor=south west, inner sep=0pt] (img) at (0,0.92) {\\includegraphics[width=3.45cm]{fig2_image.png}};\n")
    # caption: template words in ink, filled slots tinted by source
    for k, ((wd, src), (x0, x1)) in enumerate(zip(words, xs)):
        txt = wd.replace("\u201c", "``").replace("\u201d", "''")
        if src:
            col = "msk" if src == "m" else "vqa"
            w(f"\\node[anchor=base west, inner sep=0pt, text={col}, font=\\small\\itshape\\bfseries] (w{k}) at ({x0:.3f},{YC}) {{{txt}}};\n")
        else:
            w(f"\\node[anchor=base west, inner sep=0pt, text=ink, font=\\small\\itshape] (w{k}) at ({x0:.3f},{YC}) {{{txt}}};\n")
    w("\\begin{scope}[on background layer]\n")
    for idx, src in slots:
        col = "msk" if src == "m" else "vqa"
        first = "w0" if idx[0] == 0 else f"w{idx[0]}"
        nodes = "".join(f"(w{i})" for i in idx)
        w(f"\\node[fit={nodes}, fill={col}!13, rounded corners=1.5pt, inner xsep=1.2pt, inner ysep=1.8pt] (t{idx[0]}) {{}};\n")
    w("\\end{scope}\n")
    # cards
    area = a["area"]
    names = ["count", "size", "vqa", "loc"]
    labels = ["1 region", f"area {area:.0f}\\%", "``colour?'' ``shape?''", "centroid cell"]
    for k, ((idx, src), xc) in enumerate(zip(slots, cc)):
        col = "msk" if src == "m" else "vqa"
        w(f"\\node[card={col}] ({names[k]}) at ({xc:.3f},{CY0 + CH / 2:.3f}) {{}};\n")
        w(f"\\node[lab={col}] at ({names[k]}.south) [yshift=-1.5pt] {{{labels[k]}}};\n")
        # link: card top -> up -> across -> up into the tinted word
        tx = (xs[idx[0]][0] + xs[idx[-1]][1]) / 2
        ylev = CY0 + CH + LEV[k]
        w(f"\\draw[link={col}] ({names[k]}.north) -- ({xc:.3f},{ylev:.3f}) -- ({tx:.3f},{ylev:.3f}) -- ({tx:.3f},0 |- t{idx[0]}.south);\n")
    # card contents
    s_ = CH - 0.22                                   # picture side inside a card
    cx0 = cc[0]
    w(f"\\node[inner sep=0pt] (cnt) at (count.center) {{\\includegraphics[width={s_:.2f}cm]{{fig2_count.png}}}};\n")
    px, py = a["count_xy"]
    w(f"\\node[text=white, font=\\bfseries\\small] at ([shift={{({(px - 0.5) * s_:.3f},{(py - 0.5) * s_:.3f})}}]cnt.center) {{1}};\n")
    # size: three equal bands, cut at 8% and 30%; marker by log area within its band
    bw, bh = CW - 0.36, 0.34
    bx0, by0 = cc[1] - bw / 2, CY0 + CH / 2 - 0.02
    bands = [(0.1, 8, "S"), (8, 30, "M"), (30, 100, "L")]
    for i, (blo, bhi, lt) in enumerate(bands):
        on = blo <= area < bhi
        x_ = bx0 + i * bw / 3
        w(f"\\draw[draw=black!40, line width=0.4pt, fill={'msk!35' if on else 'black!4'}] ({x_:.3f},{by0:.3f}) rectangle ++({bw / 3:.3f},{bh:.3f});\n")
        w(f"\\node[text={'msk' if on else 'black!55'}, anchor=north, inner sep=1pt{', font=\\bfseries' if on else ''}] at ({x_ + bw / 6:.3f},{by0 - 0.06:.3f}) {{{lt}}};\n")
    i = next(j for j, b in enumerate(bands) if b[0] <= area < b[1])
    mx = bx0 + (i + (np.log10(area) - np.log10(bands[i][0])) / (np.log10(bands[i][1]) - np.log10(bands[i][0]))) * bw / 3
    w(f"\\draw[ink, line width=1.1pt] ({mx:.3f},{by0 - 0.03:.3f}) -- ({mx:.3f},{by0 + bh + 0.03:.3f});\n")
    w(f"\\fill[ink] ({mx:.3f},{by0 + bh + 0.06:.3f}) -- ++(-0.07,0.13) -- ++(0.14,0) -- cycle;\n")
    # VQA: the polyp in the image fills the card
    w(f"\\begin{{scope}}\\clip[rounded corners=2pt] ([shift={{(0.03,0.03)}}]vqa.south west) rectangle ([shift={{(-0.03,-0.03)}}]vqa.north east);\n"
      f"\\node[inner sep=0pt] at (vqa.center) {{\\includegraphics[width={CW:.2f}cm]{{fig2_crop.png}}}};\\end{{scope}}\n"
      f"\\draw[vqa, line width=0.8pt, rounded corners=2pt] (vqa.south west) rectangle (vqa.north east);\n")
    # location: the mask on a 3 x 3 grid, centroid marked, its cell shaded
    gx0, gy0 = cc[3] - s_ / 2, CY0 + 0.11
    w(f"\\node[inner sep=0pt, anchor=south west] at ({gx0:.3f},{gy0:.3f}) {{\\includegraphics[width={s_:.2f}cm]{{fig2_mask.png}}}};\n")
    col_c, row_c = a["cell"]
    w(f"\\fill[msk, opacity=0.22] ({gx0 + col_c * s_ / 3:.3f},{gy0 + (2 - row_c) * s_ / 3:.3f}) rectangle ++({s_ / 3:.3f},{s_ / 3:.3f});\n")
    for q in (1, 2):
        w(f"\\draw[black!45, line width=0.4pt] ({gx0 + q * s_ / 3:.3f},{gy0:.3f}) -- ++(0,{s_:.3f});\n"
          f"\\draw[black!45, line width=0.4pt] ({gx0:.3f},{gy0 + q * s_ / 3:.3f}) -- ++({s_:.3f},0);\n")
    ccx, ccy = a["cxy"]
    w(f"\\draw[ink, line width=1pt] ({gx0 + ccx * s_ - 0.11:.3f},{gy0 + ccy * s_:.3f}) -- ++(0.22,0) "
      f"({gx0 + ccx * s_:.3f},{gy0 + ccy * s_ - 0.11:.3f}) -- ++(0,0.22);\n")
    # key, bottom, in the same faint frame as every other key
    w("\\begin{scope}[shift={(2.05,0.28)}]\n")
    w("\\fill[msk] (0,-0.09) rectangle ++(0.18,0.18); \\node[anchor=west, inner sep=2pt] (k1) at (0.2,0) {measured on the reference mask};\n"
      "\\fill[vqa] ([xshift=12pt]k1.east) ++(0,-0.09) rectangle ++(0.18,0.18);\n"
      "\\node[anchor=west, inner sep=2pt] (k2) at ([xshift=12pt+0.2cm]k1.east) {answered from the image by a VQA model};\n"
      "\\coordinate (k0) at (-0.02,0);\n"
      "\\node[draw=black!20, rounded corners=2.5pt, line width=0.4pt, inner xsep=4pt, inner ysep=2pt, fit=(k0)(k1)(k2)] {};\n"
      "\\end{scope}\n")
    # panel (b)
    w(f"\\node[anchor=south west, inner sep=0pt] at ({B_X:.2f},0.05) {{\\includegraphics[width={B_W:.2f}cm,height={B_H:.2f}cm]{{fig_generation_b.pdf}}}};\n")
    w("\\end{tikzpicture}\n")
    (FIGS / "fig_generation.tex").write_text("".join(out))


WRAPPER = r"""% Standalone wrapper for Fig. 2, written by scripts/fig2_v3.py.
\documentclass[border=1mm]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,fit,backgrounds}
\definecolor{msk}{HTML}{D55E00}
\definecolor{vqa}{HTML}{0072B2}
\definecolor{ink}{HTML}{222222}
\pagestyle{empty}
\begin{document}
\noindent\input{fig_generation.tex}
\end{document}
"""


def main():
    a = assets()
    B_X, B_W, B_H = 12.95, 5.2, 4.95
    panel_b(B_W / CM, B_H / CM)
    tikz(a, B_X, B_W, B_H)
    (FIGS / "fig_generation_standalone.tex").write_text(WRAPPER)
    subprocess.run([TECTONIC, "-X", "compile", str(FIGS / "fig_generation_standalone.tex")], check=True,
                   capture_output=True)
    (FIGS / "fig_generation_standalone.pdf").replace(FIGS / "fig_generation.pdf")
    print("wrote figs/fig_generation.pdf")


if __name__ == "__main__":
    main()
