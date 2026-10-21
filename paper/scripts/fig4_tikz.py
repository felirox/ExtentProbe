"""Write paper/figs/fig_extentseg.tex (Fig. 4), the architecture figure.

(a) MedCLIPSeg as published, redrawn after the authors' own diagram: frozen text and image encoders
    whose layers exchange information through PVL adapters (outputs added back into both streams),
    a sentence token through an MLP and patch tokens through an upscaler, their dot product, and
    the mean over stochastic passes.
(b) ExtentSeg on the same drawing: the caption, word embedding and text encoder are replaced by a
    bank of extent tokens and twelve residual stages; an extent head estimates the extent from a
    first pass without extent information.
(c) The extent code, with the real soft target and the real estimate for the example image.

Reads the ExtentSeg map of the example image written by render_xs.py.

    python paper/scripts/fig4_tikz.py
"""
import json
from pathlib import Path

import numpy as np

from extentprobe.paths import MAPS, SCORES

ROOT = Path(__file__).resolve().parent.parent
EDGES = json.load(open(SCORES / "finegrained_bins_fine20.json"))["edges"]
Z = np.load(MAPS / "retrained/xs2f_s1/Kvasir/xs2_pred/cju2rqo702wpx0855fn7d5cxh.npz")
P_HAT, K_TRUE = Z["p_hat"].astype(float), int(Z["true_bin"])
AREA = 2.9   # true area of the example (% of image), from the reference mask

out = []
w = out.append

# ------------------------------------------------------------------ geometry of one lane
TY = 2.1                                  # text stream (image stream at y = 0)
L = [3.85, 5.45, 8.45, 9.55]              # layer boxes: 1, 2, 11, 12
A = [4.65, 6.25, 7.65]                    # adapters / additions: 1, 2, 10
DOTS = 6.95
CX0, CX1 = 3.3, 10.15                     # encoder containers
HX = 10.9                                 # heads column
# layer / stage labels stacked on two lines so that the 7-pt text fits the 0.7-cm boxes
LAYERS = [f"layer\\\\{k}" for k in (1, 2, 11, 12)]


def lane(y0, text_kind):
    """text_kind: 'bert' (MedCLIPSeg) or 'stages' (ExtentSeg)."""
    s = f"\\begin{{scope}}[shift={{(0,{y0})}}]\n"
    if text_kind == "bert":
        s += (f"\\draw[cont, fill=txtenc] ({CX0},{TY-0.45}) rectangle ({CX1},{TY+0.45});\n"
              f"\\node[lab, anchor=south west] at ({CX0},{TY+0.47}) {{text encoder $E_t$: 12 PubMedBERT layers\\fz}};\n")
        names, sty = LAYERS, "frz"
    else:
        s += (f"\\draw[cont, draw=okgreen!70!black, fill=okgreen!7] ({CX0},{TY-0.45}) rectangle ({CX1},{TY+0.45});\n"
              f"\\node[lab, anchor=south west, text=okgreen!50!black] at ({CX0},{TY+0.47}) "
              f"{{12 residual stages $\\mathbf T\\leftarrow\\mathbf T+\\mathrm{{Lin}}_\\ell(\\mathrm{{LN}}(\\mathbf T))$ in place of $E_t$\\fr}};\n")
        names, sty = [f"stage\\\\{k}" for k in (1, 2, 11, 12)], "trn"
    s += (f"\\draw[cont, fill=imgenc] ({CX0},-0.45) rectangle ({CX1},0.45);\n"
          f"\\node[lab, anchor=north west] at ({CX0},-0.47) {{image encoder $E_v$: 12 ViT-B/16 layers\\fz}};\n")
    for y, nm, st in ((TY, names, sty), (0, LAYERS, "frz")):
        for x, n in zip(L, nm):
            s += f"\\node[{st}, align=center, minimum width=0.7cm, minimum height=0.5cm] at ({x},{y}) {{{n}}};\n"
        s += f"\\node at ({DOTS},{y}) {{$\\cdots$}};\n"
        for x in A:
            s += f"\\node[plus] (p{x}{y}) at ({x},{y}) {{}};\n"
        # stream arrows
        seq = [L[0], A[0], L[1], A[1], DOTS, A[2], L[2], L[3]]
        half = {L[0]: .35, L[1]: .35, L[2]: .35, L[3]: .35, A[0]: .12, A[1]: .12, A[2]: .12, DOTS: .22}
        for a, b in zip(seq[:-1], seq[1:]):
            s += f"\\draw[flow] ({a+half[a]},{y}) -- ({b-half[b]},{y});\n"
    for x in A:
        s += (f"\\node[adp] at ({x},{TY/2}) {{PVL}};\n"
              f"\\draw[flow] ({x-0.27},{TY}) -- ({x-0.27},{TY/2+0.25});\n"     # T^(l) down
              f"\\draw[flow] ({x},{TY/2+0.25}) -- ({x},{TY-0.12});\n"           # T-hat up into +
              f"\\draw[flow] ({x-0.27},0) -- ({x-0.27},{TY/2-0.25});\n"         # V^(l) up
              f"\\draw[flow] ({x},{TY/2-0.25}) -- ({x},0.12);\n")               # V-hat down into +
    s += f"\\node[lab, text=okgreen!55!black, align=center] at (9.0,{TY/2}) {{10 PVL\\\\adapters\\fr}};\n"
    # heads
    tok = "sentence token" if text_kind == "bert" else "mean token"
    s += (f"\\draw[flow] ({L[3]+.35},{TY}) -- ({HX},{TY}) -- ({HX},{TY/2+0.73});\n"
          f"\\draw[flow] ({L[3]+.35},0) -- ({HX},0) -- ({HX},{TY/2-0.73});\n"
          f"\\node[lab, anchor=west] at ({HX+0.1},{TY}) {{{tok}}};\n"
          f"\\node[lab, anchor=west] at ({HX+0.1},0) {{patch tokens}};\n"
          f"\\node[head] (mlp) at ({HX},{TY/2+0.55}) {{MLP $\\phi$\\fr}};\n"
          f"\\node[head] (ups) at ({HX},{TY/2-0.55}) {{upscale $\\psi$\\fr}};\n"
          f"\\node[dotp] (dp) at ({HX},{TY/2}) {{}};\n"
          f"\\draw[flow] (mlp.south) -- (dp.north); \\draw[flow] (ups.north) -- (dp.south);\n"
          f"\\node[box, text width=1.45cm] (mc) at (12.55,{TY/2}) {{mean of 30 stochastic passes}};\n"
          f"\\draw[flow] (dp.east) -- (mc.west);\n")
    return s


def bars(x0, y0, vals, width, gap, h, style):
    s = ""
    for k, v in enumerate(vals):
        if v > 0.004:
            s += f"\\draw[{style}] ({x0 + k * gap:.3f},{y0}) rectangle ++({width},{v * h:.3f});\n"
    return s


# ------------------------------------------------------------------ document
w(r"""% Fig. 4, written by scripts/fig4_tikz.py -- edit the generator, not this file.
\definecolor{predc}{RGB}{0,229,255}\definecolor{prede}{RGB}{0,180,205}\definecolor{refc}{RGB}{255,214,0}
\definecolor{txtenc}{HTML}{EFEBF7}\definecolor{imgenc}{HTML}{EAF3EE}
\begin{tikzpicture}[x=1cm, y=1cm, font=\sffamily\scriptsize, line width=0.45pt,
  >={Stealth[length=1.4mm, width=1.1mm]},
  cont/.style={draw=black!35, rounded corners=3pt},
  frz/.style={draw=black!45, fill=white, rounded corners=1pt, inner sep=1pt, font=\sffamily\fontsize{7}{8}\selectfont},
  trn/.style={draw=okgreen!80!black, fill=okgreen!14, rounded corners=1pt, inner sep=1pt, font=\sffamily\fontsize{7}{8}\selectfont},
  adp/.style={draw=okgreen!80!black, fill=okgreen!28, rounded corners=2pt, minimum width=0.62cm, minimum height=0.5cm,
              font=\sffamily\fontsize{7}{8}\selectfont\bfseries},
  plus/.style={circle, draw=black!75, fill=white, inner sep=0pt, minimum size=0.24cm, path picture={
    \draw[black!75] (path picture bounding box.west) -- (path picture bounding box.east)
                    (path picture bounding box.north) -- (path picture bounding box.south);}},
  dotp/.style={circle, draw=black!75, fill=white, inner sep=0pt, minimum size=0.24cm, path picture={
    \fill[black!75] (path picture bounding box.center) circle (0.035);}},
  head/.style={draw=okgreen!80!black, fill=okgreen!10, rounded corners=1.5pt, inner sep=2pt, minimum height=0.36cm},
  box/.style={draw=black!55, fill=white, rounded corners=1.5pt, align=center, inner sep=2.5pt},
  lab/.style={font=\sffamily\scriptsize, text=black!70},
  flow/.style={->, black!75},
  est/.style={draw=img!85, fill=img!6},
  emb/.style={draw=black!45, fill=black!5, rounded corners=1pt, minimum width=0.36cm, minimum height=1.05cm},
  ]
\def\fz{\,\textcolor{black!55}{\faSnowflake[regular]}}
\def\fr{\,\textcolor{okgreen!85!black}{\faFire}}
""")

# ---------------- (a)
YA = 5.4
w(f"\\node[anchor=west, font=\\sffamily\\small\\bfseries] at (-0.1,{YA+3.25}) {{(a)}};\n"
  f"\\node[anchor=west, font=\\sffamily\\small] at (0.38,{YA+3.25}) "
  f"{{MedCLIPSeg, as published (redrawn after Koleilat et al., 2026): the caption is written from the reference mask}};\n")
w(lane(YA, "bert"))
w(f"""\\node[box, draw=leak, fill=leak!6, text width=2.05cm] (cap) at (1.2,{TY})
  {{``one \\textcolor{{leak}}{{\\textbf{{small}}}} pink circle polyp, located in right of the image''}};
\\node[lab, text=leak, anchor=north] at (cap.south) {{written from the mask}};
\\node[emb] (we) at (2.72,{TY}) {{}}; \\node[rotate=90, font=\\sffamily\\fontsize{{7}}{{8}}\\selectfont] at (2.72,{TY}) {{word embed.\\fz}};
\\draw[flow] (cap.east) -- (we.west); \\draw[flow] (we.east) -- ({CX0},{TY});
\\node (img) at (1.2,0) {{\\includegraphics[width=1.15cm]{{thumb4_image.png}}}};
\\node[emb] (pe) at (2.72,0) {{}}; \\node[rotate=90, font=\\sffamily\\fontsize{{7}}{{8}}\\selectfont] at (2.72,0) {{patch embed.\\fz}};
\\draw[flow] (img.east) -- (pe.west); \\draw[flow] (pe.east) -- ({CX0},0);
\\node (pa) at (14.35,{TY/2}) {{\\includegraphics[width=1.25cm]{{thumb4_published.png}}}};
\\draw[flow] (mc.east) -- (pa.west); \\node[lab, anchor=north] at (pa.south) {{prediction}};
\\end{{scope}}
""")
w(f"\\draw[black!18, line width=0.4pt] (-0.1,{YA-1.12}) -- (17.4,{YA-1.12});\n")

# ---------------- (b)
w(f"\\node[anchor=west, font=\\sffamily\\small\\bfseries] at (-0.1,3.98) {{(b)}};\n"
  f"\\node[anchor=west, font=\\sffamily\\small] at (0.38,3.98) "
  f"{{ExtentSeg: the caption branch is replaced by an extent estimated from the image}};\n")
w(lane(0, "stages"))
tok = "".join(f"\\draw[est, fill=img!16, rounded corners=0.4pt] ({1.62 + 0.15 * k:.2f},{TY-0.17}) rectangle ++(0.11,0.34);\n"
              for k in range(8))
w(tok)
w(f"""\\node[lab, anchor=north, align=center] at (2.17,{TY-0.22}) {{8 extent tokens\\\\$\\mathbf T(\\mathbf p)=\\mathbf B+\\mathbf 1_M\\mathbf p^{{\\top}}\\mathbf E$}};
\\draw[flow] (2.83,{TY}) -- ({CX0},{TY});
\\node (img2) at (1.2,0) {{\\includegraphics[width=1.15cm]{{thumb4_image.png}}}};
\\node[emb] (pe2) at (2.72,0) {{}}; \\node[rotate=90, font=\\sffamily\\fontsize{{7}}{{8}}\\selectfont] at (2.72,0) {{patch embed.\\fz}};
\\draw[flow] (img2.east) -- (pe2.west); \\draw[flow] (pe2.east) -- ({CX0},0);
\\node (pb) at (14.35,{TY/2}) {{\\includegraphics[width=1.25cm]{{thumb4_extentseg.png}}}};
\\draw[flow] (mc.east) -- (pb.west); \\node[lab, anchor=north] at (pb.south) {{prediction}};
\\node[box, est, align=left, anchor=west] (sel) at (0.0,3.18) {{condition on $\\mathbf p=\\hat{{\\mathbf p}}(x)$ at test\\\\(in training, see (c))}};
\\draw[flow, img!85] (2.17,3.18 |- sel.south) -- (2.17,{TY+0.2});
\\node[box, est, minimum height=0.5cm] (eh) at (14.35,3.18) {{extent head\\fr}};
\\draw[img!85, line width=0.6pt, dash pattern=on 2.5pt off 1.5pt, ->] (10.6,0) -- (10.6,-0.95) -- (15.55,-0.95) -- (15.55,3.18) -- (eh.east);
\\node[lab, text=img!90!black, anchor=north east] at (15.55,-0.98) {{pass 1 with $\\mathbf p=\\mathbf u$ (no extent): class and mean patch token}};
""")
hx = 11.35
w(f"\\begin{{scope}}[shift={{({hx},2.98)}}]\n" + bars(0, 0, P_HAT, 0.05, 0.062, 1.05, "draw=none, fill=img!75")
  + "\\draw[black!55] (-0.03,0) -- (1.26,0);\n"
    "\\node[lab, anchor=north] at (0.62,-0.01) {$\\hat{\\mathbf p}(x)$ over 20 extent bins};\n\\end{scope}\n")
w(f"\\draw[flow, img!85] (eh.west) -- ({hx+1.33},3.18);\n\\draw[flow, img!85] ({hx-0.07},3.18) -- (sel.east);\n"
  f"\\node[lab, text=img!90!black, anchor=south] at (7.0,3.2) {{pass 2: segment with the tokens built from $\\mathbf p$}};\n" + "\\end{scope}\n")

# ---------------- (c) the extent code
YC = -1.62
q = np.exp(-0.5 * ((np.arange(20) - K_TRUE) / 1.0) ** 2); q /= q.sum()
X0, G, H = 0.55, 0.36, 3.4
base = YC - 2.1
w(f"\\draw[black!18, line width=0.4pt] (-0.1,{YC+0.25}) -- (17.4,{YC+0.25});\n"
  f"\\node[anchor=west, font=\\sffamily\\small\\bfseries] at (-0.1,{YC}) {{(c)}};\n"
  f"\\node[anchor=west, font=\\sffamily\\small] at (0.38,{YC}) {{The extent code, for the image above}};\n")
w(bars(X0 + 0.04, base, q, 0.13, G, H, "draw=none, fill=leak!70"))
w(bars(X0 + 0.19, base, P_HAT, 0.13, G, H, "draw=none, fill=img!80"))
w(f"\\draw[black!60] ({X0},{base}) -- ({X0 + 20 * G},{base});\n")
for j in range(21):
    w(f"\\draw[black!45] ({X0 + j * G:.2f},{base}) -- ++(0,-0.06);\n")
for j in (1, 5, 10, 15, 19):
    w(f"\\node[lab, anchor=north, font=\\sffamily\\scriptsize] at ({X0 + j * G:.2f},{base-0.06}) {{{EDGES[j-1]*100:.1f}}};\n")
w(f"\\node[lab, anchor=north] at ({X0 + 10 * G:.2f},{base-0.3}) "
  f"{{lesion area (\\% of image); 20 bins at the quantiles of the training areas}};\n")
xt = X0 + (K_TRUE + (np.log(AREA) - np.log(EDGES[K_TRUE-1]*100)) / (np.log(EDGES[K_TRUE]*100) - np.log(EDGES[K_TRUE-1]*100))) * G
w(f"\\fill[leak] ({xt:.2f},{base-0.02}) -- ++(-0.07,-0.13) -- ++(0.14,0) -- cycle;\n")
w(f"\\node[lab, text=leak, anchor=west] at ({X0 + 5.6 * G:.2f},{base+1.05}) {{true area {AREA:.1f}\\,\\%, from the mask: soft target $\\tilde{{\\mathbf q}}(k)$}};\n"
  f"\\fill[leak!70] ({X0 + 5.15 * G:.2f},{base+1.0}) rectangle ++(0.13,0.1);\n"
  f"\\node[lab, text=img!90!black, anchor=west] at ({X0 + 5.6 * G:.2f},{base+0.7}) {{estimate $\\hat{{\\mathbf p}}(x)$ of the extent head, from the image}};\n"
  f"\\fill[img!80] ({X0 + 5.15 * G:.2f},{base+0.65}) rectangle ++(0.13,0.1);\n")
w(f"""\\node[lab, anchor=north west, align=left, text width=9.3cm] at (8.1,{YC-0.28}) {{%
\\textbf{{Training.}} The extent head is fitted to the soft target, $\\mathrm{{CE}}(\\tilde{{\\mathbf q}}(k),\\hat{{\\mathbf p}})$.
The tokens are built from $\\mathbf p=\\tilde{{\\mathbf q}}(k)$ in 45\\,\\% of the samples, from the stopped-gradient
estimate $\\mathrm{{sg}}[\\hat{{\\mathbf p}}]$ in 45\\,\\% and from the uniform $\\mathbf u$ in 10\\,\\%, so the model learns
to follow a true extent, to use its own estimate and to work without one. On samples conditioned on the true
extent an area loss $(\\log\\bar m-\\log\\bar a)^2$ ties the predicted area to that extent.\\\\[3pt]
\\textbf{{Test.}} $\\mathbf p=\\hat{{\\mathbf p}}(x)$: no caption and nothing derived from the mask.}};
""")

# ---------------- key
YK = YC - 3.05
w(f"""\\begin{{scope}}[shift={{(0.0,{YK})}}, every node/.style={{lab, anchor=west, inner xsep=2pt}}]
\\draw[black!45, fill=white] (0,-0.1) rectangle ++(0.3,0.2); \\node (k1) at (0.32,0) {{frozen\\fz}};
\\draw[okgreen!80!black, fill=okgreen!14] ([xshift=6pt]k1.east) ++(0,-0.1) rectangle ++(0.3,0.2);
\\node (k2) at ([xshift=6pt+0.32cm]k1.east) {{trained\\fr}};
\\node[plus, minimum size=0.2cm] at ([xshift=6pt+0.1cm]k2.east) {{}}; \\node (k3) at ([xshift=6pt+0.28cm]k2.east) {{addition}};
\\node[dotp, minimum size=0.2cm] at ([xshift=6pt+0.1cm]k3.east) {{}}; \\node (k4) at ([xshift=6pt+0.28cm]k3.east) {{dot product}};
\\draw[leak, fill=leak!6] ([xshift=6pt]k4.east) ++(0,-0.1) rectangle ++(0.3,0.2);
\\node (k5) at ([xshift=6pt+0.32cm]k4.east) {{from the mask}};
\\draw[img!85, fill=img!6] ([xshift=6pt]k5.east) ++(0,-0.1) rectangle ++(0.3,0.2);
\\node (k6) at ([xshift=6pt+0.32cm]k5.east) {{from the image}};
\\draw[draw=prede, line width=0.8pt, fill=predc, fill opacity=0.45] ([xshift=6pt]k6.east) ++(0,-0.1) rectangle ++(0.3,0.2);
\\node (k7) at ([xshift=6pt+0.32cm]k6.east) {{model prediction}};
\\draw[black!80, line width=1.8pt] ([xshift=6pt]k7.east) -- ++(0.3,0);
\\draw[refc, line width=0.8pt] ([xshift=6pt]k7.east) -- ++(0.3,0);
\\node at ([xshift=6pt+0.32cm]k7.east) {{reference mask}};
\\end{{scope}}
\\end{{tikzpicture}}
""")

(ROOT / "figs/fig_extentseg.tex").write_text("".join(out))
print("wrote figs/fig_extentseg.tex")
