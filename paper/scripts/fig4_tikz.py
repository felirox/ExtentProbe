"""Write paper/figs/fig_extentseg.tex (Fig. 4), the ExtentSeg architecture.

ExtentSeg keeps MedCLIPSeg's frozen image encoder and PVL adapters and replaces the caption branch with a
bank of extent tokens and twelve trained residual stages. A first pass with the uniform extent feeds an
extent head; its estimate builds the tokens of the second pass, which segments.

Reads the ExtentSeg map of the example image written by render_xs.py.

    python paper/scripts/fig4_tikz.py
"""
import json
from pathlib import Path

import numpy as np

from extentprobe.paths import MAPS

ROOT = Path(__file__).resolve().parent.parent
Z = np.load(MAPS / "retrained/xs2f_s1/ClinicDB/xs2_pred/64.npz")
P_HAT = Z["p_hat"].astype(float)

out = []
w = out.append

TY, PY = 2.3, 1.15                        # token lane, adapter row (image lane at y = 0)
LX = [4.15, 5.75, 9.05, 10.35]            # layer / stage boxes 1, 2, 11, 12
AX = [4.95, 6.55, 8.25]                   # adapters 1, 2, 10 (centres)
D = 0.17                                  # tap and return offsets from an adapter's centre
DOTS = 7.4
C0, C1 = 3.5, 10.9                        # encoder containers
HX = 11.75                                # heads column

w(r"""% Fig. 4, written by scripts/fig4_tikz.py -- edit the generator, not this file.
\definecolor{predc}{RGB}{0,229,255}\definecolor{prede}{RGB}{0,180,205}\definecolor{refc}{RGB}{255,214,0}
\begin{tikzpicture}[x=1cm, y=1cm, font=\footnotesize, line width=0.5pt,
  >={Stealth[length=1.5mm, width=1.15mm]},
  cont/.style={draw=black!30, rounded corners=3pt},
  frz/.style={draw=black!50, fill=white, rounded corners=1.5pt, minimum width=0.62cm, minimum height=0.5cm, inner sep=0pt},
  trn/.style={draw=okgreen!80!black, fill=okgreen!16, rounded corners=1.5pt, minimum width=0.62cm, minimum height=0.5cm, inner sep=0pt},
  adp/.style={draw=okgreen!80!black, fill=okgreen!30, rounded corners=2pt, minimum width=0.78cm, minimum height=0.48cm, inner sep=0pt},
  plus/.style={circle, draw=black!75, fill=white, inner sep=0pt, minimum size=0.24cm, path picture={
    \draw[black!75] (path picture bounding box.west) -- (path picture bounding box.east)
                    (path picture bounding box.north) -- (path picture bounding box.south);}},
  dotp/.style={circle, draw=black!75, fill=white, inner sep=0pt, minimum size=0.26cm, path picture={
    \fill[black!75] (path picture bounding box.center) circle (0.035);}},
  head/.style={draw=okgreen!80!black, fill=okgreen!16, rounded corners=1.5pt, minimum width=1.05cm, minimum height=0.46cm, inner xsep=4pt, inner ysep=1pt},
  box/.style={draw=black!55, fill=white, rounded corners=1.5pt, align=center, inner sep=2.5pt},
  lab/.style={text=black!75},
  flow/.style={->, black!75},
  loop/.style={->, img!85, line width=0.65pt},
  ]
""")

# ---------------- encoder containers and their labels
w(f"\\draw[cont, fill=okgreen!6, draw=okgreen!55] ({C0},{TY-0.42}) rectangle ({C1},{TY+0.42});\n"
  f"\\node[lab, anchor=south west, inner sep=1pt] at ({C0},{TY+0.44}) {{12 trained residual stages}};\n"
  f"\\draw[cont, fill=black!4] ({C0},-0.42) rectangle ({C1},0.42);\n"
  f"\\node[lab, anchor=north west, inner sep=1pt] at ({C0},-0.44) {{frozen image encoder}};\n")

for y, sty in ((TY, "trn"), (0, "frz")):
    for x, k in zip(LX, (1, 2, 11, 12)):
        w(f"\\node[{sty}] at ({x},{y}) {{{k}}};\n")
    w(f"\\node at ({DOTS},{y}) {{$\\cdots$}};\n")
    for x in AX:
        w(f"\\node[plus] at ({x + D},{y}) {{}};\n")
    seq = [(LX[0], .31), (AX[0] + D, .12), (LX[1], .31), (AX[1] + D, .12), (DOTS, .25), (AX[2] + D, .12),
           (LX[2], .31), (LX[3], .31)]
    for (a, ha), (b, hb) in zip(seq[:-1], seq[1:]):
        w(f"\\draw[flow] ({a + ha},{y}) -- ({b - hb},{y});\n")

# ---------------- adapters: tap at centre - D, return at centre + D, so both arrows sit symmetrically
for x in AX:
    w(f"\\node[adp] (a{x}) at ({x},{PY}) {{PVL}};\n"
      f"\\draw[flow] ({x - D},{TY}) -- ({x - D},{PY + 0.24});\n"
      f"\\draw[flow] ({x + D},{PY + 0.24}) -- ({x + D},{TY - 0.12});\n"
      f"\\draw[flow] ({x - D},0) -- ({x - D},{PY - 0.24});\n"
      f"\\draw[flow] ({x + D},{PY - 0.24}) -- ({x + D},0.12);\n")
w(f"\\node at ({DOTS},{PY}) {{$\\cdots$}};\n"
  f"\\node[lab, anchor=west] at ({AX[2] + 0.5},{PY}) {{10 adapters}};\n")

# ---------------- inputs: image and extent tokens
w(f"""\\node (img) at (0.85,0) {{\\includegraphics[width=1.3cm]{{thumb4_image.png}}}};
\\node[frz, minimum width=0.95cm, align=center, font=\\scriptsize] (pe) at (2.5,0) {{patch\\\\[-1pt]embed}};
\\draw[flow] (img.east) -- (pe.west); \\draw[flow] (pe.east) -- ({C0},0);
""")
for k in range(8):
    w(f"\\draw[draw=img!85, fill=img!18, rounded corners=0.4pt] ({1.95 + 0.14 * k:.2f},{TY - 0.2}) rectangle ++(0.1,0.4);\n")
w(f"\\node[lab, anchor=north] at (2.48,{TY - 0.24}) {{$\\mathbf T(\\mathbf p)$}};\n"
  f"\\node[lab, anchor=east, align=right] at (1.85,{TY}) {{extent\\\\[-1pt]tokens}};\n"
  f"\\draw[flow] (3.08,{TY}) -- ({C0},{TY});\n")

# ---------------- heads, mean over passes, prediction
w(f"""\\draw[flow] ({LX[3] + .31},{TY}) -- ({HX},{TY}) -- ({HX},{PY + 0.79});
\\draw[flow] ({LX[3] + .31},0) -- ({HX},0) -- ({HX},{PY - 0.79});
\\node[head] (mlp) at ({HX},{PY + 0.56}) {{MLP}};
\\node[head] (ups) at ({HX},{PY - 0.56}) {{upsample}};
\\node[dotp] (dp) at ({HX},{PY}) {{}};
\\draw[flow] (mlp.south) -- (dp.north); \\draw[flow] (ups.north) -- (dp.south);
\\node[box, minimum height=0.5cm] (mc) at ({HX + 1.55},{PY}) {{mean of 30 passes}};
\\draw[flow] (dp.east) -- (mc.west);
\\node (pr) at ({HX + 3.75},{PY}) {{\\includegraphics[width=1.3cm]{{thumb4_extentseg.png}}}};
\\draw[flow] (mc.east) -- (pr.west);
""")

# ---------------- the extent loop: pass 1 (uniform extent) -> extent head -> estimate -> tokens of pass 2
YL = 3.55
w(f"""\\node[head, draw=img!85, fill=img!14] (eh) at ({HX + 3.75},{YL}) {{extent head}};
\\draw[loop, dash pattern=on 2.6pt off 1.6pt] ({C1 + 0.18},0) -- ({C1 + 0.18},-0.8) -- ({HX + 4.75},-0.8) -- ({HX + 4.75},{YL}) -- (eh.east);
\\node[lab, text=img!90!black, anchor=north] at ({HX + 2.0},-0.8) {{pass 1, $\\mathbf p=\\mathbf u$}};
""")
# the estimate p_hat(x): a small bar chart over the K extent bins, framed on the return path
BW, BH, BX = 1.55, 0.62, HX + 1.35            # chart box width, height, centre x (cm)
bx0, by0 = BX - BW / 2, YL - BH / 2
w(f"\\draw[loop] (eh.west) -- ({bx0 + BW:.3f},{YL});\n"
  f"\\draw[loop] ({bx0:.3f},{YL}) -- (2.48,{YL}) -- (2.48,{TY + 0.24});\n"
  f"\\draw[draw=img!85, fill=white, rounded corners=1.5pt, line width=0.5pt] ({bx0:.3f},{by0:.3f}) rectangle ++({BW},{BH});\n")
K = len(P_HAT)
pad, step = 0.1, (BW - 0.2) / K
base, top = by0 + 0.08, BH - 0.17
w(f"\\draw[black!45, line width=0.35pt] ({bx0 + pad - 0.01:.3f},{base:.3f}) -- ({bx0 + BW - pad + 0.01:.3f},{base:.3f});\n")
for k, v in enumerate(P_HAT):
    h = max(v / P_HAT.max() * top, 0.012)
    w(f"\\fill[img!{75 if v > 0.004 else 30}] ({bx0 + pad + k * step + 0.012:.3f},{base:.3f}) rectangle ++({step - 0.024:.3f},{h:.3f});\n")
w(f"\\node[lab, text=img!90!black, anchor=north] at ({BX:.3f},{by0 - 0.03:.3f}) {{$\\hat{{\\mathbf p}}(x)$}};\n"
  f"\\node[lab, text=img!90!black, anchor=south] at ({(2.48 + bx0) / 2:.3f},{YL + 0.02}) {{pass 2, $\\mathbf p=\\hat{{\\mathbf p}}(x)$}};\n")

# ---------------- key, bottom: each entry is a 0.45-cm symbol node followed by its label
KEY = [("frz", r"\node[frz, minimum width=0.4cm, minimum height=0.3cm] at (s.center) {};", "frozen"),
       ("trn", r"\node[trn, minimum width=0.4cm, minimum height=0.3cm] at (s.center) {};", "trained"),
       ("plus", r"\node[plus] at (s.center) {};", "addition"),
       ("dotp", r"\node[dotp] at (s.center) {};", "dot product"),
       ("loop", r"\draw[loop, dash pattern=on 2.6pt off 1.6pt] (s.west) -- (s.east);", "first pass"),
       ("pred", r"\draw[draw=prede, line width=0.8pt, fill=predc, fill opacity=0.45] ([yshift=-0.1cm]s.west) rectangle ([yshift=0.1cm]s.east);", "model prediction"),
       ("ref", r"\draw[black!80, line width=1.8pt] (s.west) -- (s.east); \draw[refc, line width=0.8pt] (s.west) -- (s.east);", "reference mask")]
w("\\begin{scope}[shift={(%.2f,-1.78)}]\n" % 1.2)
prev = None
for k, (nm, sym, lab) in enumerate(KEY):
    at = "(0,0)" if prev is None else f"([xshift=11pt]{prev}.east)"
    w(f"\\node[minimum width=0.45cm, minimum height=0.3cm, inner sep=0pt, anchor=west] (s) at {at} {{}};\n{sym}\n"
      f"\\node[lab, anchor=west, inner xsep=3pt] (k{k}) at (s.east) {{{lab}}};\n")
    if k == 0:
        w("\\coordinate (s0) at (s.west);\n")
    prev = f"k{k}"
# the same thin, light-grey rounded frame as the keys of the other figures
w(f"\\node[draw=black!20, rounded corners=2.5pt, line width=0.4pt, inner xsep=4pt, inner ysep=2.5pt, "
  f"fit=(s0)(k0)(k{len(KEY) - 1})] {{}};\n")
w("\\end{scope}\n\\end{tikzpicture}\n")

(ROOT / "figs/fig_extentseg.tex").write_text("".join(out))
WRAPPER = r"""% Standalone wrapper generated by paper/scripts/fig4_tikz.py.
\documentclass[border=1mm]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{newtxtext,newtxmath}
\usepackage{graphicx}
\usepackage[table]{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,fit,calc,backgrounds,patterns}
\definecolor{leak}{HTML}{B8332A}
\definecolor{img}{HTML}{2B6A9E}
\definecolor{soft}{HTML}{F3F5F8}
\definecolor{find}{HTML}{FBE6D6}
\definecolor{okgreen}{HTML}{00795A}
\pagestyle{empty}
\begin{document}
\noindent\input{fig_extentseg.tex}
\end{document}
"""
(ROOT / "figs/fig_extentseg_standalone.tex").write_text(WRAPPER)
print("wrote figs/fig_extentseg.tex")
