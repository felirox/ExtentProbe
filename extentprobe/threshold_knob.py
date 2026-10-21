"""Is the size word a threshold knob? (criteria K-THR1 to K-THR3)

A per-word logit bias b_w is fitted on the Kvasir-SEG training null maps (grid search for
the best mean Dice among images whose training caption has size word w, plus a single
constant bias for all images) and added to each test image's null map according to the
size word of its released (oracle) caption:

    K-THR1  share of (x_sizeonly - null) recovered by the knob, DG pooled
            (PASS if CI lower >= 70 %, KILL if point < 40 %)
    K-THR2  median per-image R^2 of the affine fit x_size_<w> ~ a * null + b, DG
            (PASS >= 0.90, KILL < 0.75)
    K-THR3  knob - constant bias, DG pooled (PASS >= +1.0 DSC)

Inputs: MC-mean maps saved by infer.py, data/maps/mc/<target>/medclipseg/<cond>/<img>.npz
(test) and data/maps/mc_train/Kvasir/medclipseg/null/ (training), with key p_bar and,
where present, gt224.

Usage: python -m extentprobe.threshold_knob
Outputs: data/scores/threshold_knob.{parquet,json}
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from extentprobe.paths import CAPTIONS, MAPS, MEDCLIPSEG_DATA, SCORES

DG = ["ClinicDB", "CVC300", "ColonDB", "BKAI"]
ALL = ["Kvasir"] + DG + ["BUSI"]
WORDS = ("small", "medium", "large")
GRID = np.round(np.arange(-12, 12.0001, 0.05), 2)
rng = np.random.default_rng(0)

def sig(x): return 1 / (1 + np.exp(-x))
def dice(p, g):
    p = p.astype(bool); g = g.astype(bool); s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2 * (p & g).sum() / s

LABEL_TRAIN = MEDCLIPSEG_DATA / "Kvasir/Train_Folder/label"

def _gt_from_label(stem: str) -> np.ndarray:
    from PIL import Image
    for cand in (f"{stem}.png", f"mask_{stem}.png", f"{stem}.jpg"):
        if (LABEL_TRAIN / cand).exists():
            im = Image.open(LABEL_TRAIN / cand).convert("L").resize((224, 224), Image.NEAREST)
            return (np.array(im) > 127).astype(np.uint8)
    raise FileNotFoundError(stem)

def load(split_root: Path, target: str, cond: str) -> dict[str, dict]:
    """M is defined everywhere as logit(p_bar) so train (p_bar only) and test files agree."""
    out = {}
    for f in sorted((split_root / target / "medclipseg" / cond).glob("*.npz")):
        z = np.load(f); pb = np.clip(z["p_bar"].astype(np.float32), 1e-4, 1 - 1e-4)
        gt = z["gt224"] if "gt224" in z.files else _gt_from_label(f.stem)
        out[f.stem] = {"M": np.log(pb / (1 - pb)), "gt": gt}
    return out

def size_word(caption: str) -> str | None:
    m = re.search(r"\b(small|medium|large)\b", str(caption).lower()); return m.group(1) if m else None

def caption_words(target: str, cond_file: str = "oracle") -> dict[str, str]:
    d = {}
    for line in (CAPTIONS / target / f"{cond_file}.jsonl").open():
        r = json.loads(line); d[Path(r["Image"]).stem] = size_word(r["Description"])
    return d

def main():
    # ---- fit on Kvasir train null maps -----------------------------------------
    tr = load(MAPS / "mc_train", "Kvasir", "null")
    txt = pd.read_excel(MEDCLIPSEG_DATA / "Kvasir/Prompts_Folder/Train_text.xlsx")
    tw = {Path(r.Image).stem: size_word(r.Description) for r in txt.itertuples()}
    def fit(names):
        best, bb = -1, 0.0
        for b in GRID:
            m = np.mean([dice(sig(tr[n]["M"] + b) > 0.5, tr[n]["gt"]) for n in names])
            if m > best: best, bb = m, b
        return bb, best
    b_w = {}
    for w in WORDS:
        names = [n for n in tr if tw.get(n) == w]
        b_w[w], d = fit(names); print(f"fit b[{w:6s}] = {b_w[w]:+.2f}  (n={len(names)}, train Dice {100*d:.2f})")
    b_const, d0 = fit(list(tr)); print(f"fit b[const ] = {b_const:+.2f}  (n={len(tr)}, train Dice {100*d0:.2f})")

    # ---- evaluate --------------------------------------------------------------
    rows = []
    for t in ALL:
        words = caption_words(t)
        null = load(MAPS / "mc", t, "null"); so = load(MAPS / "mc", t, "x_sizeonly"); orc = load(MAPS / "mc", t, "oracle")
        xs = {w: load(MAPS / "mc", t, f"x_size_{w}") for w in WORDS}
        for n in null:
            w = words.get(n) or words.get(n.replace("mask_", "")) or words.get("mask_" + n)
            if w is None: continue
            g = null[n]["gt"]; M0 = null[n]["M"]
            knob = dice(sig(M0 + b_w[w]) > 0.5, g)
            const = dice(sig(M0 + b_const) > 0.5, g)
            best_b = max(dice(sig(M0 + b) > 0.5, g) for b in GRID[::4])
            Mw = xs[w][n]["M"]
            A = np.stack([M0.ravel(), np.ones(M0.size)], 1); coef, *_ = np.linalg.lstsq(A, Mw.ravel(), rcond=None)
            res = Mw.ravel() - A @ coef; r2 = 1 - res.var() / Mw.ravel().var()
            rows.append(dict(target=t, image=n, word=w, null=dice(M0 > 0, g), knob=knob, const=const, best_b=best_b,
                             sizeonly=dice(so[n]["M"] > 0, g), oracle=dice(orc[n]["M"] > 0, g),
                             xsize=dice(Mw > 0, g), r2=r2, a=coef[0], b=coef[1]))
    df = pd.DataFrame(rows); df.to_parquet(SCORES / "threshold_knob.parquet", index=False)

    def share(d, num_hi, den_hi, B=10000):
        x = d[num_hi].values - d["null"].values; y = d[den_hi].values - d["null"].values
        idx = rng.integers(0, len(d), (B, len(d)))
        s = x[idx].mean(1) / y[idx].mean(1)
        return x.mean() / y.mean(), np.percentile(s, [2.5, 97.5])
    def delta(d, a, b, B=10000):
        x = d[a].values - d[b].values; idx = rng.integers(0, len(d), (B, len(d)))
        return x.mean(), np.percentile(x[idx].mean(1), [2.5, 97.5])

    print(f"\n{'target':9s} {'n':>4s} {'null':>6s} {'const':>6s} {'knob':>6s} {'sizeonly':>8s} {'oracle':>6s} {'x_size_w*':>9s} {'best_b':>6s} {'medR2':>6s}")
    for t in ALL + ["DG-pooled"]:
        d = df[df.target.isin(DG)] if t == "DG-pooled" else df[df.target == t]
        print(f"{t:9s} {len(d):4d} " + " ".join(f"{100*d[c].mean():6.2f}" for c in ["null", "const", "knob"]) +
              f" {100*d.sizeonly.mean():8.2f} {100*d.oracle.mean():6.2f} {100*d.xsize.mean():9.2f} {100*d.best_b.mean():6.2f} {d.r2.median():6.3f}")
    d = df[df.target.isin(DG)]
    s1, ci1 = share(d, "knob", "sizeonly"); s2, ci2 = share(d, "knob", "oracle")
    print(f"\nK-THR1 share of (x_sizeonly-null) recovered by knob, DG pooled n={len(d)}: {100*s1:.1f} %  CI [{100*ci1[0]:.1f}, {100*ci1[1]:.1f}]"
          f"  -> {'PASS' if ci1[0] >= 0.7 else ('KILL' if s1 < 0.4 else 'PARTIAL')}  (bar >=70 % / kill <40 %)")
    print(f"       share of (oracle-null): {100*s2:.1f} %  CI [{100*ci2[0]:.1f}, {100*ci2[1]:.1f}]")
    print(f"K-THR2 median per-image R2 of affine fit x_size_w* ~ a*null+b, DG: {d.r2.median():.3f}  -> {'PASS' if d.r2.median() >= 0.9 else ('KILL' if d.r2.median() < 0.75 else 'PARTIAL')}"
          f"   (median a={d.a.median():.2f}, b={d.b.median():+.2f})")
    m, ci = delta(d, "knob", "const")
    print(f"K-THR3 knob - const, DG pooled: {100*m:+.2f} DSC  CI [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]  -> {'PASS' if m*100 >= 1.0 else 'KILL'}  (bar >=1.0)")
    for w in WORDS:
        dw = d[d.word == w]; print(f"   word={w:6s} n={len(dw):3d}  null {100*dw.null.mean():.2f}  knob {100*dw.knob.mean():.2f}  x_size_w {100*dw.xsize.mean():.2f}  sizeonly {100*dw.sizeonly.mean():.2f}")
    json.dump({"b_w": b_w, "b_const": float(b_const), "thr1_share_sizeonly": s1, "thr1_ci": list(map(float, ci1)),
               "thr2_median_r2": float(d.r2.median()), "thr3_knob_minus_const": float(m)}, (SCORES / "threshold_knob.json").open("w"), indent=1)

if __name__ == "__main__":
    main()
