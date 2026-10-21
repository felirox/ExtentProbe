"""Score the RecLMIS caption conditions, with the truncation confound controlled.

Criteria K-REC0 (RecLMIS reproduction: its own LViT captions within 1.0 Dice of the
published QaTa-COV19 number) and K-REC3 (extent necessity on RecLMIS, bar 50 %);
registration/05_reclmis.md.

RecLMIS tokenises with `clip.tokenize(..., context_length=18, truncate=True)` and pads
anything under 9 words with `' EOF XXX'`. The two published caption wordings do not
truncate equally (LViT's original loses its tail on 24.6 % of images, the MedCLIPSeg
rewrite on 48.4 %), and the tail is where the second lung's extent clause sits. A
pooled mean therefore confounds wording with truncation.

Every comparison here is reported twice:

  all       every test image
  matched   only images where neither caption of the comparison is truncated at 18
            tokens, so the two differ in wording alone

Requires the per-image CSVs written by the patched RecLMIS `test_model.py` (via
EXTENTPROBE_SCORES_CSV; see reclmis_run.py), so the tests are paired rather than
mean-vs-mean.

Usage: python -m extentprobe.reclmis_audit
Output: data/scores/reclmis_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import CAPTIONS, SCORES as INDEX

SCORES = INDEX / "reclmis_scores"
CAPS = CAPTIONS / "Covid19"
OUT = INDEX / "reclmis_audit.json"
TOKEN_LEN = 18
PUBLISHED_DICE = 85.22          # RecLMIS Table I, QaTa-COV19
PUBLISHED_IOU = 77.00


def token_counts() -> pd.DataFrame:
    """tokens per image per condition, replicating RecLMIS's own preprocessing."""
    from clip.simple_tokenizer import SimpleTokenizer
    tok = SimpleTokenizer()
    rows = []
    for f in sorted(CAPS.glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            s = r["Description"]
            if len(s.split()) < 9:                      # RecLMIS's read_text padding
                s = s + " EOF XXX" * (9 - len(s.split()))
            rows.append({"condition": f.stem, "image": r["Image"],
                         "tokens": len(tok.encode(s)) + 2,
                         "content_tokens": len(tok.encode(r["Description"])) + 2})
    return pd.DataFrame(rows)


def load_scores() -> pd.DataFrame:
    frames = []
    for f in sorted(SCORES.glob("*.csv")):
        d = pd.read_csv(f)
        d["condition"] = f.stem
        frames.append(d)
    if not frames:
        raise SystemExit(f"no per-image CSVs in {SCORES}")
    return pd.concat(frames, ignore_index=True)


def boot(d: np.ndarray, rng, n: int = 10000):
    idx = rng.integers(0, len(d), (n, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    rng = np.random.default_rng(0)

    sc = load_scores()
    # RecLMIS names images by mask filename; conditions are keyed the same way.
    w = sc.pivot_table(index="image", columns="condition", values="dice", aggfunc="first")
    tk = token_counts()
    # RecLMIS pads captions under 9 words with " EOF XXX" before tokenising, so a
    # short caption can exceed 18 tokens while losing only padding. Content is lost
    # only when the unpadded caption itself exceeds the context length; that is the
    # flag the matched subsets use. For captions of 9 or more words the two flags
    # coincide.
    trunc = (tk.assign(t=tk.content_tokens > TOKEN_LEN)
               .pivot_table(index="image", columns="condition", values="t", aggfunc="first"))
    trunc_padded = (tk.assign(t=tk.tokens > TOKEN_LEN)
                      .pivot_table(index="image", columns="condition", values="t", aggfunc="first"))
    trunc_padded.index = [Path(i).name.removeprefix("mask_") for i in trunc_padded.index]
    # the score CSVs carry the image name as RecLMIS emitted it; align on the stem
    trunc.index = [Path(i).name.removeprefix("mask_") for i in trunc.index]
    w.index = [Path(i).name for i in w.index]
    common = w.index.intersection(trunc.index)
    w, trunc = w.loc[common], trunc.loc[common]
    trunc_padded = trunc_padded.loc[common]

    print(f"n images = {len(w)};  conditions scored: {list(w.columns)}\n")
    print(f"{'condition':22s} {'Dice (all)':>11s} {'truncated':>10s}")
    for c in w.columns:
        tr = f"{trunc[c].mean()*100:8.1f} %" if c in trunc else "         -"
        tr = tr + (f" (padded {trunc_padded[c].mean()*100:5.1f} %)" if c in trunc_padded else "")
        print(f"  {c:20s} {w[c].mean()*100:9.2f}  {tr}")

    out: dict = {"n": int(len(w)),
                 "dice_all": {c: float(w[c].mean()) for c in w.columns}}

    if "x_lvit_original" in w:
        g0 = w["x_lvit_original"].mean() * 100
        gap = g0 - PUBLISHED_DICE
        verdict = "PASS" if abs(gap) <= 1.0 else "KILL"
        print(f"\nK-REC0  reproduction: RecLMIS on its own training wording = {g0:.2f} "
              f"vs published {PUBLISHED_DICE}  ->  {gap:+.2f}  {verdict}")
        out["K-REC0"] = {"dice": g0, "published": PUBLISHED_DICE,
                         "gap": gap, "verdict": verdict}

    def compare(a: str, b: str, label: str):
        if a not in w or b not in w:
            return
        print(f"\n--- {label}:  {a}  vs  {b} ---")
        for name, mask in (("all", pd.Series(True, index=w.index)),
                           ("matched (neither truncated)",
                            ~trunc.get(a, False) & ~trunc.get(b, False))):
            sub = w[mask]
            if len(sub) < 10:
                print(f"  {name:28s} n={len(sub)} — too few to test")
                continue
            m, lo, hi = boot((sub[a] - sub[b]).to_numpy() * 100, rng)
            print(f"  {name:28s} n={len(sub):5d}  {a} {sub[a].mean()*100:6.2f}  "
                  f"{b} {sub[b].mean()*100:6.2f}   delta {m:+6.2f}  CI [{lo:+.2f}, {hi:+.2f}]")
            out.setdefault(label, {})[name] = {
                "n": int(len(sub)), a: float(sub[a].mean()), b: float(sub[b].mean()),
                "delta": m, "ci": [lo, hi]}

    compare("oracle", "x_lvit_original", "register (rewrite vs original)")
    compare("x_abllobe_lvit", "x_lvit_original", "extent ablation (register-matched)")
    compare("x_lobeonly_lvit", "null", "extent sufficiency (register-matched)")
    compare("x_abllobe", "x_lvit_original", "extent ablation")
    compare("shuffled", "x_lvit_original", "content match")
    compare("null", "x_lvit_original", "text vs no text")
    compare("x_lobe_6", "x_lobe_1", "forced extent ladder")

    def share(arm: str, ref: str, base: str, label: str, direction: str):
        """Bootstrap the share of (ref - base) that condition `arm` accounts for.

        direction "necessity":   (ref - arm) / (ref - base), the cost of removing it
        direction "sufficiency": (arm - base) / (ref - base), what it buys alone
        """
        if not {arm, ref, base} <= set(w.columns):
            return
        print(f"\n--- {label}:  {direction}  {arm} ---")
        for name, mask in (("all", pd.Series(True, index=w.index)),
                           ("matched (neither truncated)",
                            ~trunc.get(arm, False) & ~trunc.get(ref, False))):
            sub = w[mask]
            if len(sub) < 10:
                print(f"  {name:28s} n={len(sub)} - too few to test")
                continue
            a = sub[arm].to_numpy() * 100
            r = sub[ref].to_numpy() * 100
            b = sub[base].to_numpy() * 100
            num = (r - a) if direction == "necessity" else (a - b)
            den = r - b
            pt = float(num.mean() / den.mean() * 100)
            idx = rng.integers(0, len(sub), (10000, len(sub)))
            bs = num[idx].mean(1) / den[idx].mean(1) * 100
            lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
            print(f"  {name:28s} n={len(sub):5d}  {arm} {a.mean():6.2f}  {ref} {r.mean():6.2f}  "
                  f"{base} {b.mean():6.2f}   share {pt:5.1f} %  CI [{lo:.1f}, {hi:.1f}]")
            out.setdefault(f"share::{label}", {})[name] = {
                "n": int(len(sub)), "arm": arm, "ref": ref, "base": base,
                "direction": direction, "share_pct": pt, "ci": [lo, hi]}

    # K-REC3 was preregistered on `x_abllobe`, which uses MedCLIPSeg's wording while
    # RecLMIS was trained on LViT's. It is kept as registered; the first two calls
    # below are the wording-matched versions of the same quantity, reported
    # alongside it rather than in place of it.
    share("x_abllobe_lvit", "x_lvit_original", "null",
          "extent necessity (register-matched)", "necessity")
    share("x_lobeonly_lvit", "x_lvit_original", "null",
          "extent sufficiency (register-matched)", "sufficiency")
    share("x_abllobe", "x_lvit_original", "null",
          "extent necessity (K-REC3 as preregistered)", "necessity")

    if {"x_lvit_original", "x_abllobe", "null"} <= set(w.columns):
        own = w["x_lvit_original"].mean(); abl = w["x_abllobe"].mean(); nul = w["null"].mean()
        share = (own - abl) / (own - nul) * 100
        verdict = "PASS" if share >= 50 else "KILL"
        print(f"\nK-REC3  extent share of the text benefit on RecLMIS = {share:.1f} % "
              f"(bar 50 %)  {verdict}")
        out["K-REC3"] = {"share_pct": float(share), "verdict": verdict}

    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
