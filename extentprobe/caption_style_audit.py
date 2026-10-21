"""Caption style (criteria K-PARA1 to K-PARA3): does the caption channel carry meaning,
or a template?

Reads the conditions built by `conditions_paraphrase.py` and applies the three criteria
registered before any of them was run (registration/06_caption_style.md; K-PARA1 is the
"Caption style" row of the paper).

The reference is `x_para_terse`, not `oracle`. Every style is rendered from the same
parsed content, so any attribute the parser does not carry (BUSI's `irregular`) is
absent from all of them equally; `oracle - x_para_terse` is the parser's own
reconstruction loss and is reported separately rather than charged to the restyles.

Usage:
    python -m extentprobe.caption_style_audit
    python -m extentprobe.caption_style_audit --targets Covid19
Output: data/scores/paraphrase_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
PAIRS = [("BUSI", "BUSI"), ("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"),
         ("Kvasir", "CVC300"), ("Kvasir", "BKAI"), ("Kvasir", "ColonDB"),
         ("Covid19", "Covid19")]

REF = "x_para_terse"
SEEN = ["x_para_verbose"]
UNSEEN = ["x_para_clinical", "x_para_list"]
FRAMES = ["x_para_clinical_frame", "x_para_list_frame"]
STYLES = [REF] + SEEN + UNSEEN + FRAMES
# the established ablation each _frame control should land on
ABLATION = {"Covid19": "x_abllobe"}
ABLATION_DEFAULT = "abl_size"
CONTEXT = ["null", "shuffled", "oracle"]


def boot(d: np.ndarray, rng, n: int = 10000) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), (n, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def load(source: str, target: str) -> pd.DataFrame | None:
    f = INDEX / f"scores_{source}__{target}.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    return d[d["method"] == "medclipseg"] if "method" in d else d


def wide(d: pd.DataFrame, conds: list[str]) -> pd.DataFrame | None:
    """One row per image, one column per condition; only conditions present."""
    have = [c for c in conds if c in set(d["condition"])]
    if REF not in have:
        return None
    w = d[d["condition"].isin(have)].pivot_table(
        index="image", columns="condition", values="dsc", aggfunc="first")
    return w.dropna(subset=[REF])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--out", default=str(INDEX / "paraphrase_audit.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    pairs = [p for p in PAIRS if args.targets is None or p[1] in args.targets]
    summary: dict[str, dict] = {}
    pooled: dict[str, list[np.ndarray]] = {c: [] for c in STYLES}
    pooled_ctx: dict[str, list[np.ndarray]] = {c: [] for c in CONTEXT}

    print(f"{'pair':22s} " + " ".join(f"{c.replace('x_para_',''):>10s}" for c in STYLES)
          + "   |" + " ".join(f"{c:>9s}" for c in CONTEXT))
    for src, tgt in pairs:
        d = load(src, tgt)
        if d is None:
            continue
        w = wide(d, STYLES + CONTEXT + [ABLATION.get(tgt, ABLATION_DEFAULT)])
        if w is None or not set(STYLES) <= set(w.columns):
            print(f"{src+'->'+tgt:22s} (incomplete: "
                  f"{sorted(set(STYLES) - set(w.columns if w is not None else []))})")
            continue
        row = " ".join(f"{w[c].mean()*100:10.2f}" for c in STYLES)
        ctx = " ".join(f"{w[c].mean()*100:9.2f}" if c in w else f"{'-':>9s}" for c in CONTEXT)
        print(f"{src+'->'+tgt:22s} {row}   |{ctx}")
        for c in STYLES:
            pooled[c].append(w[c].to_numpy())
        for c in CONTEXT:
            if c in w:
                pooled_ctx[c].append(w[c].to_numpy())
        summary[f"{src}->{tgt}"] = {
            "n": int(len(w)),
            **{f"dsc.{c}": float(w[c].mean()) for c in STYLES},
            **{f"dsc.{c}": float(w[c].mean()) for c in CONTEXT if c in w},
            **({f"dsc.{ABLATION.get(tgt, ABLATION_DEFAULT)}":
                float(w[ABLATION.get(tgt, ABLATION_DEFAULT)].mean())}
               if ABLATION.get(tgt, ABLATION_DEFAULT) in w else {}),
        }

    if not summary:
        print("\nno complete pair yet")
        return

    P = {c: np.concatenate(v) for c, v in pooled.items() if v}
    n = len(P[REF])
    print(f"\n--- pooled, n={n}, paired bootstrap vs {REF} (10 000 resamples, seed 0) ---")
    verdict: dict[str, dict] = {}
    for c in SEEN + UNSEEN + FRAMES:
        m, lo, hi = boot((P[c] - P[REF]) * 100, rng)
        print(f"  {c:24s} {P[c].mean()*100:6.2f}   delta {m:+6.2f}  CI [{lo:+.2f}, {hi:+.2f}]")
        verdict[c] = {"dsc": float(P[c].mean()), "delta_vs_terse": m, "ci": [lo, hi]}
    for c, v in pooled_ctx.items():
        if v:
            print(f"  {'('+c+')':24s} {np.concatenate(v).mean()*100:6.2f}")

    print("\n--- preregistered verdicts (thresholds fixed before any run) ---")
    k1 = [c for c in SEEN + UNSEEN
          if abs(verdict[c]["delta_vs_terse"]) > 1.0
          and not (verdict[c]["ci"][0] < 0 < verdict[c]["ci"][1])]
    print(f"K-PARA1  content-preserving restyles within 1.0 DSC of {REF}: "
          f"{'PASS -> the channel is semantic extent' if not k1 else 'KILL -> template matching: ' + ', '.join(k1)}")
    k3 = abs(verdict['x_para_verbose']['delta_vs_terse'])
    print(f"K-PARA3  the two seen styles interchangeable: "
          f"{'PASS' if k3 <= 1.0 else 'KILL'} (|delta| = {k3:.2f})")
    print("K-PARA2  _frame controls vs their ablation: see the per-pair table above")

    # Addendum: the cost of an unseen style should track the dataset-prior share of the
    # published gain, because what `shuffled` buys is a distribution match and an unseen
    # style gives up exactly that. The hypothesis was formed after seeing three targets
    # (Kvasir, CVC300, BKAI) and is tested here on all seven.
    prior, cost, labels = [], [], []
    for pair, s in summary.items():
        if {"dsc.shuffled", "dsc.null", "dsc.oracle"} <= set(s) and "dsc.x_para_clinical" in s:
            gain = s["dsc.oracle"] - s["dsc.null"]
            if gain <= 0:
                continue
            prior.append((s["dsc.shuffled"] - s["dsc.null"]) / gain * 100)
            cost.append((s["dsc.x_para_clinical"] - s["dsc.x_para_terse"]) * 100)
            labels.append(pair)
    if len(prior) >= 4:
        from scipy.stats import spearmanr
        rho, pv = spearmanr(prior, cost)
        verdict = "SUPPORTED" if rho <= -0.6 else "NOT SUPPORTED"
        print(f"\n--- addendum: style cost vs dataset-prior share (n={len(prior)} targets) ---")
        for l, a, b in zip(labels, prior, cost):
            print(f"  {l:22s} prior {a:6.1f} %   clinical-terse {b:+6.2f}")
        print(f"  Spearman rho = {rho:+.3f} (p={pv:.3f}); bar was <= -0.60  ->  {verdict}")
        verdict_d = {"rho": float(rho), "p": float(pv), "verdict": verdict,
                     "targets": labels, "prior_pct": prior, "register_cost": cost}
    else:
        verdict_d = {"note": f"only {len(prior)} targets complete; need >= 4"}

    Path(args.out).write_text(json.dumps(
        {"per_pair": summary, "pooled": verdict, "n": int(n),
         "addendum_prior_vs_register": verdict_d}, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
