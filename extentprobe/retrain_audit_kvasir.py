"""Counterfactual retraining on Kvasir-SEG: do the training captions create the extent channel?

extentprobe/counterfactual_train_captions.py writes five sibling training-caption folders
for Kvasir-SEG (orig, nosize, sizeonly, shuffled, null). MedCLIPSeg is retrained on each
with the released recipe, and every model is scored on the five polyp targets under the
same caption conditions as the released checkpoint.

This script reads those scores and applies the preregistered criteria K-RT0 to K-RT4
(R0 to R4 in the paper; registration/01_retraining_kvasir.md). K-RT0 is read first: if
the recipe does not reproduce the released checkpoint, every other comparison is within
the recipe (T-x vs T-orig) and is not attributed to the published model.

Usage:
    python -m extentprobe.retrain_audit_kvasir
    python -m extentprobe.retrain_audit_kvasir --arms orig nosize   # partial read

Inputs:  data/scores/scores_Kvasir__<tgt>__rt_<arm>_s<seed>.parquet
         data/scores/scores_Kvasir__<tgt>.parquet   (released checkpoint)
Output:  data/scores/krt_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
DIMS = INDEX / "image_dims.json"
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"]
DG_TARGETS = ["ClinicDB", "CVC300", "BKAI", "ColonDB"]       # Kvasir is in-domain
ARMS = ["orig", "nosize", "null", "sizeonly", "shuffled"]
CONDS = ["null", "shuffled", "oracle", "x_sizeonly", "abl_size",
         "x_size_small", "x_size_medium", "x_size_large"]
NBOOT = 10000
SEED = 0


# --------------------------------------------------------------------------- io

def image_dims() -> dict[str, int]:
    """Total pixel count per (target, image), cached. n_pred is in ground-truth
    resolution pixels (see `scoring.score_pair`), so an area fraction needs the image size."""
    if DIMS.exists():
        return json.loads(DIMS.read_text())
    from extentprobe.masks import load_mask
    dims: dict[str, int] = {}
    for tgt in TARGETS + ["BUSI", "Covid19"]:
        f = INDEX / f"scores_Kvasir__{tgt}.parquet"
        if not f.exists():
            f = INDEX / f"scores_{tgt}__{tgt}.parquet"
        if not f.exists():
            continue
        for img in pd.read_parquet(f)["image"].unique():
            try:
                m = load_mask(tgt, str(img), "Test")
            except FileNotFoundError:
                continue
            dims[f"{tgt}/{img}"] = int(m.size)
    DIMS.write_text(json.dumps(dims))
    return dims


def load_model(tag: str | None) -> pd.DataFrame | None:
    """Per-image rows for one model over the five polyp targets.

    `tag=None` is the released seed666 checkpoint. Returns None if nothing scored.
    """
    frames = []
    for tgt in TARGETS:
        f = INDEX / (f"scores_Kvasir__{tgt}__{tag}.parquet" if tag
                     else f"scores_Kvasir__{tgt}.parquet")
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d = d[d["condition"].isin(CONDS)].copy()
        d["target"] = tgt
        d["key"] = tgt + "/" + d["image"].astype(str)
        frames.append(d)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def wide(df: pd.DataFrame, value: str = "dsc") -> pd.DataFrame:
    return df.pivot_table(index="key", columns="condition", values=value, aggfunc="first")


# -------------------------------------------------------------------- estimates

def boot_mean(d: np.ndarray, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_ratio(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float, float]:
    """Ratio of two per-image deltas, resampled jointly (the same images index both)."""
    idx = rng.integers(0, len(num), (NBOOT, len(num)))
    s = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def text_benefit(w: pd.DataFrame) -> np.ndarray:
    """Per-image (oracle - null) in DSC points."""
    return (w["oracle"] - w["null"]).to_numpy() * 100


def steering_span(df: pd.DataFrame, dims: dict[str, int]) -> tuple[float, int]:
    """Mean predicted area fraction under `x_size_large` minus under `x_size_small`.

    Area comes from `n_pred`, the predicted foreground pixel count recorded by the
    scorer, so no saved maps are needed (retraining runs do not write them). The unit
    is the area fraction used by the inference-time steering figures, but it is
    measured at the 0.5 threshold rather than from the mean logit map, so the two are
    compared only as a ratio within the K-RT criteria.
    """
    d = df[df["condition"].isin(["x_size_small", "x_size_large"])].copy()
    d["px"] = d["key"].map(dims)
    d = d[d["px"].notna()]
    if not len(d):
        return float("nan"), 0
    d["frac"] = d["n_pred"] / d["px"]
    w = d.pivot_table(index="key", columns="condition", values="frac", aggfunc="first")
    if not {"x_size_small", "x_size_large"} <= set(w.columns):
        return float("nan"), 0
    w = w.dropna()
    return float((w["x_size_large"] - w["x_size_small"]).mean()), int(len(w))


# ------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3])
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    dims = image_dims()
    out: dict = {"n_boot": NBOOT, "seed": SEED, "models": {}}

    # ---- what exists
    models: dict[str, pd.DataFrame] = {}
    for arm in args.arms:
        for seed in args.seeds:
            tag = f"rt_{arm}_s{seed}"
            d = load_model(tag)
            if d is None:
                continue
            got = sorted(d["target"].unique())
            if len(got) < len(TARGETS):
                print(f"  ! {tag}: only {len(got)}/5 targets scored ({', '.join(got)}) "
                      f"- partial, excluded from pooled criteria")
                continue
            models[tag] = d
    released = load_model(None)

    if not models:
        print("no retrained models scored yet; nothing to read.\n"
              "  expected data/scores/scores_Kvasir__<tgt>__rt_<arm>_s<seed>.parquet")
        return

    # ---- per-model table
    print(f"{'model':18s} {'n':>5s} " + " ".join(f"{c:>12s}" for c in CONDS))
    for tag, d in sorted(models.items()):
        w = wide(d)
        row = {c: float(w[c].mean()) * 100 if c in w else None for c in CONDS}
        span, n_span = steering_span(d, dims)
        out["models"][tag] = {"n": int(len(w)), "dsc": row,
                              "steering_span": span, "n_span": n_span,
                              "per_target": {
                                  t: {c: float(v) * 100 for c, v in
                                      wide(d[d.target == t]).mean().items()}
                                  for t in sorted(d["target"].unique())}}
        print(f"{tag:18s} {len(w):5d} " +
              " ".join(f"{row[c]:12.2f}" if row.get(c) is not None else f"{'-':>12s}"
                       for c in CONDS))
    if released is not None:
        w = wide(released)
        out["released"] = {"n": int(len(w)),
                           "dsc": {c: float(w[c].mean()) * 100 for c in CONDS if c in w}}
        print(f"{'RELEASED seed666':18s} {len(w):5d} " +
              " ".join(f"{float(w[c].mean())*100:12.2f}" if c in w else f"{'-':>12s}"
                       for c in CONDS))

    def pooled(tag: str) -> pd.DataFrame | None:
        return wide(models[tag]) if tag in models else None

    def arm_seeds(arm: str) -> list[str]:
        return [t for t in models if t.startswith(f"rt_{arm}_s")]

    # ---- K-RT0 (R0): does the released recipe reproduce the released model?
    print("\n" + "=" * 78)
    orig = arm_seeds("orig")
    if orig and released is not None:
        vals = [float(pooled(t)["oracle"].mean()) * 100 for t in orig]
        rel = float(wide(released)["oracle"].mean()) * 100
        gap = float(np.mean(vals)) - rel
        verdict = "PASS" if abs(gap) <= 1.5 else "KILL"
        print(f"K-RT0  T-orig oracle (mean of {len(vals)} seed(s): "
              f"{', '.join(f'{v:.2f}' for v in vals)}) = {np.mean(vals):.2f} "
              f"vs released {rel:.2f}  ->  {gap:+.2f}  (bar ±1.5)  {verdict}")
        if verdict == "KILL":
            print("       => every K-RT comparison below is within-recipe (T-x vs T-orig);\n"
                  "          no retrained number may be attributed to the published model.")
        out["K-RT0"] = {"seeds": vals, "mean": float(np.mean(vals)), "released": rel,
                        "gap": gap, "bar": 1.5, "verdict": verdict,
                        "n_seeds": len(vals), "complete": len(vals) == 3}
        if len(vals) < 3:
            print(f"       (preregistered as the mean over 3 seeds; {len(vals)} available, "
                  f"provisional)")
    else:
        print("K-RT0  not readable yet (needs T-orig and the released scores).")

    # ---- criteria that compare an arm against T-orig
    def against_orig(arm: str, rule: str, bar: float, mode: str):
        """mode 'le': pass if ratio <= bar.  mode 'ge': pass if ratio >= bar."""
        tags, otags = arm_seeds(arm), arm_seeds("orig")
        if not tags or not otags:
            print(f"{rule:7s} not readable yet (needs T-{arm} and T-orig).")
            return
        a = pd.concat([pooled(t)["oracle"] - pooled(t)["null"] for t in tags], axis=1).mean(1)
        o = pd.concat([pooled(t)["oracle"] - pooled(t)["null"] for t in otags], axis=1).mean(1)
        keys = a.index.intersection(o.index)
        num, den = a.loc[keys].to_numpy() * 100, o.loc[keys].to_numpy() * 100
        r, lo, hi = boot_ratio(num, den, rng)
        ok = (r <= bar and hi < bar) if mode == "le" else (r >= bar and lo > bar)
        verdict = "PASS" if ok else ("KILL" if (r > bar if mode == "le" else r < bar)
                                     else "PARTIAL (point over the bar, CI spans it)")
        print(f"{rule:7s} T-{arm} keeps {r*100:.1f} % of T-orig's text benefit "
              f"({num.mean():+.2f} vs {den.mean():+.2f} DSC, n={len(keys)}), "
              f"CI [{lo*100:.1f}, {hi*100:.1f}] %  (bar {mode} {bar*100:.0f} %)  {verdict}")
        out[rule] = {"arm": arm, "ratio": r, "ci": [lo, hi], "bar": bar, "mode": mode,
                     "benefit_arm": float(num.mean()), "benefit_orig": float(den.mean()),
                     "n": int(len(keys)), "seeds_arm": tags, "seeds_orig": otags,
                     "verdict": verdict}
        if rule == "K-RT2" and verdict.startswith("KILL"):
            print("       => the leak is fungible: another caption slot took over. Score the abl_*\n"
                  "          conditions on T-nosize to identify it (diagnostic only).")

    print()
    # K-RT1 (R1): is the extent axis taught by the size word?
    otags = arm_seeds("orig")
    ntags = arm_seeds("nosize")
    if otags and ntags:
        so = float(np.mean([out["models"][t]["steering_span"] for t in otags]))
        sn = float(np.mean([out["models"][t]["steering_span"] for t in ntags]))
        ratio = sn / so if so else float("nan")
        verdict = "PASS" if ratio < 0.25 else "KILL"
        print(f"K-RT1  steering span (area frac, large-small): T-orig {so:+.4f}, "
              f"T-nosize {sn:+.4f}  ->  {ratio*100:.1f} % (bar < 25 %)  {verdict}")
        if verdict == "KILL":
            print("       => the axis survives without a size word in training: the text encoder\n"
                  "          carries it natively.")
        out["K-RT1"] = {"span_orig": so, "span_nosize": sn, "ratio": ratio,
                        "bar": 0.25, "verdict": verdict}
    else:
        print("K-RT1  not readable yet (needs T-orig and T-nosize).")

    against_orig("nosize", "K-RT2", 0.50, "le")      # R2: is the text benefit mostly the size word?
    against_orig("sizeonly", "K-RT3", 0.75, "ge")    # R3: does size alone suffice to train it?

    # K-RT4 (R4): is uncorrelated text learned as nothing?
    stags, ntags2 = arm_seeds("shuffled"), arm_seeds("null")
    if stags and ntags2:
        # per-image means over every scored seed; the 3-seed read uses the per-image
        # seed mean with the same bar
        sw = sum(pooled(t) for t in stags) / len(stags)
        nw = sum(pooled(t) for t in ntags2) / len(ntags2)
        keys = sw.index.intersection(nw.index)
        sw, nw = sw.loc[keys], nw.loc[keys]
        gain = float((sw["oracle"] - sw["null"]).mean()) * 100
        nn, nn2 = float(sw["null"].mean()) * 100, float(nw["null"].mean()) * 100
        ok = abs(gain) <= 1.0 and abs(nn - nn2) <= 1.0
        r4 = np.random.default_rng(SEED)
        g_ci = boot_mean((sw["oracle"] - sw["null"]).to_numpy() * 100, r4)
        d_ci = boot_mean((sw["null"] - nw["null"]).to_numpy() * 100, np.random.default_rng(SEED))
        print(f"K-RT4  T-shuffled ({len(stags)} seed(s)) (oracle-null) = {gain:+.2f} "
              f"CI [{g_ci[1]:+.2f}, {g_ci[2]:+.2f}] (bar ±1.0); its null {nn:.2f} vs T-null's "
              f"({len(ntags2)} seed(s)) null {nn2:.2f} ({nn-nn2:+.2f} CI [{d_ci[1]:+.2f}, {d_ci[2]:+.2f}], "
              f"bar ±1.0)  {'PASS' if ok else 'KILL'}")
        if not ok:
            print("       => a model trained on mismatched text still responds to text:\n"
                  "          memorised caption statistics. Report as such.")
        out["K-RT4"] = {"gain": gain, "null_shuffled": nn, "null_null": nn2,
                        "gain_ci": [g_ci[1], g_ci[2]], "null_diff_ci": [d_ci[1], d_ci[2]],
                        "seeds_shuffled": stags, "seeds_null": ntags2,
                        "verdict": "PASS" if ok else "KILL"}
    else:
        print("K-RT4  not readable yet (needs T-shuffled and T-null).")

    # ---- descriptive, not preregistered
    print("\n--- descriptive (not preregistered) ---")
    if otags and ntags2:
        ow, nw = pooled(otags[0]), pooled(ntags2[0])
        keys = ow.index.intersection(nw.index)
        d = (nw.loc[keys, "null"] - ow.loc[keys, "null"]).to_numpy() * 100
        m, lo, hi = boot_mean(d, rng)
        print(f"  text crutch: T-null under `null` - T-orig under `null` = {m:+.2f} "
              f"CI [{lo:+.2f}, {hi:+.2f}]  "
              f"({'caption training hurts the image branch' if m > 0 else 'no crutch'})")
        out["text_crutch"] = {"delta": m, "ci": [lo, hi], "n": int(len(keys))}
    ntg = arm_seeds("nosize")
    if otags and ntg:
        ow, nw = pooled(otags[0]), pooled(ntg[0])
        keys = ow.index.intersection(nw.index)
        d = (nw.loc[keys, "null"] - ow.loc[keys, "null"]).to_numpy() * 100
        m, lo, hi = boot_mean(d, rng)
        print(f"  size-word crutch: T-nosize under `null` - T-orig under `null` = {m:+.2f} "
              f"CI [{lo:+.2f}, {hi:+.2f}]  "
              f"({'training with the size word hurts the image branch' if lo > 0 else 'not resolved'})")
        out["sizeword_crutch"] = {"delta": m, "ci": [lo, hi], "n": int(len(keys))}
    for tag in sorted(models):
        w = pooled(tag)
        if not {"oracle", "null", "x_sizeonly", "abl_size"} <= set(w.columns):
            continue
        den = float((w["oracle"] - w["null"]).mean())
        if abs(den) < 1e-9:
            continue
        suff = float((w["x_sizeonly"] - w["null"]).mean()) / den * 100
        nec = float((w["oracle"] - w["abl_size"]).mean()) / den * 100
        print(f"  {tag:18s} extent sufficiency {suff:6.1f} %   necessity {nec:6.1f} %"
              f"   (of its own {den*100:+.2f} DSC text benefit)")
        out["models"][tag]["extent_sufficiency_pct"] = suff
        out["models"][tag]["extent_necessity_pct"] = nec
    # domain generalisation: the dataset-prior share may move under retraining
    for tag in sorted(models):
        d = models[tag]
        w = wide(d[d.target.isin(DG_TARGETS)])
        if not {"oracle", "null", "shuffled"} <= set(w.columns):
            continue
        gain = float((w["oracle"] - w["null"]).mean()) * 100
        prior = float((w["shuffled"] - w["null"]).mean()) * 100
        print(f"  {tag:18s} DG (n={len(w)}): gain {gain:+.2f}, of which prior "
              f"{prior:+.2f} ({prior/gain*100:5.1f} %)" if abs(gain) > 1e-9 else "")
        out["models"][tag]["dg"] = {"n": int(len(w)), "gain": gain, "prior": prior}

    (INDEX / "krt_audit.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {INDEX / 'krt_audit.json'}")


if __name__ == "__main__":
    main()
