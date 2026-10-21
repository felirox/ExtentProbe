"""ExtentSeg stage 1 (criteria K-XS1, K-XS1c): text gain versus the number of extent levels.

Four MedCLIPSeg models are trained with the released recipe on captions that are
identical except for the number of ordered extent levels in the size slot (3 / 5 / 10 /
20; `fine3` is a TGANet-style self-conditioned baseline built in the same pipeline).
Each is scored on the five polyp targets under

    null            constant "a medical image"
    oracle          the released 3-level caption, written from the test mask
    x_fineN_pred    N-level word from the ridge area regressor fitted on the source
                    training split; no test annotation is used
    x_fineN_true    N-level word from the test mask; a ceiling, not a method

Preregistered criteria, read pooled over the four domain-generalisation targets
(ClinicDB, CVC300, BKAI, ColonDB; n=581) with a paired bootstrap (10 000, seed 0):

    K-XS1   x_fine20_pred  >  the released checkpoint's `oracle`, CI excluding 0
            (20-level self-conditioning without test annotation beats the published
            caption written from the test mask)
    K-XS1c  x_fine20_pred  >  x_fine3_pred, CI excluding 0
            (finer resolution helps under identical self-conditioning)

Everything else is reported descriptively: for each N, pred and true against the
model's own null (self-conditioning gain and ceiling), true - pred (estimator gap),
and fine3_pred against the released model's `honest_attrhead` (the same 3-level
self-conditioning on the released weights).

Usage: python -m extentprobe.extentseg_audit_common   # reads whichever xs_fineN_s1 exist
Output: data/scores/xs_audit.json (xs_audit_<pred>.json with --pred hv2 or hB)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
TARGETS = ["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"]
DG = ["ClinicDB", "CVC300", "BKAI", "ColonDB"]
LEVELS = [3, 5, 10, 20]
NBOOT, SEED = 10000, 0


def load(tag: str | None, conds: list[str]) -> pd.DataFrame | None:
    frames = []
    for tgt in TARGETS:
        f = INDEX / (f"scores_Kvasir__{tgt}__{tag}.parquet" if tag else f"scores_Kvasir__{tgt}.parquet")
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d = d[d["condition"].isin(conds)].copy()
        d["target"] = tgt
        d["key"] = tgt + "/" + d["image"].astype(str)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


def wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first")


def boot(d: np.ndarray, rng) -> tuple[float, float, float]:
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def dg_only(w: pd.DataFrame) -> pd.DataFrame:
    return w[[k.split("/")[0] in DG for k in w.index]]


def paired(a: pd.Series, b: pd.Series, rng) -> tuple[float, float, float, int]:
    keys = a.dropna().index.intersection(b.dropna().index)
    d = (a.loc[keys] - b.loc[keys]).to_numpy() * 100
    m, lo, hi = boot(d, rng)
    return m, lo, hi, int(len(keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pred", choices=["v1", "hv2", "hB"], default="v1",
                    help="v1: x_fineN_pred (ridge on caption-assisted features, which estimator_leak_check "
                         "shows reads the test caption) and released honest_attrhead. "
                         "hv2: x_fineN_hv2 (extent_estimator_v2, frozen vision tower only) and released "
                         "honest_v2, both annotation-free; same criteria, output xs_audit_hv2.json. "
                         "hB: x_fineN_hB and released honest_B (honest_describer_b: released model with a "
                         "constant caption, cross-validated heads; v2's count head overfits). Output xs_audit_hB.json.")
    args = ap.parse_args()
    PRED = {"v1": "x_fine{n}_pred", "hv2": "x_fine{n}_hv2", "hB": "x_fine{n}_hB"}[args.pred]
    REL_H = {"v1": "honest_attrhead", "hv2": "honest_v2", "hB": "honest_B"}[args.pred]
    OUT = INDEX / ("xs_audit.json" if args.pred == "v1" else f"xs_audit_{args.pred}.json")
    print(f"predicted-extent condition = {PRED}   released describer = {REL_H}")
    rng = np.random.default_rng(SEED)
    out: dict = {"n_boot": NBOOT, "seed": SEED, "models": {}}

    rel = load(None, ["null", "oracle", REL_H, "x_sizeonly"])
    relw = wide(rel) if rel is not None else None

    models: dict[int, pd.DataFrame] = {}
    for n in LEVELS:
        tag = f"xs_fine{n}_s{args.seed}"
        d = load(tag, ["null", "oracle", PRED.format(n=n), f"x_fine{n}_true"])
        if d is None:
            continue
        got = sorted(d["target"].unique())
        if len(got) < len(TARGETS):
            print(f"  ! {tag}: {len(got)}/5 targets scored ({', '.join(got)}), excluded")
            continue
        w = wide(d)
        if PRED.format(n=n) not in w.columns:
            print(f"  ! {tag}: no {PRED.format(n=n)} scored yet, excluded")
            continue
        models[n] = w.rename(columns={PRED.format(n=n): "pred", f"x_fine{n}_true": "true"})
    if not models:
        print("no xs_fineN model fully scored yet.")
        return

    # ---- table: pooled all five (n=681) and DG-only (n=581)
    print(f"{'model':14s} {'scope':6s} {'n':>4s} {'null':>7s} {'oracle':>7s} {'pred':>7s} {'true':>7s}  "
          f"{'pred−null':>10s} {'true−pred':>10s}")
    for n, w in sorted(models.items()):
        for scope, ww in (("all", w), ("DG", dg_only(w))):
            row = {c: float(ww[c].mean()) * 100 for c in ["null", "oracle", "pred", "true"]}
            pn = paired(ww["pred"], ww["null"], rng)
            tp = paired(ww["true"], ww["pred"], rng)
            out["models"].setdefault(f"fine{n}", {})[scope] = {
                "n": int(len(ww)), "dsc": row,
                "pred_minus_null": pn[:3], "true_minus_pred": tp[:3]}
            print(f"{'fine'+str(n):14s} {scope:6s} {len(ww):4d} {row['null']:7.2f} {row['oracle']:7.2f} "
                  f"{row['pred']:7.2f} {row['true']:7.2f}  {pn[0]:+6.2f} [{pn[1]:+.2f},{pn[2]:+.2f}]"
                  f"  {tp[0]:+6.2f} [{tp[1]:+.2f},{tp[2]:+.2f}]")
    if relw is not None and REL_H not in relw.columns:
        print(f"  ! released {REL_H} not scored yet; released describer lines skipped")
        relw_h = None
    else:
        relw_h = relw
    if relw_h is not None:
        for scope, ww in (("all", relw), ("DG", dg_only(relw))):
            print(f"{'RELEASED':14s} {scope:6s} {len(ww):4d} {ww['null'].mean()*100:7.2f} "
                  f"{ww['oracle'].mean()*100:7.2f} {ww[REL_H].mean()*100:7.2f} "
                  f"{'-':>7s}   (pred = {REL_H}, the released 3-level describer)")
        out["released"] = {s: {c: float(ww[c].mean()) * 100 for c in ["null", "oracle", REL_H]}
                           for s, ww in (("all", relw), ("DG", dg_only(relw)))}

    print("\n" + "=" * 78)
    # ---- K-XS1: annotation-free 20-level vs the released model's oracle caption, DG
    if 20 in models and relw is not None:
        m, lo, hi, k = paired(dg_only(models[20])["pred"], dg_only(relw)["oracle"], rng)
        v = "PASS" if lo > 0 else ("KILL" if hi < 0 else "MISS (CI spans 0)")
        print(f"K-XS1   fine20 pred - released oracle, DG n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  {v}")
        out["K-XS1"] = {"delta": m, "ci": [lo, hi], "n": k, "verdict": v}
    else:
        print("K-XS1   not readable yet (needs fine20 and the released scores).")
    # ---- K-XS1c: 20 vs 3 under identical self-conditioning, DG
    if 20 in models and 3 in models:
        m, lo, hi, k = paired(dg_only(models[20])["pred"], dg_only(models[3])["pred"], rng)
        v = "PASS" if lo > 0 else ("KILL" if hi < 0 else "MISS (CI spans 0)")
        print(f"K-XS1c  fine20 pred − fine3 pred, DG n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  {v}")
        out["K-XS1c"] = {"delta": m, "ci": [lo, hi], "n": k, "verdict": v}
        m, lo, hi, k = paired(dg_only(models[20])["true"], dg_only(models[3])["true"], rng)
        print(f"        (ceiling) fine20 true − fine3 true, DG n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out["curve_true_20_vs_3"] = {"delta": m, "ci": [lo, hi], "n": k}
    else:
        print("K-XS1c  not readable yet (needs fine20 and fine3).")

    if relw_h is not None:
        m, lo, hi, k = paired(dg_only(relw)[REL_H], dg_only(relw)["oracle"], rng)
        print(f"        released {REL_H} − released oracle, DG n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out["released_describer_minus_oracle_DG"] = {"delta": m, "ci": [lo, hi], "n": k}
        m, lo, hi, k = paired(relw[REL_H], relw["oracle"], rng)
        print(f"        released {REL_H} − released oracle, all n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out["released_describer_minus_oracle_all"] = {"delta": m, "ci": [lo, hi], "n": k}
    print("\n--- descriptive ---")
    if 3 in models and relw_h is not None:
        m, lo, hi, k = paired(dg_only(models[3])["pred"], dg_only(relw)[REL_H], rng)
        print(f"  fine3 pred − released {REL_H} (same 3-level self-conditioning), DG n={k}: "
              f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        out["fine3_vs_released_describer"] = {"delta": m, "ci": [lo, hi], "n": k}
    if 3 in models and relw is not None:
        m, lo, hi, k = paired(dg_only(models[3])["null"], dg_only(relw)["null"], rng)
        print(f"  fine3 null − released null, DG n={k}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  (floor check)")
    for n, w in sorted(models.items()):
        per = {t: {c: float(v) * 100 for c, v in wide_t.mean().items()}
               for t in TARGETS for wide_t in [w[[k.startswith(t + "/") for k in w.index]]]}
        out["models"][f"fine{n}"]["per_target"] = per
        print(f"  fine{n} per target (pred / true / null): " +
              "  ".join(f"{t} {per[t]['pred']:.1f}/{per[t]['true']:.1f}/{per[t]['null']:.1f}" for t in TARGETS))
    out["pred_arm"] = PRED; out["released_describer"] = REL_H
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
