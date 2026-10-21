"""Where the remaining headroom is, by true lesion area (descriptive, no preregistered bars).

threshold_knob.py finds that a tuned scalar matches the size word on medium and large
lesions and loses on small ones. This module repeats that localisation for every
method, so that the comparison does not rest on a single pair of conditions.

Binning: the test images of the five polyp targets and BUSI are binned by their true
area fraction using the Kvasir-SEG training-split area deciles
(`calib_Kvasir_Train.parquet`, 800 images), so a bin means the same thing on every
target. Empty ground truths (BUSI's 13 "No tumor" cases) form their own bin. Per bin,
pooled over targets: n, mean DSC of `null`, `oracle`, `honest_attrhead`, `ens__grad`,
`ens__gt` and the best extent-decoding condition (read from
`extent_decode_summary.json`), each method's gap to `ens__gt`, and the caption's own
benefit `oracle - null`. Deltas carry a paired bootstrap CI (10 000 resamples, seed 0).
Also per bin: the ridge regressor's log-area error (`area_regressor.parquet`), signed
and absolute.

Usage: python -m extentprobe.area_stratified
Outputs: data/scores/area_stratified.{parquet,json,md}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from extentprobe.area_channel import PAIRS
from extentprobe.paths import SCORES

INDEX = SCORES
N_PIX = 224 * 224
N_BOOT, SEED = 10_000, 0
ORDER = [("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"), ("Kvasir", "CVC300"),
         ("Kvasir", "BKAI"), ("Kvasir", "ColonDB"), ("BUSI", "BUSI")]
METHODS = ["null", "oracle", "honest", "grad", "best_exd", "ens_gt"]


def boot(d: np.ndarray):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    summ = json.loads((INDEX / "extent_decode_summary.json").read_text())
    best = summ["best"]
    exd = pd.read_parquet(INDEX / "extent_decode.parquet")[["dataset", "image", f"dsc__{best}"]]
    rules = pd.read_parquet(INDEX / "area_rules_v2.parquet")
    reg = pd.read_parquet(INDEX / "area_regressor.parquet")[["dataset", "image", "a_hat"]]
    frames = []
    for src, tgt in ORDER:
        sc = pd.read_parquet(INDEX / f"scores_{src}__{tgt}.parquet")
        w = (sc[sc.condition.isin(["null", "oracle", "honest_attrhead"])]
             .pivot_table(index="image", columns="condition", values="dsc", aggfunc="first")
             .rename(columns={"honest_attrhead": "honest"}).reset_index())
        r = rules[rules.dataset == tgt][["image", "gt_area", "ens__grad", "ens__gt"]].rename(
            columns={"ens__grad": "grad", "ens__gt": "ens_gt"})
        g = r.merge(w, on="image").merge(exd[exd.dataset == tgt].drop(columns="dataset"), on="image")
        g = g.merge(reg[reg.dataset == tgt].drop(columns="dataset"), on="image")
        g = g.rename(columns={f"dsc__{best}": "best_exd"})
        g["source"], g["dataset"] = src, tgt
        assert len(g) == len(r), (tgt, len(g), len(r))
        frames.append(g)
    df = pd.concat(frames, ignore_index=True)
    assert len(df) == 759, len(df)

    train = pd.read_parquet(INDEX / "calib_Kvasir_Train.parquet")
    edges = np.quantile(train["gt_area"].to_numpy(), np.arange(1, 10) / 10)
    labels = [f"D{i+1}" for i in range(10)]
    df["bin"] = pd.cut(df["gt_area"], bins=np.concatenate([[-np.inf], edges, [np.inf]]),
                       labels=labels).astype(str)
    df.loc[df["gt_area"] <= 0, "bin"] = "empty"
    order = ["empty"] + labels
    df["bin"] = pd.Categorical(df["bin"], categories=order, ordered=True)

    lg = lambda x: np.log(np.clip(x, 1.0 / N_PIX, None))
    df["log_err_reg"] = lg(df["a_hat"]) - lg(df["gt_area"])

    rows, per_bin = [], {}
    for b, g in df.groupby("bin", observed=True, sort=True):
        e = {"bin": str(b), "n": int(len(g)),
             "gt_area_min": float(g.gt_area.min()), "gt_area_max": float(g.gt_area.max()),
             "gt_area_median": float(g.gt_area.median()),
             "n_per_target": g.dataset.value_counts().to_dict()}
        for m in METHODS:
            e[m] = float(g[m].mean() * 100)
        for m in METHODS[:-1]:
            d, lo, hi = boot((g[m] - g["ens_gt"]).to_numpy() * 100)
            e[f"gap__{m}"] = {"delta": d, "ci": [lo, hi]}
        d, lo, hi = boot((g["oracle"] - g["null"]).to_numpy() * 100)
        e["benefit__oracle_minus_null"] = {"delta": d, "ci": [lo, hi]}
        d, lo, hi = boot((g["honest"] - g["null"]).to_numpy() * 100)
        e["benefit__honest_minus_null"] = {"delta": d, "ci": [lo, hi]}
        nz = g.gt_area > 0
        if nz.any():
            e["reg_logerr_signed_mean"] = float(g.loc[nz, "log_err_reg"].mean())
            e["reg_logerr_signed_median"] = float(g.loc[nz, "log_err_reg"].median())
            e["reg_logerr_abs_mean"] = float(g.loc[nz, "log_err_reg"].abs().mean())
        per_bin[str(b)] = e
        for m in METHODS:
            rows.append({"bin": str(b), "n": int(len(g)), "method": m, "dsc": e[m],
                         "gap_to_ens_gt": e.get(f"gap__{m}", {}).get("delta", 0.0),
                         "gap_ci_lo": e.get(f"gap__{m}", {}).get("ci", [0, 0])[0],
                         "gap_ci_hi": e.get(f"gap__{m}", {}).get("ci", [0, 0])[1]})
    out = pd.DataFrame(rows)
    out.to_parquet(INDEX / "area_stratified.parquet", index=False)

    nz = df.gt_area > 0
    overall = {
        "n": int(len(df)), "best_exd_arm": best,
        "kvasir_train_decile_edges": [float(x) for x in edges],
        "spearman_abs_logerr_vs_log_gt_area": float(spearmanr(
            df.loc[nz, "log_err_reg"].abs(), np.log(df.loc[nz, "gt_area"])).statistic),
        "spearman_signed_logerr_vs_log_gt_area": float(spearmanr(
            df.loc[nz, "log_err_reg"], np.log(df.loc[nz, "gt_area"])).statistic),
        "pooled": {m: float(df[m].mean() * 100) for m in METHODS},
    }
    # headroom share: how much of the total (ens_gt - method) sum sits in each bin
    for m in METHODS[:-1]:
        tot = float((df["ens_gt"] - df[m]).sum())
        overall[f"headroom_share__{m}"] = {
            str(b): float((g["ens_gt"] - g[m]).sum() / tot) if tot else None
            for b, g in df.groupby("bin", observed=True, sort=True)}
    # coarse groups for the text: small = D1-D3 (below the Kvasir-train 30th percentile),
    # mid = D4-D7, large = D8-D10
    small = df["bin"].isin(["D1", "D2", "D3"])
    for name, sel in [("small_D1-D3", small), ("mid_D4-D7", df["bin"].isin(["D4", "D5", "D6", "D7"])),
                      ("large_D8-D10", df["bin"].isin(["D8", "D9", "D10"]))]:
        g = df[sel]
        e = {"n": int(len(g)), **{m: float(g[m].mean() * 100) for m in METHODS}}
        for m in METHODS[:-1]:
            d, lo, hi = boot((g[m] - g["ens_gt"]).to_numpy() * 100)
            e[f"gap__{m}"] = {"delta": d, "ci": [lo, hi]}
        d, lo, hi = boot((g["oracle"] - g["null"]).to_numpy() * 100)
        e["benefit__oracle_minus_null"] = {"delta": d, "ci": [lo, hi]}
        e["reg_logerr_signed_mean"] = float(g.loc[g.gt_area > 0, "log_err_reg"].mean())
        e["reg_logerr_abs_mean"] = float(g.loc[g.gt_area > 0, "log_err_reg"].abs().mean())
        overall[f"coarse__{name}"] = e
    summary = {"overall": overall, "per_bin": per_bin}
    (INDEX / "area_stratified.json").write_text(json.dumps(summary, indent=1, default=float))

    # markdown
    L = [f"Bins: Kvasir-train area deciles (edges {', '.join(f'{x:.4f}' for x in edges)}); "
         f"`best_exd` = `{best}`. DSC x100, pooled over the six targets (n=759).", "",
         "| bin | n | area median | null | oracle | describer | grad | best_exd | ens@gt | gap null | gap oracle | gap describer | gap grad | oracle-null |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b, e in per_bin.items():
        L.append(f"| {b} | {e['n']} | {e['gt_area_median']:.4f} | " +
                 " | ".join(f"{e[m]:.2f}" for m in METHODS) + " | " +
                 " | ".join(f"{e[f'gap__{m}']['delta']:+.2f}" for m in ["null", "oracle", "honest", "grad"]) +
                 f" | {e['benefit__oracle_minus_null']['delta']:+.2f} |")
    L += ["", "| bin | n(gt>0) | reg log-error mean (signed) | median | abs mean |", "|---|---:|---:|---:|---:|"]
    for b, e in per_bin.items():
        if "reg_logerr_abs_mean" in e:
            L.append(f"| {b} | {e['n']} | {e['reg_logerr_signed_mean']:+.3f} | "
                     f"{e['reg_logerr_signed_median']:+.3f} | {e['reg_logerr_abs_mean']:.3f} |")
    L += ["", "Share of the total (ens@gt - method) headroom per bin:", "",
          "| bin | " + " | ".join(METHODS[:-1]) + " |", "|---|" + "---:|" * 5]
    for b in per_bin:
        L.append(f"| {b} | " + " | ".join(
            f"{overall[f'headroom_share__{m}'][b]*100:.1f} %" for m in METHODS[:-1]) + " |")
    md = "\n".join(L)
    (INDEX / "area_stratified.md").write_text(md + "\n")
    print(md)
    print("\nspearman |log err| vs log gt area:", round(overall["spearman_abs_logerr_vs_log_gt_area"], 3),
          " signed:", round(overall["spearman_signed_logerr_vs_log_gt_area"], 3))
    for k in ["coarse__small_D1-D3", "coarse__mid_D4-D7", "coarse__large_D8-D10"]:
        e = overall[k]
        print(k, "n", e["n"], {m: round(e[m], 2) for m in METHODS},
              {m: (round(e[f'gap__{m}']['delta'], 2), [round(x, 2) for x in e[f'gap__{m}']['ci']]) for m in METHODS[:-1]},
              "oracle-null", round(e["benefit__oracle_minus_null"]["delta"], 2), [round(x, 2) for x in e["benefit__oracle_minus_null"]["ci"]],
              "reg signed", round(e["reg_logerr_signed_mean"], 3), "abs", round(e["reg_logerr_abs_mean"], 3))
    print("\nper-bin gaps with CI:")
    for b, e in per_bin.items():
        print(b, e["n"], {m: (round(e[f'gap__{m}']['delta'], 2), [round(x, 2) for x in e[f'gap__{m}']['ci']]) for m in METHODS[:-1]},
              "n_per_target", e["n_per_target"])


if __name__ == "__main__":
    main()
