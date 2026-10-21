"""Counterfactual retraining on BUSI and QaTa-COV19: reads the scores and applies the
preregistered criteria B-R0..B-R4, Q-R0..Q-R3 and rho (R0 to R4 and rho in the paper;
registration/02_retraining_busi_qata.md, where Amendment 1 governs if the two conflict).

Usage:
    python -m extentprobe.retrain_audit_busi_qata --dataset BUSI
    python -m extentprobe.retrain_audit_busi_qata --dataset Covid19   # provisional until 3 seeds

Criteria, as registered:
- Unit: per-image DSC (points). Each image's DSC under each condition is averaged over
  the arm's seeds first; dataset numbers are means over images of those seed means.
- Ratios of an arm's text gain to Original's: paired bootstrap over images, 10 000
  resamples, numpy.default_rng(0) (a fresh generator per statistic, so a statistic
  does not depend on what was computed before it).
- PASS: point and CI on the right side of the bar. PARTIAL: point on the right side,
  CI spans the bar. FAIL: point on the wrong side.
- BUSI populations: R1, R2, R3 and rho are read on the 65 lesion images, R0 and R4 on
  n = 78; every criterion is printed for both. Test + Val (the BUSIVal target) is a
  secondary population, printed alongside and never primary.
- B-R4: Mismatched (oracle - null) and Mismatched null - Text-free null, seed means
  with paired CIs. PASS: both points within +-1.0 and both CIs inside +-2.0;
  PARTIAL: both points within +-1.0, a CI crosses +-2.0; FAIL: a point outside +-1.0.
- R1 is unreadable if Original's own span CI includes 0.
- QaTa-COV19: no R4; a read with fewer than 3 seeds per arm is labelled provisional
  and is not quoted in the paper.

Output: data/scores/brt_audit_<dataset>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import SCORES

INDEX = SCORES
NBOOT = 10000

CFG = {
    "BUSI": {"prefix": "brt", "crit": "B", "targets": ["BUSI", "BUSIVal"],
             "arms": {"orig": "Original", "nosize": "Size-blind", "sizeonly": "Size-only",
                      "null": "Text-free", "shuffled": "Mismatched"},
             "blind": "nosize", "only": "sizeonly",
             "span": ("x_size_small", "x_size_large"),
             "suff": "x_sizeonly_strict", "nec": "abl_size",
             "released_oracle": 85.73},
    "Covid19": {"prefix": "qrt", "crit": "Q", "targets": ["Covid19"],
                "arms": {"orig": "Original", "zoneblind": "Zone-blind", "zoneonly": "Zone-only",
                         "null": "Text-free"},
                "blind": "zoneblind", "only": "zoneonly",
                "span": ("x_lobe_1", "x_lobe_6"),
                "suff": "x_lobeonly", "nec": "x_zoneblind",
                "released_oracle": 83.41},
}


def rng():
    return np.random.default_rng(0)


def boot_mean(d):
    idx = rng().integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(1)
    return {"est": float(d.mean()), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5))}


def boot_ratio(num, den):
    idx = rng().integers(0, len(num), (NBOOT, len(num)))
    s = num[idx].mean(1) / den[idx].mean(1)
    return {"est": float(num.mean() / den.mean()), "lo": float(np.percentile(s, 2.5)),
            "hi": float(np.percentile(s, 97.5))}


def dims_for(target: str, keys) -> pd.Series:
    """Pixel count per image (n_pred is in mask-resolution pixels)."""
    cache = json.loads((INDEX / "image_dims.json").read_text())
    out = {}
    for k in keys:
        if k in cache:
            out[k] = cache[k]
        else:
            from extentprobe.masks import load_mask
            out[k] = int(load_mask(target, k.split("/", 1)[1], "Test").size)
    return pd.Series(out)


def load(ds: str, target: str, tag: str | None) -> pd.DataFrame | None:
    f = INDEX / (f"scores_{ds}__{target}__{tag}.parquet" if tag else f"scores_{ds}__{target}.parquet")
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d["key"] = target + "/" + d["image"].astype(str)
    return d


def seed_mean(frames: list[pd.DataFrame], value: str) -> pd.DataFrame:
    ws = [f.pivot_table(index="key", columns="condition", values=value, aggfunc="first") for f in frames]
    return sum(ws) / len(ws)


def verdict(est, lo, hi, bar, mode):
    if mode == "le":
        return "PASS" if est <= bar and hi < bar else ("FAIL" if est > bar else "PARTIAL")
    if mode == "ge":
        return "PASS" if est >= bar and lo > bar else ("FAIL" if est < bar else "PARTIAL")
    if mode == "gt0":
        return "PASS" if est > 0 and lo > 0 else ("FAIL" if est <= 0 else "PARTIAL")
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(CFG), required=True)
    a = ap.parse_args()
    ds, c = a.dataset, CFG[a.dataset]
    P = c["crit"]

    # ---- models with every target scored
    models: dict[str, dict[str, pd.DataFrame]] = {}
    for arm in c["arms"]:
        for s in (1, 2, 3):
            tag = f"{c['prefix']}_{arm}_s{s}"
            got = {t: load(ds, t, tag) for t in c["targets"]}
            if all(v is not None for v in got.values()):
                models[tag] = got
    seeds = {arm: [t for t in models if t.startswith(f"{c['prefix']}_{arm}_s")] for arm in c["arms"]}
    complete = all(len(v) == 3 for v in seeds.values())
    out = {"dataset": ds, "seeds": seeds, "complete": complete, "n_boot": NBOOT,
           "rng": "fresh numpy.default_rng(0) per statistic",
           "label": "final" if complete else "PROVISIONAL (fewer than 3 seeds in some arm)"}
    print(f"{ds}: seeds per arm {{{', '.join(f'{k}: {len(v)}' for k, v in seeds.items())}}}  "
          f"-> {out['label']}")

    # ---- per-arm seed-mean wide tables (DSC in points; area fraction for span)
    W, A = {}, {}
    for arm, tags in seeds.items():
        if not tags:
            continue
        frames = [pd.concat([models[t][x] for x in c["targets"]]) for t in tags]
        W[arm] = seed_mean(frames, "dsc") * 100
        npred = seed_mean(frames, "n_pred")
        A[arm] = npred.div(dims_for_all(c, npred.index), axis=0)

    pops = populations(ds, W)
    out["populations"] = {k: int(len(v)) for k, v in pops.items()}

    # ---- per-model and per-arm tables
    out["models"] = {}
    for tag, got in sorted(models.items()):
        w = got[c["targets"][0]].pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100
        out["models"][tag] = {k: float(v) for k, v in w.mean().items()}
    out["arms"] = {arm: {pop: {k: float(v) for k, v in w.loc[keys].mean().items()}
                         for pop, keys in pops.items()}
                   for arm, w in W.items()}
    rel = load(ds, c["targets"][0], None)
    relw = rel.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100 if rel is not None else None

    def gain(arm, keys):
        w = W[arm].loc[keys]
        return (w["oracle"] - w["null"]).to_numpy()

    res = {}
    for pop, keys in pops.items():
        r = {}
        # R0 (the released checkpoint is scored on the test target only)
        if "orig" in W and pop in ("all", "test_all") and relw is not None:
            ok = W["orig"].loc[keys, "oracle"]
            rk = relw.index.intersection(keys)
            per_seed = [float(models[t][c["targets"][0]].pivot_table(index="key", columns="condition",
                                                                       values="dsc", aggfunc="first")["oracle"].mean() * 100)
                        for t in seeds["orig"]]
            g = float(ok.mean()) - float(relw.loc[rk, "oracle"].mean())
            r[f"{P}-R0"] = {"orig_oracle": float(ok.mean()), "per_seed": per_seed,
                            "released": float(relw.loc[rk, "oracle"].mean()), "gap": g, "bar": 1.5,
                            "verdict": "PASS" if abs(g) <= 1.5 else "FAIL"}
        # R1 steering span
        lo_c, hi_c = c["span"]
        if "orig" in A and c["blind"] in A and {lo_c, hi_c} <= set(A["orig"].columns):
            so = (A["orig"].loc[keys, hi_c] - A["orig"].loc[keys, lo_c]).to_numpy()
            sb = (A[c["blind"]].loc[keys, hi_c] - A[c["blind"]].loc[keys, lo_c]).to_numpy()
            so_ci = boot_mean(so)
            rr = boot_ratio(sb, so)
            readable = so_ci["lo"] > 0 or so_ci["hi"] < 0
            r[f"{P}-R1"] = {"span_orig": so_ci, "span_blind": boot_mean(sb), "ratio": rr, "bar": 0.25,
                            "verdict": ("PASS" if rr["est"] < 0.25 else "FAIL") if readable else "UNREADABLE"}
        # R2 / R3
        for arm, key, bar, mode in ((c["blind"], "R2", 0.50, "le"), (c["only"], "R3", 0.75, "ge")):
            if arm in W and "orig" in W:
                rr = boot_ratio(gain(arm, keys), gain("orig", keys))
                r[f"{P}-{key}"] = {"arm": arm, "ratio": rr, "gain_arm": float(gain(arm, keys).mean()),
                                   "gain_orig": float(gain("orig", keys).mean()), "bar": bar,
                                   "verdict": verdict(rr["est"], rr["lo"], rr["hi"], bar, mode)}
        # R4 (BUSI only)
        if "shuffled" in W and "null" in W:
            gs = gain("shuffled", keys)
            dn = (W["shuffled"].loc[keys, "null"] - W["null"].loc[keys, "null"]).to_numpy()
            g4, d4 = boot_mean(gs), boot_mean(dn)
            pts = abs(g4["est"]) <= 1.0 and abs(d4["est"]) <= 1.0
            cis = all(-2.0 < x < 2.0 for x in (g4["lo"], g4["hi"], d4["lo"], d4["hi"]))
            nrm = [k for k in keys if "normal" in k]
            r[f"{P}-R4"] = {"mism_gain": g4, "null_minus_textfree": d4,
                            "verdict": ("PASS" if cis else "PARTIAL") if pts else "FAIL",
                            "normals_contribution": {
                                "n": len(nrm),
                                "mism_gain_sum_share": float(gs[[k in nrm for k in keys]].sum() / len(keys)) if nrm else 0.0,
                                "null_diff_sum_share": float(dn[[k in nrm for k in keys]].sum() / len(keys)) if nrm else 0.0}}
        # rho (preregistered) and the text crutch (descriptive)
        if c["blind"] in W and "orig" in W:
            d = (W[c["blind"]].loc[keys, "null"] - W["orig"].loc[keys, "null"]).to_numpy()
            m = boot_mean(d)
            r[f"{P}-rho"] = {"delta": m, "verdict": verdict(m["est"], m["lo"], m["hi"], 0, "gt0")}
        if "null" in W and "orig" in W:
            r["text_crutch_descriptive"] = boot_mean(
                (W["null"].loc[keys, "null"] - W["orig"].loc[keys, "null"]).to_numpy())
        # sufficiency / necessity of the extent attribute per arm (descriptive)
        sn = {}
        for arm, w in W.items():
            if not {c["suff"], c["nec"], "oracle", "null"} <= set(w.columns):
                continue
            g_ = gain(arm, keys)
            if abs(g_.mean()) < 0.5:
                continue
            sn[arm] = {"S_ext": boot_ratio(w.loc[keys, c["suff"]].to_numpy() - w.loc[keys, "null"].to_numpy(), g_),
                       "N_ext": boot_ratio(w.loc[keys, "oracle"].to_numpy() - w.loc[keys, c["nec"]].to_numpy(), g_)}
        r["suff_nec_descriptive"] = sn
        res[pop] = r
    out["criteria"] = res

    # ---- print
    for pop, r in res.items():
        print(f"\n=== population {pop} (n={len(pops[pop])})")
        for k, v in r.items():
            if k.endswith("descriptive"):
                continue
            print(f"  {k:7s} {v['verdict']:10s} " + summary(v))
        if "text_crutch_descriptive" in r:
            m = r["text_crutch_descriptive"]
            print(f"  crutch  (desc.)    Text-free null - Original null {m['est']:+.2f} [{m['lo']:+.2f}, {m['hi']:+.2f}]")
    f = INDEX / f"brt_audit_{ds}.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {f}")


def dims_for_all(c, keys) -> pd.Series:
    parts = []
    for t in c["targets"]:
        ks = [k for k in keys if k.startswith(t + "/")]
        if ks:
            parts.append(dims_for(t, ks))
    return pd.concat(parts)


def populations(ds: str, W: dict) -> dict:
    keys = next(iter(W.values())).index
    if ds == "BUSI":
        test = [k for k in keys if k.startswith("BUSI/")]
        both = list(keys)
        les = lambda ks: [k for k in ks if "normal" not in k]
        return {"test_all": test, "test_lesion": les(test), "testval_all": both, "testval_lesion": les(both)}
    return {"all": list(keys)}


def summary(v: dict) -> str:
    if "ratio" in v and "gain_arm" in v:
        r = v["ratio"]
        return (f"{v['arm']} keeps {r['est']*100:.1f}% [{r['lo']*100:.1f}, {r['hi']*100:.1f}] of Original's gain "
                f"({v['gain_arm']:+.2f} vs {v['gain_orig']:+.2f}), bar {v['bar']*100:.0f}%")
    if "span_orig" in v:
        r = v["ratio"]
        return (f"span Original {v['span_orig']['est']:+.4f} [{v['span_orig']['lo']:+.4f}, {v['span_orig']['hi']:+.4f}], "
                f"blind {v['span_blind']['est']:+.4f}; ratio {r['est']*100:.1f}% [{r['lo']*100:.1f}, {r['hi']*100:.1f}], bar <25%")
    if "orig_oracle" in v:
        return (f"Original oracle {v['orig_oracle']:.2f} (seeds {', '.join(f'{x:.2f}' for x in v['per_seed'])}) "
                f"vs released {v['released']:.2f}: {v['gap']:+.2f}, bar +-1.5")
    if "mism_gain" in v:
        g, d = v["mism_gain"], v["null_minus_textfree"]
        return (f"Mismatched gain {g['est']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}]; null - Text-free null "
                f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]; normals n={v['normals_contribution']['n']}")
    if "delta" in v:
        d = v["delta"]
        return f"blind null - Original null {d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"
    return ""


if __name__ == "__main__":
    main()
