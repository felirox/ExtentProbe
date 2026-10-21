"""ExtentSeg reader: criteria K-XS2a/b, K-XS2L, K-XS3, K-XG and K-XF.

ExtentSeg is MedCLIPSeg with the text branch replaced by a learned 20-bin extent bank and
a jointly trained image-only extent head. `xs2` models are trained without the area loss
(configs/Kvasir_ExtentSeg_noarea.yaml), `xs2f` models with it
(configs/Kvasir_ExtentSeg.yaml), and the `xs0f` controls with the area loss but no extent
input (configs/Kvasir_ExtentSeg_noextent.yaml). Conditions:

    xs2_pred      the model's own extent estimate, from the image only
    xs2_true      the smoothed true bin it was trained on (a ceiling, not a method)
    xs2_uniform   no extent information
    xs2_fixed     self-consistent decoding (re-bin the predicted area, 3 rounds)
    xs2_offset    same model; extent enters only as a per-bin logit offset on the
                  uniform pass, fitted on the Kvasir training split and applied with
                  the predicted bin

Preregistered bars, fixed before any ExtentSeg output existed, pooled over the four
domain-generalisation targets (ClinicDB, CVC300, BKAI, ColonDB; n=581), paired bootstrap
10 000, seed 0:

    K-XS2a  xs2_pred − best stage-1 annotation-free condition (fine3/fine20, higher DG
            mean): PASS iff point ≥ 0 and CI lower ≥ −0.5
    K-XS2b  xs2_pred − xs2_offset: PASS iff point ≥ 2.0 and CI excludes 2.0
    K-XS2L  xs2_pred − the released checkpoint's `oracle` (caption written from the
            test mask): PASS iff CI excludes 0 (above); "ExtentSeg against the
            published model" in the paper
    K-XS3   xs2_fixed − xs2_pred: PASS iff point ≥ +1.0 and CI excludes 0;
            images whose bin moves (start ≠ final) reported per target
    K-XF    xs2f_pred − xs2_pred: PASS iff point ≥ +0.5 and CI excludes 0
Descriptive: xs2_true − xs2_pred (estimator gap), extent-head exact / ±1-bin accuracy and
MAE in bins per target, xs2_uniform against T-null (crutch readout).

The xs2_fixed, xs2_offset, xs2_guided and xs2_marg / xs2_margdice conditions are produced
by code that is not part of this release. Each read of them is optional: it is skipped
(printed as not readable) when the condition is absent from the score files. The released
xs2f_s1 score files do include xs2_fixed and xs2_offset.

Usage:
    python -m extentprobe.extentseg_audit --tag xs2f_s1   # data/scores/xs2_audit_xs2f_s1.json
    python -m extentprobe.extentseg_audit --control       # data/scores/xs2_control_audit.json
    python -m extentprobe.extentseg_audit --tag xs2_smoke --allow-partial   # mechanics only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.extentseg_audit_common import DG, INDEX, NBOOT, SEED, TARGETS, boot, dg_only

XS2 = ["xs2_pred", "xs2_true", "xs2_uniform", "xs2_fixed", "xs2_guided", "xs2_offset", "xs2_offset_global"]
N3 = ["xs2_pred", "xs2_marg", "xs2_margdice"]


def load_tag(tag, conds, allow_partial=False):
    frames = []
    for tgt in TARGETS:
        f = INDEX / (f"scores_Kvasir__{tgt}__{tag}.parquet" if tag else f"scores_Kvasir__{tgt}.parquet")
        if f.exists():
            d = pd.read_parquet(f)
            d = d[d["condition"].isin(conds)].copy()
            d["target"] = tgt
            d["key"] = tgt + "/" + d["image"].astype(str)
            frames.append(d)
    if not frames:
        return None
    d = pd.concat(frames, ignore_index=True)
    got = sorted(d["target"].unique())
    if len(got) < len(TARGETS) and not allow_partial:
        print(f"  ! {tag}: {len(got)}/5 targets ({', '.join(got)}), not read")
        return None
    return d


def wide(d):
    return d.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first")


def paired(a, b, rng):
    keys = a.dropna().index.intersection(b.dropna().index)
    if len(keys) == 0:
        return None
    m, lo, hi = boot((a.loc[keys] - b.loc[keys]).to_numpy() * 100, rng)
    return m, lo, hi, int(len(keys))


def show(name, r, verdict):
    if r is None:
        print(f"{name:7s} not readable yet"); return None
    m, lo, hi, k = r
    print(f"{name:7s} {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  n={k}  {verdict}")
    return {"delta": m, "ci": [lo, hi], "n": k, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="xs2_s1")
    ap.add_argument("--f-tag", default="xs2f_s1")
    ap.add_argument("--allow-partial", action="store_true", help="mechanics check only; never a verdict")
    ap.add_argument("--control", action="store_true",
                    help="K-XF0 / K-XF1 read against the extent-free controls (xs0_s1, xs0f_s1); "
                         "writes xs2_control_audit.json")
    ap.add_argument("--n3", action="store_true",
                    help="K-N3 marginalised-decode read (xs2_marg / xs2_margdice vs xs2_pred). "
                         "Reads nothing unless the marg conditions are scored.")
    ap.add_argument("--c0-tag", default="xs0_s1")
    ap.add_argument("--c0f-tag", default="xs0f_s1")
    args = ap.parse_args()
    if args.control:
        return control(args)
    if args.n3:
        return n3(args)
    rng = np.random.default_rng(SEED)
    out = {"n_boot": NBOOT, "seed": SEED, "tag": args.tag, "partial": args.allow_partial}

    d = load_tag(args.tag, XS2, args.allow_partial)
    if d is None:
        print(f"{args.tag}: not fully scored yet."); return
    w = wide(d)
    have = [c for c in XS2 if c in w.columns]
    print(f"{args.tag}: conditions {have}; targets {sorted(d['target'].unique())}")
    if args.allow_partial:
        print("  (--allow-partial: mechanics only, not a verdict)")

    print(f"\n{'scope':6s} {'n':>4s} " + " ".join(f"{c[4:]:>9s}" for c in have))
    for scope, ww in (("all", w), ("DG", dg_only(w))):
        if len(ww):
            print(f"{scope:6s} {len(ww):4d} " + " ".join(f"{ww[c].mean()*100:9.2f}" for c in have))
            out.setdefault("dsc", {})[scope] = {c: float(ww[c].mean()) * 100 for c in have}
    per = {t: {c: float(w.loc[[k.startswith(t + '/') for k in w.index], c].mean()) * 100 for c in have}
           for t in sorted(d["target"].unique())}
    out["per_target"] = per
    for t, v in per.items():
        print(f"  {t:9s} " + "  ".join(f"{c[4:]} {x:.1f}" for c, x in v.items()))

    # references
    rel = load_tag(None, ["oracle"], allow_partial=True)
    relw = wide(rel) if rel is not None else None
    # The stage-1 comparison uses the annotation-free describer B (`x_fineN_hB`).
    # `x_fineN_pred` is caption-assisted (see estimator_leak_check) and is printed only
    # as a labelled line.
    s1, s1_ca = {}, {}
    for n in (3, 20):
        x = load_tag(f"xs_fine{n}_s1", [f"x_fine{n}_hB", f"x_fine{n}_pred"], allow_partial=True)
        if x is not None:
            xw = wide(x)
            if f"x_fine{n}_hB" in xw:
                s1[n] = xw[f"x_fine{n}_hB"]
            if f"x_fine{n}_pred" in xw:
                s1_ca[n] = xw[f"x_fine{n}_pred"]
    tnull = load_tag("rt_null_s1", ["null"], allow_partial=True)

    dw = dg_only(w)
    print("\n" + "=" * 78)
    # K-XS2a
    if s1:
        best = max(s1, key=lambda n: dg_only(s1[n].to_frame()).iloc[:, 0].mean())
        r = paired(dw["xs2_pred"], dg_only(s1[best].to_frame()).iloc[:, 0], rng)
        v = None if r is None else ("PASS" if r[0] >= 0 and r[1] >= -0.5 else "MISS")
        out["K-XS2a"] = show("K-XS2a", r, f"{v} vs fine{best} hB (bar: point ≥ 0, CI lower ≥ −0.5)")
    for n, s in s1_ca.items():
        r = paired(dw["xs2_pred"], dg_only(s.to_frame()).iloc[:, 0], rng)
        if r:
            print(f"        (caption-assisted, not used) vs fine{n} pred {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
    # K-XS2b is fair only if the offset control applied the same predicted bin as
    # xs2_pred (the offset control replays infer's seeded p_hat pass in a separate process).
    same_bin = None
    if "xs2_offset" in w:
        a = d[d.condition == "xs2_pred"].set_index("key")["xs2_bin_pred"]
        b = d[d.condition == "xs2_offset"].set_index("key")["xs2_bin_pred"]
        k = a.index.intersection(b.index)
        same_bin = float((a.loc[k] == b.loc[k]).mean() * 100) if len(k) else None
        print(f"        offset control used the same predicted bin as xs2_pred on {same_bin:.1f} % of {len(k)} images")
        out["offset_same_bin_pct"] = same_bin
    # K-XS2b
    if "xs2_offset" in w and (same_bin is None or same_bin < 100.0):
        print("K-XS2b  not read: the offset control did not use xs2_pred's bins on every image")
    elif "xs2_offset" in w:
        r = paired(dw["xs2_pred"], dw["xs2_offset"], rng)
        v = None if r is None else ("PASS" if r[0] >= 2.0 and r[1] > 2.0 else "MISS")
        out["K-XS2b"] = show("K-XS2b", r, f"{v} (bar: point ≥ 2.0, CI excludes 2.0)")
        if "xs2_offset_global" in w:
            g = paired(dw["xs2_pred"], dw["xs2_offset_global"], rng)
            if g:
                print(f"        (single global offset) {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]")
    else:
        print("K-XS2b  not readable yet (xs2_offset not scored)")
    # K-XS2L: against the released checkpoint's oracle caption
    if relw is not None:
        r = paired(dw["xs2_pred"], dg_only(relw)["oracle"], rng)
        v = None if r is None else ("PASS" if r[1] > 0 else ("KILL" if r[2] < 0 else "MISS (CI spans 0)"))
        out["K-XS2L"] = show("K-XS2L", r, f"{v} vs the released checkpoint's oracle (bar: CI excludes 0, above)")
    # K-XS3
    if "xs2_fixed" in w:
        r = paired(dw["xs2_fixed"], dw["xs2_pred"], rng)
        v = None if r is None else ("PASS" if r[0] >= 1.0 and r[1] > 0 else "MISS")
        out["K-XS3"] = show("K-XS3", r, f"{v} (bar: point ≥ +1.0, CI excludes 0)")
        fx = d[d.condition == "xs2_fixed"].dropna(subset=["xs2_fp_bins"])
        if len(fx):
            tr = fx["xs2_fp_bins"].str.split(",")
            fx = fx.assign(moved=tr.apply(lambda x: x[0] != x[-1]),
                           final=tr.apply(lambda x: int(x[-1])),
                           settled=tr.apply(lambda x: x[-1] == x[-2]))
            mv = fx.groupby("target")["moved"].agg(["sum", "count"])
            print("        bin moved (start≠final): " + "  ".join(f"{t} {int(r_['sum'])}/{int(r_['count'])}" for t, r_ in mv.iterrows()))
            print(f"        settled (last two rounds equal): {fx['settled'].mean()*100:.1f} %")
            out["K-XS3_moved"] = {t: [int(r_["sum"]), int(r_["count"])] for t, r_ in mv.iterrows()}
    else:
        print("K-XS3   not readable yet (xs2_fixed not scored)")
    # K-XG (extent guidance; its weight w is fitted on the Kvasir validation split)
    if "xs2_guided" in w:
        r = paired(dw["xs2_guided"], dw["xs2_pred"], rng)
        v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
        gw = INDEX / f"xs2_guidance_{args.tag}.json"
        wtxt = json.loads(gw.read_text())["chosen_w"] if gw.exists() else "?"
        out["K-XG"] = show("K-XG", r, f"{v} w={wtxt} (bar: point ≥ +0.5, CI excludes 0)")
    else:
        print("K-XG    not readable yet (xs2_guided not scored)")
    # K-XF
    f = load_tag(args.f_tag, ["xs2_pred"], args.allow_partial)
    if f is not None:
        r = paired(dg_only(wide(f))["xs2_pred"], dw["xs2_pred"], rng)
        v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
        out["K-XF"] = show("K-XF", r, f"{v} {args.f_tag} − {args.tag} (bar: point ≥ +0.5, CI excludes 0)")
    else:
        print(f"K-XF    not readable yet ({args.f_tag} not scored)")

    print("\n--- descriptive ---")
    if "xs2_true" in w:
        r = paired(dw["xs2_true"], dw["xs2_pred"], rng)
        print(f"  estimator gap xs2_true − xs2_pred, DG: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
        out["estimator_gap"] = r[:3]
    if "xs2_uniform" in w and tnull is not None:
        tn = wide(tnull)["null"]
        r = paired(w["xs2_uniform"], tn, rng)
        if r:
            print(f"  crutch readout: xs2_uniform − T-null (null), all n={r[3]}: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]"
                  f"  (for reference, T-orig under null is 3.82 below T-null)")
            out["crutch_uniform_vs_tnull"] = r[:3]
    pr = d[d.condition == "xs2_pred"].dropna(subset=["xs2_bin_pred", "xs2_bin_true"])
    if len(pr):
        e = (pr["xs2_bin_pred"] - pr["xs2_bin_true"]).abs()
        acc = pr.assign(e=e).groupby("target")["e"].agg(
            exact=lambda x: (x == 0).mean() * 100, within1=lambda x: (x <= 1).mean() * 100, mae="mean")
        print("  extent head (argmax vs true bin):")
        for t, r_ in acc.iterrows():
            print(f"    {t:9s} exact {r_['exact']:5.1f} %   ±1 bin {r_['within1']:5.1f} %   MAE {r_['mae']:.2f} bins")
        out["extent_head"] = acc.to_dict(orient="index")
    name = f"xs2_audit_{args.tag}" + ("_partial" if args.allow_partial else "") + ".json"
    (INDEX / name).write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {INDEX / name}")


def n3(args):
    """K-N3 (preregistered): marginalised decoding.

        `xs2_marg - xs2_pred` >= +0.5 pooled DG (n=581), paired bootstrap 10 000 (seed 0),
        CI excluding 0. Read on xs2f_s1 and xs2_s1; a pass at one seed is confirmed at the
        other seeds.

    `xs2_margdice - xs2_pred` (the Dice-optimal-threshold variant) is printed under the
    same bar. Also printed, per target, are the mean Dice-optimal threshold and the share
    of images where it is 0.5 (there margdice equals marg by construction), which shows
    whether the margdice variant differs from marg at all.

    Skipped, with nothing written, when the marg conditions have not been scored.
    """
    rng = np.random.default_rng(SEED)
    out = {"n_boot": NBOOT, "seed": SEED, "bar": "point >= +0.5 and CI excludes 0"}
    for tag in (args.f_tag, args.tag):
        d = load_tag(tag, N3, args.allow_partial)
        if d is None:
            print(f"{tag}: xs2_marg not scored yet; K-N3 not readable"); continue
        w = wide(d)
        if "xs2_marg" not in w.columns:
            print(f"{tag}: no xs2_marg column; K-N3 not readable"); continue
        dw = dg_only(w)
        print(f"\n{tag}: DG n={len(dw)}  " + "  ".join(f"{c[4:]} {dw[c].mean()*100:.2f}"
                                                      for c in w.columns if c in N3))
        res = {}
        for c in ("xs2_marg", "xs2_margdice"):
            if c not in w.columns:
                continue
            r = paired(dw[c], dw["xs2_pred"], rng)
            v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
            res[c] = show(f"K-N3 {c[4:]}", r, f"{v} {tag} {c[4:]} − pred (bar: point ≥ +0.5, CI excludes 0)")
        th = d[d.condition == "xs2_margdice"].dropna(subset=["xs2_marg_thresh"])
        if len(th):
            g = th.groupby("target")["xs2_marg_thresh"]
            print("        Dice-optimal threshold: " + "  ".join(
                f"{t} mean {g.mean()[t]:.2f} (=0.5 on {100*(th[th.target==t].xs2_marg_thresh==0.5).mean():.0f} %)"
                for t in sorted(th["target"].unique())))
            res["thresh_mean"] = {t: float(g.mean()[t]) for t in g.mean().index}
        out[tag] = res
    if not args.allow_partial and len(out) > 3:
        (INDEX / "xs2_n3_audit.json").write_text(json.dumps(out, indent=1, default=float))
        print(f"wrote {INDEX / 'xs2_n3_audit.json'}")


def control(args):
    """Read against the extent-free controls (registration/04_extentseg_control.md).

    K-XF0: xs0f - xs0 >= +0.5 pooled DG (n=581), CI excluding 0 (the area loss helps with
           no extent input).
    K-XF1: xs2f_pred - xs0f >= +0.5, CI excluding 0 (the extent input adds to the area
           loss; "Extent input of ExtentSeg" in the paper).
    xs0/xs0f are scored on `xs2_uniform`, the only input they were trained with; `xs2_pred`
    is printed as a descriptive check only. Also descriptive: xs0 - T-null (null caption),
    paired. Output: data/scores/xs2_control_audit.json.
    """
    rng = np.random.default_rng(SEED)
    c0 = load_tag(args.c0_tag, ["xs2_uniform", "xs2_pred"], args.allow_partial)
    c0f = load_tag(args.c0f_tag, ["xs2_uniform", "xs2_pred"], args.allow_partial)
    xf = load_tag(args.f_tag, ["xs2_pred"], args.allow_partial)
    tnull = load_tag("rt_null_s1", ["null"], allow_partial=True)
    out = {"n_boot": NBOOT, "seed": SEED, "partial": args.allow_partial}
    for name, d in ((args.c0_tag, c0), (args.c0f_tag, c0f)):
        if d is not None:
            w = wide(d)
            print(f"{name}: DG " + "  ".join(f"{c} {dg_only(w)[c].mean()*100:.2f}" for c in w.columns)
                  + "  |  all " + "  ".join(f"{c} {w[c].mean()*100:.2f}" for c in w.columns))
    print("=" * 78)
    if c0 is not None and c0f is not None:
        a, b = dg_only(wide(c0f))["xs2_uniform"], dg_only(wide(c0))["xs2_uniform"]
        r = paired(a, b, rng)
        v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
        out["K-XF0"] = show("K-XF0", r, f"{v} {args.c0f_tag} − {args.c0_tag} (bar: point ≥ +0.5, CI excludes 0)")
    else:
        print("K-XF0   not readable yet")
    if xf is not None and c0f is not None:
        r = paired(dg_only(wide(xf))["xs2_pred"], dg_only(wide(c0f))["xs2_uniform"], rng)
        v = None if r is None else ("PASS" if r[0] >= 0.5 and r[1] > 0 else "MISS")
        out["K-XF1"] = show("K-XF1", r, f"{v} {args.f_tag} pred − {args.c0f_tag} (bar: point ≥ +0.5, CI excludes 0)")
    else:
        print("K-XF1   not readable yet")
    print("--- descriptive ---")
    if c0 is not None and tnull is not None:
        for scope, f in (("DG", dg_only), ("all", lambda x: x)):
            r = paired(f(wide(c0))["xs2_uniform"], f(wide(tnull))["null"], rng)
            if r:
                print(f"  {args.c0_tag} uniform − T-null null ({scope}, seed 1): {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] n={r[3]}")
    for name, d in ((args.c0_tag, c0), (args.c0f_tag, c0f)):
        if d is not None:
            r = paired(dg_only(wide(d))["xs2_pred"], dg_only(wide(d))["xs2_uniform"], rng)
            if r:
                print(f"  {name} pred − uniform (should be ≈ 0; p_hat is out of distribution): {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
    if not args.allow_partial:
        (INDEX / "xs2_control_audit.json").write_text(json.dumps(out, indent=1))
        print(f"wrote {INDEX / 'xs2_control_audit.json'}")


if __name__ == "__main__":
    main()
