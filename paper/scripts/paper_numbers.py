"""Compute every number the paper quotes.

    python paper/scripts/paper_numbers.py

Writes paper/data/numbers.json, then the LaTeX macros in paper/numbers.tex and the
source of each macro in paper/data/macro_sources.json. Retrained-model rows use
whatever seeds exist (a seed counts only when all five polyp targets are scored).
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import (DG, INDEX, PAPER, POLYP, boot_mean, boot_ratio, polyp, rng,
                    scores, seed_mean, seeds_of, wide)

OUT: dict = {}


def ci(t):
    return {"est": t[0], "lo": t[1], "hi": t[2]}


# ------------------------------------------------------------ released models
def released() -> None:
    lp = json.loads((INDEX / "leakage_protocol.json").read_text())
    OUT["protocol"] = lp
    OUT["sufficiency"] = json.loads((INDEX / "sufficiency_table.json").read_text())
    w = wide(polyp())
    g = w["oracle"] - w["null"]
    OUT["polyp_pooled"] = {
        "n": int(len(w)),
        "null": float(w["null"].mean()), "shuffled": float(w["shuffled"].mean()),
        "oracle": float(w["oracle"].mean()), "gain": float(g.mean()),
        "prior_share": ci(boot_ratio((w["shuffled"] - w["null"]).values, g.values)),
        "rock_minus_oracle": ci(boot_mean((w["x_noun_rock"] - w["oracle"]).values)),
        "coin_minus_oracle": ci(boot_mean((w["x_noun_coin"] - w["oracle"]).values)),
        "gib1_minus_null": ci(boot_mean((w["x_gib_1"] - w["null"]).values)),
        "gib2_minus_null": ci(boot_mean((w["x_gib_2"] - w["null"]).values)),
        "sizeonly": float(w["x_sizeonly"].mean()),
        "numeric": float(w["x_numeric"].mean()),
        "numeric_shuffled": float(w["x_numeric_shuffled"].mean()),
    }
    wd = wide(polyp(targets=DG))
    OUT["polyp_dg"] = {"n": int(len(wd)), "null": float(wd["null"].mean()),
                       "oracle": float(wd["oracle"].mean())}
    # the lexical scale axis: mean predicted area fraction per forced word
    a = wide(polyp(), "frac_pred")
    conds = ["null", "x_word_minuscule", "x_word_tiny", "x_sizeonly_small", "x_bare_small",
             "x_sizeonly_medium", "x_bare_medium", "x_sizeonly_large", "x_bare_large",
             "x_word_huge", "x_word_enormous", "x_gib_1", "x_gib_2", "x_size_small",
             "x_size_medium", "x_size_large", "oracle"]
    OUT["area_axis"] = {c: float(a[c].mean()) for c in conds if c in a}
    OUT["area_axis_gt"] = float(wide(polyp(), "frac_gt")["oracle"].mean())
    # gain by lesion size band (Kvasir-train decile edges), polyp + BUSI as in the audit
    edges = json.loads((INDEX / "area_stratified.json").read_text())["overall"]["kvasir_train_decile_edges"]
    fr = []
    for s, t in [("Kvasir", x) for x in POLYP] + [("BUSI", "BUSI")]:
        d = scores(s, t)
        fr.append(d)
    d = pd.concat(fr)
    wv = wide(d)
    gt = wide(d, "frac_gt")["oracle"]
    dec = np.searchsorted(edges, gt.values, side="right") + 1          # 1..10
    dec = pd.Series(np.where(gt.values > 0, dec, 0), index=gt.index)
    bands = {"small (D1-D3)": (1, 3), "medium (D4-D7)": (4, 7), "large (D8-D10)": (8, 10)}
    OUT["bands"] = {"n_total": int(len(wv))}
    for name, (lo, hi) in bands.items():
        k = dec[(dec >= lo) & (dec <= hi)].index
        OUT["bands"][name] = {"n": int(len(k)),
                              "gain": ci(boot_mean((wv.loc[k, "oracle"] - wv.loc[k, "null"]).values))}
    per = {}
    for q in range(1, 11):
        k = dec[dec == q].index
        per[q] = {"n": int(len(k)), "gain": float((wv.loc[k, "oracle"] - wv.loc[k, "null"]).mean()),
                  "null": float(wv.loc[k, "null"].mean()), "oracle": float(wv.loc[k, "oracle"].mean())}
    OUT["deciles"] = per
    for q in range(1, 11):
        k = dec[dec == q].index
        OUT["deciles"][q]["ci"] = list(boot_mean((wv.loc[k, "oracle"] - wv.loc[k, "null"]).values)[1:])
    OUT["decile_edges"] = edges
    # prior gain P and text gain G with CIs, per published model
    dec_ci = {}
    pairs = [("MedCLIPSeg Kvasir->" + t, "Kvasir", t) for t in POLYP] + \
            [("MedCLIPSeg BUSI->BUSI", "BUSI", "BUSI"), ("MedCLIPSeg Covid19->Covid19", "Covid19", "Covid19")]
    for name, src, tgt in pairs:
        w = wide(scores(src, tgt))
        dec_ci[name] = {"P": ci(boot_mean((w["shuffled"] - w["null"]).values)),
                        "G": ci(boot_mean((w["oracle"] - w["null"]).values))}
    rc = {c: pd.read_csv(INDEX / "reclmis_scores" / f"{c}.csv").set_index("image")["dice"] * 100
          for c in ("null", "shuffled", "x_lvit_original")}
    k = rc["null"].index
    dec_ci["RecLMIS Covid19->Covid19"] = {
        "P": ci(boot_mean((rc["shuffled"].loc[k] - rc["null"]).values)),
        "G": ci(boot_mean((rc["x_lvit_original"].loc[k] - rc["null"]).values))}
    OUT["decomp_ci"] = dec_ci
    OUT["threshold_knob"] = json.loads((INDEX / "threshold_knob.json").read_text())
    tk = pd.read_parquet(INDEX / "threshold_knob.parquet")
    tk = tk[~tk["target"].isin(["Kvasir", "BUSI"])]
    OUT["threshold_knob"].update({"n_dg": int(len(tk)), "per_image_best": float(tk["best_b"].mean() * 100),
                                  "sizeonly_dg": float(tk["sizeonly"].mean() * 100)})
    OUT["edge_qata"] = json.loads((INDEX / "area_rules_covid_summary.json").read_text())["Covid19->Covid19"]
    a_dg = wide(polyp(targets=DG), "frac_pred"); g_dg = wide(polyp(targets=DG), "frac_gt")
    OUT["calib_dg"] = {"null_area": float(a_dg["null"].mean() * 100), "true_area": float(g_dg["oracle"].mean() * 100),
                       "shuf_area": float(a_dg["shuffled"].mean() * 100)}
    OUT["reclmis"] = json.loads((INDEX / "reclmis_audit.json").read_text())


# ------------------------------------------------------- counterfactual retraining
ARMS = {"orig": "released captions", "nosize": "size-blind", "sizeonly": "size-only",
        "shuffled": "mismatched", "null": "text-free"}


def retraining() -> None:
    kr = json.loads((INDEX / "krt_audit.json").read_text())
    OUT["krt"] = {k: kr[k] for k in ("K-RT0", "K-RT1", "K-RT2", "K-RT3", "K-RT4") if k in kr}
    OUT["krt_released"] = kr.get("released")
    per = {}
    for arm in ARMS:
        for tag in seeds_of(arm):
            m = kr["models"].get(tag)
            if m is None:
                continue
            per[tag] = {"arm": arm, "dsc": m["dsc"], "span": m["steering_span"]}
    OUT["krt_models"] = per
    orig = seeds_of("orig")
    o_null = seed_mean(orig, "null")
    rel = {}
    for arm in ("nosize", "sizeonly", "shuffled", "null"):
        tags = seeds_of(arm)
        if not tags:
            continue
        a_null = seed_mean(tags, "null")
        k = a_null.index.intersection(o_null.index)
        rel[arm] = {"seeds": len(tags),
                    "delta": ci(boot_mean((a_null.loc[k] - o_null.loc[k]).values)),
                    "arm_null": float(a_null.mean()), "orig_null": float(o_null.mean())}
        # every seed pairing
        pairs = []
        for t in tags:
            for u in orig:
                pairs.append(float(wide(polyp(t))["null"].mean() - wide(polyp(u))["null"].mean()))
        rel[arm]["pairings"] = pairs
    OUT["reliance"] = rel
    # text benefit per arm, seed-mean (oracle - null)
    tb = {}
    for arm in ARMS:
        tags = seeds_of(arm)
        if tags:
            b = seed_mean(tags, "oracle") - seed_mean(tags, "null")
            tb[arm] = {"seeds": len(tags), "benefit": ci(boot_mean(b.values)),
                       "per_seed": [float((wide(polyp(t))["oracle"] - wide(polyp(t))["null"]).mean())
                                    for t in tags]}
    OUT["text_benefit"] = tb


# ------------------------------------- annotation-free alternatives (Table 5)
def xs_seeds(arm: str) -> list[str]:
    """ExtentSeg tags (xs2 / xs2f / xs0f) with all five polyp targets scored."""
    return [f"{arm}_s{k}" for k in (1, 2, 3)
            if all((INDEX / f"scores_Kvasir__{t}__{arm}_s{k}.parquet").exists() for t in POLYP)]


def honest() -> None:
    res = {}
    for scope, tg in (("all", POLYP), ("dg", DG)):
        rel = wide(polyp(targets=tg))
        leak = rel["oracle"]
        rows = {}

        def add(name, s, note=""):
            s = s.dropna()
            k = s.index.intersection(leak.index)
            rows[name] = {"n": int(len(k)), "dsc": float(s.loc[k].mean()),
                          "vs_leaked": ci(boot_mean((s.loc[k] - leak.loc[k]).values)), "note": note}

        add("released, empty caption", rel["null"])
        ar = INDEX / "area_rules_barepool.parquet"
        if ar.exists():
            g = pd.read_parquet(ar)
            g = g[g["dataset"].isin(tg)]
            add("edge-aligned cut", pd.Series(g["ens__grad"].values * 100,
                                              index=g["dataset"] + "/" + g["image"].astype(str)))
        add("released + image-only describer", rel["honest_B"])
        tn = seeds_of("null")
        if tn:
            add("text-free training", seed_mean(tn, "null", tg), f"{len(tn)} seed(s)")
        # ExtentSeg rows: per-image mean over every seed whose five targets are scored.
        for arm, cond, name in (("xs2", "xs2_pred", "ExtentSeg, no area loss"),
                                ("xs2f", "xs2_pred", "ExtentSeg"),
                                ("xs2f", "xs2_uniform", "ExtentSeg, extent withheld"),
                                ("xs0f", "xs2_pred", "ExtentSeg architecture, no extent input"),
                                ("xs2f", "xs2_true", "ExtentSeg, true extent")):
            tags = xs_seeds(arm)
            if tags:
                add(name, seed_mean(tags, cond, tg), f"{len(tags)} seed(s)")
                rows[name]["seeds"] = len(tags)
        to = seeds_of("orig")
        add("retrained, leaked caption", seed_mean(to, "oracle", tg), f"{len(to)} seeds")
        add("released, leaked caption", leak)
        res[scope] = rows
    OUT["honest"] = res
    # ExtentSeg against its controls, per-image seed means, paired bootstrap
    xs = {}
    for scope, tg in (("all", POLYP), ("dg", DG)):
        a = seed_mean(xs_seeds("xs2f"), "xs2_pred", tg)
        at = seed_mean(xs_seeds("xs2f"), "xs2_true", tg)
        d = {}
        for key, b in (("vs_noE", seed_mean(xs_seeds("xs0f"), "xs2_pred", tg)),
                       ("vs_noA", seed_mean(xs_seeds("xs2"), "xs2_pred", tg)),
                       ("vs_TF", seed_mean(seeds_of("null"), "null", tg))):
            k = a.index.intersection(b.index)
            d[key] = ci(boot_mean((a.loc[k] - b.loc[k]).values))
        # seed pairings (descriptive): ExtentSeg seed i against control seed j, image means
        for key, (arm, cond) in (("vs_noE", ("xs0f", "xs2_pred")), ("vs_noA", ("xs2", "xs2_pred"))):
            pa = [seed_mean([t], "xs2_pred", tg) for t in xs_seeds("xs2f")]
            pb = [seed_mean([t], cond, tg) for t in xs_seeds(arm)]
            diffs = [float(x.loc[x.index.intersection(y.index)].mean() - y.loc[x.index.intersection(y.index)].mean())
                     for x in pa for y in pb]
            d[key]["pairings_pos"], d[key]["pairings_n"] = int(sum(v > 0 for v in diffs)), len(diffs)
        r = seed_mean(seeds_of("orig"), "oracle", tg)
        k = at.index.intersection(r.index)
        d["true_vs_retleak"] = ci(boot_mean((at.loc[k] - r.loc[k]).values))
        xs[scope] = d
    OUT["xs_controls"] = xs
    # ExtentSeg head accuracy and own-estimate gap
    xa = json.loads((INDEX / "xs2_audit_xs2f_s1.json").read_text())
    OUT["xs2f_audit"] = {k: xa[k] for k in ("K-XS2a", "K-XS2L", "estimator_gap", "extent_head") if k in xa}
    # describer + SAM + estimator requirement come from audited summaries
    OUT["sam_area"] = json.loads((INDEX / "sam_area_summary.json").read_text())


# -------------------------------------------------------------- leak score
def leak() -> None:
    OUT["leak"] = json.loads((INDEX / "caption_leak_score.json").read_text())
    OUT["leak_covid_cf"] = json.loads((INDEX / "covid19_cf_leak_check.json").read_text())


# ------------------------------------------------------- robustness analyses
def robust() -> None:
    OUT["hier_boot"] = json.loads((INDEX / "p1fix_hier_bootstrap.json").read_text())["stats"]
    OUT["hier_pairings"] = json.loads((INDEX / "p1fix_hier_bootstrap.json").read_text())["pairings"]
    # CVC-300 captions: how many say "small", and the in-sample R^2 of size-word group means on log area
    c = pd.read_parquet(INDEX / "scores_Kvasir__CVC300.parquet")
    c = c[(c.condition == "oracle") & (c.n_gt > 0)]
    w = c.caption.str.extract(r"\b(small|medium|large)\b")[0].fillna("none")
    la = np.log(c.n_gt.astype(float))
    ss_tot = float(((la - la.mean()) ** 2).sum())
    ss_within = float(((la - la.groupby(w).transform("mean")) ** 2).sum())
    OUT["cvc300_words"] = {"n": int(len(c)), "small": int((w == "small").sum()), "ceiling": 1 - ss_within / ss_tot}
    OUT["edge_loto"] = json.loads((INDEX / "p1fix_edge_loto.json").read_text())[
        "schemes"]["primary_barepool_pooled"]["polyp_all"]
    d = json.loads((INDEX.parent / "qata_deriv" / "derivability.json").read_text())["test_frozen_rule"]
    OUT["qata_zone_rule"] = {"exact": d["exact"], "ci": d["exact_ci95_cluster"],
                             "majority": d["majority_baseline_exact"],
                             "laterality": d["laterality_agree"], "count_cc": d["count_agree_cc"]}
    OUT["amend1"] = json.loads((INDEX / "p1fix_amend1.json").read_text())
    OUT["ckpt_best"] = json.loads((INDEX / "p1fix_ckpt_best.json").read_text())["summary"]
    OUT["brt"] = json.loads((INDEX / "brt_audit_BUSI.json").read_text())
    OUT["qrt"] = json.loads((INDEX / "brt_audit_Covid19.json").read_text())
    OUT["qrt_hier"] = json.loads((INDEX / "p1fix_hier_bootstrap_qata.json").read_text())
    # rho of the QaTa Zone-only models (all 2113 images, seed means), same rule as retrain_audit_busi_qata's rho
    w = {}
    for arm in ("orig", "zoneonly"):
        fr = [pd.read_parquet(INDEX / f"scores_Covid19__Covid19__qrt_{arm}_s{k}.parquet") for k in (1, 2, 3)]
        w[arm] = sum(f[f.condition == "null"].set_index("image")["dsc"] for f in fr) / 3 * 100
    OUT["qrt_rho_zoneonly"] = ci(boot_mean((w["zoneonly"] - w["orig"].loc[w["zoneonly"].index]).to_numpy()))
    # rho of the BUSI Size-only models (lesion images, seed means), same rule as retrain_audit_busi_qata's rho
    w = {}
    for arm in ("orig", "sizeonly"):
        fr = [pd.read_parquet(INDEX / f"scores_BUSI__BUSI__brt_{arm}_s{k}.parquet") for k in (1, 2, 3)]
        w[arm] = sum(f[f.condition == "null"].set_index("image")["dsc"] for f in fr) / 3 * 100
    les = [i for i in w["orig"].index if "normal" not in i]
    d = (w["sizeonly"].loc[les] - w["orig"].loc[les]).to_numpy()
    OUT["brt_rho_sizeonly"] = ci(boot_mean(d))
    # released BUSI attribute sufficiency on the 65 lesion images (Fig. attributes); the template's
    # isolated captions keep the class word where the caption has one, x_sizeonly_strict does not
    st = pd.read_parquet(INDEX / "scores_BUSI__BUSI.parquet")
    sw = st.pivot_table(index="image", columns="condition", values="dsc", aggfunc="first") * 100
    sw = sw.loc[[i for i in sw.index if "normal" not in i]]
    g = (sw["oracle"] - sw["null"]).to_numpy()
    OUT["busi_lesion_attrs"] = {"n": int(len(sw)), **{
        a: ci(boot_ratio((sw[c] - sw["null"]).to_numpy() * 100, g * 100))
        for a, c in (("extent_classword", "x_sizeonly"), ("location", "x_locationonly"),
                     ("count", "x_countonly"), ("shape", "x_shapeonly"))}}


# ------------------------------------- further analyses and sensitivity checks
SENS = ("sens_dedup", "sens_cluster", "sens_tables", "sens_misc", "sens_sametext")


def extra() -> None:
    """Inputs of the part0() macros, and the sensitivity JSONs (paper/data/sens_*.json).

    Each sensitivity JSON is copied whole except its list of input files and hashes
    (`inputs`, `header.inputs`), which stays in the JSON itself."""
    # caption-only leakage of the BUSI / QaTa-COV19 counterfactual training-caption sets (fig_leak (d))
    OUT["leak_rt"] = json.loads((INDEX / "rtgen_caption_leak.json").read_text())
    OUT["describer_eq1"] = json.loads((INDEX / "p1fix_describer_eq1.json").read_text())
    OUT["qata_deriv_classifier"] = json.loads(
        (INDEX.parent / "qata_deriv" / "derivability.json").read_text())["classifier"]
    # the rest of derivability.json (Appendix E: side convention, selected rule, frozen-rule test metrics)
    OUT["qata_deriv"] = {k: v for k, v in json.loads(
        (INDEX.parent / "qata_deriv" / "derivability.json").read_text()).items() if k != "classifier"}
    OUT["leak_audit_datasets"] = json.loads((INDEX / "leak_audit_datasets.json").read_text())
    OUT["paraphrase_audit"] = json.loads((INDEX / "paraphrase_audit.json").read_text())
    # text gain of the BUSI / QaTa-COV19 retrained models with 95% CIs (fig_leak panel (d)); same estimator as
    # OUT["text_benefit"]: per-image seed-mean (oracle - null), paired image bootstrap, fresh default_rng(0).
    # BUSI: the 65 test images with a lesion (as R2/R3); QaTa-COV19: all 2113 test images.
    tbr = {}
    for ds, tgt, pre, arms in (("BUSI", "BUSI", "brt", ("orig", "sizeonly", "nosize", "shuffled", "null")),
                               ("Covid19", "Covid19", "qrt", ("orig", "zoneonly", "zoneblind", "null"))):
        tbr[ds] = {}
        for arm in arms:
            fr = [pd.read_parquet(INDEX / f"scores_{ds}__{tgt}__{pre}_{arm}_s{k}.parquet") for k in (1, 2, 3)]
            per = [f.pivot_table(index="image", columns="condition", values="dsc", aggfunc="first") * 100 for f in fr]
            b = sum(p["oracle"] - p["null"] for p in per) / 3
            if ds == "BUSI":
                b = b.loc[[i for i in b.index if "normal" not in i]]
            assert not b.isna().any()
            tbr[ds][arm] = {"benefit": ci(boot_mean(b.to_numpy())), "seeds": 3,
                            "population": "test_lesion" if ds == "BUSI" else "all", "n": int(len(b))}
    assert tbr["BUSI"]["orig"]["n"] == 65 and tbr["Covid19"]["orig"]["n"] == 2113
    OUT["text_benefit_rt"] = tbr
    sens = {}
    for name in SENS:
        d = json.loads((PAPER / "data" / f"{name}.json").read_text())
        d.pop("inputs", None)
        if isinstance(d.get("header"), dict):
            d["header"].pop("inputs", None)
        sens[name] = d
    OUT["sens"] = sens


if __name__ == "__main__":
    released()
    retraining()
    honest()
    leak()
    robust()
    extra()
    p = PAPER / "data" / "numbers.json"
    p.write_text(json.dumps(OUT, indent=1, default=float))
    print("wrote", p)


# ------------------------------------------------------------------ macros
def f1(x):
    return f"{x:.1f}".replace("-", "\\ensuremath{-}")


def f2(x):
    return f"{x:.2f}".replace("-", "\\ensuremath{-}")


def sg(x, d=2):
    s = f"{x:+.{d}f}"
    return s.replace("-", "\\ensuremath{-}") if s.startswith("-") else s


def z(x, d=2):
    """Like f1/f2, but a value that rounds to zero prints without a minus sign."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "\\ensuremath{-}")


def z1(x):
    return z(x, 1)


def zs(x, d=2):
    """Like sg, but a value that rounds to zero prints as 0.00 (no sign)."""
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        return s[1:]
    return s.replace("-", "\\ensuremath{-}") if s.startswith("-") else s


def zs1(x):
    return zs(x, 1)


NAME_RE = re.compile(r"[A-Za-z]+")
SRC: dict[str, str] = {}          # "\n<Name>" / "\s<Name>" -> source of the value (for macro_sources.json)
CHECKED: list[str] = []           # macros whose value was asserted against an expected value


def plain(v: str) -> str:
    return v.replace("\\ensuremath{-}", "-")


def _put(d: dict, prefix: str, name: str, val: str, src: str, expect=None) -> None:
    assert NAME_RE.fullmatch(name), f"macro name not letters-only: {name!r}"
    assert name not in d, f"macro name collision: \\{prefix}{name}"
    for bad in ("_", "%", "&", "#", "^", "{", "}"):
        assert bad not in plain(val).replace("\\ensuremath", ""), f"LaTeX-unsafe value in \\{prefix}{name}: {val!r}"
    d[name] = val
    SRC[f"\\{prefix}{name}"] = src
    if expect is not None:
        assert plain(val) == str(expect), f"\\{prefix}{name} = {plain(val)!r}, expected {expect!r} ({src})"
        CHECKED.append(f"\\{prefix}{name}")


# Table 2 rows: macro set name, protocol key, sufficiency_table key, paraphrase/rules pair key, display name
T2 = [("Kvasir", "MedCLIPSeg Kvasir->Kvasir", "  Kvasir", "Kvasir->Kvasir", "Kvasir-SEG"),
      ("Clinic", "MedCLIPSeg Kvasir->ClinicDB", "  ClinicDB", "Kvasir->ClinicDB", "CVC-ClinicDB"),
      ("CvcThree", "MedCLIPSeg Kvasir->CVC300", "  CVC300", "Kvasir->CVC300", "CVC-300"),
      ("Bkai", "MedCLIPSeg Kvasir->BKAI", "  BKAI", "Kvasir->BKAI", "BKAI-IGH"),
      ("Colon", "MedCLIPSeg Kvasir->ColonDB", "  ColonDB", "Kvasir->ColonDB", "CVC-ColonDB"),
      ("Busi", "MedCLIPSeg BUSI->BUSI", "BUSI", "BUSI->BUSI", "BUSI"),
      ("Qata", "MedCLIPSeg Covid19->Covid19", "QaTa-COV19", "Covid19->Covid19", "QaTa-COV19")]
EXT = "extent (size / lobe)"


def part0(O: dict, m: dict) -> None:
    """Further \\n macros. Each value is asserted against its reference value, so
    `make numbers` fails if a source changes."""
    def put(name, val, src, expect=None):
        _put(m, "n", name, val, src, expect)

    put("CalibShuf", f1(O["calib_dg"]["shuf_area"]), 'numbers.json["calib_dg"]["shuf_area"]', "5.7")
    # caption-only leakage score I_ext (tercile, excess over the permutation null) and R^2_cap
    L = O["leak"]["datasets"]
    iext = {"Kvasir/Train": ("KvasirTr", "0.56"), "Kvasir/Test": ("KvasirTe", "0.57"),
            "ClinicDB/Train": ("ClinicTr", "0.44"), "ClinicDB/Test": ("ClinicTe", "0.48"),
            "CVC300/Test": ("CvcThreeTe", "0.02"), "ColonDB/Test": ("ColonTe", "0.35"),
            "BKAI/Train": ("BkaiTr", "0.18"), "BKAI/Test": ("BkaiTe", "0.28"),
            "BUSI/Train": ("BusiTr", "0.48"), "BUSI/Test": ("BusiTe", "0.47"),
            "Covid19/Train": ("QataTr", "0.50"), "Covid19/Test": ("QataTe", "0.52")}
    for k, (nm, e) in iext.items():
        put("Iext" + nm, z(L[k]["mi"]["tercile"]["mi_excess_over_H"]),
            f'numbers.json["leak"]["datasets"]["{k}"]["mi"]["tercile"]["mi_excess_over_H"]', e)
    put("IextCvcThreeP", z(L["CVC300/Test"]["mi"]["tercile"]["p_perm"]),
        'numbers.json["leak"]["datasets"]["CVC300/Test"]["mi"]["tercile"]["p_perm"]', "0.31")
    rtr = {"Kvasir/Train": ("Kvasir", "0.77"), "ClinicDB/Train": ("Clinic", "0.68"), "BKAI/Train": ("Bkai", "0.48"),
           "BUSI/Train": ("Busi", "0.72"), "Covid19/Train": ("Qata", "0.74")}
    rte = {"Kvasir/Test": ("Kvasir", "0.70"), "ClinicDB/Test": ("Clinic", "0.54"), "CVC300/Test": ("CvcThree", "0.24"),
           "ColonDB/Test": ("Colon", "0.71"), "BKAI/Test": ("Bkai", "0.59"), "BUSI/Test": ("Busi", "0.60"),
           "Covid19/Test": ("Qata", "0.77")}
    for tag, dd in (("Tr", rtr), ("Te", rte)):
        for k, (nm, e) in dd.items():
            put("Rcap" + tag + nm, z(L[k]["ridge"]["r2"]), f'numbers.json["leak"]["datasets"]["{k}"]["ridge"]["r2"]', e)
    cf = O["leak"]["kvasir_cf"]
    for a, nm, e in (("orig", "Orig", "0.77"), ("sizeonly", "SizeOnly", "0.76"), ("nosize", "SizeBlind", "0.37"),
                     ("shuffled", "Shuf", "-0.01"), ("null", "TF", "0.00")):
        put("RcapCF" + nm, z(cf[f"{a}/Train"]["ridge"]["r2"]), f'numbers.json["leak"]["kvasir_cf"]["{a}/Train"]["ridge"]["r2"]', e)
    # no IextCFShuf here (the Mismatched token depends on the image's own caption); sens_misc gives \sIextCFShuf
    for a, nm, e in (("orig", "Orig", "0.56"), ("sizeonly", "SizeOnly", "0.56"), ("nosize", "SizeBlind", "0.16"),
                     ("null", "TF", "0.00")):
        put("IextCF" + nm, z(cf[f"{a}/Train"]["mi"]["tercile"]["mi_excess_over_H"]),
            f'numbers.json["leak"]["kvasir_cf"]["{a}/Train"]["mi"]["tercile"]["mi_excess_over_H"]', e)
    put("IextCFTFP", z(cf["null/Train"]["mi"]["tercile"]["p_perm"]),
        'numbers.json["leak"]["kvasir_cf"]["null/Train"]["mi"]["tercile"]["p_perm"]', "0.48")
    put("SizeOnlyDistinct", str(cf["sizeonly/Train"]["n_distinct_captions"]),
        'numbers.json["leak"]["kvasir_cf"]["sizeonly/Train"]["n_distinct_captions"]', "19")
    # BUSI / QaTa-COV19 counterfactual caption sets; mi_excess_over_H as in extentprobe/caption_leak_score.py
    rt = O["leak_rt"]

    def excess(t):
        return 0.0 if t["mi_bits"] <= 0 else t["mi_over_H"] * (1 - t["null_mean"] / t["mi_bits"])
    for key, nm, e in (("Covid19/orig/Train", "QIextCFOrig", "0.50"), ("Covid19/zoneonly/Train", "QIextCFZoneOnly", "0.47"),
                       ("Covid19/zoneblind/Train", "QIextCFZoneBlind", "0.19"), ("BUSI/orig/Train", "BIextCFOrig", "0.40"),
                       ("BUSI/sizeonly/Train", "BIextCFSizeOnly", "0.45"), ("BUSI/nosize/Train", "BIextCFSizeBlind", "0.21"),
                       ("BUSI/shuffled/Train", "BIextCFShuf", "0.00")):
        put(nm, z(excess(rt[key]["mi"]["tercile"])),
            f'rtgen_caption_leak.json["{key}"]["mi"]["tercile"]: mi_over_H * (1 - null_mean / mi_bits)', e)
    put("BIextCFShufP", z(rt["BUSI/shuffled/Train"]["mi"]["tercile"]["p_perm"]),
        'rtgen_caption_leak.json["BUSI/shuffled/Train"]["mi"]["tercile"]["p_perm"]', "0.45")
    for key, nm, e in (("Covid19/orig/Train", "QRcapOrig", "0.74"), ("Covid19/zoneonly/Train", "QRcapZoneOnly", "0.71"),
                       ("Covid19/zoneblind/Train", "QRcapZoneBlind", "0.47"), ("BUSI/orig/Train", "BRcapOrig", "0.72"),
                       ("BUSI/sizeonly/Train", "BRcapSizeOnly", "0.66"), ("BUSI/nosize/Train", "BRcapSizeBlind", "0.29"),
                       ("BUSI/shuffled/Train", "BRcapShuf", "-0.01")):
        put(nm, z(rt[key]["ridge"]["r2"]), f'rtgen_caption_leak.json["{key}"]["ridge"]["r2"]', e)
    # text gain in the largest Kvasir-train decile, and the decile edges around it
    d10 = O["deciles"]["10"]
    put("DecTenGain", zs(d10["gain"]), 'numbers.json["deciles"]["10"]["gain"]', "+7.99")
    put("DecTenLo", zs(d10["ci"][0]), 'numbers.json["deciles"]["10"]["ci"][0]', "+2.39")
    put("DecTenHi", zs(d10["ci"][1]), 'numbers.json["deciles"]["10"]["ci"][1]', "+15.44")
    put("DecTenN", str(d10["n"]), 'numbers.json["deciles"]["10"]["n"]', "29")
    put("DecEightNineLo", f1(O["decile_edges"][6] * 100), 'numbers.json["decile_edges"][6] * 100', "17.9")
    put("DecEightNineHi", f1(O["decile_edges"][8] * 100), 'numbers.json["decile_edges"][8] * 100', "32.2")
    # describer forced to one lesion
    de = O["describer_eq1"]["all"]
    put("DescEqOne", f2(de["honest_B_eq1"]), 'p1fix_describer_eq1.json["all"]["honest_B_eq1"]', "72.18")
    for q, nm, e in (("est", "D", "-0.19"), ("lo", "Lo", "-0.58"), ("hi", "Hi", "+0.12")):
        put("DescEqOne" + nm, zs(de["eq1_minus_honest_B"][q]), f'p1fix_describer_eq1.json["all"]["eq1_minus_honest_B"]["{q}"]', e)
    qz = O["qata_zone_rule"]
    put("QataLaterality", f1(qz["laterality"] * 100), 'numbers.json["qata_zone_rule"]["laterality"] * 100', "92.7")
    put("QataCountCC", f1(qz["count_cc"] * 100), 'numbers.json["qata_zone_rule"]["count_cc"] * 100', "98.4")
    ps = O["text_benefit"]["orig"]["per_seed"]
    put("TBOrigSeedMin", f2(min(ps)), 'min(numbers.json["text_benefit"]["orig"]["per_seed"])', "5.15")
    put("TBOrigSeedMax", f2(max(ps)), 'max(numbers.json["text_benefit"]["orig"]["per_seed"])', "7.53")
    put("GibOneAbs", f2(abs(O["polyp_pooled"]["gib1_minus_null"]["est"])),
        'abs(numbers.json["polyp_pooled"]["gib1_minus_null"]["est"]) (source of \\nGibOne)', "1.55")
    put("XSvsNoEDGAbs", f2(abs(O["xs_controls"]["dg"]["vs_noE"]["est"])),
        'abs(numbers.json["xs_controls"]["dg"]["vs_noE"]["est"]) (source of \\nXSvsNoEDG)', "0.59")
    # extent sufficiency / necessity ranges for the abstract. Colonoscopy: the five per-test-set rows of
    # O["sufficiency"]; QaTa necessity: the \nQataNec source (amend1, zone phrase deleted from every caption), NOT
    # O["sufficiency"]["QaTa-COV19"] necessity (template ablation, 45.6); RecLMIS: O["reclmis"] register-matched.
    suf = O["sufficiency"]
    colon = [suf[k]["attrs"][EXT] for k in ("  Kvasir", "  ClinicDB", "  CVC300", "  BKAI", "  ColonDB")]
    rec = O["reclmis"]
    S = [a["sufficiency"]["value"] for a in colon] + [suf["QaTa-COV19"]["attrs"][EXT]["sufficiency"]["value"],
                                                     rec["share::extent sufficiency (register-matched)"]["all"]["share_pct"]]
    N = [a["necessity"]["value"] for a in colon] + [O["amend1"]["QaTa_rescored_zoneblind"]["N_ext"]["est"],
                                                   rec["share::extent necessity (register-matched)"]["all"]["share_pct"]]
    ssrc = ('min/max over numbers.json["sufficiency"][five colonoscopy rows]["attrs"]["extent (size / lobe)"]["sufficiency"]["value"], '
            '["sufficiency"]["QaTa-COV19"] (same field), ["reclmis"]["share::extent sufficiency (register-matched)"]["all"]["share_pct"]')
    nsrc = ('min/max over numbers.json["sufficiency"][five colonoscopy rows]["attrs"]["extent (size / lobe)"]["necessity"]["value"], '
            '["amend1"]["QaTa_rescored_zoneblind"]["N_ext"]["est"] (= \\nQataNec), ["reclmis"]["share::extent necessity (register-matched)"]["all"]["share_pct"]')
    put("SextLo", f1(min(S)), ssrc, "84.1")
    put("SextHi", f1(max(S)), ssrc, "98.3")
    put("NextLo", f1(min(N)), nsrc, "51.8")
    put("NextHi", f1(max(N)), nsrc, "77.2")
    for nm, v, e in (("SextLoInt", min(S), "84"), ("SextHiInt", max(S), "98"), ("NextLoInt", min(N), "52"), ("NextHiInt", max(N), "77")):
        put(nm, str(round(v)), (ssrc if nm.startswith("S") else nsrc) + ", rounded to an integer", e)
    assert round(min(N)) == 52 and round(max(N)) == 77 and round(min(S)) == 84 and round(max(S)) == 98
    assert f1(O["amend1"]["QaTa_rescored_zoneblind"]["N_ext"]["est"]) == m["QataNec"]
    # paraphrase audit pooled over the seven pairs, weighted by n (Dice x100)
    pp = O["paraphrase_audit"]["per_pair"]
    assert sorted(pp) == sorted(t[3] for t in T2)
    ntot = sum(v["n"] for v in pp.values())

    def pool(c):
        return sum(v["n"] * v["dsc." + c] for v in pp.values()) / ntot * 100
    psrc = 'paraphrase_audit.json["per_pair"] (seven pairs), n-weighted mean of dsc.<condition> x100'
    put("ParaMaxShift", f1(max(abs(pool("x_para_" + s) - pool("oracle")) for s in ("terse", "verbose", "clinical", "list"))),
        psrc + "; max over terse/verbose/clinical/list of |restyle - oracle|", "2.1")
    put("ParaMaxShiftTerse", f1(max(abs(pool("x_para_" + s) - pool("x_para_terse")) for s in ("verbose", "clinical", "list"))),
        psrc + "; max over verbose/clinical/list of |restyle - terse| (K-PARA1 reference)", "1.5")
    put("ParaN", str(ntot), 'sum of paraphrase_audit.json["per_pair"][*]["n"]', "2872")
    put("ParaQataN", str(pp["Covid19->Covid19"]["n"]), 'paraphrase_audit.json["per_pair"]["Covid19->Covid19"]["n"]', "2113")
    put("ParaFrameLossLo", f1(pool("oracle") - pool("x_para_clinical_frame")), psrc + "; oracle - clinical_frame", "16.1")
    put("ParaFrameLossHi", f1(pool("oracle") - pool("x_para_list_frame")), psrc + "; oracle - list_frame", "24.0")
    put("ParaFrameVsEmptyMax", f1(max(abs(pool(f) - pool("null")) for f in ("x_para_clinical_frame", "x_para_list_frame"))),
        psrc + "; max over frames of |frame - null|", "4.7")
    # Table 2 cells. Suff/Nec only for the five colonoscopy rows; BUSI/QaTa keep \nBusiSuff, \nBusiNec, \nQataNec
    lit = {"Kvasir": ("81.04", "81.04", "90.15", "9.11", "-0.1", "87.7", "51.8"),
           "Clinic": ("69.92", "76.06", "80.80", "10.87", "56.5", "84.1", "67.4"),
           "CvcThree": ("65.32", "79.49", "80.84", "15.53", "91.3", "85.9", "67.2"),
           "Bkai": ("54.55", "73.75", "79.16", "24.61", "78.0", "92.0", "77.2"),
           "Colon": ("59.17", "60.96", "71.89", "12.72", "14.1", "98.3", "68.2"),
           "Busi": ("71.73", "59.50", "85.73", "14.00", "-87.4"),
           "Qata": ("60.24", "70.67", "83.41", "23.17", "45.0"),
           "Rec": ("70.53", "72.66", "85.21", "14.68", "14.5", "87.8", "58.0")}   # reference values (an earlier draft's Table 2)
    pr = O["protocol"]
    rows = [(s, p) for s, p, *_ in T2] + [("Rec", "RecLMIS Covid19->Covid19")]
    for s, p in rows:
        r = pr[p]
        mk = "x_lvit_original" if s == "Rec" else "oracle"
        b = f'numbers.json["protocol"]["{p}"]'
        e = lit[s]
        put(f"TabTwo{s}Empty", f2(r["null"]), b + '["null"]', e[0])
        put(f"TabTwo{s}Mism", f2(r["shuffled"]), b + '["shuffled"]', e[1])
        put(f"TabTwo{s}Match", f2(r[mk]), b + f'["{mk}"]', e[2])
        put(f"TabTwo{s}G", f2(r["published_gain"]["delta"]), b + '["published_gain"]["delta"]', e[3])
        put(f"TabTwo{s}Pi", f1(r["L"]["value"] * 100), b + '["L"]["value"] * 100', e[4])
    for s, _, sk, *_ in T2[:5]:
        a = suf[sk]["attrs"][EXT]
        put(f"TabTwo{s}Suff", f1(a["sufficiency"]["value"]),
            f'numbers.json["sufficiency"]["{sk}"]["attrs"]["{EXT}"]["sufficiency"]["value"]', lit[s][5])
        put(f"TabTwo{s}Nec", f1(a["necessity"]["value"]),
            f'numbers.json["sufficiency"]["{sk}"]["attrs"]["{EXT}"]["necessity"]["value"]', lit[s][6])
    put("TabTwoQataSuff", f1(suf["QaTa-COV19"]["attrs"][EXT]["sufficiency"]["value"]),
        f'numbers.json["sufficiency"]["QaTa-COV19"]["attrs"]["{EXT}"]["sufficiency"]["value"]', "90.9")
    put("TabTwoRecSuff", f1(rec["share::extent sufficiency (register-matched)"]["all"]["share_pct"]),
        'numbers.json["reclmis"]["share::extent sufficiency (register-matched)"]["all"]["share_pct"]', lit["Rec"][5])
    put("TabTwoRecNec", f1(rec["share::extent necessity (register-matched)"]["all"]["share_pct"]),
        'numbers.json["reclmis"]["share::extent necessity (register-matched)"]["all"]["share_pct"]', lit["Rec"][6])
    # unsigned copies. \nRzeroGap is the unrounded gap, so it prints as Table 5's \nRetLeakAllD (-1.22)
    kr = O["krt"]["K-RT0"]
    put("RzeroGapAbs", f2(abs(kr["gap"])),
        'abs(krt["K-RT0"]["gap"]) (source of \\nRzeroGap; same quantity as \\nRetLeakAllD)', "1.22")
    put("XStrueVsRetAllLoAbs", f2(abs(O["xs_controls"]["all"]["true_vs_retleak"]["lo"])),
        'abs(numbers.json["xs_controls"]["all"]["true_vs_retleak"]["lo"]) (source of \\nXStrueVsRetAllLo)', "0.84")
    assert plain(m["RzeroGap"]) == "-1.22" == plain(m["RetLeakAllD"]) and plain(m["XStrueVsRetAllLo"]) == "-0.84"
    put("RecRepro", f2(rec["K-REC0"]["dice"]), 'numbers.json["reclmis"]["K-REC0"]["dice"]', "85.21")
    put("RecPublished", f2(rec["K-REC0"]["published"]), 'numbers.json["reclmis"]["K-REC0"]["published"]', "85.22")
    # the seven label-free edge rules evaluated on QaTa-COV19 (best and gt_area_cut use the label)
    eq = O["edge_qata"]
    seven = ("half", "otsu", "drop", "plateau", "agree", "grad", "gdrop")
    assert set(eq) == set(seven) | {"n", "null", "oracle", "best", "gt_area_cut"}, sorted(eq)
    best = max(seven, key=lambda r: eq[r])
    put("EdgeQataBest", f2(eq[best] * 100), 'max over the seven label-free rules of area_rules_covid_summary.json["Covid19->Covid19"] x100', "76.22")
    put("EdgeQataBestRule", best, "argmax of the same", "otsu")
    put("EdgeQataHigherN", str(sum(eq[r] > eq["grad"] for r in seven)), "count of the seven rules scoring above grad", "3")
    # 106-feature classifier, exact zone-set accuracy on the QaTa-COV19 test split
    qc = O["qata_deriv_classifier"]
    put("QataClfAcc", f1(qc["test"]["exact"] * 100), 'derivability.json["classifier"]["test"]["exact"] * 100', "65.1")
    put("QataClfLo", f1(qc["test"]["exact_ci95_cluster"][0] * 100), 'derivability.json["classifier"]["test"]["exact_ci95_cluster"][0] * 100', "61.0")
    put("QataClfHi", f1(qc["test"]["exact_ci95_cluster"][1] * 100), 'derivability.json["classifier"]["test"]["exact_ci95_cluster"][1] * 100', "69.1")
    # rule-based derivability of count / location / size on the three large colonoscopy training splits
    la = [r for r in O["leak_audit_datasets"]
          if r["dataset"] in ("Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI") and r["split"] == "Train" and r["n"] >= 490]
    assert sorted(r["dataset"] for r in la) == ["BKAI", "ClinicDB", "Kvasir"]
    lsrc = 'leak_audit_datasets.json, {Kvasir,ClinicDB,BKAI}/Train'
    for att, nm, e in (("number", "Count", ("85.5", "99.5", "81.4", "90.1")), ("location", "Loc", ("56.2", "76.2", "37.0", "41.0"))):
        acc = [r[att]["accuracy"] * 100 for r in la]
        maj = [r[att]["majority"] * 100 for r in la]
        put(f"Rec{nm}Lo", f1(min(acc)), lsrc + f' min ["{att}"]["accuracy"] x100', e[0])
        put(f"Rec{nm}Hi", f1(max(acc)), lsrc + f' max ["{att}"]["accuracy"] x100', e[1])
        put(f"Rec{nm}MajLo", f1(min(maj)), lsrc + f' min ["{att}"]["majority"] x100', e[2])
        put(f"Rec{nm}MajHi", f1(max(maj)), lsrc + f' max ["{att}"]["majority"] x100', e[3])
    acc = [r["size"]["accuracy"] * 100 for r in la]
    put("RecSizeLo", f1(min(acc)), lsrc + ' min ["size"]["accuracy"] x100', "96.9")
    put("RecSizeHi", f1(max(acc)), lsrc + ' max ["size"]["accuracy"] x100', "99.8")
    qa = suf["QaTa-COV19"]["attrs"]
    put("QataOtherNecMax", f1(max(qa["count"]["necessity"]["value"], qa["laterality"]["necessity"]["value"])),
        'max of numbers.json["sufficiency"]["QaTa-COV19"]["attrs"]["count"/"laterality"]["necessity"]["value"]', "1.8")
    # no \nQataLocNec: the free-form location ablation deletes the zone words themselves


def sens_macros(O: dict, m: dict) -> dict:
    """\\s macros from the sensitivity JSONs (paper/data/sens_*.json).

    Units: in sens_dedup / sens_cluster (except busi_hier) / sens_tables / sens_misc, the shares pi, S_ext,
    N_ext and the ratios R2, R3 are already in percent; busi_hier ratios and the register fractions are
    fractions (x100 here)."""
    J = O["sens"]
    s: dict[str, str] = {}

    def put(name, val, src, expect=None):
        _put(s, "s", name, val, src, expect)

    def get(f, *keys):
        v = J[f]
        for k in keys:
            v = v[k]
        return v, f + ".json" + "".join(f'["{k}"]' for k in keys)

    def est3(name, f, keys, fmt, scale=1.0, bounds=("lo", "hi"), sfx=("Lo", "Hi"), point=True, expect=None):
        """name <- est, name+Lo/Hi <- lo/hi of an {est, lo, hi} estimate."""
        v, p = get(f, *keys)
        if point:
            put(name, fmt(v["est"] * scale), p + '["est"]' + (f" x{scale:g}" if scale != 1 else ""), expect)
        for b, x in zip(bounds, sfx):
            put(name + x, fmt(v[b] * scale), p + f'["{b}"]' + (f" x{scale:g}" if scale != 1 else ""))

    def scal(name, f, keys, fmt=str, expect=None):
        v, p = get(f, *keys)
        put(name, fmt(v), p, expect)

    # quantity key -> (macro stem, format of est and bounds, format of a change)
    Q = [("G", "G", f2, zs), ("P", "P", zs, zs), ("pi", "Pi", z1, zs1), ("S_ext", "Suff", z1, zs1),
         ("N_ext", "Nec", z1, zs1), ("R2", "Rtwo", z1, zs1), ("R3", "Rthree", z1, zs1),
         ("rho_SizeBlind", "RelyNoSize", zs, zs), ("rho_SizeOnly", "RelySizeOnly", zs, zs),
         ("rho_Mismatched", "RelyShuf", zs, zs), ("rho_TextFree", "RelyTF", zs, zs)]
    ROWS = {"released, empty caption": "RelEmpty", "edge-aligned cut": "EdgeCut",
            "released + image-only describer": "Describer", "text-free training": "TextFree",
            "ExtentSeg, no area loss": "XSnoA", "ExtentSeg": "XS", "ExtentSeg, extent withheld": "XSwithheld",
            "ExtentSeg architecture, no extent input": "XSnoE", "ExtentSeg, true extent": "XStrue",
            "retrained, leaked caption": "RetLeak", "released, leaked caption": "RelLeak"}
    POP = (("all", ""), ("dg", "DG"))

    # ---------------- sens_dedup: CVC-300 copies of CVC-ColonDB dropped, duplicate scan, BKAI rows
    f = "sens_dedup"
    scal("DedupDropN", f, ("dedup", "n_drop"), str, "55")
    scal("DedupN", f, ("dedup", "all", "n"), str, "626")
    scal("DedupNDG", f, ("dedup", "dg", "n"), str, "526")
    for pop, ps in POP:
        for k, nm, fmt, dfmt in Q:
            est3(f"Dedup{nm}{ps}", f, ("dedup", pop, k), fmt,
                 expect={("G", ""): "13.92", ("pi", ""): "34.9"}.get((k, ps)))
            v, p = get(f, "dedup", "delta_vs_full", pop, k)
            put(f"Dedup{nm}{ps}Delta", dfmt(v), p + " (dedup - full)",
                {("G", ""): "-0.10", ("pi", ""): "-4.8"}.get((k, ps)))
        t5 = J[f]["dedup"][pop]["table5"]
        assert sorted(t5) == sorted(ROWS), sorted(t5)
        for row, sh in ROWS.items():
            assert t5[row]["short"] == sh
            sfx = "All" if pop == "all" else "DG"
            scal(f"Dedup{sh}{sfx}", f, ("dedup", pop, "table5", row, "dsc"), f2)
            if sh != "RelLeak":
                est3(f"Dedup{sh}{sfx}D", f, ("dedup", pop, "table5", row, "delta"), zs)
                v, p = get(f, "dedup", "delta_vs_full", pop, f"table5.{row}.delta")
                put(f"Dedup{sh}{sfx}DShift", zs(v), p + " (change of the Delta: dedup - full)")
    shifts = [abs(get(f, "dedup", "delta_vs_full", pop, f"table5.{row}.delta")[0])
              for pop, _ in POP for row, sh in ROWS.items() if sh != "RelLeak"]
    put("DedupTabFiveMaxShift", f"{max(shifts):.2f}", 'max |sens_dedup.json["dedup"][pop]["delta_vs_full"]["table5.*.delta"]|')
    ds = J[f]["dup_scan"]
    for t, nm in (("Kvasir", "Kvasir"), ("ClinicDB", "Clinic"), ("CVC300", "CvcThree"), ("BKAI", "Bkai"), ("ColonDB", "Colon")):
        scal(f"{nm}DupTest", f, ("dup_scan", f"kvasir_trainval_vs_{t}", "n_flagged"), str, "1" if nm == "Kvasir" else "0")
    scal("PolypDupTotal", f, ("dup_scan", "polyp_total", "n_flagged"), str, "1")
    scal("PolypDupTestN", f, ("dup_scan", "polyp_total", "n_test"), str, "681")
    scal("BusiDupTest", f, ("dup_scan", "busi_trainval_vs_test", "n_flagged"), str, "20")
    scal("BusiDupExact", f, ("dup_scan", "busi_trainval_vs_test", "n_exact"), str, "0")
    scal("BusiDupTestLesion", f, ("busi_dedup", "n_flagged_lesion"), str, "15")
    put("BusiDupTestNormal", str(ds["busi_trainval_vs_test"]["n_flagged"] - J[f]["busi_dedup"]["n_flagged_lesion"]),
        'sens_dedup.json["dup_scan"]["busi_trainval_vs_test"]["n_flagged"] - ["busi_dedup"]["n_flagged_lesion"]', "5")
    scal("DupThreshold", f, ("dup_scan", "busi_trainval_vs_test", "threshold"), str, "0.98")
    scal("BusiDedupN", f, ("busi_dedup", "n"), str, "50")
    for k, nm, fmt, dfmt in Q:
        est3(f"BusiDedup{nm}", f, ("busi_dedup", k), fmt)
        v, p = get(f, "busi_dedup", "delta_vs_full", k)
        put(f"BusiDedup{nm}Delta", dfmt(v), p + " (dedup - lesion65)")
    est3("BusiDedupSuffClass", f, ("busi_dedup", "S_ext_classword_stored"), z1)
    q = ds["qata"]
    for split, nm in (("train", "Train"), ("val", "Val"), ("test", "Test")):
        scal(f"Q{nm}SubjN", f, ("dup_scan", "qata", "subjects", split), str, {"train": "1493", "val": "597", "test": "474"}[split])
        scal(f"Q{nm}NoIdN", f, ("dup_scan", "qata", "no_id", split), str, {"train": "2354", "val": "597", "test": "0"}[split])
        scal(f"Q{nm}ImagesN", f, ("dup_scan", "qata", "n_images", split), str)
    for o, nm in (("train_test", "QTrainTestOverlap"), ("val_test", "QValTestOverlap"), ("train_val", "QTrainValOverlap")):
        scal(nm, f, ("dup_scan", "qata", "overlap", o), str, {"train_test": "0", "val_test": "0", "train_val": "434"}[o])
    scal("QMdFiveExact", f, ("dup_scan", "qata", "md5_exact"), str, "0")
    assert q["subjects"]["test"] == J["sens_cluster"]["qata_subject"]["n_subjects"]
    put("BkaiDupRow", J[f]["bkai_rows"]["duplicated"][0], 'sens_dedup.json["bkai_rows"]["duplicated"][0]')
    assert len(J[f]["bkai_rows"]["duplicated"]) == 1
    scal("BkaiTrainRows", f, ("bkai_rows", "n_rows"), str, "800")
    scal("BkaiTrainImages", f, ("bkai_rows", "n_images"), str, "799")
    scal("BkaiNoPolypN", f, ("bkai_no_polyp", "n_with_polyp"), str, "3")
    mf = J[f]["bkai_no_polyp"]["mask_frac"]
    put("BkaiNoPolypFracMin", f1(min(mf) * 100), 'min(sens_dedup.json["bkai_no_polyp"]["mask_frac"]) x100', "6.4")
    put("BkaiNoPolypFracMax", f1(max(mf) * 100), 'max(sens_dedup.json["bkai_no_polyp"]["mask_frac"]) x100', "22.5")
    scal("NoPolypN", f, ("no_polyp_sens", "all", "n"), str, "678")
    scal("NoPolypNDG", f, ("no_polyp_sens", "dg", "n"), str, "578")
    for pop, ps in POP:
        for k, nm, fmt, dfmt in Q[:5]:
            est3(f"NoPolyp{nm}{ps}", f, ("no_polyp_sens", pop, k), fmt)
            v, p = get(f, "no_polyp_sens", pop, "delta_vs_full", k)
            put(f"NoPolyp{nm}{ps}Delta", dfmt(v), p + " (without - full)")

    # ---------------- sens_cluster: sequence clusters (clu06 primary), QaTa-COV19 subjects, BUSI seed resampling
    f = "sens_cluster"
    CL = (("clu06", ""), ("clu05", "Five"), ("clu07", "Seven"), ("clu06_split", "Split"))
    for clu, cn in CL:
        for pop, ps in POP:
            base = ("cluster", clu, pop)
            scal(f"Cluster{cn}NClusters{ps}", f, base + ("n_clusters",), str,
                 {("clu06", "all"): "273", ("clu06", "dg"): "173"}.get((clu, pop)))
            for k, nm, fmt, _ in Q:
                est3(f"Cluster{cn}{nm}{ps}", f, base + (k,), fmt, point=(clu == "clu06"))
                if clu == "clu06":
                    est3(f"Cluster{nm}{ps}Img", f, base + (k,), fmt, bounds=("image_lo", "image_hi"), point=False)
            g, p = get(f, *base, "G")
            put(f"Cluster{cn}G{ps}Width", f2(g["hi"] - g["lo"]), p + ' hi - lo',
                {("clu06", "all"): "5.25", ("clu06", "dg"): "6.14"}.get((clu, pop)))
            if clu == "clu06":
                put(f"ClusterG{ps}ImageWidth", f2(g["image_hi"] - g["image_lo"]), p + ' image_hi - image_lo',
                    {"all": "3.23", "dg": "3.68"}[pop])
            sfx = "All" if pop == "all" else "DG"
            for row, sh in ROWS.items():
                if sh == "RelLeak":
                    continue
                est3(f"Cluster{cn}{sh}{sfx}D", f, base + ("table5", sh), zs, point=(clu == "clu06"))
    # cross-checks against the paper's own macros (image bootstrap on the same code path)
    assert J[f]["cluster"]["clu06"]["all"]["G"]["est"] == round(O["polyp_pooled"]["gain"], 6)
    scal("QSubjN", f, ("qata_subject", "n_subjects"), str, "474")
    scal("QSubjImagesN", f, ("qata_subject", "n_images"), str, "2113")
    for k, nm, fmt in (("R2", "Rtwo", z1), ("R3", "Rthree", z1), ("rho_ZoneBlind", "RelyBlind", zs),
                       ("rho_ZoneOnly", "RelyZoneOnly", zs), ("rho_TextFree", "RelyTF", zs)):
        est3(f"QCluster{nm}", f, ("qata_subject", k), fmt, point=False)
        est3(f"QCluster{nm}Img", f, ("qata_subject", k), fmt, bounds=("image_lo", "image_hi"), point=False)
    for mdl, mn in (("medclipseg", "QCluster"), ("reclmis", "QRecCluster")):
        for k, nm, fmt, _ in Q[:5]:
            est3(f"{mn}{nm}", f, ("qata_subject", mdl, k), fmt, point=False)
            est3(f"{mn}{nm}Img", f, ("qata_subject", mdl, k), fmt, bounds=("image_lo", "image_hi"), point=False)
    BH = (("R2", "Rtwo", z1, 100.0), ("R3", "Rthree", z1, 100.0), ("rho_SizeBlind", "RelyNoSize", zs, 1.0),
          ("rho_SizeOnly", "RelySizeOnly", zs, 1.0), ("rho_TextFree", "RelyTF", zs, 1.0),
          ("rho_Mismatched", "RelyShuf", zs, 1.0), ("G_orig", "TBOrig", f2, 1.0), ("G_nosize", "TBNoSize", f2, 1.0),
          ("G_sizeonly", "TBSizeOnly", f2, 1.0))
    for pop, ps in (("lesion65", ""), ("all78", "All")):
        scal(f"BHierN{ps}", f, ("busi_hier", pop, "n"), str, {"lesion65": "65", "all78": "78"}[pop])
        for k, nm, fmt, sc in BH:
            for iv, iname in (("hierarchical", "Hier"), ("seed_only", "Seed"), ("image_only", "Img")):
                est3(f"B{nm}{ps}{iname}", f, ("busi_hier", pop, k, iv), fmt, scale=sc, point=False)
            if k in ("R2", "R3"):
                scal(f"B{nm}{ps}PairsMet", f, ("busi_hier", pop, k, "pairs_met"), str,
                     {("R2", ""): "6", ("R3", ""): "2"}.get((k, ps)))
                pv, p = get(f, "busi_hier", pop, k, "pairings")
                put(f"B{nm}{ps}PairMin", f1(min(pv) * 100), f"min({p}) x100")
                put(f"B{nm}{ps}PairMax", f1(max(pv) * 100), f"max({p}) x100")
    # the BUSI image-only points must be the paper's \nBRtwo / \nBRthree (39.1 / 49.9)
    assert f1(J[f]["busi_hier"]["lesion65"]["R2"]["point"] * 100) == "39.1"
    assert f1(J[f]["busi_hier"]["lesion65"]["R3"]["point"] * 100) == "49.9"
    for k, v in (("BRtwoHierLo", "18.1"), ("BRtwoHierHi", "79.7"), ("BRthreeHierLo", "12.7"), ("BRthreeHierHi", "124.4"),
                 ("BRelySizeOnlyHierLo", "-3.01"), ("BRelySizeOnlyHierHi", "+17.01")):
        assert plain(s[k]) == v, (k, s[k], v)
        CHECKED.append("\\s" + k)

    # ---------------- sens_tables: NSD versions of the tables, empty predictions, paraphrase, rules, per seed
    f = "sens_tables"
    NS = [(n, pk) for n, _, _, pk, _ in T2] + [("Polyp", "polyp_pooled"), ("PolypDG", "polyp_dg")]
    for nm, pk in NS:
        b = ("nsd", "table2", pk)
        scal(f"Nsd{nm}Empty", f, b + ("null",), f2)
        scal(f"Nsd{nm}Mism", f, b + ("shuffled",), f2)
        scal(f"Nsd{nm}Match", f, b + ("oracle",), f2)
        est3(f"Nsd{nm}G", f, b + ("G",), f2)
        est3(f"Nsd{nm}Pi", f, b + ("pi",), z1)
        est3(f"Nsd{nm}Suff", f, b + ("S_ext",), z1)
        est3(f"Nsd{nm}Nec", f, b + ("N_ext",), z1)
    assert plain(s["NsdPolypG"]) == "14.80"
    b = ("nsd", "table2", "BUSI->BUSI", "lesion65_published")
    scal("NsdBusiLesEmpty", f, b + ("null",), f2)
    scal("NsdBusiLesMism", f, b + ("shuffled",), f2)
    scal("NsdBusiLesMatch", f, b + ("oracle",), f2)
    est3("NsdBusiLesG", f, b + ("G",), f2)
    est3("NsdBusiLesPi", f, b + ("pi",), z1)
    for pop, sfx in (("all", "All"), ("dg", "DG")):
        t5 = J[f]["nsd"]["table5"][pop]
        assert sorted(t5) == sorted(ROWS), sorted(t5)
        for row, sh in ROWS.items():
            p = f'sens_tables.json["nsd"]["table5"]["{pop}"]["{row}"]'
            if t5[row] is None:      # edge-aligned cut: per-image Dice only, no NSD
                assert sh == "EdgeCut"
                for x in ("", "D", "DLo", "DHi"):
                    put(f"Nsd{sh}{sfx}{x}", "--", p + " is null (the rule's masks were scored for Dice only)")
                continue
            scal(f"Nsd{sh}{sfx}", f, ("nsd", "table5", pop, row, "value"), f2)
            if sh != "RelLeak":
                est3(f"Nsd{sh}{sfx}D", f, ("nsd", "table5", pop, row, "delta"), zs)
    b = ("nsd", "reclmis_iou")
    for c, nm in (("null", "Empty"), ("shuffled", "Mism"), ("matched", "Match"), ("x_lobeonly_lvit", "LobeOnly"),
                  ("x_abllobe_lvit", "LobeAbl")):
        scal(f"RecIou{nm}", f, b + (c,), f2)
    est3("RecIouG", f, b + ("G",), f2)
    for k, nm in (("pi", "Pi"), ("S_ext", "Suff"), ("N_ext", "Nec")):
        est3(f"RecIou{nm}", f, b + (k,), z1)
    EC = (("null", "Empty"), ("shuffled", "Mism"), ("oracle", "Matched"), ("x_sizeonly", "SizeOnly"),
          ("x_size_small", "Small"), ("x_size_large", "Large"))
    for pop, pn in (("polyp681", ""), ("busi65", "Busi")):
        scal(f"EmptyPred{pn}N", f, ("empty_pred", pop, "n"), str, {"polyp681": "681", "busi65": "65"}[pop])
        for c, nm in EC:
            scal(f"EmptyPred{pn}{nm}", f, ("empty_pred", pop, c), str,
                 {("polyp681", "oracle"): "22", ("polyp681", "x_size_small"): "25", ("polyp681", "null"): "0"}.get((pop, c)))
        ls = J[f]["empty_pred"]["large_small"][pop]
        assert ls["sets_equal"] and ls["n_large_by_area"] == ls["n_large_by_word"]
        scal(f"EmptyPred{pn}LargeN", f, ("empty_pred", "large_small", pop, "n_large_by_area"), str)
        scal(f"EmptyPred{pn}LargeSmallN", f, ("empty_pred", "large_small", pop, "n_empty_small_by_area"), str)
        put(f"EmptyPred{pn}LargeSmall", f'{ls["n_empty_small_by_area"]} of {ls["n_large_by_area"]}',
            f'sens_tables.json["empty_pred"]["large_small"]["{pop}"]: "n_empty_small_by_area of n_large_by_area"',
            "1 of 30" if pop == "polyp681" else None)
    scal("EmptyPredMatchedColon", f, ("empty_pred", "polyp681_by_target", "ColonDB", "oracle"), str, "21")
    scal("EmptyPredSmallColon", f, ("empty_pred", "polyp681_by_target", "ColonDB", "x_size_small"), str, "24")
    v, p = get(f, "empty_pred", "polyp681_empty_frac_gt_max", "x_size_small")
    put("EmptyPredSmallMaxArea", f1(v * 100), p + " x100 (largest lesion emptied by the word small, % of image)")
    # paraphrase (both references)
    PS = [(n, pk) for n, _, _, pk, _ in T2] + [("Pooled", "pooled")]
    PC = (("oracle", "Match"), ("x_para_terse", "Terse"), ("x_para_verbose", "Verbose"), ("x_para_clinical", "Clinical"),
          ("x_para_list", "List"), ("x_para_clinical_frame", "ClinicalFrame"), ("x_para_list_frame", "ListFrame"),
          ("null", "Empty"))
    for nm, pk in PS:
        scal(f"Para{nm}N", f, ("para", pk, "n"), str)
        for c, cn in PC:
            scal(f"Para{nm}{cn}", f, ("para", pk, c), f2)
            if c != "oracle":
                est3(f"Para{nm}{cn}D", f, ("para", pk, "delta_oracle", c), zs)
            if c in ("x_para_verbose", "x_para_clinical", "x_para_list"):
                est3(f"Para{nm}{cn}DT", f, ("para", pk, "delta_terse", c), zs)
            if c.endswith("_frame"):
                est3(f"Para{nm}{cn}VsEmpty", f, ("para", pk, "frame_minus_null", c), zs)
    sm = J[f]["para"]["set_max_loss"]
    put("ParaSetMaxLoss", f1(sm["value"]), 'sens_tables.json["para"]["set_max_loss"]["value"]', "6.8")
    put("ParaSetMaxLossSet", {t[3]: t[4] for t in T2}[sm["pair"]], 'sens_tables.json["para"]["set_max_loss"]["pair"] (display name)', "BUSI")
    put("ParaSetMaxLossStyle", sm["style"], 'sens_tables.json["para"]["set_max_loss"]["style"]', "list")
    pm = J[f]["para"]["pooled_max_shift"]       # must equal the part0() macros computed from paraphrase_audit.json
    assert f1(pm["vs_released"]) == m["ParaMaxShift"] and f1(pm["vs_terse"]) == m["ParaMaxShiftTerse"]
    assert f1(pm["frame_vs_empty_max"]) == m["ParaFrameVsEmptyMax"]
    # rule families
    RL = {"half": "Half", "otsu": "Otsu", "drop": "Drop", "plateau": "Plateau", "agree": "Agree", "grad": "Grad",
          "compact": "Compact", "gradimg": "GradImg", "gradcomp": "GradComp", "contrast": "Contrast",
          "gradwin": "GradWin", "gdrop": "GDrop", "gt_area_cut": "GtAreaCut", "best": "Best", "null": "Empty",
          "oracle": "Match"}
    LABEL_FREE12 = ("half", "otsu", "drop", "plateau", "agree", "grad", "compact", "gradimg", "gradcomp",
                    "contrast", "gradwin", "gdrop")
    rq = J[f]["rules"]["qata"]
    for r, rn in RL.items():
        if r in rq:
            scal(f"RuleQata{rn}", f, ("rules", "qata", r), f2)
    scal("RuleQataBestLabelFree", f, ("rules", "qata", "best_label_free"), str, "otsu")
    scal("RuleQataNAboveGrad", f, ("rules", "qata", "n_above_grad"), str, "3")
    assert s["RuleQataGrad"] == m["EdgeQata"] and s["RuleQataOtsu"] == m["EdgeQataBest"]
    for pop, ps in (("all", "All"), ("dg", "DG")):
        rp = J[f]["rules"]["polyp"][pop]
        for r, rn in RL.items():
            scal(f"RulePolyp{rn}{ps}", f, ("rules", "polyp", pop, r), f2)
        scal(f"RulePolypBestLabelFree{ps}", f, ("rules", "polyp", pop, "best_label_free"), str, "grad")
        scal(f"RulePolypNAboveGrad{ps}", f, ("rules", "polyp", pop, "n_above_grad"), str, "0")
        put(f"RulePolypMedian{ps}", f2(statistics.median(rp[r] for r in LABEL_FREE12)),
            f'median over the twelve label-free rules of sens_tables.json["rules"]["polyp"]["{pop}"]')
    assert s["RulePolypGradAll"] == m["EdgeCutAll"] and s["RulePolypGradDG"] == m["EdgeCutDG"]
    for nm, _, _, pk, _ in T2[:5]:
        for r, rn in RL.items():
            scal(f"Rule{nm}{rn}", f, ("rules", "polyp", pk, r), f2)
    rb = J[f]["rules"]["busi"]
    for r, rn in RL.items():
        scal(f"RuleBusi{rn}", f, ("rules", "busi", r), f2)
    scal("RuleBusiBestLabelFree", f, ("rules", "busi", "best_label_free"), str, "gradcomp")
    put("RuleBusiNAboveEmpty", str(sum(rb[r] > rb["null"] for r in LABEL_FREE12)),
        'count of the twelve label-free rules of sens_tables.json["rules"]["busi"] above ["null"]', "0")
    # per seed (point values, Dice x100)
    SEED = {1: "One", 2: "Two", 3: "Three"}
    AK = {"orig": "Orig", "nosize": "NoSize", "sizeonly": "SizeOnly", "shuffled": "Shuf", "null": "TF"}
    AQ = {"orig": "Orig", "zoneblind": "Blind", "zoneonly": "Only", "null": "TF"}
    STAT = {"null": "Empty", "oracle": "Match", "G": "G", "null_best": "EmptyBest", "oracle_best": "MatchBest",
            "G_best": "GBest"}
    ps_ = J[f]["per_seed"]
    for ds, amap, pops in (("kvasir", AK, (("all", "All"), ("dg", "DG"))),
                           ("busi", AK, (("lesion65", "Les"), ("all78", "All"))),
                           ("qata", AQ, (("all", ""),))):
        dn = {"kvasir": "Kvasir", "busi": "Busi", "qata": "Qata"}[ds]
        assert sorted(ps_[ds]) == sorted(amap), (ds, sorted(ps_[ds]))
        for arm, an in amap.items():
            for k, kn in SEED.items():
                for pop, pn in pops:
                    for st, sn in STAT.items():
                        v = ps_[ds][arm][f"s{k}"][pop].get(st)
                        if v is None:
                            continue
                        scal(f"Seed{dn}{an}{pn}{sn}{kn}", f, ("per_seed", ds, arm, f"s{k}", pop, st), f2)
    for k, v in zip(("SeedKvasirOrigAllGOne", "SeedKvasirOrigAllGTwo", "SeedKvasirOrigAllGThree"),
                    O["text_benefit"]["orig"]["per_seed"]):
        assert s[k] == f2(v), k
    XA = {"xs2f": "XS", "xs2": "XSnoA", "xs0f": "XSnoE"}
    XST = {"pred": "Pred", "true": "True", "uniform": "Withheld"}
    for arm, an in XA.items():
        for k, kn in SEED.items():
            for pop, pn in (("all", "All"), ("dg", "DG")):
                for st, sn in XST.items():
                    if st in ps_["extentseg"][arm][f"s{k}"][pop]:
                        scal(f"Seed{an}{pn}{sn}{kn}", f, ("per_seed", "extentseg", arm, f"s{k}", pop, st), f2)

    # ---------------- sens_misc: bin-0 lesions, I_ext of the mismatched set, RecLMIS caption register, split counts, image sizes
    f = "sens_misc"
    scal("XSBinZeroN", f, ("xs_bin0", "n_bin0_224"), str, "40")
    scal("XSBinZeroTrainN", f, ("xs_bin0", "n_train"), str, "800")
    scal("XSBinZeroNative", f, ("xs_bin0", "n_bin0_native"), str, "40")
    scal("XSBinZeroEmpty", f, ("xs_bin0", "n_empty"), str, "0")
    scal("XSBinZeroAllAngles", f, ("xs_bin0", "augmentation", "rotation_sweep", "n_bin0_at_some_angle"), str, "40")
    put("XSBinZeroEdge", f2(J[f]["xs_bin0"]["first_edge"] * 100), 'sens_misc.json["xs_bin0"]["first_edge"] x100 (% of image)', "2.54")
    assert J[f]["xs_bin0"]["augmentation"]["bin0_membership_invariant_under_augmentation"] is True
    scal("IextCFShuf", f, ("iext_shuf", "mi_excess_over_H"), z, "0.00")
    scal("IextCFShufP", f, ("iext_shuf", "p_perm"), z, "0.38")
    scal("IextCFShufSetJoinP", f, ("iext_shuf", "variants", "set_join", "p_perm"), z, "0.61")
    scal("IextCFShufSameText", f, ("iext_shuf", "n_rows_same_text_as_own"), str, "11")
    rr = ("reclmis_register",)
    est3("RecPiSameRegister", f, rr + ("pi_same_register",), z1, expect="15.9")
    est3("RecPiMixed", f, rr + ("pi_mixed",), z1, expect="14.5")
    assert s["RecPiMixed"] == m["TabTwoRecPi"]
    est3("RecGSameRegister", f, rr + ("G_same_register",), f2)
    v, p = get(f, *rr, "shuffled_template_frac")
    put("RecShuffledTemplateFrac", f1(v * 100), p + " x100", "82.7")
    v, p = get(f, *rr, "register_counts", "oracle", "template_frac")
    put("RecOracleTemplateFrac", f1(v * 100), p + " x100", "82.7")
    scal("RecDistinctCaptions", f, rr + ("derangement_check", "n_distinct_captions"), str, "191")
    scal("RecSameTextN", f, rr + ("derangement_check", "n_rows_same_text_as_own"), str, "230")
    v, p = get(f, *rr, "on_same_text_rows", "frac")
    put("RecSameTextFrac", f1(v * 100), p + " x100", "10.9")
    scal("RecSameTextP", f, rr + ("on_same_text_rows", "P"), f2, "19.57")
    scal("RecRestP", f, rr + ("on_same_text_rows", "P_rest"), lambda x: zs(x, 3), "-0.005")
    scal("RecRestN", f, rr + ("excluding_same_text_rows", "n"), str, "1883")
    est3("RecPiMixedExclSameText", f, rr + ("excluding_same_text_rows", "pi_mixed"), z1)
    est3("RecPiSameRegisterExclSameText", f, rr + ("excluding_same_text_rows", "pi_same_register"), z1)
    SPL = (("Kvasir", "Kvasir"), ("ClinicDB", "Clinic"), ("CVC300", "CvcThree"), ("ColonDB", "Colon"), ("BKAI", "Bkai"),
           ("BUSI", "Busi"), ("Covid19", "Qata"))
    exp = {"Kvasir": (800, 100, 100), "ClinicDB": (490, 61, 61), "CVC300": (6, 0, 60), "ColonDB": (20, 0, 360),
           "BKAI": (799, 100, 100), "BUSI": (624, 78, 78), "Covid19": (5716, 1429, 2113)}
    for d, dn in SPL:
        for i, sp in enumerate(("Train", "Val", "Test")):
            scal(f"Split{dn}{sp}", f, ("split_counts", d, sp), str, str(exp[d][i]))
        for k, kn in (("w_min", "WMin"), ("w_max", "WMax"), ("h_min", "HMin"), ("h_max", "HMax")):
            scal(f"Size{dn}{kn}", f, ("native_sizes", d, k), str)
    scal("BusiWidthMin", f, ("native_sizes", "BUSI", "w_min"), str, "319")
    scal("BusiWidthMax", f, ("native_sizes", "BUSI", "w_max"), str, "916")
    return s


def leftover_macros(O: dict, m: dict, s: dict) -> None:
    """Macros for numbers that were first typed into the text as literals. Every value is asserted
    against the literal it replaces, so `make numbers` fails if a source changes."""
    def put(name, val, src, expect=None):
        _put(m, "n", name, val, src, expect)

    def sput(name, val, src, expect=None):
        _put(s, "s", name, val, src, expect)

    # abstract: the four retraining ratios as integers, and the test-set R^2_cap range without CVC-300
    kr = O["krt"]
    put("RtwoInt", str(round(kr["K-RT2"]["ratio"] * 100)), 'numbers.json["krt"]["K-RT2"]["ratio"] x100, rounded (\\nRtwo)', "37")
    put("RthreeInt", str(round(kr["K-RT3"]["ratio"] * 100)), 'numbers.json["krt"]["K-RT3"]["ratio"] x100, rounded (\\nRthree)', "90")
    qc = O["qrt"]["criteria"]["all"]
    put("QRtwoInt", str(round(qc["Q-R2"]["ratio"]["est"] * 100)),
        'numbers.json["qrt"]["criteria"]["all"]["Q-R2"]["ratio"]["est"] x100, rounded (\\nQRtwo)', "9")
    put("QRthreeInt", str(round(qc["Q-R3"]["ratio"]["est"] * 100)),
        'numbers.json["qrt"]["criteria"]["all"]["Q-R3"]["ratio"]["est"] x100, rounded (\\nQRthree)', "91")
    L = O["leak"]["datasets"]
    te = [L[k]["ridge"]["r2"] for k in ("Kvasir/Test", "ClinicDB/Test", "ColonDB/Test", "BKAI/Test", "BUSI/Test", "Covid19/Test")]
    rsrc = 'min/max of numbers.json["leak"]["datasets"][<test set>/Test]["ridge"]["r2"] over the seven test sets except CVC300'
    put("RcapTeMinNoCvc", z(min(te)), rsrc, "0.54")
    put("RcapTeMaxNoCvc", z(max(te)), rsrc, "0.77")
    # chance level of R^2_cap (permuted captions): Table 2 footnote (seven test sets), Table 4 footnote (its rows:
    # the five scored training sets and the counterfactual training-caption sets it lists)
    psrc = 'numbers.json["leak"]["datasets"][<set>]["ridge"]["r2_shuffled_mean"]'
    pt = [L[k]["ridge"]["r2_shuffled_mean"] for k in L if k.endswith("/Test")]
    assert len(pt) == 7
    put("RcapPermTeMin", z(min(pt)), "min over the seven test sets of " + psrc, "-0.10")
    put("RcapPermTeMax", z(max(pt)), "max over the seven test sets of " + psrc, "0.00")
    cf, rt = O["leak"]["kvasir_cf"], O["leak_rt"]
    pr = ([L[k]["ridge"]["r2_shuffled_mean"] for k in ("Kvasir/Train", "ClinicDB/Train", "BKAI/Train", "BUSI/Train", "Covid19/Train")]
          + [cf[f"{a}/Train"]["ridge"]["r2_shuffled_mean"] for a in ("sizeonly", "nosize", "shuffled", "null")]
          + [rt[k]["ridge"]["r2_shuffled_mean"] for k in ("BUSI/sizeonly/Train", "BUSI/nosize/Train", "BUSI/shuffled/Train",
                                                         "Covid19/zoneonly/Train", "Covid19/zoneblind/Train")])
    tsrc = ('min/max of r2_shuffled_mean over the R^2_cap rows of Table 4: numbers.json["leak"]["datasets"][five /Train sets], '
            '["leak"]["kvasir_cf"][sizeonly/nosize/shuffled/null], ["leak_rt"][BUSI sizeonly/nosize/shuffled, Covid19 zoneonly/zoneblind]')
    put("RcapPermTrMin", z(min(pr)), tsrc, "-0.01")
    put("RcapPermTrMax", z(max(pr)), tsrc, "0.00")
    # Table D.4 footnote: the subject-resampled upper bound of rho_Zone-only before rounding to two decimals
    hi = O["sens"]["sens_cluster"]["qata_subject"]["rho_ZoneOnly"]["hi"]
    sput("QClusterRelyZoneOnlyHiThree", zs(hi, 3), 'sens_cluster.json["qata_subject"]["rho_ZoneOnly"]["hi"], 3 decimals', "+0.002")
    assert s["QClusterRelyZoneOnlyHi"] == "0.00"
    # Table 1 totals: sums of the split counts (sens_misc split_counts)
    sc = O["sens"]["sens_misc"]["split_counts"]
    for d, dn, e in (("Kvasir", "Kvasir", "1000"), ("ClinicDB", "Clinic", "612"), ("CVC300", "CvcThree", "66"),
                     ("ColonDB", "Colon", "380"), ("BKAI", "Bkai", "999"), ("BUSI", "Busi", "780"), ("Covid19", "Qata", "9258")):
        sput(f"Split{dn}Total", str(sum(sc[d][k] for k in ("Train", "Val", "Test"))),
             f'sum of sens_misc.json["split_counts"]["{d}"][Train, Val, Test]', e)
    # Table D.11 (RecLMIS under every caption condition) and Table B.1 (K-REC3)
    rec = O["reclmis"]
    da = rec["dice_all"]
    for c, nm, e in (("oracle", "Oracle", "83.87"), ("x_lobeonly_lvit", "ZoneOnlyLvit", "83.43"),
                     ("x_abllobe_lvit", "DelLvit", "76.70"), ("x_abllobe", "Del", "78.82"),
                     ("x_lobe_1", "OneZone", "75.99"), ("x_lobe_6", "SixZones", "71.54")):
        put("RecDice" + nm, f2(da[c] * 100), f'numbers.json["reclmis"]["dice_all"]["{c}"] x100', e)
    for key, nm, e in (("share::extent sufficiency (register-matched)", "RecSuff", ("86.1", "89.4")),
                       ("share::extent necessity (register-matched)", "RecNec", ("55.8", "60.2"))):
        c = rec[key]["all"]["ci"]
        put(nm + "Lo", f1(c[0]), f'numbers.json["reclmis"]["{key}"]["all"]["ci"][0]', e[0])
        put(nm + "Hi", f1(c[1]), f'numbers.json["reclmis"]["{key}"]["all"]["ci"][1]', e[1])
    assert f1(rec["share::extent sufficiency (register-matched)"]["all"]["share_pct"]) == m["TabTwoRecSuff"]
    k3 = rec["share::extent necessity (K-REC3 as preregistered)"]["all"]
    k3s = 'numbers.json["reclmis"]["share::extent necessity (K-REC3 as preregistered)"]["all"]'
    put("RecNecReg", f1(k3["share_pct"]), k3s + '["share_pct"]', "43.6")
    put("RecNecRegLo", f1(k3["ci"][0]), k3s + '["ci"][0]', "41.3")
    put("RecNecRegHi", f1(k3["ci"][1]), k3s + '["ci"][1]', "45.8")
    fl = rec["forced extent ladder"]["all"]
    put("RecSixMinusOne", f2(fl["delta"]), 'numbers.json["reclmis"]["forced extent ladder"]["all"]["delta"]', "-4.46")
    put("RecSixMinusOneLo", f2(fl["ci"][0]), 'numbers.json["reclmis"]["forced extent ladder"]["all"]["ci"][0]', "-5.36")
    put("RecSixMinusOneHi", f2(fl["ci"][1]), 'numbers.json["reclmis"]["forced extent ladder"]["all"]["ci"][1]', "-3.57")
    assert f2((da["x_lobe_6"] - da["x_lobe_1"]) * 100) == m["RecSixMinusOne"]
    rc = rec["register (rewrite vs original)"]["all"]
    put("RecRegisterCost", f2(rc["delta"]), 'numbers.json["reclmis"]["register (rewrite vs original)"]["all"]["delta"]', "-1.35")
    put("RecRegisterCostLo", f2(rc["ci"][0]), 'numbers.json["reclmis"]["register (rewrite vs original)"]["all"]["ci"][0]', "-1.57")
    put("RecRegisterCostHi", f2(rc["ci"][1]), 'numbers.json["reclmis"]["register (rewrite vs original)"]["all"]["ci"][1]', "-1.13")
    # Appendix E: QaTa-COV19 zone-phrase derivability (data/qata_deriv/derivability.json)
    qd = O["qata_deriv"]
    dsrc = "derivability.json"
    put("QataSideLeft", f1(qd["side_convention"]["image_right_share_left_captions"] * 100),
        dsrc + '["side_convention"]["image_right_share_left_captions"] x100', "4.7")
    put("QataSideRight", f1(qd["side_convention"]["image_right_share_right_captions"] * 100),
        dsrc + '["side_convention"]["image_right_share_right_captions"] x100', "87.5")
    put("QataTau", f"{qd['selected']['tau'] * 100:.0f}", dsrc + '["selected"]["tau"] x100', "10")
    tf = qd["test_frozen_rule"]
    put("QataJaccard", f2(tf["jaccard"]), dsrc + '["test_frozen_rule"]["jaccard"]', "0.77")
    kap = [v["kappa"] for v in tf["per_zone"].values()]
    put("QataKappaMin", f2(min(kap)), "min over " + dsrc + '["test_frozen_rule"]["per_zone"][*]["kappa"]', "0.56")
    put("QataKappaMax", f2(max(kap)), "max over " + dsrc + '["test_frozen_rule"]["per_zone"][*]["kappa"]', "0.91")
    assert f2(min(kap)) == f2(tf["min_kappa"])
    put("QataClfFeatures", str(O["qata_deriv_classifier"]["n_features"]), dsrc + '["classifier"]["n_features"]', "106")
    # unsigned copies of signed macros where the verb gives the direction ("gains", "adds", "lead by",
    # "outperforms by", "by at least"); each is the printed signed value without its "+" (same rounding path)
    for nm, e in (("XSvsTFAll", "1.94"), ("XSvsNoADG", "0.84"), ("PairsNoSizeMin", "1.05"), ("PairsNoSizeMax", "3.47"),
                  ("BRelyNoSize", "8.43"), ("BRelyTF", "13.43"), ("BRelySizeOnly", "6.73"), ("QPairsBlindMin", "6.45")):
        assert m[nm].startswith("+"), (nm, m[nm])
        put(nm + "Abs", m[nm][1:], f"\\n{nm} without its sign (positive; same rounding path)", e)
    # mismatched captions identical to the image's own (paper/data/sens_sametext.json; Table 2, Appendix D)
    st = O["sens"]["sens_sametext"]
    sp = st["pairs"]
    for set_, p, *_ in T2:
        b = sp[p]
        src = f'sens_sametext.json["pairs"]["{p}"]'
        sput(f"SameText{set_}N", str(b["n_same_text"]), src + '["n_same_text"]')
        sput(f"SameText{set_}PiExcl", z1(b["pi_excl"]["est"]), src + '["pi_excl"]["est"]')
        sput(f"SameText{set_}PiExclLo", z1(b["pi_excl"]["lo"]), src + '["pi_excl"]["lo"]')
        sput(f"SameText{set_}PiExclHi", z1(b["pi_excl"]["hi"]), src + '["pi_excl"]["hi"]')
        assert f1(b["pi"]["est"]) == m[f"TabTwo{set_}Pi"], (set_, b["pi"]["est"])
    exp = {"Kvasir": "1", "Clinic": "0", "CvcThree": "11", "Bkai": "1", "Colon": "16", "Busi": "4", "Qata": "230"}
    for k, v in exp.items():
        assert s[f"SameText{k}N"] == v, (k, s[f"SameText{k}N"])
    assert s["SameTextQataN"] == s["RecSameTextN"]
    r = sp["RecLMIS Covid19->Covid19"]
    assert z1(r["pi_excl"]["est"]) == s["RecPiMixedExclSameText"] and str(r["n_same_text"]) == s["RecSameTextN"]
    assert f1(r["pi"]["est"]) == m["TabTwoRecPi"]
    pa = st["pooled"]["polyp_all"]
    psrc = 'sens_sametext.json["pooled"]["polyp_all"]'
    assert f1(pa["pi"]["est"]) == m["PolypPrior"]
    sput("SameTextPolypN", str(pa["n_same_text"]), psrc + '["n_same_text"]', "29")
    sput("SameTextPolypPiExcl", z1(pa["pi_excl"]["est"]), psrc + '["pi_excl"]["est"]', "36.6")
    sput("SameTextPolypPiExclLo", z1(pa["pi_excl"]["lo"]), psrc + '["pi_excl"]["lo"]', "23.1")
    sput("SameTextPolypPiExclHi", z1(pa["pi_excl"]["hi"]), psrc + '["pi_excl"]["hi"]', "48.2")
    colon = [sp[p] for _, p, *_ in T2[:5]]
    sput("SameTextColonMaxN", str(max(b["n_same_text"] for b in colon)),
         'max over the five colonoscopy pairs of sens_sametext.json["pairs"][*]["n_same_text"]', "16")
    sput("SameTextColonMaxShift", f1(max(abs(b["pi_excl"]["est"] - b["pi"]["est"]) for b in colon)),
         'max over the five colonoscopy pairs of |pi_excl - pi| (sens_sametext.json)', "3.1")
    assert s["SameTextQataPiExcl"] == "36.2" and s["SameTextBusiPiExcl"] == "\\ensuremath{-}106.6"
    # text_benefit_rt (fig_leak (d)) reproduces the printed BUSI / QaTa-COV19 gains and their image-bootstrap CIs
    tbr = O["text_benefit_rt"]
    for ds, arm, nm in (("BUSI", "orig", "BTBOrig"), ("BUSI", "nosize", "BTBNoSize"), ("BUSI", "sizeonly", "BTBSizeOnly"),
                        ("Covid19", "orig", "QTBOrig"), ("Covid19", "zoneblind", "QTBBlind"), ("Covid19", "zoneonly", "QTBOnly")):
        assert f2(tbr[ds][arm]["benefit"]["est"]) == m[nm], (ds, arm)
    for arm, nm in (("orig", "BTBOrigImg"), ("nosize", "BTBNoSizeImg"), ("sizeonly", "BTBSizeOnlyImg")):
        assert f2(tbr["BUSI"][arm]["benefit"]["lo"]) == s[nm + "Lo"] and f2(tbr["BUSI"][arm]["benefit"]["hi"]) == s[nm + "Hi"], arm
    b = tbr["BUSI"]["shuffled"]["benefit"]
    assert (sg(b["est"]), sg(b["lo"]), sg(b["hi"])) == (m["BRfourGainLes"], m["BRfourGainLesLo"], m["BRfourGainLesHi"])


def apply_macros(O: dict, m: dict, s: dict) -> None:
    """Counts and checkpoint digests. Counts come from paper/data/counts.json (paper/scripts/counts.py),
    digests from paper/data/ckpt_digests.json (paper/scripts/ckpt_digests.py); every value that replaces
    a typed literal is asserted against it."""
    def put(name, val, src, expect=None):
        _put(m, "n", name, val, src, expect)

    # unsigned copies of signed Table 5 differences used in prose
    ha = O["honest"]["all"]
    put("XStrueAllDAbs", f2(abs(ha["ExtentSeg, true extent"]["vs_leaked"]["est"])),
        'abs(numbers.json["honest"]["all"]["ExtentSeg, true extent"]["vs_leaked"]["est"]) (source of \\nXStrueAllD)', "1.38")
    assert plain(m["XStrueAllD"]) == "-1.38"
    # necessity of the location word, pooled colonoscopy
    loc = O["sufficiency"]["polyp pooled (5 targets)"]["attrs"]["location"]["necessity"]
    lsrc = 'numbers.json["sufficiency"]["polyp pooled (5 targets)"]["attrs"]["location"]["necessity"]'
    put("LocNec", f1(loc["value"]), lsrc + '["value"]', "11.3")
    put("LocNecLo", f1(loc["ci"][0]), lsrc + '["ci"][0]', "7.9")
    put("LocNecHi", f1(loc["ci"][1]), lsrc + '["ci"][1]', "15.1")
    cnt = O["sufficiency"]["polyp pooled (5 targets)"]["attrs"]["count"]["necessity"]
    assert cnt["ci"][0] < 0 < cnt["ci"][1], cnt          # 'deleting the count word costs none'
    # counts computed by paper/scripts/counts.py (paper/data/counts.json)
    c = json.loads((PAPER / "data" / "counts.json").read_text())
    b, q = c["busi"], c["quantiser"]
    assert b["diag_word_matches_label"] and b["train_nolesion_is_empty_mask"]
    put("BusiDiagN", str(b["test_lesion_diag_named"]), 'counts.json["busi"]["test_lesion_diag_named"]', "30")
    put("BusiTrainEmptyN", str(b["train_nolesion_caption"]), 'counts.json["busi"]["train_nolesion_caption"]', "107")
    put("BRfourEmptyEvalN", str(b["brt_shuffled_lesionfree_evals"]), 'counts.json["busi"]["brt_shuffled_lesionfree_evals"]', "39")
    put("BRfourEmptyPosN", str(b["brt_shuffled_lesionfree_evals_lesion_predicted"]),
        'counts.json["busi"]["brt_shuffled_lesionfree_evals_lesion_predicted"]', "2")
    put("BusiNoLesionTestN", str(b["test_lesionfree_n"]), 'counts.json["busi"]["test_lesionfree_n"]', "13")
    put("BusiLesionTVN", str(b["test_lesion_n"] + b["val_lesion_n"]),
        'counts.json["busi"]["test_lesion_n"] + ["val_lesion_n"] (the declared secondary population)', "130")
    unseen = sum(int(s["Split" + k + "Test"]) for k in ("Clinic", "CvcThree", "Bkai", "Colon"))
    put("UnseenN", str(unseen), 'sum of \\sSplit{Clinic,CvcThree,Bkai,Colon}Test (the four unseen-centre test sets)', "581")
    bd = O["bands"]
    axis = sum(bd[k]["n"] for k in ("small (D1-D3)", "medium (D4-D7)", "large (D8-D10)"))
    assert str(axis) == str(int(m["BandSmallN"]) + int(m["BandMidN"]) + int(m["BandLargeN"]))
    put("AxisN", str(axis), 'sum of numbers.json["bands"][small/medium/large]["n"] (not bands.n_total, which adds the 13 lesion-free BUSI images)', "746")
    put("QuantN", str(q["single_lesion_captions"]), 'counts.json["quantiser"]["single_lesion_captions"]', "2633")
    # identity of the MedCLIPSeg caption files with Poudel et al.'s P6 prompts (paper/scripts/check_poudel_identity.py)
    pi = json.loads((PAPER / "data" / "poudel_identity.json").read_text())
    assert pi["p6_exact"] == pi["rows"], pi
    put("PoudelRows", str(pi["rows"]), 'poudel_identity.json["rows"] (all equal to a P6 prompt of the same image)', "3852")
    put("QuantOk", str(q["follow_rule"]), 'counts.json["quantiser"]["follow_rule"]', "2617")
    put("QuantOff", str(q["off_rule"]), 'counts.json["quantiser"]["off_rule"]', "16")
    put("QuantTol", f'{q["off_rule_max_distance_ceil3"]:.3f}', 'counts.json["quantiser"]["off_rule_max_distance"], rounded up to 3 decimals', "0.006")
    put("QataZoneAreaSpearman", f'{c["qata"]["spearman_nzones_vs_area"]:.2f}', 'counts.json["qata"]["spearman_nzones_vs_area"] (post hoc)', "0.89")
    # SHA-256 prefixes (16 hex digits) of every reported checkpoint
    dg = json.loads((PAPER / "data" / "ckpt_digests.json").read_text())["files"]
    word = {1: "One", 2: "Two", 3: "Three"}
    key = {"Original": "Orig", "Size-blind": "NoSize", "Size-only": "SizeOnly", "Mismatched": "Shuf", "Text-free": "TF",
           "Zone-blind": "Blind", "Zone-only": "Only", "ExtentSeg": "XS", "ExtentSeg without area loss": "XSnoA",
           "ExtentSeg, extent input removed": "XSnoE"}
    grp = {"Kvasir-SEG retraining": "Kvasir", "BUSI retraining": "Busi", "QaTa-COV19 retraining": "Qata", "ExtentSeg": "Kvasir"}
    pubk = {("Published MedCLIPSeg", "Kvasir-SEG"): "PubKvasir", ("Published MedCLIPSeg", "BUSI"): "PubBusi",
            ("Published MedCLIPSeg", "QaTa-COV19"): "PubQata", ("Published RecLMIS", "QaTa-COV19"): "PubRec"}
    for r in dg:
        assert len(r["sha256"]) == 64
        nm = pubk[(r["group"], r["model"])] if r["seed"] is None else grp[r["group"]] + key[r["model"]] + word[r["seed"]]
        put("Ckpt" + nm, r["sha256"][:16], f'ckpt_digests.json sha256[:16] of {r["path"]}')
    assert len(dg) == 55, len(dg)


def write_tex(O: dict) -> None:
    m: dict[str, str] = {}
    kr = O["krt"]
    m["RzeroMean"] = f2(kr["K-RT0"]["mean"])
    m["RzeroGap"] = sg(kr["K-RT0"]["gap"])   # unrounded; round(mean) - round(released) would give -1.23
    m["RzeroSeeds"] = " / ".join(f2(v) for v in kr["K-RT0"]["seeds"])
    m["RoneRatio"] = f1(kr["K-RT1"]["ratio"] * 100)
    m["RoneSpanOrig"] = f1(kr["K-RT1"]["span_orig"] * 100)
    m["RoneSpanNoSize"] = f"{kr['K-RT1']['span_nosize']*100:.2f}"
    for key, name in (("K-RT2", "Rtwo"), ("K-RT3", "Rthree")):
        m[name] = f1(kr[key]["ratio"] * 100)
        m[name + "Lo"] = f1(kr[key]["ci"][0] * 100)
        m[name + "Hi"] = f1(kr[key]["ci"][1] * 100)
    m["RfourGain"] = sg(kr["K-RT4"]["gain"])
    m["RfourNullShuf"] = f2(kr["K-RT4"]["null_shuffled"])
    m["RfourNullTF"] = f2(kr["K-RT4"]["null_null"])
    tb = O["text_benefit"]
    for arm, name in (("orig", "Orig"), ("nosize", "NoSize"), ("sizeonly", "SizeOnly"),
                      ("shuffled", "Shuf"), ("null", "TF")):
        if arm in tb:
            b = tb[arm]["benefit"]
            m["TB" + name] = f2(b["est"])  # a gain, printed unsigned like G in the tables
            m["TB" + name + "Lo"] = sg(b["lo"])
            m["TB" + name + "Hi"] = sg(b["hi"])
            m["Seeds" + name] = str(tb[arm]["seeds"])
    rl = O["reliance"]
    m["NullOrig"] = f2(rl["nosize"]["orig_null"])
    for arm, name in (("nosize", "NoSize"), ("sizeonly", "SizeOnly"), ("shuffled", "Shuf"), ("null", "TF")):
        if arm in rl:
            r = rl[arm]
            m["Null" + name] = f2(r["arm_null"])
            m["Rely" + name] = sg(r["delta"]["est"])
            m["Rely" + name + "Lo"] = sg(r["delta"]["lo"])
            m["Rely" + name + "Hi"] = sg(r["delta"]["hi"])
            p = r["pairings"]
            m["Pairs" + name + "N"] = str(len(p))
            m["Pairs" + name + "Pos"] = str(sum(x > 0 for x in p))
            m["Pairs" + name + "Min"] = sg(min(p))
            m["Pairs" + name + "Max"] = sg(max(p))
    names = {"released, empty caption": "RelEmpty", "edge-aligned cut": "EdgeCut",
             "released + image-only describer": "Describer", "text-free training": "TextFree",
             "ExtentSeg, no area loss": "XSnoA", "ExtentSeg": "XS",
             "ExtentSeg, extent withheld": "XSuni", "ExtentSeg, true extent": "XStrue",
             "ExtentSeg architecture, no extent input": "XSnoE",
             "retrained, leaked caption": "RetLeak", "released, leaked caption": "RelLeak"}
    for scope, suf in (("all", "All"), ("dg", "DG")):
        for k, v in O["honest"][scope].items():
            n = names[k] + suf
            m[n] = f2(v["dsc"])
            m[n + "D"] = sg(v["vs_leaked"]["est"])
            m[n + "Lo"] = sg(v["vs_leaked"]["lo"])
            m[n + "Hi"] = sg(v["vs_leaked"]["hi"])
    for scope, suf in (("all", "All"), ("dg", "DG")):
        for key, nm in (("vs_noE", "XSvsNoE"), ("vs_noA", "XSvsNoA"), ("vs_TF", "XSvsTF"),
                        ("true_vs_retleak", "XStrueVsRet")):
            v = O["xs_controls"][scope][key]
            m[nm + suf] = sg(v["est"]); m[nm + suf + "Lo"] = sg(v["lo"]); m[nm + suf + "Hi"] = sg(v["hi"])
            if "pairings_pos" in v:
                m[nm + suf + "Pairs"] = str(v["pairings_pos"])
    # CVC-300 caption-score ceiling: share of log-area variance a size-word regressor can explain
    cv = O["cvc300_words"]
    m["CvcSmallN"], m["CvcN"], m["CvcCeiling"] = str(cv["small"]), str(cv["n"]), f2(cv["ceiling"])
    # seed pairings of the retraining ratios (descriptive)
    kp = O["hier_pairings"]
    m["RtwoPairMin"], m["RtwoPairMax"] = f"{min(kp['R2']) * 100:.0f}", f"{max(kp['R2']) * 100:.0f}"
    m["RthreePairsMet"] = str(sum(v >= 0.75 for v in kp["R3"]))
    m["QRthreePairsMet"] = str(sum(v >= 0.75 for v in O["qrt_hier"]["pairings"]["R3"]))
    zg = O["qrt_hier"]["per_seed"]["Zone-only"]["G"]
    m["QTBOnlySeedMin"], m["QTBOnlySeedMax"] = f1(min(zg)), f1(max(zg))
    ha = O["honest"]["all"]
    m["XSgap"] = f"{-ha['ExtentSeg']['vs_leaked']['est']:.2f}"
    m["XSgapEst"] = f"{ha['ExtentSeg, true extent']['dsc'] - ha['ExtentSeg']['dsc']:.2f}"
    # the checkpoint part is the printed gap minus the printed estimation cost, so that the two parts add up
    # to \nXSgap as printed (unrounded: released, leaked caption - ExtentSeg, true extent = 1.378, which prints as 1.38)
    m["XSgapCkpt"] = f"{round(float(m['XSgap']) - float(m['XSgapEst']), 2):.2f}"
    assert m["XSgapCkpt"] == "1.37" and f"{ha['released, leaked caption']['dsc'] - ha['ExtentSeg, true extent']['dsc']:.2f}" == "1.38"
    m["SeedsXS"] = str(ha["ExtentSeg"].get("seeds", 1))
    m["SeedsXSnoA"] = str(ha["ExtentSeg, no area loss"].get("seeds", 1))
    m["SeedsXSnoE"] = str(ha["ExtentSeg architecture, no extent input"].get("seeds", 1))
    word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    for k in ("SeedsXS", "SeedsXSnoA", "SeedsXSnoE"):
        m[k + "Word"] = word[int(m[k])]
        m[k + "Phrase"] = word[int(m[k])] + (" seed" if m[k] == "1" else " seeds")
    xc = json.loads((INDEX / "xs2_control_audit.json").read_text())
    for k, nm in (("K-XF0", "KXFzero"), ("K-XF1", "KXFone")):
        v = xc.get(k, {})
        if "delta" in v:
            m[nm] = sg(v["delta"]); m[nm + "Lo"] = sg(v["ci"][0]); m[nm + "Hi"] = sg(v["ci"][1])
    hd = O["honest"]["dg"]
    m["XSminusDescDG"] = f"{hd['ExtentSeg']['dsc'] - hd['released + image-only describer']['dsc']:.1f}"
    m["XSminusTFDG"] = f"{hd['ExtentSeg']['dsc'] - hd['text-free training']['dsc']:.1f}"
    tk = O["threshold_knob"]
    m["ThrShare"] = f1(tk["thr1_share_sizeonly"] * 100); m["ThrShareLo"] = f1(tk["thr1_ci"][0] * 100)
    m["ThrShareHi"] = f1(tk["thr1_ci"][1] * 100); m["ThrPerImage"] = f2(tk["per_image_best"])
    m["ThrSizeOnly"] = f2(tk["sizeonly_dg"]); m["ThrN"] = str(tk["n_dg"])
    eq = O["edge_qata"]
    m["EdgeQata"] = f2(eq["grad"] * 100); qp = O["protocol"]["MedCLIPSeg Covid19->Covid19"]
    m["QataNull"] = f2(qp["null"]); m["QataOracle"] = f2(qp["oracle"])
    cd = O["calib_dg"]
    m["CalibNull"] = f1(cd["null_area"]); m["CalibTrue"] = f1(cd["true_area"])
    pp = O["polyp_pooled"]
    m["PolypNull"], m["PolypShuf"], m["PolypOracle"] = f2(pp["null"]), f2(pp["shuffled"]), f2(pp["oracle"])
    m["PolypGain"] = f2(pp["gain"])
    m["PolypPrior"] = f1(pp["prior_share"]["est"] * 100)
    m["PolypPriorLo"] = f1(pp["prior_share"]["lo"] * 100)
    m["PolypPriorHi"] = f1(pp["prior_share"]["hi"] * 100)
    m["Rock"] = sg(pp["rock_minus_oracle"]["est"])
    m["RockLo"] = sg(pp["rock_minus_oracle"]["lo"])
    m["RockHi"] = sg(pp["rock_minus_oracle"]["hi"])
    m["Coin"] = sg(pp["coin_minus_oracle"]["est"])
    m["GibOne"] = sg(pp["gib1_minus_null"]["est"])
    m["GibTwo"] = sg(pp["gib2_minus_null"]["est"])
    ed = json.loads((INDEX / "area_stratified.json").read_text())["overall"]["kvasir_train_decile_edges"]
    m["BandCutLo"], m["BandCutHi"] = f1(ed[2] * 100), f1(ed[6] * 100)   # upper edges of D3 and D7
    for b, name in (("small (D1-D3)", "Small"), ("medium (D4-D7)", "Mid"), ("large (D8-D10)", "Large")):
        g = O["bands"][b]
        m["Band" + name] = sg(g["gain"]["est"])
        m["Band" + name + "Lo"] = sg(g["gain"]["lo"])
        m["Band" + name + "Hi"] = sg(g["gain"]["hi"])
        m["Band" + name + "N"] = str(g["n"])
    m["TBSizeOnlyMinSeed"] = f1(min(tb["sizeonly"]["per_seed"]))
    hb = O["hier_boot"]
    for key, name in (("R2", "Rtwo"), ("R3", "Rthree")):
        m[name + "HierLo"] = f1(hb[key]["hierarchical"]["lo"] * 100)
        m[name + "HierHi"] = f1(hb[key]["hierarchical"]["hi"] * 100)
    for key, name in (("rho_SizeBlind", "RelyNoSize"), ("rho_TextFree", "RelyTF")):
        m[name + "HierLo"] = sg(hb[key]["hierarchical"]["lo"])
        m[name + "HierHi"] = sg(hb[key]["hierarchical"]["hi"])
    el = O["edge_loto"]
    m["EdgeLoto"] = f2(el["heldout"])
    m["EdgeLotoD"] = sg(el["heldout_minus_grad"]["est"])
    m["EdgeLotoLo"] = sg(el["heldout_minus_grad"]["lo"])
    m["EdgeLotoHi"] = sg(el["heldout_minus_grad"]["hi"])
    qz = O["qata_zone_rule"]
    m["QataZoneRule"] = f1(qz["exact"] * 100)
    m["QataZoneRuleLo"] = f1(qz["ci"][0] * 100)
    m["QataZoneRuleHi"] = f1(qz["ci"][1] * 100)
    m["QataZoneMajority"] = f1(qz["majority"] * 100)
    k4 = O["krt"]["K-RT4"]
    m["RfourGainLo"], m["RfourGainHi"] = sg(k4["gain_ci"][0]), sg(k4["gain_ci"][1])
    m["RfourNullDiff"] = sg(k4["null_shuffled"] - k4["null_null"])
    m["RfourNullDiffLo"], m["RfourNullDiffHi"] = sg(k4["null_diff_ci"][0]), sg(k4["null_diff_ci"][1])
    # BUSI counterfactual retraining (brt_audit_BUSI.json, written by retrain_audit_busi_qata)
    bc = O["brt"]["criteria"]
    r0 = bc["test_all"]["B-R0"]
    m["BRzeroMean"], m["BRzeroGap"], m["BusiOracle"] = f2(r0["orig_oracle"]), sg(r0["gap"]), f2(r0["released"])
    m["BRzeroSeeds"] = " / ".join(f2(v) for v in r0["per_seed"])
    r1 = bc["test_lesion"]["B-R1"]
    m["BRoneRatio"] = f1(r1["ratio"]["est"] * 100)
    m["BRoneSpanOrig"] = f1(r1["span_orig"]["est"] * 100)
    m["BRoneSpanNoSize"] = f"{r1['span_blind']['est']*100:.2f}"
    for key, nm in (("B-R2", "BRtwo"), ("B-R3", "BRthree")):
        for pop, suf in (("test_lesion", ""), ("test_all", "All"), ("testval_lesion", "TV")):
            r = bc[pop][key]["ratio"]
            m[nm + suf] = f1(r["est"] * 100)
            m[nm + suf + "Lo"], m[nm + suf + "Hi"] = f1(r["lo"] * 100), f1(r["hi"] * 100)
    for pop, suf in (("test_all", ""), ("test_lesion", "Les")):
        r4 = bc[pop]["B-R4"]
        for q, nm in (("mism_gain", "BRfourGain"), ("null_minus_textfree", "BRfourNullDiff")):
            m[nm + suf] = sg(r4[q]["est"])
            m[nm + suf + "Lo"], m[nm + suf + "Hi"] = sg(r4[q]["lo"]), sg(r4[q]["hi"])
    m["BRfourNormals"] = sg(bc["test_all"]["B-R4"]["normals_contribution"]["mism_gain_sum_share"])
    for pop, suf in (("test_lesion", ""), ("test_all", "All")):
        d = bc[pop]["B-rho"]["delta"]
        m["BRelyNoSize" + suf] = sg(d["est"])
        m["BRelyNoSize" + suf + "Lo"], m["BRelyNoSize" + suf + "Hi"] = sg(d["lo"]), sg(d["hi"])
    d = bc["test_lesion"]["text_crutch_descriptive"]
    m["BRelyTF"], m["BRelyTFLo"], m["BRelyTFHi"] = sg(d["est"]), sg(d["lo"]), sg(d["hi"])
    d = O["brt_rho_sizeonly"]
    m["BRelySizeOnly"], m["BRelySizeOnlyLo"], m["BRelySizeOnlyHi"] = sg(d["est"]), sg(d["lo"]), sg(d["hi"])
    m["BTBOrig"] = f2(bc["test_lesion"]["B-R2"]["gain_orig"])
    m["BTBNoSize"] = f2(bc["test_lesion"]["B-R2"]["gain_arm"])
    m["BTBSizeOnly"] = f2(bc["test_lesion"]["B-R3"]["gain_arm"])
    ba = O["brt"]["arms"]
    for arm, nm in (("orig", "Orig"), ("sizeonly", "SizeOnly"), ("null", "TF")):
        m["BNull" + nm] = f2(ba[arm]["test_lesion"]["null"])
        m["BOracle" + nm] = f2(ba[arm]["test_lesion"]["oracle"])
    # QaTa counterfactual retraining (brt_audit_Covid19.json)
    qc = O["qrt"]["criteria"]["all"]
    r0 = qc["Q-R0"]
    m["QRzeroMean"], m["QRzeroGap"] = f2(r0["orig_oracle"]), sg(r0["gap"])
    m["QRzeroSeeds"] = " / ".join(f2(v) for v in r0["per_seed"])
    r1 = qc["Q-R1"]
    nz = lambda x, d: f"{x:.{d}f}".replace(f"-{0:.{d}f}", f"{0:.{d}f}")  # no "-0.0"
    m["QRoneRatio"] = nz(r1["ratio"]["est"] * 100, 1)
    m["QRoneSpanOrig"] = f1(r1["span_orig"]["est"] * 100)
    m["QRoneSpanBlind"] = nz(r1["span_blind"]["est"] * 100, 2)
    for key, nm in (("Q-R2", "QRtwo"), ("Q-R3", "QRthree")):
        r = qc[key]["ratio"]
        m[nm], m[nm + "Lo"], m[nm + "Hi"] = f1(r["est"] * 100), f1(r["lo"] * 100), f1(r["hi"] * 100)
    for key, nm in (("Q-rho", "QRelyBlind"), ("text_crutch_descriptive", "QRelyTF")):
        d = qc[key]["delta"] if key == "Q-rho" else qc[key]
        m[nm], m[nm + "Lo"], m[nm + "Hi"] = sg(d["est"]), sg(d["lo"]), sg(d["hi"])
    d = O["qrt_rho_zoneonly"]
    m["QRelyZoneOnly"], m["QRelyZoneOnlyLo"], m["QRelyZoneOnlyHi"] = sg(d["est"]), sg(d["lo"]), sg(d["hi"])
    m["QTBOrig"] = f2(qc["Q-R2"]["gain_orig"])
    m["QTBBlind"] = f2(qc["Q-R2"]["gain_arm"])
    m["QTBOnly"] = f2(qc["Q-R3"]["gain_arm"])
    qh = O["qrt_hier"]
    for key, nm in (("R2", "QRtwo"), ("R3", "QRthree")):
        h = qh["stats"][key]["hierarchical"]
        m[nm + "HierLo"], m[nm + "HierHi"] = f1(h["lo"] * 100), f1(h["hi"] * 100)
    for key, nm in (("rho_ZoneBlind", "QRelyBlind"), ("rho_TextFree", "QRelyTF"), ("rho_ZoneOnly", "QRelyZoneOnly")):
        h = qh["stats"][key]["hierarchical"]
        m[nm + "HierLo"], m[nm + "HierHi"] = sg(h["lo"]), sg(h["hi"])
    g = qh["per_seed"]["Original"]["G"]
    m["QTBOrigSeedMin"], m["QTBOrigSeedMax"] = f2(min(g)), f2(max(g))
    m["QPairsBlindMin"] = sg(min(qh["pairings"]["rho_ZoneBlind"]))
    m["QPairsTFMin"] = sg(min(qh["pairings"]["rho_TextFree"]))
    qo = O["qrt"]["arms"]["zoneonly"]["all"]
    m["QTFGapPub"] = f2(qc["Q-R0"]["released"] - O["qrt"]["arms"]["null"]["all"]["null"])
    m["QTBOnlyOwn"] = f1((qo["x_lobeonly"] - qo["null"]) / qc["Q-R2"]["gain_orig"] * 100)
    qa = O["qrt"]["arms"]
    for arm, nm in (("orig", "Orig"), ("zoneblind", "Blind"), ("zoneonly", "Only"), ("null", "TF")):
        m["QNull" + nm] = f2(qa[arm]["all"]["null"])
        m["QOracle" + nm] = f2(qa[arm]["all"]["oracle"])
    # released BUSI / QaTa-COV19 extent shares after the registered amendment (p1fix_amend1.json)
    am = O["amend1"]
    for pop, suf in (("lesion65", ""), ("all78", "All")):
        r = am["BUSI_rescored"][pop]["x_sizeonly_strict"]
        m["BusiSuff" + suf], m["BusiNec" + suf] = f1(r["S_ext"]["est"]), f1(r["N_ext"]["est"])
        m["BusiSuff" + suf + "Lo"], m["BusiSuff" + suf + "Hi"] = f1(r["S_ext"]["ci"][0]), f1(r["S_ext"]["ci"][1])
        m["BusiNec" + suf + "Lo"], m["BusiNec" + suf + "Hi"] = f1(r["N_ext"]["ci"][0]), f1(r["N_ext"]["ci"][1])
    bl = O["busi_lesion_attrs"]
    m["BusiSuffClass"] = f1(bl["extent_classword"]["est"] * 100)
    m["BusiLocClass"] = f1(bl["location"]["est"] * 100)
    m["BusiShapeClass"] = f1(bl["shape"]["est"] * 100)
    q = am["QaTa_rescored_zoneblind"]["N_ext"]
    m["QataNec"], m["QataNecLo"], m["QataNecHi"] = f1(q["est"]), f1(q["ci"][0]), f1(q["ci"][1])
    m["QataNecAbl"] = f1(am["QaTa_stored_abllobe"]["N_ext"]["est"])
    m["QataAblLeakN"] = str(am["QaTa_abllobe_leak"]["n_leak"])
    # checkpoint selection by validation Dice (p1fix_ckpt_best.json)
    cb = O["ckpt_best"]
    m["Gbest"], m["GbestLo"], m["GbestHi"] = f2(cb["G_orig_best"]["est"]), f2(cb["G_orig_best"]["lo"]), f2(cb["G_orig_best"]["hi"])
    for key, nm in (("R2_best", "RtwoBest"), ("R3_best", "RthreeBest")):
        m[nm], m[nm + "Lo"], m[nm + "Hi"] = (f1(cb[key][x] * 100) for x in ("est", "lo", "hi"))
    m["RelyTFBest"], m["RelyTFBestLo"], m["RelyTFBestHi"] = (sg(cb["rho_TextFree_best"][x]) for x in ("est", "lo", "hi"))
    n_old = len(m)
    part0(O, m)                                   # further \\n macros, asserted against reference values
    s = sens_macros(O, m)                         # \\s macros from paper/data/sens_*.json
    leftover_macros(O, m, s)                      # numbers first typed into the text as literals
    apply_macros(O, m, s)                         # counts and checkpoint digests
    lines = ["% generated by scripts/paper_numbers.py -- do not edit by hand"]
    for k, v in sorted(m.items()):
        lines.append(f"\\newcommand{{\\n{k}}}{{{v}}}")
    lines.append("% sensitivity analyses (data/sens_dedup.json, sens_cluster.json, sens_tables.json, sens_misc.json, sens_sametext.json)")
    for k, v in sorted(s.items()):
        lines.append(f"\\newcommand{{\\s{k}}}{{{v}}}")
    (PAPER / "numbers.tex").write_text("\n".join(lines) + "\n")
    # where every new macro's value comes from (macro -> source, value); asserted macros are flagged
    src = {k: {"source": SRC[k], "value": (m if k[1] == "n" else s)[k[2:]], "asserted": k in CHECKED}
           for k in sorted(SRC)}
    (PAPER / "data" / "macro_sources.json").write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")
    print("wrote", PAPER / "numbers.tex", len(m), "\\n macros (", len(m) - n_old, "new ),", len(s), "\\s macros;",
          len(set(CHECKED)), "values asserted")


if __name__ == "__main__":
    write_tex(json.loads((PAPER / "data" / "numbers.json").read_text()))
