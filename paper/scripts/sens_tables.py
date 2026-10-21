"""Sensitivity tables for Appendix D: NSD twins, empty predictions, paraphrase table,
edge-rule families and the per-seed table (B4, B6, B9, B11).

    python paper/scripts/sens_tables.py

Writes paper/data/sens_tables.json only. Reads only the per-image score files and audit
summaries under data/scores and paper/data/numbers.json.

Conventions are those of paper_numbers.py and common.py: paired percentile bootstrap
over test images, 10 000 resamples, a fresh numpy default_rng(0) per estimate,
2.5/97.5 percentiles; a ratio resamples numerator and denominator jointly; rows are
fed to the bootstrap in the sorted key order that common.wide() produces; retrained
arms are averaged over seeds per image before the bootstrap. Every estimate is stored
as {est, lo, hi, n}. Dice and NSD are in points (x100).

A `reference` block recomputes, on the same code path, the values the paper already
prints and records the agreement; point estimates must agree to 1e-6 (the script
aborts otherwise), CI bounds within 0.5 points for shares and 0.05 Dice for
differences (recorded, not asserted).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common  # noqa: E402
from common import (DG, INDEX, NBOOT, PAPER, POLYP, boot_mean, boot_ratio, polyp, rel,  # noqa: E402
                    scores, seed_mean, seeds_of, wide)

# ----------------------------------------------------------------- input tracking
INPUTS: set[str] = {str(INDEX / "image_dims.json")}
_read_parquet, _read_csv = pd.read_parquet, pd.read_csv


def _rp(p, *a, **k):
    INPUTS.add(str(p))
    return _read_parquet(p, *a, **k)


def _rc(p, *a, **k):
    INPUTS.add(str(p))
    return _read_csv(p, *a, **k)


pd.read_parquet, pd.read_csv = _rp, _rc


def jload(p: Path):
    INPUTS.add(str(p))
    return json.loads(Path(p).read_text())


NUMBERS = jload(PAPER / "data" / "numbers.json")
CHECKS: list[dict] = []          # reference agreement records
INFO: list[dict] = []            # CI bounds vs leakage_protocol.json (different RNG stream)
OUT: dict = {}


# ----------------------------------------------------------------------- helpers
def E(t, n):
    return {"est": float(t[0]), "lo": float(t[1]), "hi": float(t[2]), "n": int(n)}


def E100(t, n):
    return {"est": float(t[0]) * 100, "lo": float(t[1]) * 100, "hi": float(t[2]) * 100, "n": int(n)}


def wv(d: pd.DataFrame, value: str) -> pd.DataFrame:
    """wide() in points for both Dice and NSD (common.wide scales Dice only)."""
    w = wide(d, value)
    return w if value == "dsc" else w * 100


def seed_mean_v(tags, cond, targets, value):
    if value == "dsc":
        return seed_mean(tags, cond, targets)
    cols = [wv(polyp(t, targets), value)[cond] for t in tags]
    return pd.concat(cols, axis=1).mean(axis=1)


def check(name, ours, ref, kind="point", tol=1e-6):
    ok = bool(abs(float(ours) - float(ref)) <= tol)
    CHECKS.append({"name": name, "ours": float(ours), "ref": float(ref), "diff": float(ours) - float(ref),
                   "kind": kind, "tol": tol, "ok": ok})
    return ok


def check_ci(name, ours: dict, ref_lo, ref_hi, tol):
    check(name + ".lo", ours["lo"], ref_lo, "ci", tol)
    check(name + ".hi", ours["hi"], ref_hi, "ci", tol)


def decomp(w: pd.DataFrame, ref: str = "oracle") -> dict:
    """null/shuffled/matched means, G and pi (ratio bootstrap) on one wide frame."""
    n = len(w)
    g = (w[ref] - w["null"]).values
    return {"n": n, "null": float(w["null"].mean()), "shuffled": float(w["shuffled"].mean()),
            "oracle": float(w[ref].mean()),
            "G": E(boot_mean(g), n),
            "pi": E100(boot_ratio((w["shuffled"] - w["null"]).values, g), n)}


def suff(w, cond, ref="oracle"):
    return E100(boot_ratio((w[cond] - w["null"]).values, (w[ref] - w["null"]).values), len(w))


def nec(w, cond, ref="oracle"):
    return E100(boot_ratio((w[ref] - w[cond]).values, (w[ref] - w["null"]).values), len(w))


def lesion(w: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    les = set(d.loc[(d.condition == "oracle") & (d.n_gt > 0), "key"])
    return w.loc[[k for k in w.index if k in les]]


PAIRS = [(f"Kvasir->{t}", "Kvasir", t) for t in POLYP] + [("BUSI->BUSI", "BUSI", "BUSI"),
                                                         ("Covid19->Covid19", "Covid19", "Covid19")]


# ==================================================================== B4: NSD twins
def table2(value: str) -> dict:
    """Table 2 rows (MedCLIPSeg) with the paper's populations and conditions."""
    res = {}
    for name, src, tgt in PAIRS:
        d = scores(src, tgt)
        w = wv(d, value)
        if tgt in POLYP:
            r = decomp(w)
            r["S_ext"] = {**suff(w, "x_sizeonly"), "arm": "x_sizeonly", "source": "published"}
            r["N_ext"] = {**nec(w, "abl_size"), "arm": "abl_size", "source": "published"}
        elif tgt == "BUSI":
            r = decomp(w)                                       # all 78, published parquet
            dp = scores("BUSI", "BUSI", "p1fix_busi")
            wp = lesion(wv(dp, value), dp)                      # 65 lesion images, re-score parquet
            gp = E(boot_mean((wp["oracle"] - wp["null"]).values), len(wp))
            r["S_ext"] = {**suff(wp, "x_sizeonly_strict"), "arm": "x_sizeonly_strict",
                          "source": "p1fix_busi lesion65", "G_own": gp}
            r["N_ext"] = {**nec(wp, "abl_size"), "arm": "abl_size", "source": "p1fix_busi lesion65", "G_own": gp}
            # the whole row on the 65 lesion images of the published parquet (variant)
            wl = lesion(w, d)
            r["lesion65_published"] = decomp(wl)
        else:                                                   # QaTa-COV19
            r = decomp(w)
            r["S_ext"] = {**suff(w, "x_lobeonly"), "arm": "x_lobeonly", "source": "published"}
            dq = scores("Covid19", "Covid19", "p1fix_qata")
            wq = wv(dq, value)
            gq = E(boot_mean((wq["oracle"] - wq["null"]).values), len(wq))
            r["N_ext"] = {**nec(wq, "x_zoneblind"), "arm": "x_zoneblind", "source": "p1fix_qata", "G_own": gq}
        res[name] = r
    w = wv(polyp(), value)
    r = decomp(w)
    r["S_ext"] = {**suff(w, "x_sizeonly"), "arm": "x_sizeonly"}
    r["N_ext"] = {**nec(w, "abl_size"), "arm": "abl_size"}
    res["polyp_pooled"] = r
    w = wv(polyp(targets=DG), value)
    r = decomp(w)
    r["S_ext"] = {**suff(w, "x_sizeonly"), "arm": "x_sizeonly"}
    r["N_ext"] = {**nec(w, "abl_size"), "arm": "abl_size"}
    res["polyp_dg"] = r
    return res


def reclmis(value: str) -> dict:
    """RecLMIS row on Dice or IoU from the per-image CSVs (x_lvit_original is matched)."""
    conds = ("null", "shuffled", "x_lvit_original", "x_lobeonly_lvit", "x_abllobe_lvit")
    rc = {c: pd.read_csv(INDEX / "reclmis_scores" / f"{c}.csv").set_index("image")[value] * 100 for c in conds}
    k = rc["null"].index                                       # CSV order, as paper_numbers.decomp_ci
    w = pd.DataFrame({c: rc[c].loc[k] for c in conds})
    r = decomp(w, "x_lvit_original")
    r["matched"] = r.pop("oracle")
    r["x_lobeonly_lvit"] = float(w["x_lobeonly_lvit"].mean())
    r["x_abllobe_lvit"] = float(w["x_abllobe_lvit"].mean())
    r["S_ext"] = {**suff(w, "x_lobeonly_lvit", "x_lvit_original"), "arm": "x_lobeonly_lvit"}
    r["N_ext"] = {**nec(w, "x_abllobe_lvit", "x_lvit_original"), "arm": "x_abllobe_lvit"}
    return r


def xs_seeds(arm: str) -> list[str]:
    return [f"{arm}_s{k}" for k in (1, 2, 3)
            if all((INDEX / f"scores_Kvasir__{t}__{arm}_s{k}.parquet").exists() for t in POLYP)]


ROWS5 = [("released, empty caption", "RelEmpty"), ("edge-aligned cut", "EdgeCut"),
         ("released + image-only describer", "Describer"), ("text-free training", "TextFree"),
         ("ExtentSeg, no area loss", "XSnoA"), ("ExtentSeg", "XS"), ("ExtentSeg, extent withheld", "XSuni"),
         ("ExtentSeg architecture, no extent input", "XSnoE"), ("ExtentSeg, true extent", "XStrue"),
         ("retrained, leaked caption", "RetLeak"), ("released, leaked caption", "RelLeak")]


def table5(value: str) -> dict:
    """Table 5 rows exactly as paper_numbers.honest() builds them, on Dice or NSD."""
    res = {}
    for scope, tg in (("all", POLYP), ("dg", DG)):
        rel = wv(polyp(targets=tg), value)
        leak = rel["oracle"]
        rows = {}

        def add(name, s, note=""):
            s = s.dropna()
            k = s.index.intersection(leak.index)
            rows[name] = {"n": int(len(k)), "value": float(s.loc[k].mean()),
                          "delta": E(boot_mean((s.loc[k] - leak.loc[k]).values), len(k)), "note": note}

        add("released, empty caption", rel["null"])
        if value == "dsc":
            g = pd.read_parquet(INDEX / "area_rules_barepool.parquet")
            g = g[g["dataset"].isin(tg)]
            add("edge-aligned cut", pd.Series(g["ens__grad"].values * 100,
                                              index=g["dataset"] + "/" + g["image"].astype(str)))
        else:
            rows["edge-aligned cut"] = None   # area_rules_barepool.parquet stores Dice only (no per-image NSD)
        add("released + image-only describer", rel["honest_B"])
        tn = seeds_of("null")
        add("text-free training", seed_mean_v(tn, "null", tg, value), f"{len(tn)} seed(s)")
        for arm, cond, name in (("xs2", "xs2_pred", "ExtentSeg, no area loss"),
                                ("xs2f", "xs2_pred", "ExtentSeg"),
                                ("xs2f", "xs2_uniform", "ExtentSeg, extent withheld"),
                                ("xs0f", "xs2_pred", "ExtentSeg architecture, no extent input"),
                                ("xs2f", "xs2_true", "ExtentSeg, true extent")):
            tags = xs_seeds(arm)
            add(name, seed_mean_v(tags, cond, tg, value), f"{len(tags)} seed(s)")
        to = seeds_of("orig")
        add("retrained, leaked caption", seed_mean_v(to, "oracle", tg, value), f"{len(to)} seeds")
        add("released, leaked caption", leak)
        res[scope] = rows
    return res


def b4() -> None:
    nsd = {"table2": table2("nsd"), "table5": table5("nsd")}
    iou = reclmis("iou")
    probe = jload(INDEX / "reclmis_probe.json")
    for c, key in (("null", "null"), ("shuffled", "shuffled"), ("x_lvit_original", "matched"),
                   ("x_lobeonly_lvit", "x_lobeonly_lvit"), ("x_abllobe_lvit", "x_abllobe_lvit")):
        assert check(f"reclmis_iou.{c}.mean_vs_probe", iou[key], probe[c]["iou"], tol=1e-4), c
    iou["note"] = ("RecLMIS per-image scores (reclmis_scores/*.csv) hold Dice and IoU only; "
                   "no per-image NSD exists for RecLMIS, so its twin is on IoU.")
    nsd["reclmis_iou"] = iou
    nsd["note"] = ("NSD = parquet column nsd: surface Dice at a 2-pixel tolerance "
                   "(extentprobe/scoring.py NSD_TOLERANCE = 2.0); both empty = 1, GT empty and "
                   "prediction not = 0. The edge-aligned cut row of Table 5 has no NSD twin: "
                   "area_rules_barepool.parquet stores per-image Dice only.")
    OUT["nsd"] = nsd

    # ---------------------------------------------------------- empty predictions
    conds = ["null", "shuffled", "oracle", "x_sizeonly", "x_size_small", "x_size_large"]
    ep = {}
    dp = polyp()
    npred = wide(dp, "n_pred")
    les = lesion(npred, dp)
    ep["polyp681"] = {"n": int(len(les)), **{c: int((les[c] == 0).sum()) for c in conds}}
    tgt = les.index.str.split("/").str[0]
    ep["polyp681_by_target"] = {t: {"n": int((tgt == t).sum()), **{c: int((les.loc[tgt == t, c] == 0).sum())
                                                                  for c in conds}} for t in POLYP}
    fg = wide(dp, "frac_gt")["oracle"]
    ep["polyp681_empty_frac_gt_max"] = {c: (float(fg.loc[les.index[les[c] == 0]].max()) if (les[c] == 0).any()
                                            else None) for c in conds}
    db = scores("BUSI", "BUSI")
    nb = lesion(wide(db, "n_pred"), db)
    ep["busi65"] = {"n": int(len(nb)), **{c: int((nb[c] == 0).sum()) for c in conds}}
    ls = {}
    for nm, d, npr in (("polyp681", dp, les), ("busi65", db, nb)):
        o = d[(d.condition == "oracle") & (d.n_gt > 0)].set_index("key")
        word = o["caption"].str.extract(r"\b(small|medium|large)\b", expand=False).fillna("none")
        by_area = set(o.index[o["frac_gt"] > 0.30])
        by_word = set(o.index[word == "large"])
        e_small = set(npr.index[npr["x_size_small"] == 0])
        ls[nm] = {"n_large_by_area": len(by_area), "n_empty_small_by_area": len(by_area & e_small),
                  "n_large_by_word": len(by_word), "n_empty_small_by_word": len(by_word & e_small),
                  "sets_equal": by_area == by_word,
                  "only_area": sorted(by_area - by_word), "only_word": sorted(by_word - by_area),
                  "frac_gt_min_large_word": float(o.loc[list(by_word), "frac_gt"].min()) if by_word else None,
                  "frac_gt_max_not_large_word": float(o.loc[o.index.difference(list(by_word)), "frac_gt"].max()),
                  "empty_small_names": sorted(by_area & e_small)}
    ep["large_small"] = ls
    ep["rule"] = ("count of lesion images (n_gt > 0) with n_pred == 0 under a condition; 'large' lesions: "
                  "frac_gt = n_gt / native pixel count > 0.30, and separately the oracle caption containing "
                  "the word 'large'")
    OUT["empty_pred"] = ep


# ============================================================ B6: paraphrase table
PARA = ["oracle", "x_para_terse", "x_para_verbose", "x_para_clinical", "x_para_list",
        "x_para_clinical_frame", "x_para_list_frame", "null"]
RESTYLE = ["x_para_terse", "x_para_verbose", "x_para_clinical", "x_para_list"]


def para_block(w: pd.DataFrame) -> dict:
    n = len(w)
    r = {"n": n, **{c: float(w[c].mean()) for c in PARA}}
    r["delta_oracle"] = {c: E(boot_mean((w[c] - w["oracle"]).values), n) for c in PARA if c != "oracle"}
    r["delta_terse"] = {c: E(boot_mean((w[c] - w["x_para_terse"]).values), n)
                        for c in ("x_para_verbose", "x_para_clinical", "x_para_list")}
    r["frame_minus_null"] = {c: E(boot_mean((w[c] - w["null"]).values), n)
                             for c in ("x_para_clinical_frame", "x_para_list_frame")}
    return r


def b6() -> None:
    pa = jload(INDEX / "paraphrase_audit.json")["per_pair"]
    out, frames = {}, []
    for name, src, tgt in PAIRS:
        w = wide(scores(src, tgt))[PARA]
        assert len(w) == pa[name]["n"], name
        for c in PARA:
            assert check(f"para.{name}.{c}.vs_audit", w[c].mean() / 100, pa[name][f"dsc.{c}"], tol=1e-6), (name, c)
        out[name] = para_block(w)
        frames.append(w)
    pooled = pd.concat(frames).sort_index()
    assert pooled.index.is_unique
    out["pooled"] = para_block(pooled)
    # n-weighted pooling of the audit JSON equals the concatenated mean
    N = sum(pa[k]["n"] for k, _, _ in PAIRS)
    for c in PARA:
        jw = sum(pa[k]["n"] * pa[k][f"dsc.{c}"] for k, _, _ in PAIRS) / N * 100
        assert check(f"para.pooled.{c}.vs_audit_weighted", out["pooled"][c], jw, tol=1e-6), c
    best = max(((out[k]["oracle"] - out[k][c], k, c) for k, _, _ in PAIRS
                for c in ("x_para_clinical", "x_para_list")))
    out["set_max_loss"] = {"value": best[0], "pair": best[1], "style": best[2].replace("x_para_", ""),
                           "rule": "max over the seven pairs and over {clinical, list} of (oracle - restyle), points"}
    best4 = max(((out[k]["oracle"] - out[k][c], k, c) for k, _, _ in PAIRS for c in RESTYLE))
    out["set_max_loss_any_restyle"] = {"value": best4[0], "pair": best4[1], "style": best4[2].replace("x_para_", "")}
    po = out["pooled"]
    sh = {c: abs(po[c] - po["oracle"]) for c in RESTYLE}
    st = {c: abs(po[c] - po["x_para_terse"]) for c in ("x_para_verbose", "x_para_clinical", "x_para_list")}
    out["pooled_max_shift"] = {"vs_released": max(sh.values()),
                               "vs_released_style": max(sh, key=sh.get).replace("x_para_", ""),
                               "vs_terse": max(st.values()),
                               "vs_terse_style": max(st, key=st.get).replace("x_para_", ""),
                               "frame_loss_clinical": po["oracle"] - po["x_para_clinical_frame"],
                               "frame_loss_list": po["oracle"] - po["x_para_list_frame"],
                               "frame_vs_empty_max": max(abs(po[c] - po["null"])
                                                         for c in ("x_para_clinical_frame", "x_para_list_frame"))}
    OUT["para"] = out


# ========================================================= B9: edge-rule families
RULES7 = ["half", "otsu", "drop", "plateau", "agree", "grad", "gdrop"]
RULES12 = ["half", "otsu", "drop", "plateau", "agree", "grad", "compact", "gradimg", "gradcomp",
           "contrast", "gradwin", "gdrop"]
LABEL_RULES = ["gt_area_cut", "best"]


def b9() -> None:
    cv = jload(INDEX / "area_rules_covid_summary.json")["Covid19->Covid19"]
    bp = jload(INDEX / "area_rules_barepool_summary.json")
    r = {"qata": {"n": cv["n"], **{k: cv[k] * 100 for k in RULES7 + ["null", "oracle"] + LABEL_RULES}}}
    r["qata"]["best_label_free"] = max(RULES7, key=lambda k: cv[k])
    r["qata"]["n_above_grad"] = sum(cv[k] > cv["grad"] for k in RULES7)
    pol = {}
    keys = [f"Kvasir->{t}" for t in POLYP]
    for k in keys:
        pol[k] = {"n": bp[k]["n"], **{x: bp[k][x] * 100 for x in RULES12 + ["null", "oracle"] + LABEL_RULES}}
    ar = pd.read_parquet(INDEX / "area_rules_barepool.parquet")
    for scope, ks in (("all", keys), ("dg", [f"Kvasir->{t}" for t in DG])):
        n = sum(bp[k]["n"] for k in ks)
        pol[scope] = {"n": n, **{x: sum(bp[k]["n"] * bp[k][x] for k in ks) / n * 100
                                 for x in RULES12 + ["null", "oracle"] + LABEL_RULES}}
        sub = ar[ar.dataset.isin([k.split("->")[1] for k in ks])]
        for x in RULES12:
            assert check(f"rules.polyp.{scope}.{x}.vs_parquet", pol[scope][x], sub[f"ens__{x}"].mean() * 100,
                         tol=1e-6), (scope, x)
        pol[scope]["best_label_free"] = max(RULES12, key=lambda x: pol[scope][x])
        pol[scope]["n_above_grad"] = sum(pol[scope][x] > pol[scope]["grad"] for x in RULES12)
    r["polyp"] = pol
    b = bp["BUSI->BUSI"]
    r["busi"] = {"n": b["n"], **{x: b[x] * 100 for x in RULES12 + ["null", "oracle"] + LABEL_RULES}}
    r["busi"]["best_label_free"] = max(RULES12, key=lambda x: b[x])
    r["rule_in_paper"] = "grad"
    r["label_using"] = LABEL_RULES
    r["note"] = ("seven label-free rules on QaTa-COV19 (area_rules_covid_summary.json), twelve on colonoscopy "
                 "and BUSI (area_rules_barepool_summary.json); gt_area_cut and best use the reference mask; "
                 "polyp all/dg pooled weighted by n")
    OUT["rules"] = r


# ============================================================ B11: per-seed table
def b11() -> None:
    ps = {}
    tb = NUMBERS["text_benefit"]
    cb = jload(INDEX / "p1fix_ckpt_best.json")["models"]
    kv = {}
    for arm in ("orig", "nosize", "sizeonly", "shuffled", "null"):
        tags = seeds_of(arm)
        assert len(tags) == 3, arm
        kv[arm] = {}
        for i, tag in enumerate(tags):
            s = {}
            for scope, tg in (("all", POLYP), ("dg", DG)):
                w = wide(polyp(tag, tg))
                s[scope] = {"null": float(w["null"].mean()), "oracle": float(w["oracle"].mean()),
                            "G": float((w["oracle"] - w["null"]).mean()), "n": int(len(w))}
                bt = f"{tag}_best"
                if all((INDEX / f"scores_Kvasir__{t}__{bt}.parquet").exists() for t in tg):
                    wb = wide(polyp(bt, tg))
                    s[scope].update({"null_best": float(wb["null"].mean()), "oracle_best": float(wb["oracle"].mean()),
                                     "G_best": float((wb["oracle"] - wb["null"]).mean())})
                else:
                    s[scope].update({"null_best": None, "oracle_best": None, "G_best": None})
            assert check(f"per_seed.kvasir.{tag}.all.G.vs_numbers", s["all"]["G"], tb[arm]["per_seed"][i])
            if f"{tag}_latest" in cb:
                for q in ("null", "oracle", "G"):
                    assert check(f"per_seed.kvasir.{tag}.all.{q}.vs_ckpt_latest", s["all"][q], cb[f"{tag}_latest"][q])
                    assert check(f"per_seed.kvasir.{tag}.all.{q}_best.vs_ckpt_best", s["all"][q + "_best"],
                                 cb[f"{tag}_best"][q])
            kv[arm][tag.split("_")[-1]] = s
    ps["kvasir"] = kv

    # BUSI: brt_<arm>_s<k>, lesion65 and all78
    ba = jload(INDEX / "brt_audit_BUSI.json")
    bu = {}
    for arm in ("orig", "nosize", "sizeonly", "shuffled", "null"):
        bu[arm] = {}
        for k in (1, 2, 3):
            tag = f"brt_{arm}_s{k}"
            d = scores("BUSI", "BUSI", tag)
            w = wide(d)
            s = {}
            for pop, ww in (("all78", w), ("lesion65", lesion(w, d))):
                s[pop] = {"null": float(ww["null"].mean()), "oracle": float(ww["oracle"].mean()),
                          "G": float((ww["oracle"] - ww["null"]).mean()), "n": int(len(ww))}
            for q in ("null", "oracle"):
                assert check(f"per_seed.busi.{tag}.all78.{q}.vs_brt_audit", s["all78"][q], ba["models"][tag][q])
            bu[arm][f"s{k}"] = s
        for pop, ap in (("all78", "test_all"), ("lesion65", "test_lesion")):
            for q in ("null", "oracle"):
                m = np.mean([bu[arm][f"s{k}"][pop][q] for k in (1, 2, 3)])
                check(f"per_seed.busi.{arm}.{pop}.{q}.seedmean_vs_brt_arms", m, ba["arms"][arm][ap][q], tol=1e-6)
    ps["busi"] = bu

    # QaTa: qrt_<arm>_s<k>, all 2113
    qa = jload(INDEX / "brt_audit_Covid19.json")
    qh = jload(INDEX / "p1fix_hier_bootstrap_qata.json")["per_seed"]
    qn = {"orig": "Original", "zoneblind": "Zone-blind", "zoneonly": "Zone-only", "null": "Text-free"}
    qt = {}
    for arm in ("orig", "zoneblind", "zoneonly", "null"):
        qt[arm] = {}
        for k in (1, 2, 3):
            tag = f"qrt_{arm}_s{k}"
            w = wide(scores("Covid19", "Covid19", tag))
            s = {"all": {"null": float(w["null"].mean()), "oracle": float(w["oracle"].mean()),
                         "G": float((w["oracle"] - w["null"]).mean()), "n": int(len(w))}}
            for q in ("null", "oracle"):
                assert check(f"per_seed.qata.{tag}.{q}.vs_brt_audit", s["all"][q], qa["models"][tag][q])
            assert check(f"per_seed.qata.{tag}.G.vs_hier", s["all"]["G"], qh[qn[arm]]["G"][k - 1])
            qt[arm][f"s{k}"] = s
    ps["qata"] = qt

    # ExtentSeg per seed
    hx = NUMBERS["honest"]
    xs = {}
    for arm in ("xs2f", "xs2", "xs0f"):
        tags = xs_seeds(arm)
        assert len(tags) == 3, arm
        xs[arm] = {}
        for tag in tags:
            s = {}
            for scope, tg in (("all", POLYP), ("dg", DG)):
                w = wide(polyp(tag, tg))
                s[scope] = {"pred": float(w["xs2_pred"].mean()), "n": int(len(w))}
                if arm == "xs2f":
                    s[scope]["true"] = float(w["xs2_true"].mean())
                    s[scope]["uniform"] = float(w["xs2_uniform"].mean())
            xs[arm][tag.split("_")[-1]] = s
        row = {"xs2f": "ExtentSeg", "xs2": "ExtentSeg, no area loss",
               "xs0f": "ExtentSeg architecture, no extent input"}[arm]
        for scope in ("all", "dg"):
            m = np.mean([xs[arm][f"s{k}"][scope]["pred"] for k in (1, 2, 3)])
            assert check(f"per_seed.extentseg.{arm}.{scope}.seedmean_vs_table5", m, hx[scope][row]["dsc"]), (arm, scope)
            if arm == "xs2f":
                m = np.mean([xs[arm][f"s{k}"][scope]["true"] for k in (1, 2, 3)])
                assert check(f"per_seed.extentseg.xs2f.{scope}.true.seedmean_vs_table5", m,
                             hx[scope]["ExtentSeg, true extent"]["dsc"])
    ps["extentseg"] = xs
    ps["note"] = ("point values per seed (mean over the population's images); Kvasir latest = the stored rt_* "
                  "scores, best = the *_best parquets (validation-Dice-selected checkpoint, p1fix_ckpt_best.json); "
                  "no best-epoch checkpoints exist for the Mismatched arm")
    OUT["per_seed"] = ps


# ===================================================== reference (Dice, same path)
def reference() -> None:
    ref = {"table2_dice": table2("dsc"), "reclmis_dice": reclmis("dice"), "table5_dice": table5("dsc")}
    pr = NUMBERS["protocol"]
    t2 = ref["table2_dice"]
    for name, src, tgt in PAIRS:
        p = pr[f"MedCLIPSeg {name}"]
        r = t2[name]
        for q in ("null", "shuffled", "oracle"):
            assert check(f"ref.t2.{name}.{q}", r[q], p[q])
        assert check(f"ref.t2.{name}.G", r["G"]["est"], p["published_gain"]["delta"])
        # G CIs: paper_numbers.decomp_ci uses this code path (fresh rng per estimate) -> exact
        dc = NUMBERS["decomp_ci"][f"MedCLIPSeg {name}"]["G"]
        check_ci(f"ref.t2.{name}.G.vs_decomp_ci", r["G"], dc["lo"], dc["hi"], tol=1e-6)
        # leakage_protocol.py draws every estimate from one generator shared across models,
        # so its CI bounds are a different RNG stream: recorded for information only
        INFO.append({"name": f"{name}.G", "ours": [r["G"]["lo"], r["G"]["hi"]], "protocol": p["published_gain"]["ci"]})
        assert check(f"ref.t2.{name}.pi", r["pi"]["est"], p["L"]["value"] * 100)
        INFO.append({"name": f"{name}.pi", "ours": [r["pi"]["lo"], r["pi"]["hi"]],
                     "protocol": [x * 100 for x in p["L"]["ci"]]})
        if tgt in POLYP:
            for key, pk in (("S_ext", "extent_sufficiency"), ("N_ext", "extent_necessity")):
                assert check(f"ref.t2.{name}.{key}", r[key]["est"], p[pk]["value"] * 100)
                INFO.append({"name": f"{name}.{key}", "ours": [r[key]["lo"], r[key]["hi"]],
                             "protocol": [x * 100 for x in p[pk]["ci"]]})
    # the protocol differences are only the RNG stream: replaying leakage_protocol.profile's
    # shared generator on its first model (Kvasir->Kvasir: G, L, S, N in that order) matches exactly
    w = wide(scores("Kvasir", "Kvasir"))
    g0 = np.random.default_rng(0)
    den = (w["oracle"] - w["null"]).values
    def _bm(d):
        idx = g0.integers(0, len(d), (NBOOT, len(d))); s = d[idx].mean(1)
        return np.percentile(s, 2.5), np.percentile(s, 97.5)
    def _br(a, b):
        idx = g0.integers(0, len(a), (NBOOT, len(a))); s = a[idx].mean(1) / b[idx].mean(1)
        return np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100
    p = pr["MedCLIPSeg Kvasir->Kvasir"]
    lo, hi = _bm(den); check_ci("ref.protocol_stream.Kvasir.G", {"lo": lo, "hi": hi}, *p["published_gain"]["ci"], tol=1e-6)
    lo, hi = _br((w["shuffled"] - w["null"]).values, den)
    check_ci("ref.protocol_stream.Kvasir.pi", {"lo": lo, "hi": hi}, *(x * 100 for x in p["L"]["ci"]), tol=1e-6)
    lo, hi = _br((w["x_sizeonly"] - w["null"]).values, den)
    check_ci("ref.protocol_stream.Kvasir.S_ext", {"lo": lo, "hi": hi},
             *(x * 100 for x in p["extent_sufficiency"]["ci"]), tol=1e-6)
    lo, hi = _br((w["oracle"] - w["abl_size"]).values, den)
    check_ci("ref.protocol_stream.Kvasir.N_ext", {"lo": lo, "hi": hi},
             *(x * 100 for x in p["extent_necessity"]["ci"]), tol=1e-6)
    am = NUMBERS["amend1"]
    b = am["BUSI_rescored"]["lesion65"]["x_sizeonly_strict"]
    for key in ("S_ext", "N_ext"):
        assert check(f"ref.t2.BUSI.{key}", t2["BUSI->BUSI"][key]["est"], b[key]["est"])
        check_ci(f"ref.t2.BUSI.{key}", t2["BUSI->BUSI"][key], *b[key]["ci"], tol=0.5)
    assert check("ref.t2.BUSI.G_own", t2["BUSI->BUSI"]["S_ext"]["G_own"]["est"], b["G"])
    q = am["QaTa_rescored_zoneblind"]
    assert check("ref.t2.QaTa.N_ext", t2["Covid19->Covid19"]["N_ext"]["est"], q["N_ext"]["est"])
    check_ci("ref.t2.QaTa.N_ext", t2["Covid19->Covid19"]["N_ext"], *q["N_ext"]["ci"], tol=0.5)
    assert check("ref.t2.QaTa.N_ext.G_own", t2["Covid19->Covid19"]["N_ext"]["G_own"]["est"], q["G"])
    pq = pr["MedCLIPSeg Covid19->Covid19"]["extent_sufficiency"]
    assert check("ref.t2.QaTa.S_ext", t2["Covid19->Covid19"]["S_ext"]["est"], pq["value"] * 100)
    pp = NUMBERS["polyp_pooled"]
    r = t2["polyp_pooled"]
    assert check("ref.polyp.G", r["G"]["est"], pp["gain"])
    for q in ("null", "shuffled", "oracle"):
        assert check(f"ref.polyp.{q}", r[q], pp[q])
    assert check("ref.polyp.pi", r["pi"]["est"], pp["prior_share"]["est"] * 100)
    check_ci("ref.polyp.pi", r["pi"], pp["prior_share"]["lo"] * 100, pp["prior_share"]["hi"] * 100, tol=0.5)
    sp = NUMBERS["sufficiency"]["polyp pooled (5 targets)"]["attrs"]["extent (size / lobe)"]
    assert check("ref.polyp.S_ext", r["S_ext"]["est"], sp["sufficiency"]["value"])
    check_ci("ref.polyp.S_ext", r["S_ext"], *sp["sufficiency"]["ci"], tol=0.5)
    assert check("ref.polyp.N_ext", r["N_ext"]["est"], sp["necessity"]["value"])
    check_ci("ref.polyp.N_ext", r["N_ext"], *sp["necessity"]["ci"], tol=0.5)
    # RecLMIS Dice row
    rp = pr["RecLMIS Covid19->Covid19"]
    rr = ref["reclmis_dice"]
    for q, pk in (("null", "null"), ("shuffled", "shuffled"), ("matched", "x_lvit_original")):
        assert check(f"ref.reclmis.{q}", rr[q], rp[pk], tol=1e-6)
    assert check("ref.reclmis.G", rr["G"]["est"], rp["published_gain"]["delta"])
    dc = NUMBERS["decomp_ci"]["RecLMIS Covid19->Covid19"]["G"]
    check_ci("ref.reclmis.G.vs_decomp_ci", rr["G"], dc["lo"], dc["hi"], tol=1e-6)
    assert check("ref.reclmis.pi", rr["pi"]["est"], rp["L"]["value"] * 100)
    for key, pk in (("S_ext", "extent_sufficiency"), ("N_ext", "extent_necessity")):
        assert check(f"ref.reclmis.{key}", rr[key]["est"], rp[pk]["value"] * 100)
        INFO.append({"name": f"RecLMIS.{key}", "ours": [rr[key]["lo"], rr[key]["hi"]],
                     "protocol": [x * 100 for x in rp[pk]["ci"]]})
    # Table 5 Dice rows vs numbers.json honest
    for scope in ("all", "dg"):
        for name, _ in ROWS5:
            h = NUMBERS["honest"][scope][name]
            o = ref["table5_dice"][scope][name]
            assert check(f"ref.t5.{scope}.{name}.dsc", o["value"], h["dsc"])
            assert check(f"ref.t5.{scope}.{name}.delta", o["delta"]["est"], h["vs_leaked"]["est"])
            check_ci(f"ref.t5.{scope}.{name}.delta", o["delta"], h["vs_leaked"]["lo"], h["vs_leaked"]["hi"], tol=0.05)
    # edge rule pooled grad equals the Table 5 edge-aligned cut row
    for scope in ("all", "dg"):
        assert check(f"ref.rules.polyp.{scope}.grad_vs_t5", OUT["rules"]["polyp"][scope]["grad"],
                     NUMBERS["honest"][scope]["edge-aligned cut"]["dsc"])
    assert check("ref.rules.qata.grad_vs_EdgeQata", OUT["rules"]["qata"]["grad"], NUMBERS["edge_qata"]["grad"] * 100)
    ref["protocol_ci_info"] = {"note": "leakage_protocol.py shares one default_rng(0) across all estimates and "
                                       "models; this script (like paper_numbers.py) uses a fresh default_rng(0) per "
                                       "estimate. Bounds differ by the RNG stream only; ref.protocol_stream.* replays "
                                       "the shared stream on the first model and matches exactly.",
                               "rows": INFO}
    ref["checks"] = CHECKS
    ref["n_checks"] = len(CHECKS)
    ref["n_failed"] = sum(not c["ok"] for c in CHECKS)
    ref["failed"] = [c for c in CHECKS if not c["ok"]]
    OUT["reference"] = ref


# --------------------------------------------------------------------- output
def _round(x):
    if isinstance(x, float):
        return round(x, 6) if np.isfinite(x) else None
    if isinstance(x, (np.floating,)):
        return _round(float(x))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v) for v in x]
    return x


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


RULES_TEXT = {
    "bootstrap": "paired percentile bootstrap over test images, 10000 resamples, a fresh numpy default_rng(0) "
                 "per estimate, 2.5 and 97.5 percentiles; ratios resample numerator and denominator jointly "
                 "(common.boot_ratio); rows in the sorted key order of common.wide(); retrained arms: per-image "
                 "mean over seeds first (common.seed_mean). Exception: the RecLMIS rows use the row order of "
                 "reclmis_scores/null.csv, as paper_numbers.decomp_ci does",
    "G": "mean(oracle - null) over the population, points",
    "pi": "mean(shuffled - null) / mean(oracle - null), x100, ratio bootstrap",
    "S_ext": "mean(extent-only - null) / mean(oracle - null), x100",
    "N_ext": "mean(oracle - extent-ablated) / mean(oracle - null), x100",
    "table2_populations": "polyp pairs: all images (all have a lesion); BUSI: null/shuffled/oracle/G/pi on all 78 "
                          "(scores_BUSI__BUSI.parquet), S_ext (x_sizeonly_strict) and N_ext (abl_size) on the 65 lesion "
                          "images of scores_BUSI__BUSI__p1fix_busi.parquet with that file's own null/oracle; QaTa: "
                          "S_ext x_lobeonly from scores_Covid19__Covid19.parquet, N_ext x_zoneblind from "
                          "scores_Covid19__Covid19__p1fix_qata.parquet with that file's own null/oracle",
    "nsd": "parquet column nsd, surface Dice at 2-pixel tolerance (extentprobe/scoring.py NSD_TOLERANCE=2.0)",
    "table5_delta": "mean(row - released oracle) over images present in both, rows as paper_numbers.honest()",
    "empty_pred": "n_pred == 0 on lesion images (n_gt > 0); large lesion: frac_gt > 0.30 or oracle caption says 'large'",
    "para_set_max_loss": "max over the seven pairs and over {clinical, list} of (oracle - restyle), points",
    "rules_pool": "polyp all = five Kvasir pairs, dg = four unseen, weighted by n",
}


if __name__ == "__main__":
    b4()
    b6()
    b9()
    b11()
    reference()
    fails = OUT["reference"]["failed"]
    script = Path(__file__).resolve()
    hdr = {"written": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script": {"path": rel(script), "sha256": sha(script)},
           "inputs": {rel(p): sha(p) for p in sorted(INPUTS)},
           "nboot": NBOOT, "rng": "numpy.random.default_rng(0), fresh per estimate",
           "rules": RULES_TEXT,
           "determinism": "all keys except header.written reproduce byte for byte on rerun"}
    OUT["header"] = hdr
    p = PAPER / "data" / "sens_tables.json"
    p.write_text(json.dumps(_round(OUT), indent=1, sort_keys=True) + "\n")
    print("wrote", p, "| checks", OUT["reference"]["n_checks"], "| failed", len(fails))
    for f in fails:
        print("  FAIL", f["name"], f["ours"], f["ref"], f["diff"])
