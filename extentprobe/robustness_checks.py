"""Robustness checks for the paper (A1-A6 and amend), each selected by name on the
command line:

    a1     image, seed and hierarchical bootstrap intervals for the Kvasir-SEG retraining
           statistics (R2, R3, rho, G)
    a1q    the same for the QaTa-COV19 retraining
    a2     leave-one-dataset-out selection among the area rules of area_rules.py
    a3     best-validation versus latest checkpoints of the Kvasir-SEG retraining
    a4     the image-only describer cut at the paper's Eq. (1) thresholds (honest_B_eq1)
    a5     BUSI size-word-only captions
    a6     extent sufficiency and necessity, MedCLIPSeg and RecLMIS
    amend  BUSI lesion-only population and QaTa-COV19 zone-blind necessity

Usage:
    python -m extentprobe.robustness_checks a1 a2 a6      # CPU only
    python -m extentprobe.robustness_checks a3 a4 a5      # needs the re-scored runs
    python -m extentprobe.robustness_checks a1q           # needs the QaTa-COV19 retraining scores

Estimators follow paper/scripts/common.py: Dice in points, paired bootstrap over images,
10^4 resamples, numpy default_rng(0) (a fresh generator per quantity), 95 % percentile
intervals, ratios resampled jointly. Outputs: data/scores/p1fix_<name>.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from extentprobe.paths import CAPTIONS, ROOT, SCORES

INDEX = SCORES
POLYP = ["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"]
DG = ["ClinicDB", "CVC300", "BKAI", "ColonDB"]
NBOOT = 10000


def rng():
    return np.random.default_rng(0)


def ci(est, s):
    return {"est": float(est), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5))}


def boot_mean(d):
    d = np.asarray(d, float)
    idx = rng().integers(0, len(d), (NBOOT, len(d)))
    return ci(d.mean(), d[idx].mean(1))


def boot_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = rng().integers(0, len(num), (NBOOT, len(num)))
    return ci(num.mean() / den.mean(), num[idx].mean(1) / den[idx].mean(1))


def wide(source, tag, targets=POLYP, value="dsc"):
    fr = []
    for t in targets:
        f = INDEX / (f"scores_{source}__{t}__{tag}.parquet" if tag else f"scores_{source}__{t}.parquet")
        d = pd.read_parquet(f)
        d["key"] = t + "/" + d["image"].astype(str)
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    w = d.pivot_table(index="key", columns="condition", values=value, aggfunc="first")
    return w * 100 if value == "dsc" else w


def dump(name, obj):
    p = INDEX / f"p1fix_{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=float))
    print("wrote", p)


# ---------------------------------------------------------------- A1
ARMS = {"orig": "Original", "nosize": "Size-blind", "sizeonly": "Size-only", "null": "Text-free"}


def _hier(source, prefix, targets, arms, blind, only, names):
    """Image, seed and hierarchical intervals for R2, R3, rho and G of one retrained dataset.
    `blind`/`only` are the arm keys of the extent-blind/-only sets, `names` their stat suffixes."""
    keys = None
    X = {}                                   # arm -> cond -> (seeds, images)
    for arm in arms:
        ws = [wide(source, f"{prefix}_{arm}_s{s}", targets) for s in (1, 2, 3)]
        k = ws[0].index
        for w in ws[1:]:
            k = k.intersection(w.index)
        keys = k if keys is None else keys.intersection(k)
        X[arm] = ws
    keys = keys.sort_values()
    A = {arm: {c: np.stack([w.loc[keys, c].to_numpy() for w in ws]) for c in ("null", "oracle")}
         for arm, ws in X.items()}
    n = len(keys)
    G = {arm: A[arm]["oracle"] - A[arm]["null"] for arm in arms}       # (3, n)
    N = {arm: A[arm]["null"] for arm in arms}
    # Every statistic is a ratio or difference of IMAGE MEANS of seed-averaged per-image values.
    # The image mean of a seed average equals the seed average of per-seed image means, so the
    # statistics take per-arm image means (scalars for the point estimate, vectors over draws).
    stats = {
        "R2": lambda g, nl: g[blind] / g["orig"],
        "R3": lambda g, nl: g[only] / g["orig"],
        f"rho_{names[0]}": lambda g, nl: nl[blind] - nl["orig"],
        f"rho_{names[1]}": lambda g, nl: nl[only] - nl["orig"],
        "rho_TextFree": lambda g, nl: nl["null"] - nl["orig"],
        "G_orig": lambda g, nl: g["orig"],
        f"G_{only}": lambda g, nl: g[only],
        f"G_{blind}": lambda g, nl: g[blind],
    }
    point = {k: float(f({a: G[a].mean() for a in arms}, {a: N[a].mean() for a in arms}))
             for k, f in stats.items()}
    # image indices: default_rng(0), shape (NBOOT, n) -- the paper's draw, shared by all arms
    idx = np.random.default_rng(0).integers(0, n, (NBOOT, n))
    Gs = {a: np.stack([G[a][s][idx].mean(1) for s in range(3)]) for a in arms}   # (3, NBOOT)
    Ns = {a: np.stack([N[a][s][idx].mean(1) for s in range(3)]) for a in arms}
    # seed indices: default_rng(1), independently per arm, 3 draws with replacement per resample
    r_seed = np.random.default_rng(1)
    sidx = {a: r_seed.integers(0, 3, (NBOOT, 3)) for a in arms}
    cols = np.arange(NBOOT)[:, None]
    gh = {a: Gs[a].T[cols, sidx[a]].mean(1) for a in arms}       # hierarchical
    nh = {a: Ns[a].T[cols, sidx[a]].mean(1) for a in arms}
    gi = {a: Gs[a].mean(0) for a in arms}                        # image-only (paper's scheme)
    ni = {a: Ns[a].mean(0) for a in arms}
    gfull = {a: G[a].mean(1) for a in arms}                      # (3,) per-seed full-sample means
    nfull = {a: N[a].mean(1) for a in arms}
    gso = {a: gfull[a][sidx[a]].mean(1) for a in arms}           # seed-only (images fixed)
    nso = {a: nfull[a][sidx[a]].mean(1) for a in arms}
    res = {"n": n, "nboot": NBOOT, "rng": "images default_rng(0); seeds default_rng(1), independent per arm",
           "stats": {}}
    for k, f in stats.items():
        res["stats"][k] = {"point": point[k],
                           "image_only": ci(point[k], f(gi, ni)),
                           "hierarchical": ci(point[k], f(gh, nh)),
                           "seed_only": ci(point[k], f(gso, nso))}
    # per-seed values and every seed pairing
    res["per_seed"] = {arms[a]: {"G": gfull[a].tolist(), "null_dice": nfull[a].tolist(),
                                 "oracle_dice": A[a]["oracle"].mean(1).tolist()} for a in arms}
    res["pairings"] = {
        "R2": [float(gfull[blind][i] / gfull["orig"][j]) for i in range(3) for j in range(3)],
        "R3": [float(gfull[only][i] / gfull["orig"][j]) for i in range(3) for j in range(3)],
        f"rho_{names[0]}": [float(nfull[blind][i] - nfull["orig"][j]) for i in range(3) for j in range(3)],
        f"rho_{names[1]}": [float(nfull[only][i] - nfull["orig"][j]) for i in range(3) for j in range(3)],
        "rho_TextFree": [float(nfull["null"][i] - nfull["orig"][j]) for i in range(3) for j in range(3)],
        "order": "arm seed i (1..3) outer, Original seed j (1..3) inner"}
    return res


def _print_hier(res):
    for k, v in res["stats"].items():
        print(f"{k:14s} point {v['point']:8.4f} | image {v['image_only']['lo']:8.4f} {v['image_only']['hi']:8.4f}"
              f" | hier {v['hierarchical']['lo']:8.4f} {v['hierarchical']['hi']:8.4f}"
              f" | seed-only {v['seed_only']['lo']:8.4f} {v['seed_only']['hi']:8.4f}")


def a1():
    res = _hier("Kvasir", "rt", POLYP, ARMS, "nosize", "sizeonly", ("SizeBlind", "SizeOnly"))
    # paper values for comparison
    kr = json.loads((INDEX / "krt_audit.json").read_text())
    nb = json.loads((ROOT / "paper" / "data" / "numbers.json").read_text())
    res["paper"] = {"R2": {"est": kr["K-RT2"]["ratio"], "ci": kr["K-RT2"]["ci"]},
                    "R3": {"est": kr["K-RT3"]["ratio"], "ci": kr["K-RT3"]["ci"]},
                    "rho_SizeBlind": nb["reliance"]["nosize"]["delta"],
                    "rho_SizeOnly": nb["reliance"]["sizeonly"]["delta"],
                    "rho_TextFree": nb["reliance"]["null"]["delta"],
                    "G_orig": nb["text_benefit"]["orig"]["benefit"]}
    _print_hier(res)
    dump("hier_bootstrap", res)


def a1q():
    """A1's seed-resampled intervals for the QaTa-COV19 retraining, quoted beside the
    Kvasir-SEG ones (descriptive)."""
    arms = {"orig": "Original", "zoneblind": "Zone-blind", "zoneonly": "Zone-only", "null": "Text-free"}
    res = _hier("Covid19", "qrt", ["Covid19"], arms, "zoneblind", "zoneonly", ("ZoneBlind", "ZoneOnly"))
    _print_hier(res)
    dump("hier_bootstrap_qata", res)


# ---------------------------------------------------------------- A2
RULES = ["half", "otsu", "drop", "plateau", "agree", "grad", "compact", "gradimg",
         "gradcomp", "contrast", "gradwin", "gdrop"]
SETS = POLYP + ["BUSI"]


def a2():
    bare = pd.read_parquet(INDEX / "area_rules_barepool.parquet")
    v2 = pd.read_parquet(INDEX / "area_rules_v2.parquet")
    for g in (bare, v2):
        g["key"] = g["dataset"] + "/" + g["image"].astype(str)
    bare = bare.set_index("key"); v2 = v2.set_index("key")
    assert set(bare.index) == set(v2.index)
    res = {"rules": RULES, "sets": SETS, "schemes": {}}

    def select(tab, others, crit):
        sub = tab[tab["dataset"].isin(others)]
        if crit == "pooled":
            sc = sub[[f"ens__{r}" for r in RULES]].mean()
        else:
            sc = sub.groupby("dataset")[[f"ens__{r}" for r in RULES]].mean().mean()
        return sc.idxmax()[5:], {k[5:]: float(v) for k, v in sc.items()}

    for scheme, sel_tab, crit in (("primary_barepool_pooled", bare, "pooled"),
                                  ("secondary_v2select_pooled", v2, "pooled"),
                                  ("secondary_barepool_macro", bare, "macro"),
                                  ("secondary_v2select_macro", v2, "macro")):
        folds, held = {}, []
        for h in SETS:
            others = [s for s in SETS if s != h]
            rule, scores = select(sel_tab, others, crit)
            hs = bare[bare["dataset"] == h]
            folds[h] = {"selected": rule, "selection_scores_top3": dict(sorted(scores.items(), key=lambda x: -x[1])[:3]),
                        "heldout_dice": float(hs[f"ens__{rule}"].mean() * 100),
                        "grad_dice": float(hs["ens__grad"].mean() * 100), "n": int(len(hs))}
            held.append(pd.Series(hs[f"ens__{rule}"].to_numpy() * 100, index=hs.index))
        held = pd.concat(held)
        grad = bare["ens__grad"] * 100
        out = {"folds": folds, "n_grad_selected": sum(f["selected"] == "grad" for f in folds.values())}
        for scope, tg in (("polyp_all", POLYP), ("polyp_unseen", DG), ("all6", SETS)):
            k = bare.index[bare["dataset"].isin(tg)]
            out[scope] = {"n": int(len(k)), "heldout": float(held.loc[k].mean()),
                          "grad": float(grad.loc[k].mean()),
                          "heldout_minus_grad": boot_mean((held.loc[k] - grad.loc[k]).to_numpy())}
        res["schemes"][scheme] = out
        print(scheme, {h: (f["selected"], round(f["heldout_dice"], 2)) for h, f in folds.items()},
              "polyp held-out", round(out["polyp_all"]["heldout"], 2), "vs grad", round(out["polyp_all"]["grad"], 2))
    # descriptive: per-set means of every rule, and the rank of grad on QaTa-COV19
    res["per_set_means_barepool"] = {s: {r: float(bare[bare.dataset == s][f"ens__{r}"].mean() * 100) for r in RULES}
                                     for s in SETS}
    q = json.loads((INDEX / "area_rules_covid_summary.json").read_text())["Covid19->Covid19"]
    res["qata_context"] = {k: (float(v) * 100 if k not in ("n",) else v) for k, v in q.items()}
    qr = {k: v for k, v in res["qata_context"].items() if k in RULES}
    res["qata_context"]["grad_rank_among_scored_rules"] = int(sorted(qr.values(), reverse=True).index(qr["grad"]) + 1)
    res["qata_context"]["n_rules_scored"] = len(qr)
    dump("edge_loto", res)


# ---------------------------------------------------------------- A6
def a6():
    s = json.loads((INDEX / "sufficiency_table.json").read_text())
    rows = {}
    for k, v in s.items():
        if not isinstance(v, dict) or "attrs" not in v:
            continue
        a = v["attrs"]["extent (size / lobe)"]
        rows["MedCLIPSeg " + k.strip()] = {
            "n": v["n"], "G": v["gain"],
            "S_ext": None if a["sufficiency"] is None else {"est": a["sufficiency"]["value"], "ci": a["sufficiency"]["ci"]},
            "N_ext": None if a["necessity"] is None else {"est": a["necessity"]["value"], "ci": a["necessity"]["ci"]},
            "source": "index/sufficiency_table.json (shared generator across blocks)"}
    rc = {c: pd.read_csv(INDEX / "reclmis_scores" / f"{c}.csv").set_index("image")["dice"] * 100
          for c in ("null", "x_lvit_original", "x_lobeonly_lvit", "x_abllobe_lvit", "oracle", "x_abllobe")}
    k = rc["null"].index
    for c in rc:
        k = k.intersection(rc[c].index)
    nl, m = rc["null"].loc[k].to_numpy(), rc["x_lvit_original"].loc[k].to_numpy()
    sx = boot_ratio(rc["x_lobeonly_lvit"].loc[k].to_numpy() - nl, m - nl)
    nx = boot_ratio(m - rc["x_abllobe_lvit"].loc[k].to_numpy(), m - nl)
    rows["RecLMIS QaTa-COV19"] = {"n": int(len(k)), "G": float((m - nl).mean()),
                                  "S_ext": {"est": sx["est"] * 100, "ci": [sx["lo"] * 100, sx["hi"] * 100]},
                                  "N_ext": {"est": nx["est"] * 100, "ci": [nx["lo"] * 100, nx["hi"] * 100]},
                                  "source": "index/reclmis_scores/*.csv; matched = x_lvit_original (LViT register), "
                                            "arms register-matched (x_lobeonly_lvit, x_abllobe_lvit); fresh rng(0)"}
    for name, v in rows.items():
        f = lambda x: "—" if x is None else f"{x['est']:.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]"
        print(f"{name:32s} n={v['n']:5d} G={v['G']:6.2f}  S_ext {f(v['S_ext']):24s} N_ext {f(v['N_ext'])}")
    dump("suff_nec", {"rows": rows})


# ---------------------------------------------------------------- A3
def a3():
    res = {"models": {}, "note": "best = MedCLIPSeg_unimedclip_ViT-B-16_best_dice.pth (val-Dice selected); "
                                 "latest = stored rt_* scores (first scoring run)"}
    # rt_orig_s2's best and latest checkpoints have identical weights (torch.equal), so
    # re-scoring its best checkpoint checks that stored scores reproduce on another machine
    chk = {}
    for c in ("null", "oracle"):
        a = wide("Kvasir", "rt_orig_s2_best")[c]; b = wide("Kvasir", "rt_orig_s2")[c]
        k = a.index.intersection(b.index)
        chk[c] = {"best_rescored": float(a.loc[k].mean()), "latest_stored": float(b.loc[k].mean()),
                  "diff": float((a.loc[k] - b.loc[k]).mean()), "max_abs_image_diff": float((a.loc[k] - b.loc[k]).abs().max())}
    res["crosshost_check_rt_orig_s2"] = chk
    print("reproduction check", chk)
    avail = {}
    for arm in ("orig", "null", "nosize", "sizeonly"):
        tags = []
        for s in (1, 2, 3):
            t = f"rt_{arm}_s{s}_best"
            if all((INDEX / f"scores_Kvasir__{x}__{t}.parquet").exists() for x in POLYP):
                tags.append(s)
        avail[arm] = tags
    res["available_best"] = avail
    W = {}
    for arm, ss in avail.items():
        for s in ss:
            W[(arm, s, "best")] = wide("Kvasir", f"rt_{arm}_s{s}_best")
            W[(arm, s, "latest")] = wide("Kvasir", f"rt_{arm}_s{s}")
            for sel in ("best", "latest"):
                w = W[(arm, s, sel)]
                res["models"][f"rt_{arm}_s{s}_{sel}"] = {"null": float(w["null"].mean()), "oracle": float(w["oracle"].mean()),
                                                         "G": float((w["oracle"] - w["null"]).mean())}

    def seedmean(arm, sel, cond):
        return pd.concat([W[(arm, s, sel)][cond] for s in avail[arm]], axis=1).mean(1)

    out = {}
    for arm, ss in avail.items():
        if len(ss) < 3:
            continue
        for sel in ("best", "latest"):
            g = seedmean(arm, sel, "oracle") - seedmean(arm, sel, "null")
            out[f"G_{arm}_{sel}"] = boot_mean(g.to_numpy())
            out[f"null_{arm}_{sel}"] = float(seedmean(arm, sel, "null").mean())
            out[f"oracle_{arm}_{sel}"] = float(seedmean(arm, sel, "oracle").mean())
        gb = seedmean(arm, "best", "oracle") - seedmean(arm, "best", "null")
        gl = seedmean(arm, "latest", "oracle") - seedmean(arm, "latest", "null")
        out[f"G_{arm}_best_minus_latest"] = boot_mean((gb - gl).to_numpy())
    if len(avail["orig"]) == 3 and len(avail["null"]) == 3:
        for sel in ("best", "latest"):
            d = seedmean("null", sel, "null") - seedmean("orig", sel, "null")
            out[f"rho_TextFree_{sel}"] = boot_mean(d.to_numpy())
    for arm, key in (("nosize", "R2"), ("sizeonly", "R3")):
        if len(avail[arm]) == 3 and len(avail["orig"]) == 3:
            for sel in ("best", "latest"):
                ga = seedmean(arm, sel, "oracle") - seedmean(arm, sel, "null")
                go = seedmean("orig", sel, "oracle") - seedmean("orig", sel, "null")
                out[f"{key}_{sel}"] = boot_ratio(ga.to_numpy(), go.to_numpy())
                out[f"rho_{arm}_{sel}"] = boot_mean((seedmean(arm, sel, "null") - seedmean("orig", sel, "null")).to_numpy())
    res["summary"] = out
    res["published"] = {"G": 14.018103511676824, "null": 63.20728028316333, "oracle": 77.22538379484016}
    res["best_epochs_1based"] = {"orig": [77, 100, 89], "null": [99, 44, 62], "nosize": [78, 94, 74],
                                 "sizeonly": [85, 49, 65]}
    for k, v in out.items():
        print(k, v)
    dump("ckpt_best", res)


# ---------------------------------------------------------------- A4
def a4():
    w = wide("Kvasir", "p1fix_desc")
    stored = wide("Kvasir", None)
    res = {"reproduction_vs_stored": {}}
    for c in ("null", "oracle", "honest_B"):
        k = w.index.intersection(stored.index)
        res["reproduction_vs_stored"][c] = {"rescored": float(w.loc[k, c].mean()), "stored": float(stored.loc[k, c].mean()),
                                           "diff": float((w.loc[k, c] - stored.loc[k, c]).mean()),
                                           "max_abs_image_diff": float((w.loc[k, c] - stored.loc[k, c]).abs().max())}
    tf = None
    for scope, tg in (("all", POLYP), ("unseen", DG)):
        k = w.index[w.index.str.split("/").str[0].isin(tg)]
        e, o, b = w.loc[k, "honest_B_eq1"], w.loc[k, "oracle"], w.loc[k, "honest_B"]
        res[scope] = {"n": int(len(k)), "honest_B_eq1": float(e.mean()), "honest_B": float(b.mean()),
                      "oracle": float(o.mean()), "null": float(w.loc[k, "null"].mean()),
                      "eq1_minus_matched": boot_mean((e - o).to_numpy()),
                      "eq1_minus_honest_B": boot_mean((e - b).to_numpy()),
                      "honest_B_minus_matched": boot_mean((b - o).to_numpy())}
        changed = (w.loc[k, "honest_B_eq1"] != w.loc[k, "honest_B"])
        res[scope]["n_images_score_changed"] = int(changed.sum())
        print(scope, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in res[scope].items()})
    nb = json.loads((ROOT / "paper" / "data" / "numbers.json").read_text())
    res["context"] = {s: {"text_free": nb["honest"][s]["text-free training"]["dsc"],
                          "edge_aligned": nb["honest"][s]["edge-aligned cut"]["dsc"],
                          "describer_paper": nb["honest"][s]["released + image-only describer"]["dsc"]}
                      for s in ("all", "dg")}
    res["captions"] = json.loads((INDEX / "p1fix_captions.json").read_text())["A4_describer_eq1"]
    print("repro", res["reproduction_vs_stored"])
    dump("describer_eq1", res)


# ---------------------------------------------------------------- A5
def a5():
    w = wide("BUSI", "p1fix_busi", targets=["BUSI"])
    stored = wide("BUSI", None, targets=["BUSI"])
    res = {"n": int(len(w)), "reproduction_vs_stored": {}}
    for c in ("null", "oracle", "x_sizeonly"):
        k = w.index.intersection(stored.index)
        res["reproduction_vs_stored"][c] = {"rescored": float(w.loc[k, c].mean()), "stored": float(stored.loc[k, c].mean()),
                                           "diff": float((w.loc[k, c] - stored.loc[k, c]).mean())}
    nl, o = w["null"].to_numpy(), w["oracle"].to_numpy()
    res["G"] = float((o - nl).mean())
    for arm in ("x_sizeonly", "x_sizeword_only", "x_sizeonly_noclass"):
        r = boot_ratio(w[arm].to_numpy() - nl, o - nl)
        res[f"S_ext_{arm}"] = {"est": r["est"] * 100, "ci": [r["lo"] * 100, r["hi"] * 100], "dice": float(w[arm].mean())}
    res["sizeword_only_minus_sizeonly_dice"] = boot_mean((w["x_sizeword_only"] - w["x_sizeonly"]).to_numpy())
    # same ratio on the stored arms, fresh generator, for like-for-like with the paper's 80.8
    so = stored
    r = boot_ratio(so["x_sizeonly"].to_numpy() - so["null"].to_numpy(), so["oracle"].to_numpy() - so["null"].to_numpy())
    res["S_ext_x_sizeonly_stored_fresh_rng"] = {"est": r["est"] * 100, "ci": [r["lo"] * 100, r["hi"] * 100]}
    # the S_ext and N_ext quoted in the paper, from sufficiency_table.json
    s = json.loads((INDEX / "sufficiency_table.json").read_text())["BUSI"]["attrs"]["extent (size / lobe)"]
    res["paper"] = {"S_ext": s["sufficiency"], "N_ext": s["necessity"]}
    # class-word subset descriptive
    caps = {json.loads(l)["Image"]: json.loads(l)["Description"]
            for l in (CAPTIONS / "BUSI/x_sizeonly.jsonl").read_text().splitlines()}
    cls = pd.Series({"BUSI/" + k: any(x in v for x in ("benign", "malignant")) for k, v in caps.items()})
    k = cls[cls].index.intersection(w.index)
    res["class_word_subset"] = {"n": int(len(k)),
                                "x_sizeonly": float(w.loc[k, "x_sizeonly"].mean()),
                                "x_sizeword_only": float(w.loc[k, "x_sizeword_only"].mean()),
                                "diff": boot_mean((w.loc[k, "x_sizeword_only"] - w.loc[k, "x_sizeonly"]).to_numpy())}
    res["captions"] = json.loads((INDEX / "p1fix_captions.json").read_text())["A5_busi_sizeword"]
    print(json.dumps({k: v for k, v in res.items() if k != "captions"}, indent=1, default=float))
    dump("busi_sizeword", res)



# ---------------------------------------------------------------- amend
def _sn(w, s_arm, n_arm, keys):
    w = w.loc[keys]
    nl, o = w["null"].to_numpy(), w["oracle"].to_numpy()
    out = {"n": int(len(keys)), "G": float((o - nl).mean())}
    if s_arm and s_arm in w:
        r = boot_ratio(w[s_arm].to_numpy() - nl, o - nl)
        out["S_ext"] = {"arm": s_arm, "est": r["est"] * 100, "ci": [r["lo"] * 100, r["hi"] * 100]}
    if n_arm and n_arm in w:
        r = boot_ratio(o - w[n_arm].to_numpy(), o - nl)
        out["N_ext"] = {"arm": n_arm, "est": r["est"] * 100, "ci": [r["lo"] * 100, r["hi"] * 100]}
    return out


def amend():
    res = {"note": "Registered amendment of 5 Oct 2026 (registration/02_retraining_busi_qata.md). Fresh default_rng(0) per ratio."}
    # BUSI: stored released scores and the re-scored tagged run
    st = wide("BUSI", None, targets=["BUSI"])
    lesion = st.index[~st.index.str.contains("normal")]
    res["BUSI_stored"] = {pop: {arm: _sn(st, arm, "abl_size", k) for arm in ("x_sizeonly",)}
                          for pop, k in (("all78", st.index), ("lesion65", lesion))}
    f = INDEX / "scores_BUSI__BUSI__p1fix_busi.parquet"
    if f.exists():
        tw = wide("BUSI", "p1fix_busi", targets=["BUSI"])
        les = tw.index[~tw.index.str.contains("normal")]
        res["BUSI_rescored"] = {}
        for pop, k in (("all78", tw.index), ("lesion65", les)):
            res["BUSI_rescored"][pop] = {arm: _sn(tw, arm, "abl_size" if "abl_size" in tw else None, k)
                                      for arm in ("x_sizeonly", "x_sizeonly_strict", "x_sizeword_only")
                                      if arm in tw}
        nrm = tw.index[tw.index.str.contains("normal")]
        res["BUSI_normals_dice"] = {c: float(tw.loc[nrm, c].mean()) for c in tw.columns}
    # QaTa: zone-blind necessity
    f = INDEX / "scores_Covid19__Covid19__p1fix_qata.parquet"
    sq = wide("Covid19", None, targets=["Covid19"])
    res["QaTa_stored_abllobe"] = _sn(sq, "x_lobeonly", "x_abllobe", sq.index)
    if f.exists():
        q = wide("Covid19", "p1fix_qata", targets=["Covid19"])
        res["QaTa_rescored_zoneblind"] = _sn(q, None, "x_zoneblind", q.index)
        k = q.index.intersection(sq.index)
        res["QaTa_repro"] = {c: {"rescored": float(q.loc[k, c].mean()), "stored": float(sq.loc[k, c].mean())}
                             for c in ("null", "oracle")}
        # stored null/oracle with the re-scored zone-blind condition (two scoring runs), for reference
        sq2 = sq.loc[k].copy(); sq2["x_zoneblind"] = q.loc[k, "x_zoneblind"]
        res["QaTa_mixed_zoneblind"] = _sn(sq2, "x_lobeonly", "x_zoneblind", k)
        # split images by whether a zone word survives in the x_abllobe caption
        import re
        caps = {json.loads(l)["Image"]: json.loads(l)["Description"] for l in
                (CAPTIONS / "Covid19/x_abllobe.jsonl").read_text().splitlines()}
        zone = re.compile(r"(upper|middle|lower|lung|zone|lobe)", re.I)
        leak = pd.Series({"Covid19/" + i: bool(zone.search(c)) for i, c in caps.items()})
        kk = k.intersection(leak.index)
        res["QaTa_abllobe_leak"] = {"n_leak": int(leak.loc[kk].sum()),
                                    "N_ext_abllobe_on_clean": _sn(sq, None, "x_abllobe", kk[~leak.loc[kk].to_numpy()]),
                                    "N_ext_zoneblind_on_leaky": _sn(q, None, "x_zoneblind", kk[leak.loc[kk].to_numpy()]),
                                    "N_ext_zoneblind_on_clean": _sn(q, None, "x_zoneblind", kk[~leak.loc[kk].to_numpy()])}
    print(json.dumps(res, indent=1, default=float))
    dump("amend1", res)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        globals()[a]()
