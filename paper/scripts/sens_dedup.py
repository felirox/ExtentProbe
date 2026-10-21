"""Duplicate-image and caption-row sensitivity analyses (B1, B3, B12).

    python paper/scripts/sens_dedup.py

B1  CVC-300 / CVC-ColonDB deduplication: every pooled colonoscopy quantity of the paper (published G, P, pi,
    S_ext, N_ext; retrained R2, R3, rho x4; every Table 5 row) recomputed without the 55 CVC-300 test images
    that duplicate CVC-ColonDB test images (data/scores/dedup_cvc300_in_colondb.json), on `all` (five targets)
    and `dg` (four unseen targets). A `reference` block recomputes the same quantities on the full population
    on the same code path and is checked against paper/data/numbers.json before anything is written.
B3  Train-vs-test duplicate scan with the rule of dedup_list.py: Kvasir Train+Val vs the five polyp test
    sets, BUSI Train+Val vs BUSI Test, QaTa md5 + subject IDs; then the BUSI headline on the lesion test
    images without the flagged ones.
B12 BKAI caption rows: the training spreadsheet's duplicated / missing rows, and the test captions reading
    "no polyp" whose mask has a polyp, with the pooled G, pi, S_ext, N_ext without them.

Conventions (common.py, Section 4.9): paired percentile bootstrap over test images, 10 000 resamples, a fresh
numpy.random.default_rng(0) per statistic, 2.5/97.5 percentiles; a ratio resamples numerator and denominator
jointly; retrained arms are averaged over seeds per image first. Units: Dice points for G, P, rho, dsc, delta;
percent for pi, S_ext, N_ext, R2, R3.

Writes only paper/data/sens_dedup.json.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import (DG, INDEX, NBOOT, PAPER, POLYP, boot_mean, boot_ratio, polyp, seed_mean,  # noqa: E402
                    seeds_of, wide)

from common import MEDCLIPSEG_DATA as DATA, rel  # noqa: E402
OUT = PAPER / "data" / "sens_dedup.json"
NUMBERS = PAPER / "data" / "numbers.json"
THR = 0.98
INPUTS: dict[str, dict] = {}

RULE_DUP = (
    "Rule of paper/scripts/dedup_list.py, applied to train-vs-test pairs: for each image "
    "im = Image.open(p).convert('RGB'); exact match = equal hashlib.md5(im.tobytes()).hexdigest(); "
    "near match (only if not exact) = Pearson correlation > 0.98 between standardised 64x64 greyscale "
    "thumbnails (im.convert('L').resize((64, 64), Image.BILINEAR), float64, (g - g.mean())/(g.std() + 1e-12), "
    "correlation = dot/4096) with the best-correlated (argmax) training or validation image; a test image is "
    "flagged if it has an exact or a near match. QaTa-COV19: md5 only, plus subject IDs "
    "re.search(r'sub-(S\\d+)', filename).")
RULE_CVC = None  # filled from the dedup file's own `rule`
RULE_NOPOLYP = ("BKAI test rows of Prompts_Folder/Test_text_original.xlsx whose Description contains 'no polyp' "
                "(case-insensitive) and whose mask (Test_Folder/label/<Ground Truth>, converted to 'L') has any "
                "pixel >= 127; mask_frac = share of pixels >= 127.")

ROWS = {  # paper_numbers.honest() row name -> short name used in the LaTeX macros
    "released, empty caption": "RelEmpty", "edge-aligned cut": "EdgeCut",
    "released + image-only describer": "Describer", "text-free training": "TextFree",
    "ExtentSeg, no area loss": "XSnoA", "ExtentSeg": "XS", "ExtentSeg, extent withheld": "XSwithheld",
    "ExtentSeg architecture, no extent input": "XSnoE", "ExtentSeg, true extent": "XStrue",
    "retrained, leaked caption": "RetLeak", "released, leaked caption": "RelLeak"}


# ------------------------------------------------------------------ provenance
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def note_file(p: Path) -> Path:
    INPUTS[rel(p)] = {"sha256": sha256(p)}
    return p


def note_dir(p: Path) -> list[Path]:
    files = sorted(x for x in p.iterdir() if x.is_file())
    INPUTS[rel(p)] = {"n_files": len(files),
                      "names_sha256": hashlib.sha256("\n".join(x.name for x in files).encode()).hexdigest()}
    return files


def note_scores() -> None:
    """Every score parquet that common.polyp / seed_mean read for this script."""
    tags = [None]
    for arm in ("orig", "nosize", "sizeonly", "shuffled", "null"):
        tags += seeds_of(arm)
    for arm in ("xs2", "xs2f", "xs0f"):
        tags += xs_seeds(arm)
    for tag in tags:
        for t in POLYP:
            note_file(INDEX / (f"scores_Kvasir__{t}__{tag}.parquet" if tag else f"scores_Kvasir__{t}.parquet"))
    note_file(INDEX / "image_dims.json")


# ------------------------------------------------------------------ estimators
def est(t, n, scale=1.0) -> dict:
    return {"est": t[0] * scale, "lo": t[1] * scale, "hi": t[2] * scale, "n": int(n)}


def bmean(d) -> dict:
    d = np.asarray(d, float)
    return est(boot_mean(d), len(d))


def bratio(num, den) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    return est(boot_ratio(num, den), len(num), 100.0)


def xs_seeds(arm: str) -> list[str]:
    """ExtentSeg tags with all five polyp targets scored (as paper_numbers.xs_seeds)."""
    return [f"{arm}_s{k}" for k in (1, 2, 3)
            if all((INDEX / f"scores_Kvasir__{t}__{arm}_s{k}.parquet").exists() for t in POLYP)]


# ------------------------------------------------------------------ B1 tables
class Polyp:
    """Every per-image table of the pooled colonoscopy analysis, loaded once on the full population.

    Per-image seed means do not depend on the population, so every population is a subset of these
    (keys keep the sorted order of `common.wide`)."""

    def __init__(self):
        self.pub = wide(polyp())                                   # 681 x conditions, Dice points
        self.rt = {arm: {c: seed_mean(seeds_of(arm), c) for c in ("null", "oracle")}
                   for arm in ("orig", "nosize", "sizeonly", "shuffled", "null")}
        self.rt_seeds = {arm: seeds_of(arm) for arm in self.rt}
        self.xs = {(arm, c): seed_mean(xs_seeds(arm), c) for arm, c in
                   (("xs2", "xs2_pred"), ("xs2f", "xs2_pred"), ("xs2f", "xs2_uniform"),
                    ("xs0f", "xs2_pred"), ("xs2f", "xs2_true"))}
        self.xs_seeds = {arm: xs_seeds(arm) for arm in ("xs2", "xs2f", "xs0f")}
        g = pd.read_parquet(note_file(INDEX / "area_rules_barepool.parquet"))
        self.edge_raw = g

    def edge(self, tg) -> pd.Series:
        g = self.edge_raw[self.edge_raw["dataset"].isin(tg)]
        return pd.Series(g["ens__grad"].values * 100, index=g["dataset"] + "/" + g["image"].astype(str))


def keys_of(index, tg, drop) -> pd.Index:
    t = index.str.split("/").str[0]
    return index[t.isin(tg) & ~index.isin(list(drop))]


def b1_block(P: Polyp, tg, drop) -> dict:
    """All B1 quantities on targets `tg` minus `drop` (an empty `drop` is the paper's population)."""
    w = P.pub.loc[keys_of(P.pub.index, tg, drop)]
    g = (w["oracle"] - w["null"]).values
    out = {"n": int(len(w)),
           "G": bmean(g),
           "P": bmean((w["shuffled"] - w["null"]).values),
           "pi": bratio((w["shuffled"] - w["null"]).values, g),
           "S_ext": bratio((w["x_sizeonly"] - w["null"]).values, g),
           "N_ext": bratio((w["oracle"] - w["abl_size"]).values, g)}
    # retrained: R2, R3 (seed-mean gain ratio), rho (seed-mean null minus Original null)
    o_gain = P.rt["orig"]["oracle"] - P.rt["orig"]["null"]
    o_null = P.rt["orig"]["null"]
    for arm, key in (("nosize", "R2"), ("sizeonly", "R3")):
        a_gain = P.rt[arm]["oracle"] - P.rt[arm]["null"]
        k = a_gain.index.intersection(o_gain.index)
        k = keys_of(k, tg, drop)
        out[key] = bratio(a_gain.loc[k].values, o_gain.loc[k].values)
    for arm, key in (("nosize", "rho_SizeBlind"), ("sizeonly", "rho_SizeOnly"),
                     ("shuffled", "rho_Mismatched"), ("null", "rho_TextFree")):
        a_null = P.rt[arm]["null"]
        k = keys_of(a_null.index.intersection(o_null.index), tg, drop)
        out[key] = bmean((a_null.loc[k] - o_null.loc[k]).values)
    # Table 5, exactly as paper_numbers.honest() builds each row
    leak = w["oracle"]
    rows = {}

    def add(name, s):
        s = s.dropna()
        k = s.index.intersection(leak.index)
        rows[name] = {"short": ROWS[name], "n": int(len(k)), "dsc": float(s.loc[k].mean()),
                      "delta": bmean((s.loc[k] - leak.loc[k]).values)}

    add("released, empty caption", w["null"])
    add("edge-aligned cut", P.edge(tg))
    add("released + image-only describer", w["honest_B"])
    add("text-free training", P.rt["null"]["null"])
    for (arm, cond), name in ((("xs2", "xs2_pred"), "ExtentSeg, no area loss"),
                              (("xs2f", "xs2_pred"), "ExtentSeg"),
                              (("xs2f", "xs2_uniform"), "ExtentSeg, extent withheld"),
                              (("xs0f", "xs2_pred"), "ExtentSeg architecture, no extent input"),
                              (("xs2f", "xs2_true"), "ExtentSeg, true extent")):
        add(name, P.xs[(arm, cond)])
    add("retrained, leaked caption", P.rt["orig"]["oracle"])
    add("released, leaked caption", leak)
    out["table5"] = rows
    return out


def flat_est(b: dict) -> dict:
    """quantity -> est, for delta_vs_full (Table 5 rows as table5.<row>.dsc / .delta)."""
    f = {k: v["est"] for k, v in b.items() if isinstance(v, dict) and "est" in v}
    for r, v in b["table5"].items():
        f[f"table5.{r}.dsc"] = v["dsc"]
        f[f"table5.{r}.delta"] = v["delta"]["est"]
    return f


# ------------------------------------------------------------------ reference check
CHECKS: list[dict] = []


def check(name, got, want, tol, mode):
    """mode 'exact' (|diff| < 1e-9) or 'tol' (|diff| <= tol). Records every comparison."""
    d = abs(got - want)
    ok = d < 1e-9 if mode == "exact" else d <= tol
    CHECKS.append({"quantity": name, "sens": got, "numbers_json": want, "abs_diff": d, "mode": mode,
                   "tol": tol if mode == "tol" else 0.0, "ok": bool(ok)})
    return ok


def check_reference(ref: dict, busi_ref: dict) -> None:
    N = json.loads(NUMBERS.read_text())
    INPUTS[rel(NUMBERS)] = {"sha256": sha256(NUMBERS)}
    a = ref["all"]
    pp = N["polyp_pooled"]
    check("all.n", a["n"], pp["n"], 0, "exact")
    check("all.G.est", a["G"]["est"], pp["gain"], 0, "exact")
    for x in ("est", "lo", "hi"):   # paper_numbers: fresh rng -> exact
        check(f"all.pi.{x}", a["pi"][x], pp["prior_share"][x] * 100, 0, "exact")
    su = N["sufficiency"]["polyp pooled (5 targets)"]["attrs"]["extent (size / lobe)"]
    for q, s in (("S_ext", "sufficiency"), ("N_ext", "necessity")):
        check(f"all.{q}.est", a[q]["est"], su[s]["value"], 0, "exact")
        # sufficiency_table.py shares one generator across statistics -> bounds within tolerance
        check(f"all.{q}.lo", a[q]["lo"], su[s]["ci"][0], 0.5, "tol")
        check(f"all.{q}.hi", a[q]["hi"], su[s]["ci"][1], 0.5, "tol")
    for q, k in (("R2", "K-RT2"), ("R3", "K-RT3")):
        check(f"all.{q}.est", a[q]["est"], N["krt"][k]["ratio"] * 100, 0, "exact")
        check(f"all.{q}.n", a[q]["n"], N["krt"][k]["n"], 0, "exact")
        # retrain_audit_kvasir.py shares one generator across rules -> bounds within tolerance
        check(f"all.{q}.lo", a[q]["lo"], N["krt"][k]["ci"][0] * 100, 0.5, "tol")
        check(f"all.{q}.hi", a[q]["hi"], N["krt"][k]["ci"][1] * 100, 0.5, "tol")
    for q, arm in (("rho_SizeBlind", "nosize"), ("rho_SizeOnly", "sizeonly"),
                   ("rho_Mismatched", "shuffled"), ("rho_TextFree", "null")):
        for x in ("est", "lo", "hi"):
            check(f"all.{q}.{x}", a[q][x], N["reliance"][arm]["delta"][x], 0, "exact")
    for scope in ("all", "dg"):
        for row, v in ref[scope]["table5"].items():
            h = N["honest"][scope][row]
            check(f"{scope}.table5.{row}.n", v["n"], h["n"], 0, "exact")
            check(f"{scope}.table5.{row}.dsc", v["dsc"], h["dsc"], 0, "exact")
            for x in ("est", "lo", "hi"):
                check(f"{scope}.table5.{row}.delta.{x}", v["delta"][x], h["vs_leaked"][x], 0, "exact")
    check("dg.n", ref["dg"]["n"], N["polyp_dg"]["n"], 0, "exact")
    # BUSI lesion-65 reference (retrain_audit_busi_qata and the BUSI re-score use a fresh rng per statistic -> exact)
    bc = N["brt"]["criteria"]["test_lesion"]
    for q, k in (("R2", "B-R2"), ("R3", "B-R3")):
        for x in ("est", "lo", "hi"):
            check(f"busi.{q}.{x}", busi_ref[q][x], bc[k]["ratio"][x] * 100, 0, "exact")
    for q, src in (("rho_SizeBlind", bc["B-rho"]["delta"]), ("rho_TextFree", bc["text_crutch_descriptive"]),
                   ("rho_SizeOnly", N["brt_rho_sizeonly"])):
        for x in ("est", "lo", "hi"):
            check(f"busi.{q}.{x}", busi_ref[q][x], src[x], 0, "exact")
    bl = N["busi_lesion_attrs"]["extent_classword"]
    for x in ("est", "lo", "hi"):
        check(f"busi.S_ext_classword_stored.{x}", busi_ref["S_ext_classword_stored"][x], bl[x] * 100, 1e-6, "tol")
    am = N["amend1"]["BUSI_rescored"]["lesion65"]["x_sizeonly_strict"]
    check("busi.n", busi_ref["n"], am["n"], 0, "exact")
    check("busi.G_p1fix", busi_ref["G_p1fix"], am["G"], 0, "exact")
    for q in ("S_ext", "N_ext"):
        check(f"busi.{q}.est", busi_ref[q]["est"], am[q]["est"], 0, "exact")
        check(f"busi.{q}.lo", busi_ref[q]["lo"], am[q]["ci"][0], 0, "exact")
        check(f"busi.{q}.hi", busi_ref[q]["hi"], am[q]["ci"][1], 0, "exact")
    bad = [c for c in CHECKS if not c["ok"]]
    for c in CHECKS:
        print(f"  {'ok ' if c['ok'] else 'BAD'} {c['quantity']:55s} {c['sens']:12.6f} {c['numbers_json']:12.6f} "
              f"{c['mode']}")
    if bad:
        sys.exit(f"{len(bad)} reference checks failed; not writing {OUT}")


# ------------------------------------------------------------------ B3 scan
def thumb(p: Path):
    im = Image.open(p).convert("RGB")
    g = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
    g = (g - g.mean()) / (g.std() + 1e-12)
    return hashlib.md5(im.tobytes()).hexdigest(), list(im.size), g


def scan_folder(ds: str, split: str, with_thumb: bool = True) -> dict:
    files = note_dir(DATA / ds / f"{split}_Folder" / "img")
    out = {}
    for p in files:
        if with_thumb:
            out[p.name] = thumb(p)
        else:
            im = Image.open(p).convert("RGB")
            out[p.name] = (hashlib.md5(im.tobytes()).hexdigest(), list(im.size), None)
    return out


def scan_pair(train: dict, test: dict) -> dict:
    """train: {label: (md5, size, g)} with label 'Split/name'; test: {name: ...}."""
    names = list(train)
    G = np.stack([train[k][2] for k in names])
    md5 = {}
    for k in names:
        md5.setdefault(train[k][0], []).append(k)
    exact, near, pairs = 0, 0, []
    for k, (m, size, g) in test.items():
        corr = G @ g / len(g)
        j = int(corr.argmax())
        if m in md5:
            exact += 1
            for t in md5[m]:
                pairs.append({"test": k, "train": t, "corr": float(G[names.index(t)] @ g / len(g)),
                              "match": "md5", "test_size": size, "train_size": train[t][1]})
        elif corr[j] > THR:
            near += 1
            pairs.append({"test": k, "train": names[j], "corr": float(corr[j]), "match": "near",
                          "test_size": size, "train_size": train[names[j]][1]})
    flagged = sorted({p["test"] for p in pairs})
    return {"n_test": len(test), "n_train": len(train), "n_exact": exact, "n_near": near,
            "n_flagged": len(flagged), "flagged": flagged, "threshold": THR, "pairs": pairs}


def b3_scan() -> tuple[dict, dict]:
    res = {}
    kv = {}
    for split in ("Train", "Val"):
        kv.update({f"{split}/{k}": v for k, v in scan_folder("Kvasir", split).items()})
    for t in POLYP:
        res[f"kvasir_trainval_vs_{t}"] = scan_pair(kv, scan_folder(t, "Test"))
        print(f"  {t}: flagged {res[f'kvasir_trainval_vs_{t}']['n_flagged']}")
    res["polyp_total"] = {"n_flagged": sum(res[f"kvasir_trainval_vs_{t}"]["n_flagged"] for t in POLYP),
                          "n_test": sum(res[f"kvasir_trainval_vs_{t}"]["n_test"] for t in POLYP)}
    bu = {}
    for split in ("Train", "Val"):
        bu.update({f"{split}/{k}": v for k, v in scan_folder("BUSI", split).items()})
    busi_test = scan_folder("BUSI", "Test")
    res["busi_trainval_vs_test"] = scan_pair(bu, busi_test)
    print(f"  BUSI: flagged {res['busi_trainval_vs_test']['n_flagged']}")
    # QaTa: md5 and subject IDs
    q = {s: scan_folder("Covid19", s, with_thumb=False) for s in ("Train", "Val", "Test")}
    sid = {s: {n: (re.search(r"sub-(S\d+)", n).group(1) if re.search(r"sub-(S\d+)", n) else None) for n in q[s]}
           for s in q}
    subj = {s: {v for v in sid[s].values() if v} for s in q}
    md5_tv = {}
    for s in ("Train", "Val"):
        for n, (m, _, _) in q[s].items():
            md5_tv.setdefault(m, []).append(f"{s}/{n}")
    md5_pairs = [{"test": n, "train": md5_tv[m]} for n, (m, _, _) in q["Test"].items() if m in md5_tv]
    res["qata"] = {"n_images": {s.lower(): len(q[s]) for s in q},
                   "subjects": {s.lower(): len(subj[s]) for s in q},
                   "no_id": {s.lower(): sum(v is None for v in sid[s].values()) for s in q},
                   "overlap": {"train_test": len(subj["Train"] & subj["Test"]),
                               "val_test": len(subj["Val"] & subj["Test"]),
                               "train_val": len(subj["Train"] & subj["Val"])},
                   "md5_exact": len(md5_pairs), "md5_pairs": md5_pairs}
    print(f"  QaTa: {res['qata']['subjects']} no_id {res['qata']['no_id']} overlap {res['qata']['overlap']} "
          f"md5 {len(md5_pairs)}")
    return res, busi_test


# ------------------------------------------------------------------ BUSI headline
def busi_block(drop: set) -> dict:
    st = pd.read_parquet(note_file(INDEX / "scores_BUSI__BUSI.parquet"))
    st["key"] = "BUSI/" + st["image"].astype(str)
    sw = st.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100
    ngt = st[st.condition == "oracle"].set_index("key")["n_gt"]
    les_gt = sorted(ngt[ngt > 0].index)
    les_name = sorted(k for k in sw.index if "normal" not in k)
    assert les_gt == les_name, "n_gt > 0 and the 'normal' filename rule disagree"
    keys = [k for k in sw.index if k in set(les_gt) and k not in drop]
    w = sw.loc[keys]
    g = (w["oracle"] - w["null"]).values
    out = {"n": len(keys), "G": bmean(g), "P": bmean((w["shuffled"] - w["null"]).values),
           "pi": bratio((w["shuffled"] - w["null"]).values, g),
           # template size-only caption, class word kept where present (stored scores; descriptive, and the
           # cross-check of this stored-score path against numbers.json busi_lesion_attrs.extent_classword)
           "S_ext_classword_stored": bratio((w["x_sizeonly"] - w["null"]).values, g)}
    # extent shares from the BUSI re-score with the strict size-only caption (the paper's source for the BUSI row)
    pf = pd.read_parquet(note_file(INDEX / "scores_BUSI__BUSI__p1fix_busi.parquet"))
    pf["key"] = "BUSI/" + pf["image"].astype(str)
    tw = pf.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100
    tk = [k for k in tw.index if k in set(keys)]
    t = tw.loc[tk]
    gt = (t["oracle"] - t["null"]).values
    out["G_p1fix"] = float(gt.mean())
    out["S_ext"] = bratio((t["x_sizeonly_strict"] - t["null"]).values, gt)
    out["N_ext"] = bratio((t["oracle"] - t["abl_size"]).values, gt)
    # retrained BUSI arms, seed mean per image (BUSI test target only)
    W = {}
    for arm in ("orig", "nosize", "sizeonly", "shuffled", "null"):
        fr = []
        for s in (1, 2, 3):
            d = pd.read_parquet(note_file(INDEX / f"scores_BUSI__BUSI__brt_{arm}_s{s}.parquet"))
            d["key"] = "BUSI/" + d["image"].astype(str)
            fr.append(d.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first"))
        W[arm] = sum(fr) / len(fr) * 100
    bk = [k for k in W["orig"].index if k in set(keys)]

    def gain(arm):
        return (W[arm].loc[bk, "oracle"] - W[arm].loc[bk, "null"]).values

    out["R2"] = bratio(gain("nosize"), gain("orig"))
    out["R3"] = bratio(gain("sizeonly"), gain("orig"))
    for arm, key in (("nosize", "rho_SizeBlind"), ("sizeonly", "rho_SizeOnly"),
                     ("shuffled", "rho_Mismatched"), ("null", "rho_TextFree")):
        out[key] = bmean((W[arm].loc[bk, "null"] - W["orig"].loc[bk, "null"]).values)
    out["n_brt"] = len(bk)
    out["n_p1fix"] = len(tk)
    return out


# ------------------------------------------------------------------ B12 BKAI
def b12() -> tuple[dict, dict]:
    pf = DATA / "BKAI" / "Prompts_Folder"
    tr = pd.read_excel(note_file(pf / "Train_text.xlsx"))
    imgs = {p.name for p in note_dir(DATA / "BKAI" / "Train_Folder" / "img")}
    vc = tr["Image"].value_counts()
    dup = sorted(vc[vc > 1].index)
    rows = {"file": "Prompts_Folder/Train_text.xlsx", "columns": list(tr.columns), "n_rows": int(len(tr)),
            "n_unique_names": int(tr["Image"].nunique()), "n_images": len(imgs),
            "duplicated": dup, "missing": sorted(imgs - set(tr["Image"])),
            "not_in_folder": sorted(set(tr["Image"]) - imgs),
            "duplicated_rows": {d: {"row_index": [int(i) for i in tr.index[tr["Image"] == d]],
                                    "same_description": bool(tr.loc[tr["Image"] == d, "Description"].nunique() == 1),
                                    "descriptions": [str(x).strip() for x in tr.loc[tr["Image"] == d, "Description"]]}
                                for d in dup}}
    te = pd.read_excel(note_file(pf / "Test_text_original.xlsx"))
    note_dir(DATA / "BKAI" / "Test_Folder" / "label")
    sel = te[te["Description"].astype(str).str.contains("no polyp", case=False)]
    names, fracs, flagged = [], [], []
    for _, r in sel.iterrows():
        m = np.asarray(Image.open(DATA / "BKAI" / "Test_Folder" / "label" / r["Ground Truth"]).convert("L"))
        f = float((m >= 127).mean())
        names.append(str(r["Image"])); fracs.append(f)
        if (m >= 127).any():
            flagged.append(str(r["Image"]))
    nop = {"file": "Prompts_Folder/Test_text_original.xlsx", "columns": list(te.columns),
           "n_no_polyp_captions": int(len(sel)), "names": names, "mask_frac": fracs,
           "with_polyp": flagged, "n_with_polyp": len(flagged)}
    return rows, nop


# ------------------------------------------------------------------ JSON
def dup_source() -> str:
    """The `scan` function and threshold of dedup_list.py, verbatim (the rule this scan applies)."""
    src = note_file(Path(__file__).with_name("dedup_list.py")).read_text()
    thr = next(l for l in src.splitlines() if l.startswith("THR"))
    body = src[src.index("def scan(t):"):src.index("def main():")].rstrip()
    return thr + "\n\n" + body


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 6)
    return x


def main() -> None:
    dd = json.loads(note_file(INDEX / "dedup_cvc300_in_colondb.json").read_text())
    drop = list(dd["drop_keys"])
    assert len(drop) == 55 and dd["n_exact"] == 54 and dd["n_near"] == 1
    print("loading score tables ...")
    note_scores()
    P = Polyp()
    assert all(k in P.pub.index for k in drop), "a drop key is missing from the 681 published keys"
    assert len(P.pub) == 681

    print("B1 ...")
    ref = {"all": b1_block(P, POLYP, set()), "dg": b1_block(P, DG, set())}
    ded = {"all": b1_block(P, POLYP, set(drop)), "dg": b1_block(P, DG, set(drop))}
    assert ded["all"]["n"] == 626 and ded["dg"]["n"] == 526, (ded["all"]["n"], ded["dg"]["n"])
    assert ref["all"]["table5"]["edge-aligned cut"]["n"] == 681

    print("BUSI reference ...")
    busi_ref = busi_block(set())
    print("reference checks against data/numbers.json:")
    check_reference(ref, busi_ref)

    print("B3 scan ...")
    scan, busi_test = b3_scan()
    bf = scan["busi_trainval_vs_test"]["flagged"]
    bflag_keys = {"BUSI/" + n for n in bf}
    busi_ded = busi_block(bflag_keys)
    busi_ded["flagged"] = bf
    busi_ded["n_flagged"] = len(bf)
    busi_ded["n_flagged_lesion"] = sum("normal" not in n for n in bf)

    print("B12 ...")
    rows, nop = b12()
    np_drop = {"BKAI/" + n for n in nop["with_polyp"]}
    no_polyp_sens = {}
    for scope, tg in (("all", POLYP), ("dg", DG)):
        b = b1_block(P, tg, np_drop)
        no_polyp_sens[scope] = {k: b[k] for k in ("n", "G", "P", "pi", "S_ext", "N_ext")}
        no_polyp_sens[scope]["delta_vs_full"] = {k: b[k]["est"] - ref[scope][k]["est"]
                                                 for k in ("G", "P", "pi", "S_ext", "N_ext")}

    delta = {}
    for scope in ("all", "dg"):
        f0, f1 = flat_est(ref[scope]), flat_est(ded[scope])
        delta[scope] = {k: f1[k] - f0[k] for k in f0}
    busi_delta = {k: busi_ded[k]["est"] - busi_ref[k]["est"]
                  for k in busi_ref if isinstance(busi_ref[k], dict) and "est" in busi_ref[k]}

    script = Path(__file__).resolve()
    out = {
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": {"path": rel(script), "sha256": sha256(script)},
        "inputs": INPUTS,
        "nboot": NBOOT,
        "rng": "fresh numpy.random.default_rng(0) per statistic; paired percentile bootstrap over test images "
               "(2.5, 97.5); ratios resample numerator and denominator jointly; retrained and ExtentSeg arms "
               "averaged over seeds per image before the bootstrap (seeds not resampled)",
        "units": "Dice points for G, P, rho_*, dsc, delta and delta_vs_full of those; percent for pi, S_ext, "
                 "N_ext, R2, R3 (and their delta_vs_full, in percentage points)",
        "seeds": {"rt": P.rt_seeds, "xs": P.xs_seeds},
        "rules": {"dup": RULE_DUP, "dup_source": dup_source(), "cvc300_in_colondb": dd["rule"],
                  "bkai_no_polyp": RULE_NOPOLYP,
                  "busi_lesion": "n_gt > 0 under the oracle condition (identical to the retrain_audit_busi_qata "
                                 "'normal' not in filename rule; asserted)",
                  "busi_sources": "G, P, pi from scores_BUSI__BUSI.parquet (stored published scores, the "
                                  "source of Table 2's BUSI G and pi); S_ext (x_sizeonly_strict) and N_ext "
                                  "(abl_size) from scores_BUSI__BUSI__p1fix_busi.parquet with its own G as "
                                  "denominator (Amendment 1, the source of \\nBusiSuff/\\nBusiNec); "
                                  "retrained R2, R3, rho from scores_BUSI__BUSI__brt_<arm>_s<k>.parquet"},
        "reference": {**ref, "busi_lesion65": busi_ref},
        "reference_checks": {"n": len(CHECKS), "n_ok": sum(c["ok"] for c in CHECKS), "checks": CHECKS,
                             "note": "exact = |diff| < 1e-9; tol = bound from a source script that shares one "
                                     "generator across statistics (sufficiency_table.py, retrain_audit_kvasir.py), "
                                     "so only the point is expected to match exactly"},
        "dedup": {"drop_keys": drop, "n_drop": len(drop), "all": ded["all"], "dg": ded["dg"],
                  "delta_vs_full": delta},
        "dup_scan": scan,
        "busi_dedup": {**busi_ded, "delta_vs_full": busi_delta},
        "bkai_rows": rows,
        "bkai_no_polyp": nop,
        "no_polyp_sens": no_polyp_sens,
    }
    out = clean(out)
    body = json.dumps({k: v for k, v in out.items() if k != "written"}, indent=1, sort_keys=True)
    if OUT.exists():  # keep the old timestamp when nothing else changed, so reruns are byte-identical
        old = json.loads(OUT.read_text())
        if json.dumps({k: v for k, v in old.items() if k != "written"}, indent=1, sort_keys=True) == body:
            out["written"] = old["written"]
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT)
    for scope in ("all", "dg"):
        d = ded[scope]
        print(f"  {scope} n={d['n']}: G {d['G']['est']:.2f} [{d['G']['lo']:.2f}, {d['G']['hi']:.2f}] "
              f"pi {d['pi']['est']:.1f} S {d['S_ext']['est']:.1f} N {d['N_ext']['est']:.1f} "
              f"R2 {d['R2']['est']:.1f} R3 {d['R3']['est']:.1f}")


if __name__ == "__main__":
    main()
