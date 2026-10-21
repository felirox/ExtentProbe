"""Small sensitivity checks.

    python paper/scripts/sens_misc.py

Writes paper/data/sens_misc.json with five blocks plus a `reference` block:

  xs_bin0           Kvasir training lesions that fall in fine20 bin 0 (no ExtentSeg area term)
  iext_shuf         Mismatched-caption I_ext on Kvasir train with a clean token (size word
                    of the assigned caption)
  reclmis_register  register of the QaTa captions behind the RecLMIS row; prior share with
                    matched and mismatched captions in the same (template) register
  split_counts      image counts per split folder
  native_sizes      native test-image sizes

CPU only; reads data/, the MedCLIPSeg data folder and extentprobe/ (read-only); writes only its JSON.
Bootstrap as in the paper: common.boot_mean / boot_ratio, 10 000 resamples, fresh
numpy default_rng(0) per estimate, 2.5/97.5 percentiles, ratio resamples numerator and
denominator jointly. Shares are stored in percent.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import INDEX, NBOOT, PAPER, boot_mean, boot_ratio  # noqa: E402

from common import CAPTIONS, MEDCLIPSEG_DATA as DATA, ROOT, rel  # noqa: E402

CAPS = CAPTIONS / "Covid19"
OUT = PAPER / "data" / "sens_misc.json"
DATASETS = ["Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI", "BUSI", "Covid19"]
EXPECTED_SPLITS = {"Kvasir": (800, 100, 100), "ClinicDB": (490, 61, 61), "CVC300": (6, 0, 60),
                   "ColonDB": (20, 0, 360), "BKAI": (799, 100, 100), "BUSI": (624, 78, 78),
                   "Covid19": (5716, 1429, 2113)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

INPUTS: dict = {}
RULES: dict = {}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def note_file(p: Path) -> None:
    INPUTS[rel(p)] = {"sha256": sha256_file(p)}


def note_dir(p: Path, files: list[Path], content_hash: bool = False) -> None:
    """A folder input: file count and a digest of the sorted names (or of name+content)."""
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.name.encode())
        if content_hash:
            h.update(sha256_file(f).encode())
    INPUTS[rel(p) + "/"] = {"n_files": len(files),
                            ("names_and_content_sha256" if content_hash else "names_sha256"): h.hexdigest()}


def images_in(d: Path) -> list[Path]:
    if not d.is_dir():
        return []
    return sorted(f for f in d.iterdir() if f.suffix.lower() in IMG_EXT)


def est(t, n: int, scale: float = 1.0) -> dict:
    return {"est": t[0] * scale, "lo": t[1] * scale, "hi": t[2] * scale, "n": int(n)}


def rnd(x):
    if isinstance(x, float):
        return round(x, 6) + 0.0          # + 0.0 turns -0.0 into 0.0
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return round(float(x), 6) + 0.0
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------ xs_bin0
def xs_bin0() -> dict:
    edges_f = INDEX / "finegrained_bins_fine20.json"
    note_file(edges_f)
    edges = np.asarray(json.loads(edges_f.read_text())["edges"], float)
    lab = DATA / "Kvasir/Train_Folder/label"
    files = images_in(lab)
    note_dir(lab, files, content_hash=True)
    # the population the dataloader iterates: rows of the training caption file
    xl = DATA / "Kvasir/Prompts_Folder/Train_text.xlsx"
    note_file(xl)
    rows = pd.read_excel(xl)
    gts = sorted(str(g).strip() for g in rows["Ground Truth"])
    assert len(files) == 800, len(files)
    assert gts == sorted(f.name for f in files), "Train_text rows != label files"
    RULES["xs_bin0"] = (
        "datasets/dataloader.py L207-210 and L236-240 (MedCLIPSeg): "
        "mask = cv2.imread(path, 0); mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST); "
        "mask = (mask >= 127); a = mask.mean(); bin = 0 if a <= 0 else searchsorted(edges, a, side='right'). "
        "trainers/medclipseg_unimedclip.py: the area term is applied only where extent_bin > 0 "
        "(EXTENT_AREA_ALL: on = extent_bin > 0; else on = (r < p_true) & (extent_bin > 0)). "
        "edges = finegrained_bins_fine20.json['edges'].")
    bins224, bins_nat, area224 = [], [], []
    rot_bin0_any, rot_bin0_all = 0, 0
    angles = range(-20, 21)
    for f in files:
        m = cv2.imread(str(f), 0)
        a_nat = float((m >= 127).mean())
        bins_nat.append(0 if a_nat <= 0 else int(np.searchsorted(edges, a_nat, side="right")))
        m224 = cv2.resize(m, (224, 224), interpolation=cv2.INTER_NEAREST)
        m224 = (m224 >= 127).astype(np.uint8)
        a = float(m224.mean())
        area224.append(a)
        bins224.append(0 if a <= 0 else int(np.searchsorted(edges, a, side="right")))
        # RandomGenerator: with p = 0.5, PIL rotate by randint(-20, 20) (NEAREST, no expand,
        # corners filled with 0); then a no-op resize (already 224). Sweep every angle.
        pim = Image.fromarray(m224)
        rb = []
        for ang in angles:
            ar = float(np.asarray(pim.rotate(ang), np.float32).mean())
            rb.append(0 if ar <= 0 else int(np.searchsorted(edges, ar, side="right")))
        rot_bin0_any += int(min(rb) == 0)
        rot_bin0_all += int(max(rb) == 0)
    b = np.asarray(bins224)
    area224 = np.asarray(area224)
    n_bin0 = int((b == 0).sum())
    n_empty = int((area224 <= 0).sum())
    return {
        "n_train": len(files),
        "first_edge": float(edges[0]),
        "n_bin0_224": n_bin0,
        "n_bin0_224_nonempty": n_bin0 - n_empty,
        "n_empty": n_empty,
        "n_bin0_native": int((np.asarray(bins_nat) == 0).sum()),
        "max_area_in_bin0_224": float(area224[b == 0].max()) if n_bin0 else None,
        "resolution_note": ("n_bin0_224 is the dataloader's count: mask resized to 224x224 with "
                            "cv2.INTER_NEAREST and thresholded at 127, before augmentation. "
                            "n_bin0_native thresholds the native-resolution mask (information only)."),
        "augmentation": {
            "train_transform": "MedCLIPSeg train.py L197: transforms.Compose([RandomGenerator(output_size=[224, 224])])",
            "ops": ["with probability 0.5: random_rotate, angle = random.randint(-20, 20), PIL Image.rotate "
                    "(NEAREST resampling, expand=False, corners filled with 0), same angle for image and mask",
                    "resize to 224x224 (NEAREST for the mask): a no-op, the mask is already 224x224",
                    "to tensor (and CLIP normalisation of the image)"],
            "no_flip_crop_or_zoom": True,
            "changes_mask_area": True,
            "why": ("rotation without expand clips mask pixels rotated out of the 224x224 frame and "
                    "nearest resampling changes the pixel count slightly; extent_bin is computed after "
                    "joint_transform (dataloader.py L230-240), so bin membership can vary per epoch"),
            "rotation_sweep": {"angles": "-20..20 step 1 (41 angles; rotation applied with p = 0.5)",
                               "n_bin0_at_some_angle": rot_bin0_any,
                               "n_bin0_at_every_angle": rot_bin0_all},
            "count_is": "pre-augmentation count",
            "bin0_membership_invariant_under_augmentation": bool(rot_bin0_any == rot_bin0_all == n_bin0),
        },
    }


# ------------------------------------------------------------------ iext_shuf
def iext_shuf() -> tuple[dict | None, dict]:
    """Returns (iext_shuf block, reference block for the leak score)."""
    from extentprobe import caption_leak_score as cls
    note_file(ROOT / "extentprobe/caption_leak_score.py")
    leak_json = INDEX / "caption_leak_score.json"
    note_file(leak_json)
    stored = json.loads(leak_json.read_text())
    for sub in ("Prompts_Folder", "Prompts_cf_shuffled", "Prompts_cf_nosize"):
        note_file(DATA / "Kvasir" / sub / "Train_text.xlsx")
    RULES["iext_token_first_match"] = (
        "token of image i = first match of caption_leak_score.SIZE_RE "
        r"(\b(small|medium|large|tiny|big|huge)\b, case-insensitive), lower-cased, in the caption "
        "ASSIGNED to image i in Kvasir/Prompts_cf_shuffled/Train_text.xlsx; '<none>' if absent")
    RULES["iext_token_set"] = (
        "token of image i = ','.join(sorted(set(lower-cased SIZE_RE matches))) in the assigned caption, "
        "'<none>' if absent; the rule caption_leak_score.score() uses by default (Table 4 first block)")
    RULES["iext_token_stored_cf"] = (
        "caption_leak_score.main() L150-161 (not used for the paper): words of the assigned caption absent "
        "from image i's own Prompts_cf_nosize caption; depends on image i's own caption")
    RULES["iext_score"] = (
        "r = caption_leak_score.score(df, numpy.random.default_rng(caption_leak_score.SEED), size_tok=tok); "
        "lesion images (area > 0); log-area terciles (deciles); Miller-Madow plug-in MI; 200-permutation "
        "null; mi_excess_over_H = mi_over_H * (1 - null_mean / mi_bits) (0 if mi_bits <= 0); "
        "p_perm = (1 + #null >= mi) / (1 + 200). Fresh rng per call.")

    def excess(t):
        return t["mi_over_H"] * (1 - t["null_mean"] / t["mi_bits"]) if t["mi_bits"] > 0 else 0.0

    def first_tok(s):
        m = cls.SIZE_RE.search(s)
        return m.group(1).lower() if m else "<none>"

    def set_tok(s):
        return ",".join(sorted(set(x.lower() for x in cls.SIZE_RE.findall(s)))) or "<none>"

    # reference: Kvasir/Train is the first score() call in caption_leak_score.main(), so a fresh
    # rng reproduces the stored value exactly.
    own = cls.frame("Kvasir", "Train", "Prompts_Folder", "Train_text")
    r_own = cls.score(own, np.random.default_rng(cls.SEED))
    st = stored["datasets"]["Kvasir/Train"]
    for q in ("tercile", "decile"):
        for k in ("mi_bits", "mi_over_H", "null_mean", "null_p95", "p_perm"):
            assert r_own["mi"][q][k] == st["mi"][q][k], (q, k, r_own["mi"][q][k], st["mi"][q][k])
    assert r_own["ridge"]["r2"] == st["ridge"]["r2"]
    assert round(excess(r_own["mi"]["tercile"]), 4) == st["mi"]["tercile"]["mi_excess_over_H"]
    ref = {"kvasir_train_own_caption": {
        "mi_bits": r_own["mi"]["tercile"]["mi_bits"], "mi_over_H": r_own["mi"]["tercile"]["mi_over_H"],
        "null_mean": r_own["mi"]["tercile"]["null_mean"], "p_perm": r_own["mi"]["tercile"]["p_perm"],
        "mi_excess_over_H": excess(r_own["mi"]["tercile"]), "ridge_r2": r_own["ridge"]["r2"],
        "stored_mi_excess_over_H": st["mi"]["tercile"]["mi_excess_over_H"], "matches_stored": True}}

    d = cls.frame("Kvasir", "Train", "Prompts_cf_shuffled", "Train_text")
    assert (d["Image"].to_numpy() == own["Image"].to_numpy()).all()
    assert sorted(d["Description"]) == sorted(own["Description"]), "cf_shuffled is not a permutation"
    n_same_text = int((d["Description"].to_numpy() == own["Description"].to_numpy()).sum())

    # stored-rule recomputation: MI is deterministic, the null is not (shared rng in main())
    base = cls.frame("Kvasir", "Train", "Prompts_cf_nosize", "Train_text")
    tok_old = pd.Series([",".join(sorted(set(re.findall(r"\w+", a)) - set(re.findall(r"\w+", b)))) or "<none>"
                         for a, b in zip(d["Description"], base["Description"])], index=d.index)
    r_old = cls.score(d, np.random.default_rng(cls.SEED), size_tok=tok_old)
    so = stored["kvasir_cf"]["shuffled/Train"]
    assert r_old["mi"]["tercile"]["mi_bits"] == so["mi"]["tercile"]["mi_bits"]
    assert r_old["ridge"]["r2"] == so["ridge"]["r2"]
    ref["kvasir_cf_shuffled_stored_rule"] = {
        "mi_bits": r_old["mi"]["tercile"]["mi_bits"], "stored_mi_bits": so["mi"]["tercile"]["mi_bits"],
        "mi_bits_matches_stored": True,
        "ridge_r2": r_old["ridge"]["r2"], "stored_ridge_r2": so["ridge"]["r2"],
        "fresh_rng_null_mean": r_old["mi"]["tercile"]["null_mean"],
        "fresh_rng_p_perm": r_old["mi"]["tercile"]["p_perm"],
        "fresh_rng_mi_excess_over_H": excess(r_old["mi"]["tercile"]),
        "stored_null_mean": so["mi"]["tercile"]["null_mean"], "stored_p_perm": so["mi"]["tercile"]["p_perm"],
        "stored_mi_excess_over_H": so["mi"]["tercile"]["mi_excess_over_H"],
        "n_distinct_tokens": int(tok_old.nunique()),
        "note": ("the stored null used an rng shared across ~20 earlier score() calls in main(); "
                 "MI and ridge R2 are rng-free and match; the null and p differ by rng state only")}

    out = {}
    for name, fn in (("first_match", first_tok), ("set_join", set_tok)):
        tok = pd.Series([fn(t) for t in d["Description"]], index=d.index)
        r = cls.score(d, np.random.default_rng(cls.SEED), size_tok=tok)
        assert r["mi_token"] == "size word"
        t, dc = r["mi"]["tercile"], r["mi"]["decile"]
        les = d[d["area"] > 0]
        tb = cls.bins(np.log(les["area"].to_numpy()), 3)
        mi_raw = float(cls.mi_mm(tok.loc[les.index].to_numpy(), tb))
        out[name] = {"mi_bits": t["mi_bits"], "mi_bits_unrounded": mi_raw, "mi_over_H": t["mi_over_H"], "null_mean": t["null_mean"],
                     "null_p95": t["null_p95"], "p_perm": t["p_perm"], "mi_excess_over_H": excess(t),
                     "decile": {"mi_bits": dc["mi_bits"], "mi_over_H": dc["mi_over_H"],
                                "null_mean": dc["null_mean"], "p_perm": dc["p_perm"],
                                "mi_excess_over_H": excess(dc)},
                     "n_lesion": r["n_lesion"], "token_counts": {k: int(v) for k, v in sorted(tok.value_counts().items())},
                     "ridge_r2": r["ridge"]["r2"], "ridge_r2_shuffled_mean": r["ridge"]["r2_shuffled_mean"]}
    # matched analogue under the first-match rule (own captions), for a like-for-like contrast
    tok_own = pd.Series([first_tok(t) for t in own["Description"]], index=own.index)
    r_own1 = cls.score(own, np.random.default_rng(cls.SEED), size_tok=tok_own)
    t = r_own1["mi"]["tercile"]
    ref["kvasir_train_own_caption_first_match"] = {"mi_bits": t["mi_bits"], "mi_over_H": t["mi_over_H"],
                                                   "null_mean": t["null_mean"], "p_perm": t["p_perm"],
                                                   "mi_excess_over_H": excess(t)}
    p = out["first_match"]
    block = {"mi_bits": p["mi_bits"], "mi_bits_unrounded": p["mi_bits_unrounded"], "mi_over_H": p["mi_over_H"], "null_mean": p["null_mean"],
             "p_perm": p["p_perm"], "mi_excess_over_H": p["mi_excess_over_H"], "n_perm": cls.N_PERM,
             "n_lesion": p["n_lesion"], "token_rule": RULES["iext_token_first_match"],
             "n_captions_with_two_size_words": int(sum(len(cls.SIZE_RE.findall(t)) > 1 for t in d["Description"])),
             "n_rows_same_text_as_own": n_same_text,
             "variants": out,
             "rng": "numpy.random.default_rng(caption_leak_score.SEED = 0), fresh per score() call"}
    return block, ref


# ------------------------------------------------------------------ reclmis_register
def reclmis_register() -> tuple[dict, dict]:
    def load(name):
        p = CAPS / f"{name}.jsonl"
        note_file(p)
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    o, s, x = load("oracle"), load("shuffled"), load("x_lvit_original")
    assert len(o) == len(s) == len(x) == 2113
    assert [r["Image"] for r in o] == [r["Image"] for r in s] == [r["Image"] for r in x]
    tre, lre = re.compile(r"involving .* region"), re.compile(r"infected area")
    RULES["register"] = ("template register: re.search(r'involving .* region', Description); "
                         "LViT register: re.search(r'infected area', Description); case-sensitive")

    def reg(rows):
        t = np.array([bool(tre.search(r["Description"])) for r in rows])
        v = np.array([bool(lre.search(r["Description"])) for r in rows])
        n = len(rows)
        return {"template_frac": t.mean(), "lvit_frac": v.mean(), "n_template": int(t.sum()),
                "n_lvit": int(v.sum()), "n_both": int((t & v).sum()), "n_neither": int((~t & ~v).sum()), "n": n}

    ro, rs, rx = reg(o), reg(s), reg(x)
    od = [r["Description"] for r in o]
    sd = [r["Description"] for r in s]
    same_multiset = sorted(od) == sorted(sd)
    n_same_text = sum(a == b for a, b in zip(od, sd))
    from collections import Counter
    cnt = Counter(od)
    n_nonunique = sum(1 for t in od if cnt[t] > 1)
    assert same_multiset
    assert n_same_text <= n_nonunique
    # index-level check: replay the derangement of extentprobe/conditions.py build(seed=0)
    order = list(range(len(o)))
    shuffler = random.Random(0 + 1)
    for _ in range(1000):
        shuffler.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            break
    replay_ok = all(sd[i] == od[j] for i, j in enumerate(order)) and all(i != j for i, j in enumerate(order))
    RULES["derangement"] = ("same multiset of Description strings as oracle; index-level: replay of "
                            "extentprobe/conditions.py build(seed=0) (random.Random(1).shuffle "
                            "until no fixed point) reproduces shuffled[i] = oracle[order[i]] for every i")
    is_der = bool(same_multiset and replay_ok)

    # scores: pivot exactly as leakage_protocol.reclmis() (index = image, sorted)
    frames = []
    for c in ("null", "shuffled", "oracle", "x_lvit_original"):
        p = INDEX / "reclmis_scores" / f"{c}.csv"
        note_file(p)
        f = pd.read_csv(p)
        f["condition"] = c
        frames.append(f)
    w = pd.concat(frames, ignore_index=True).pivot_table(index="image", columns="condition",
                                                         values="dice", aggfunc="first") * 100
    w = w.dropna()
    n = len(w)
    assert n == 2113, n
    nul, sh, ora, lv = (w[c].to_numpy() for c in ("null", "shuffled", "oracle", "x_lvit_original"))
    RULES["reclmis_pi"] = ("pi_mixed = mean(shuffled - null) / mean(x_lvit_original - null); "
                           "pi_same_register = mean(shuffled - null) / mean(oracle - null); Dice x100 per image "
                           "from data/scores/reclmis_scores/*.csv joined on image; common.boot_ratio, "
                           "fresh default_rng(0); stored in percent")
    pi_mixed = est(boot_ratio(sh - nul, lv - nul), n, 100)
    pi_same = est(boot_ratio(sh - nul, ora - nul), n, 100)
    # rows whose mismatched caption is textually identical to their own (index derangement of a
    # set with repeated captions); captions name images "mask_<csv image>"
    same = {r["Image"].replace("mask_", "", 1) for r, t in zip(o, sd) if r["Description"] == t}
    assert len(same) == n_same_text and same <= set(w.index)
    keep = ~w.index.isin(sorted(same))
    k_n = int(keep.sum())
    excl = {"n": k_n, "n_excluded": int(n_same_text),
            "pi_mixed": est(boot_ratio((sh - nul)[keep], (lv - nul)[keep]), k_n, 100),
            "pi_same_register": est(boot_ratio((sh - nul)[keep], (ora - nul)[keep]), k_n, 100),
            "note": "information only: images whose mismatched caption has the same text as their own removed"}
    on = ~keep
    on_same = {"n": int(on.sum()), "frac": float(on.mean()),
               "mean_shuffled_minus_oracle": float((sh - ora)[on].mean()),
               "max_abs_shuffled_minus_oracle": float(np.abs(sh - ora)[on].max()),
               "G_lvit": float((lv - nul)[on].mean()), "G_same_register": float((ora - nul)[on].mean()),
               "P": float((sh - nul)[on].mean()),
               "P_rest": float((sh - nul)[keep].mean()),
               "P_all": float((sh - nul).mean()),
               "decomposition": "P_all = frac * P + (1 - frac) * P_rest (exact)"}
    assert abs(on_same["P_all"] - (on_same["frac"] * on_same["P"] + (1 - on_same["frac"]) * on_same["P_rest"])) < 1e-9
    block = {"shuffled_template_frac": rs["template_frac"], "shuffled_lvit_frac": rs["lvit_frac"],
             "is_derangement": is_der, "pi_mixed": pi_mixed, "pi_same_register": pi_same,
             "excluding_same_text_rows": excl, "on_same_text_rows": on_same,
             "G_same_register": est(boot_mean(ora - nul), n),
             "register_counts": {"oracle": ro, "shuffled": rs, "x_lvit_original": rx},
             "derangement_check": {"same_multiset": same_multiset, "index_replay_matches": replay_ok,
                                   "n_rows_same_text_as_own": n_same_text,
                                   "n_rows_with_nonunique_text": n_nonunique,
                                   "n_distinct_captions": len(cnt)},
             "means": {"null": float(nul.mean()), "shuffled": float(sh.mean()), "oracle": float(ora.mean()),
                       "x_lvit_original": float(lv.mean())}}
    # reference: Table 2 RecLMIS row (leakage_protocol.json via numbers.json) and register cost
    num = json.loads((PAPER / "data/numbers.json").read_text())
    note_file(PAPER / "data/numbers.json")
    pr = num["protocol"]["RecLMIS Covid19->Covid19"]
    rc = num["reclmis"]["register (rewrite vs original)"]["all"]
    g = boot_mean(lv - nul)
    cost = boot_mean(ora - lv)
    ref = {"pi_mixed": {"est": pi_mixed["est"], "lo": pi_mixed["lo"], "hi": pi_mixed["hi"],
                        "stored_est": pr["L"]["value"] * 100, "stored_lo": pr["L"]["ci"][0] * 100,
                        "stored_hi": pr["L"]["ci"][1] * 100},
           "G": {"est": g[0], "lo": g[1], "hi": g[2], "stored_est": pr["published_gain"]["delta"],
                 "stored_lo": pr["published_gain"]["ci"][0], "stored_hi": pr["published_gain"]["ci"][1]},
           "register_cost": {"est": cost[0], "lo": cost[1], "hi": cost[2], "stored_est": rc["delta"],
                             "stored_lo": rc["ci"][0], "stored_hi": rc["ci"][1]},
           "note": ("stored values come from leakage_protocol.py / reclmis_audit.py, which share one rng "
                    "across models; point estimates must agree exactly, bounds within tolerance")}
    assert f"{pi_mixed['est']:.1f}" == f"{pr['L']['value'] * 100:.1f}" == "14.5"
    assert abs(pi_mixed["lo"] - pr["L"]["ci"][0] * 100) <= 0.5 and abs(pi_mixed["hi"] - pr["L"]["ci"][1] * 100) <= 0.5
    assert f"{g[0]:.2f}" == f"{pr['published_gain']['delta']:.2f}"
    assert abs(g[1] - pr["published_gain"]["ci"][0]) <= 0.05 and abs(g[2] - pr["published_gain"]["ci"][1]) <= 0.05
    assert f"{cost[0]:.2f}" == f"{rc['delta']:.2f}"
    assert abs(cost[1] - rc["ci"][0]) <= 0.05 and abs(cost[2] - rc["ci"][1]) <= 0.05
    return block, ref


# ------------------------------------------------------------------ split_counts, native_sizes
def split_counts() -> dict:
    out = {}
    for ds in DATASETS:
        out[ds] = {}
        for sp in ("Train", "Val", "Test"):
            d = DATA / ds / f"{sp}_Folder" / "img"
            fs = images_in(d)
            note_dir(d, fs)
            out[ds][sp] = len(fs)
        assert (out[ds]["Train"], out[ds]["Val"], out[ds]["Test"]) == EXPECTED_SPLITS[ds], (ds, out[ds])
    RULES["split_counts"] = ("number of image files (png/jpg/jpeg/bmp/tif) in "
                             "$MEDCLIPSEG_DATA/<DS>/{Train,Val,Test}_Folder/img; a missing folder counts 0")
    return out


def native_sizes() -> dict:
    out = {}
    for ds in DATASETS:
        fs = images_in(DATA / ds / "Test_Folder" / "img")
        sz = np.array([Image.open(f).size for f in fs])          # (w, h)
        out[ds] = {"n": len(fs), "w_min": int(sz[:, 0].min()), "w_max": int(sz[:, 0].max()),
                   "h_min": int(sz[:, 1].min()), "h_max": int(sz[:, 1].max()),
                   "n_distinct_sizes": int(len({tuple(s) for s in sz}))}
    RULES["native_sizes"] = "PIL Image.open(p).size over $MEDCLIPSEG_DATA/<DS>/Test_Folder/img"
    return out


def main() -> None:
    res: dict = {}
    reference: dict = {}
    res["xs_bin0"] = xs_bin0()
    print("xs_bin0", {k: res["xs_bin0"][k] for k in ("n_bin0_224", "n_empty", "n_bin0_native")}, flush=True)
    try:
        res["iext_shuf"], reference["leak"] = iext_shuf()
    except AssertionError:
        raise
    except Exception as e:  # import or data path failure: Table 4 prints --
        res["iext_shuf"] = None
        res["iext_shuf_error"] = f"{type(e).__name__}: {e}"
    print("iext_shuf", None if res["iext_shuf"] is None else
          {k: res["iext_shuf"][k] for k in ("mi_excess_over_H", "p_perm")}, flush=True)
    res["reclmis_register"], reference["reclmis"] = reclmis_register()
    print("reclmis", res["reclmis_register"]["pi_same_register"], flush=True)
    res["split_counts"] = split_counts()
    res["native_sizes"] = native_sizes()
    me = Path(__file__).resolve()
    doc = {"written": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script": {"path": rel(me), "sha256": sha256_file(me)},
           "inputs": INPUTS, "nboot": NBOOT,
           "rng": "numpy.random.default_rng(0), fresh per bootstrap estimate (common.rng); "
                  "caption_leak_score: default_rng(SEED=0) fresh per score() call",
           "rules": RULES, "reference": reference, **res}
    OUT.write_text(json.dumps(rnd(doc), indent=1, sort_keys=True) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
