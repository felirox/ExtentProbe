"""Mismatched captions that are textually identical to the image's own caption (Table 2 pairs).

    python paper/scripts/sens_sametext.py

The mismatched condition pairs image i with the caption of image sigma(i), sigma a permutation of the
images with no fixed points. Where a test set repeats caption texts, some images receive a
"mismatched" caption whose text equals their own; on those rows the mismatched Dice equals the
matched Dice (inference is deterministic on identical text). For every published pair of Table 2,
and for the pooled colonoscopy test sets (all five, and the four unseen centres), this script counts
those rows and recomputes the prior gain P = mean(shuffled - null) and the prior share
pi = P / mean(matched - null) without them.

Writes paper/data/sens_sametext.json. CPU only; reads the per-image score files (read-only).
Bootstrap as in the paper: common.boot_ratio, 10 000 resamples, a fresh numpy default_rng(0) per
estimate, 2.5/97.5 percentiles, numerator and denominator resampled jointly. Shares in percent.
The unexcluded pi is asserted against leakage_protocol.json: point estimate exact; bounds within
1.5 pp (observed at most 1.18 pp, BUSI), since leakage_protocol.py shares one rng across models while
this script draws a fresh rng per estimate. The pooled colonoscopy pi reproduces paper/data/numbers.json
exactly.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import DG, INDEX, NBOOT, PAPER, POLYP, boot_ratio, rel  # noqa: E402

from common import CAPTIONS, ROOT  # noqa: E402

CAPS = CAPTIONS / "Covid19"
OUT = PAPER / "data" / "sens_sametext.json"
PAIRS = [("Kvasir", "Kvasir"), ("Kvasir", "ClinicDB"), ("Kvasir", "CVC300"), ("Kvasir", "BKAI"),
         ("Kvasir", "ColonDB"), ("BUSI", "BUSI"), ("Covid19", "Covid19")]
INPUTS: dict = {}
RULES = {
    "same_text": ("a row is same-text when the caption string of its 'shuffled' condition equals the caption "
                  "string of its 'oracle' condition for the same image (exact string equality, as stored in "
                  "the score file's 'caption' column); RecLMIS: Description of captions/Covid19/shuffled.jsonl "
                  "equals that of oracle.jsonl for the same Image"),
    "pi": ("pi = mean(shuffled - null) / mean(matched - null), Dice x100 per image; matched = oracle "
           "(MedCLIPSeg) or x_lvit_original (RecLMIS); pi_excl: the same over the rows that are not same-text"),
    "pooled": ("colonoscopy pools concatenate the per-test-set rows keyed target/image (CVC-300 images that "
               "repeat CVC-ColonDB images count twice, as in the paper's pooled numbers)"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def note_file(p: Path) -> None:
    INPUTS[rel(p)] = {"sha256": sha256_file(p)}


def rnd(x):
    if isinstance(x, float):
        return round(x, 6) + 0.0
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


def est(t) -> dict:
    return {"est": t[0] * 100, "lo": t[1] * 100, "hi": t[2] * 100}


def medclipseg(src: str, tgt: str) -> pd.DataFrame:
    """Per-image frame: null, shuffled, matched (Dice x100) and the same-text flag."""
    p = INDEX / f"scores_{src}__{tgt}.parquet"
    note_file(p)
    d = pd.read_parquet(p)
    cap = d.pivot_table(index="image", columns="condition", values="caption", aggfunc="first")
    w = d.pivot_table(index="image", columns="condition", values="dsc", aggfunc="first") * 100
    f = pd.DataFrame({"null": w["null"], "shuffled": w["shuffled"], "matched": w["oracle"], "own": w["oracle"],
                      "same": cap["shuffled"] == cap["oracle"]})
    f.index = tgt + "/" + f.index.astype(str)
    return f


def reclmis() -> pd.DataFrame:
    def load(name):
        p = CAPS / f"{name}.jsonl"
        note_file(p)
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    o, s = load("oracle"), load("shuffled")
    assert [r["Image"] for r in o] == [r["Image"] for r in s]
    same = {r["Image"].replace("mask_", "", 1) for r, t in zip(o, s) if r["Description"] == t["Description"]}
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
    assert same <= set(w.index)
    return pd.DataFrame({"null": w["null"], "shuffled": w["shuffled"], "matched": w["x_lvit_original"],
                         "own": w["oracle"], "same": w.index.isin(sorted(same))}, index=w.index)


def block(f: pd.DataFrame, stored: dict | None = None) -> dict:
    nul, sh, ma = (f[c].to_numpy() for c in ("null", "shuffled", "matched"))
    same = f["same"].to_numpy(bool)
    keep = ~same
    b = {"n": int(len(f)), "n_same_text": int(same.sum()), "frac_same_text": float(same.mean()),
         "n_distinct_note": "see captions",
         "P": float((sh - nul).mean()), "G": float((ma - nul).mean()),
         "pi": est(boot_ratio(sh - nul, ma - nul)),
         "n_excl": int(keep.sum()),
         "P_excl": float((sh - nul)[keep].mean()), "G_excl": float((ma - nul)[keep].mean()),
         "pi_excl": est(boot_ratio((sh - nul)[keep], (ma - nul)[keep]))}
    b.pop("n_distinct_note")
    if same.any():
        b["P_same"] = float((sh - nul)[same].mean())
        # on a same-text row the mismatched caption is the image's own caption text ("oracle" condition)
        b["max_abs_shuffled_minus_own_on_same"] = float(np.abs(sh - f["own"].to_numpy())[same].max())
        assert b["max_abs_shuffled_minus_own_on_same"] == 0.0
    b["pi_excl_minus_pi"] = b["pi_excl"]["est"] - b["pi"]["est"]
    if stored is not None:
        b["stored_pi"] = {"est": stored["value"] * 100, "lo": stored["ci"][0] * 100, "hi": stored["ci"][1] * 100}
        assert f"{b['pi']['est']:.6f}" == f"{stored['value'] * 100:.6f}", (b["pi"]["est"], stored["value"])
        b["stored_bound_diff"] = [b["pi"]["lo"] - stored["ci"][0] * 100, b["pi"]["hi"] - stored["ci"][1] * 100]
        assert max(abs(x) for x in b["stored_bound_diff"]) <= 1.5, b["stored_bound_diff"]
    return b


def main() -> None:
    lp_path = INDEX / "leakage_protocol.json"
    note_file(lp_path)
    lp = json.loads(lp_path.read_text())
    res: dict = {"pairs": {}}
    frames = {}
    for src, tgt in PAIRS:
        f = medclipseg(src, tgt)
        frames[tgt] = f
        key = f"MedCLIPSeg {src}->{tgt}"
        cap = pd.read_parquet(INDEX / f"scores_{src}__{tgt}.parquet")
        res["pairs"][key] = {**block(f, lp[key]["L"]),
                             "n_distinct_captions": int(cap[cap.condition == "oracle"]["caption"].nunique())}
    rf = reclmis()
    res["pairs"]["RecLMIS Covid19->Covid19"] = block(rf, lp["RecLMIS Covid19->Covid19"]["L"])
    # pooled colonoscopy (all five test sets; the four unseen centres)
    num = json.loads((PAPER / "data" / "numbers.json").read_text())
    note_file(PAPER / "data" / "numbers.json")
    allp = block(pd.concat([frames[t] for t in POLYP]).sort_index())   # row order of common.wide (pivot, sorted keys)
    ps = num["polyp_pooled"]["prior_share"]
    assert f"{allp['pi']['est']:.6f}" == f"{ps['est'] * 100:.6f}", (allp["pi"]["est"], ps["est"])
    assert abs(allp["pi"]["lo"] - ps["lo"] * 100) < 1e-9 and abs(allp["pi"]["hi"] - ps["hi"] * 100) < 1e-9
    res["pooled"] = {"polyp_all": allp, "polyp_dg": block(pd.concat([frames[t] for t in DG]).sort_index())}
    # cross-check with sens_misc (RecLMIS, n = 230 and pi_mixed without them)
    sm = json.loads((PAPER / "data" / "sens_misc.json").read_text())["reclmis_register"]
    note_file(PAPER / "data" / "sens_misc.json")
    r = res["pairs"]["RecLMIS Covid19->Covid19"]
    assert r["n_same_text"] == sm["derangement_check"]["n_rows_same_text_as_own"] == 230
    for q in ("est", "lo", "hi"):
        assert abs(r["pi_excl"][q] - sm["excluding_same_text_rows"]["pi_mixed"][q]) < 1e-5, q
    q = res["pairs"]["MedCLIPSeg Covid19->Covid19"]
    assert q["n_same_text"] == 230   # the same permutation as the RecLMIS row (shared caption files)
    # summary over the published MedCLIPSeg pairs other than QaTa-COV19
    oth = [v for k, v in res["pairs"].items() if k.startswith("MedCLIPSeg") and "Covid19" not in k]
    res["summary_colonoscopy_busi"] = {
        "n_same_text_min": min(v["n_same_text"] for v in oth), "n_same_text_max": max(v["n_same_text"] for v in oth),
        "max_abs_shift_colonoscopy": max(abs(res["pairs"][f"MedCLIPSeg Kvasir->{t}"]["pi_excl_minus_pi"]) for t in POLYP),
        "sign_changes": [k for k, v in res["pairs"].items()
                         if np.sign(round(v["pi"]["est"], 1)) != np.sign(round(v["pi_excl"]["est"], 1))]}
    me = Path(__file__).resolve()
    doc = {"written": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "script": {"path": rel(me), "sha256": sha256_file(me)},
           "inputs": INPUTS, "nboot": NBOOT,
           "rng": "numpy.random.default_rng(0), fresh per bootstrap estimate (common.rng)",
           "rules": RULES,
           "note": ("information only: the excluded images are those whose caption text is shared with other "
                    "test images (common captions), not a random subset"),
           **res}
    OUT.write_text(json.dumps(rnd(doc), indent=1, sort_keys=True) + "\n")
    for k, v in list(res["pairs"].items()) + list(res["pooled"].items()):
        print(f"{k:32s} n={v['n']:5d} same={v['n_same_text']:4d}  pi={v['pi']['est']:7.2f} "
              f"[{v['pi']['lo']:7.2f},{v['pi']['hi']:7.2f}]  pi_excl={v['pi_excl']['est']:7.2f} "
              f"[{v['pi_excl']['lo']:7.2f},{v['pi_excl']['hi']:7.2f}]")
    print(res["summary_colonoscopy_busi"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
