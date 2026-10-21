"""Dataset-level caption leakage score: how much of a lesion's extent can be read off its
caption without the image?

For every (dataset, split, caption set) this reports, over lesion-bearing images:

  (a) MI(size token ; log-area tercile / decile), plug-in with Miller-Madow correction and a
      200-permutation null; normalised by H(bin). Datasets whose captions carry no size word
      (Covid19) get the MI of the whole caption string instead, flagged as such.
  (b) 5-fold bag-of-words (1-2 gram) ridge R^2 for log area from the caption alone (R^2_cap),
      with a shuffled-caption null (same pipeline, captions permuted).
  (c) (a) and (b) on the Kvasir-SEG counterfactual training caption sets `Prompts_cf_*`.

No model, CPU only.

Usage: python -m extentprobe.caption_leak_score
Output: data/scores/caption_leak_score.{json,md}
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from extentprobe.paths import MEDCLIPSEG_DATA as DATA, SCORES as OUT
DATASETS = ("Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI", "BUSI", "Covid19")
SPLITS = {"Train": "Train_text", "Test": "Test_text_original"}
CF_SETS = ("orig", "nosize", "null", "shuffled", "sizeonly", "fine3", "fine5", "fine10", "fine20")
SIZE_RE = re.compile(r"\b(small|medium|large|tiny|big|huge)\b", re.IGNORECASE)
SEED = 0
N_PERM = 200

_area_cache: dict[tuple[str, str, str], float] = {}


def area_frac(ds: str, split: str, gt: str) -> float:
    key = (ds, split, gt)
    if key not in _area_cache:
        d = DATA / ds / f"{split}_Folder" / "label"
        p = d / gt
        if not p.exists():
            m = sorted(d.glob(Path(gt).stem + ".*"))
            if not m:
                _area_cache[key] = float("nan")   # prompt row without a shipped label
                return _area_cache[key]
            p = m[0]
        a = np.asarray(Image.open(p).convert("L")) > 127
        _area_cache[key] = float(a.mean())
    return _area_cache[key]


def frame(ds: str, split: str, prompt_dir: str, fname: str) -> pd.DataFrame:
    df = pd.read_excel(DATA / ds / prompt_dir / f"{fname}.xlsx")
    df["Description"] = df["Description"].fillna("").astype(str).str.strip().str.lower()
    gt = df["Ground Truth"] if "Ground Truth" in df else df["Image"]
    df["area"] = [area_frac(ds, split, str(g).strip()) for g in gt]
    df.attrs["n_missing_label"] = int(df["area"].isna().sum())
    return df.dropna(subset=["area"])


def entropy(labels) -> float:
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mi_mm(x, y) -> float:
    """Plug-in MI (bits) with Miller-Madow bias correction on each entropy term."""
    n = len(x)
    def h(v):
        k = len(np.unique(v, axis=0))
        return entropy(v) + (k - 1) / (2 * n * np.log(2))
    xy = np.array([f"{a}\x00{b}" for a, b in zip(x, y)])
    return h(np.asarray(x)) + h(np.asarray(y)) - h(xy)


def bins(logA: np.ndarray, q: int) -> np.ndarray:
    edges = np.quantile(logA, np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(edges, logA, side="right")


def mi_block(tok: np.ndarray, logA: np.ndarray, rng) -> dict:
    out = {}
    for name, q in (("tercile", 3), ("decile", 10)):
        b = bins(logA, q)
        mi = mi_mm(tok, b)
        null = np.array([mi_mm(rng.permutation(tok), b) for _ in range(N_PERM)])
        out[name] = {"mi_bits": round(mi, 4), "mi_over_H": round(mi / entropy(b), 4),
                     "null_mean": round(float(null.mean()), 4),
                     "null_p95": round(float(np.quantile(null, 0.95)), 4),
                     "p_perm": round(float((1 + (null >= mi).sum()) / (1 + N_PERM)), 4)}
    return out


def ridge_r2(text: list[str], y: np.ndarray, rng) -> dict:
    def r2(tx):
        if len(set(tx)) < 2:
            return 0.0
        pipe = make_pipeline(CountVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b"),
                             RidgeCV(alphas=np.logspace(-2, 3, 12)))
        pred = cross_val_predict(pipe, tx, y, cv=KFold(5, shuffle=True, random_state=SEED))
        return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    real = r2(text)
    null = [r2(list(rng.permutation(np.array(text, dtype=object)))) for _ in range(5)]
    return {"r2": round(real, 4), "r2_shuffled_mean": round(float(np.mean(null)), 4)}


def score(df: pd.DataFrame, rng, force_whole: bool = False, size_tok=None) -> dict:
    """`size_tok`: optional per-row size token (Series aligned to df) overriding SIZE_RE."""
    les = df[df["area"] > 0]
    if len(les) < 30:
        return None
    logA = np.log(les["area"].to_numpy())
    text = les["Description"].tolist()
    if size_tok is None:
        size_tok = np.array([",".join(sorted(set(m.lower() for m in SIZE_RE.findall(t)))) or "<none>"
                             for t in text])
    else:
        size_tok = size_tok.loc[les.index].to_numpy()
    has_size = (size_tok != "<none>").mean()
    whole = force_whole or has_size < 0.5
    tok = np.array(text) if whole else size_tok
    return {"n": int(len(df)), "n_missing_label": df.attrs.get("n_missing_label", 0), "n_lesion": int(len(les)), "frac_with_size_word": round(float(has_size), 4),
            "mi_token": "whole caption" if whole else "size word",
            "n_distinct_captions": int(len(set(text))),
            "mi": mi_block(tok, logA, rng), "ridge": ridge_r2(text, logA, rng)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    res = {"datasets": {}, "kvasir_cf": {}}
    for ds in DATASETS:
        for split, f in SPLITS.items():
            if not (DATA / ds / "Prompts_Folder" / f"{f}.xlsx").exists():
                continue
            r = score(frame(ds, split, "Prompts_Folder", f), rng)
            if r is None:
                print("skip", ds, split, "(< 30 labelled lesion images)"); continue
            res["datasets"][f"{ds}/{split}"] = r
            print(ds, split, r["n_lesion"], r["mi_token"], r["mi"]["tercile"]["mi_over_H"], r["ridge"]["r2"], flush=True)
    # Only the training captions differ between cf sets (every Prompts_cf_*/Test file equals the
    # shipped test captions), so (c) is read on Train. The size token of a cf caption is the
    # set of words it has that the same row's `nosize` caption lacks (the fineN sets use N-word
    # vocabularies such as minute/fair/sizable/enormous that SIZE_RE does not know).
    base = frame("Kvasir", "Train", "Prompts_cf_nosize", "Train_text")
    for cf in CF_SETS:
        for split, f in (("Train", "Train_text"),):
            p = DATA / "Kvasir" / f"Prompts_cf_{cf}" / f"{f}.xlsx"
            if not p.exists():
                print("missing", p); continue
            d = frame("Kvasir", split, f"Prompts_cf_{cf}", f)
            tok = pd.Series([",".join(sorted(set(re.findall(r"\w+", a)) - set(re.findall(r"\w+", b)))) or "<none>"
                             for a, b in zip(d["Description"], base["Description"])], index=d.index)
            res["kvasir_cf"][f"{cf}/{split}"] = r = score(d, rng, size_tok=tok)
            print("cf", cf, split, r["mi_token"], r["mi"]["tercile"]["mi_over_H"], r["ridge"]["r2"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["| set | n lesion | distinct captions | size-token frac | MI token | MI/H tercile, null-corrected (p) | MI/H decile, null-corrected | ridge R² (shuffled) |",
            "|---|---|---|---|---|---|---|---|"]
    for grp in ("datasets", "kvasir_cf"):
        for k, r in res[grp].items():
            t, d = r["mi"]["tercile"], r["mi"]["decile"]
            for x in (t, d):
                x["mi_excess_over_H"] = round(x["mi_over_H"] * (1 - x["null_mean"] / x["mi_bits"]) if x["mi_bits"] > 0 else 0.0, 4)
            rows.append(f"| {'cf ' if grp == 'kvasir_cf' else ''}{k} | {r['n_lesion']} | {r['n_distinct_captions']} | {r['frac_with_size_word']} | "
                        f"{r['mi_token']} | {t['mi_excess_over_H']} ({t['p_perm']}) | {d['mi_excess_over_H']} | "
                        f"{r['ridge']['r2']} ({r['ridge']['r2_shuffled_mean']}) |")
    (OUT / "caption_leak_score.md").write_text(
        "# Caption leak score\n\nlog lesion-area fraction vs caption; lesion-bearing images only; "
        f"MI Miller-Madow, {N_PERM}-perm null; ridge 5-fold BoW 1-2gram, seed {SEED}.\n\n" + "\n".join(rows) + "\n")
    (OUT / "caption_leak_score.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "caption_leak_score.json")


if __name__ == "__main__":
    main()
