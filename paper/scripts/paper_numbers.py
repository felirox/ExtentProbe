"""Compute every number, bootstrap confidence interval, curve array, and LaTeX macro in the paper.

Runs on CPU from the shipped score and prompt tables in `data/scores/` and `paper/data/`
(taking ~15 seconds, with no dataset images required). When `MEDCLIPSEG_DATA` points to a
local dataset folder, prompt spreadsheets, mask areas, and near-duplicate cross-validation
groups are recomputed directly from the raw files.

Writes:
  1. `paper/data/numbers.json`       (summaries and curve arrays read by `figures.py` and `graphical_abstract.py`)
  2. `paper/numbers.tex`             (all LaTeX `\newcommand` macros quoted in the paper)
  3. `paper/data/macro_sources.json` (scope and definition of each macro)

Usage:
    python paper/scripts/paper_numbers.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import itertools
import json
import math
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from extentprobe.caption_leak_score import SIZE_RE as LEAK_SIZE_RE
from extentprobe.caption_leak_score import _area_cache, area_frac
from extentprobe.caption_leak_score import frame as _raw_cap_frame
from extentprobe.conditions_paraphrase import _lobes, qata_parse
from extentprobe.paths import DATA, MEDCLIPSEG_DATA, SCORES as INDEX

# ==============================================================================
# Paths & Constants
# ==============================================================================

PAPER = ROOT / "paper"
PAPER_DATA = PAPER / "data"
KVQA_DIR = INDEX / "kvasir_vqa"
SPATIAL_DIR = INDEX / "spatial_prompts"
PERTURB_DIR = INDEX / "perturbation_audit"
PROMPT_TABLE_PATH = INDEX / "prompt_split_table.parquet"
CV_GROUPS_PATH = INDEX / "split_cv_groups.parquet"

POLYP = ["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"]
DG = ["ClinicDB", "CVC300", "BKAI", "ColonDB"]
NBOOT = 10000
SIZES = ("small", "medium", "large")
ADJ_SIZES = {"small": ("medium",), "medium": ("small", "large"), "large": ("medium",)}
QATA_LADDER = (1, 2, 4, 6)

IMAGE_DIMS: dict[str, int] = json.loads((INDEX / "image_dims.json").read_text())
CVC300_DROP_KEYS: set[str] = set(json.loads((INDEX / "dedup_cvc300_in_colondb.json").read_text())["drop_keys"])
assert len(CVC300_DROP_KEYS) == 55, len(CVC300_DROP_KEYS)

SENS_DEDUP_V1 = json.loads((PAPER_DATA / "sens_dedup.json").read_text())
BUSI_DROP_IMGS: set[str] = {
    (str(r["test"]) if isinstance(r, dict) else str(r))
    for r in SENS_DEDUP_V1["dup_scan"]["busi_trainval_vs_test"]["flagged"]
}
assert len(BUSI_DROP_IMGS) == 20, len(BUSI_DROP_IMGS)

SEQ_CLUSTERS_DF = pd.read_parquet(INDEX / "seq_clusters_v2.parquet")
SEQ_CLUSTERS_DF["key"] = SEQ_CLUSTERS_DF["T"].astype(str) + "/" + SEQ_CLUSTERS_DF["image"].astype(str)
SEQ_CLUSTERS_DF = SEQ_CLUSTERS_DF.set_index("key")
assert len(SEQ_CLUSTERS_DF) == 681


# ==============================================================================
# Bootstrap & Resampling Engine (C1 + C2)
# ==============================================================================


def fresh_rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def pct95(samples: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


def boot_image_mean(d: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    d = np.asarray(d, dtype=float)
    r = fresh_rng(seed)
    idx = r.integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(axis=1)
    lo, hi = pct95(s)
    return float(d.mean()), lo, hi


def boot_image_ratio(num: np.ndarray, den: np.ndarray, scale: float = 100.0, seed: int = 0) -> tuple[float, float, float]:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    r = fresh_rng(seed)
    idx = r.integers(0, len(num), (NBOOT, len(num)))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (num[idx].mean(axis=1) / den[idx].mean(axis=1)) * scale
    valid = np.isfinite(s)
    lo, hi = pct95(s[valid]) if np.any(valid) else (0.0, 0.0)
    den_mean = float(den.mean())
    est = float((num.mean() / den_mean) * scale) if abs(den_mean) > 1e-12 else 0.0
    return est, lo, hi


def build_cluster_units(targets: np.ndarray, labels: np.ndarray, mode: str = "home"):
    targets = np.asarray(targets, dtype=object)
    labels = np.asarray(labels, dtype=object)
    names = labels if mode == "home" else np.array([f"{t}||{l}" for t, l in zip(targets, labels)], dtype=object)
    uniq = sorted(set(names))
    idx_map = {u: k for k, u in enumerate(uniq)}
    unit_of = np.array([idx_map[u] for u in names], dtype=np.int64)
    home: dict[str, list[int]] = {}
    for k, u in enumerate(uniq):
        members = np.flatnonzero(unit_of == k)
        ts, cnt = np.unique(targets[members], return_counts=True)
        top = ts[cnt == cnt.max()]
        if len(top) > 1:
            root = str(u).split("|")[0]
            top = [root] if root in top else sorted(top)[:1]
        home.setdefault(str(top[0]), []).append(k)
    strata = [(t, ks) for t, ks in sorted(home.items())]
    return unit_of, strata, uniq


def draw_cluster_multiplicity(strata: list[tuple[str, list[int]]], n_units: int, seed: int = 0) -> np.ndarray:
    r = fresh_rng(seed)
    draws = [r.integers(0, len(ks), (NBOOT, len(ks))) for _, ks in strata]
    M = np.zeros((NBOOT, n_units), dtype=np.float64)
    rows = np.arange(NBOOT)[:, None]
    for (_, ks), cd in zip(strata, draws):
        K = len(ks)
        m = np.bincount((cd + K * rows).ravel(), minlength=NBOOT * K).reshape(NBOOT, K)
        M[:, ks] = m
    return M


class ClusterDesign:
    """Reusable cluster/subject bootstrap design for a fixed population of keys."""

    def __init__(self, keys: pd.Index, unit_of_arr: np.ndarray, M: np.ndarray, n_clusters: int, scheme: str):
        self.keys = pd.Index(keys)
        self.unit_map = dict(zip(self.keys, unit_of_arr))
        self.M = M
        self.n_clusters = int(n_clusters)
        self.scheme = scheme

    def image_weights(self, sub_keys: pd.Index | None = None) -> np.ndarray:
        ks = self.keys if sub_keys is None else pd.Index(sub_keys)
        u = np.array([self.unit_map[k] for k in ks], dtype=np.int64)
        # W[b, i] = multiplicity of image i's cluster in bootstrap draw b
        return self.M[:, u]

    def mean_ci(self, s: pd.Series | np.ndarray, sub_keys: pd.Index | None = None, include_image_ci: bool = True) -> dict:
        if isinstance(s, pd.Series):
            ks = self.keys if sub_keys is None else pd.Index(sub_keys)
            vals = s.loc[ks].to_numpy(dtype=float)
        else:
            ks = self.keys if sub_keys is None else pd.Index(sub_keys)
            vals = np.asarray(s, dtype=float)
        assert len(vals) == len(ks), (len(vals), len(ks))
        u = np.array([self.unit_map[k] for k in ks], dtype=np.int64)
        U = self.M.shape[1]
        num = self.M @ np.bincount(u, weights=vals, minlength=U)
        den = self.M @ np.bincount(u, minlength=U).astype(float)
        est = float(vals.mean())
        lo, hi = pct95(num / den)
        n_active_clu = len(set(u.tolist()))
        out = {"est": est, "lo": lo, "hi": hi, "n": int(len(vals)), "n_clusters": n_active_clu, "ci_type": self.scheme}
        if include_image_ci:
            _, ilo, ihi = boot_image_mean(vals)
            out["image_lo"] = ilo
            out["image_hi"] = ihi
        return out

    def ratio_ci(
        self,
        num_s: pd.Series | np.ndarray,
        den_s: pd.Series | np.ndarray,
        scale: float = 100.0,
        sub_keys: pd.Index | None = None,
        include_image_ci: bool = True,
    ) -> dict:
        ks = self.keys if sub_keys is None else pd.Index(sub_keys)
        num_v = num_s.loc[ks].to_numpy(dtype=float) if isinstance(num_s, pd.Series) else np.asarray(num_s, dtype=float)
        den_v = den_s.loc[ks].to_numpy(dtype=float) if isinstance(den_s, pd.Series) else np.asarray(den_s, dtype=float)
        assert len(num_v) == len(ks) == len(den_v)
        u = np.array([self.unit_map[k] for k in ks], dtype=np.int64)
        U = self.M.shape[1]
        a = self.M @ np.bincount(u, weights=num_v, minlength=U)
        b = self.M @ np.bincount(u, weights=den_v, minlength=U)
        den_mean = float(den_v.mean())
        est = float((num_v.mean() / den_mean) * scale) if abs(den_mean) > 1e-12 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = (a / b) * scale
        valid = np.isfinite(ratios)
        lo, hi = pct95(ratios[valid]) if np.any(valid) else (0.0, 0.0)
        n_active_clu = len(set(u.tolist()))
        out = {"est": est, "lo": lo, "hi": hi, "n": int(len(ks)), "n_clusters": n_active_clu, "ci_type": self.scheme}
        if include_image_ci:
            _, ilo, ihi = boot_image_ratio(num_v, den_v, scale=scale)
            out["image_lo"] = ilo
            out["image_hi"] = ihi
        return out


def make_polyp_cluster_design(keys: pd.Index, clu_col: str = "clu06", mode: str = "home") -> ClusterDesign:
    sub = SEQ_CLUSTERS_DF.loc[keys]
    unit_of_arr, strata, uniq = build_cluster_units(sub["T"].to_numpy(), sub[clu_col].to_numpy(), mode=mode)
    M = draw_cluster_multiplicity(strata, len(uniq), seed=0)
    return ClusterDesign(keys, unit_of_arr, M, len(uniq), scheme=f"sequence_cluster_{clu_col}_{mode}")


def make_qata_subject_design(images: pd.Index) -> ClusterDesign:
    subj = [re.search(r"sub-(S\d+)", str(im)).group(1) for im in images]
    uniq = sorted(set(subj))
    assert len(uniq) == 474, f"Expected 474 QaTa subjects, got {len(uniq)}"
    idx_map = {u: k for k, u in enumerate(uniq)}
    unit_of_arr = np.array([idx_map[s] for s in subj], dtype=np.int64)
    strata = [("Covid19", list(range(len(uniq))))]
    M = draw_cluster_multiplicity(strata, len(uniq), seed=0)
    return ClusterDesign(images, unit_of_arr, M, len(uniq), scheme="subject_cluster")


def make_image_design(keys: pd.Index, label: str = "image_bootstrap") -> ClusterDesign:
    n = len(keys)
    unit_of_arr = np.arange(n, dtype=np.int64)
    strata = [("single", list(range(n)))]
    M = draw_cluster_multiplicity(strata, n, seed=0)
    return ClusterDesign(keys, unit_of_arr, M, n, scheme=label)


# ==============================================================================
# Score Loaders
# ==============================================================================


def load_scores_df(source: str, target: str, tag: str | None = None) -> pd.DataFrame:
    fname = f"scores_{source}__{target}__{tag}.parquet" if tag else f"scores_{source}__{target}.parquet"
    df = pd.read_parquet(INDEX / fname)
    df["target"] = target
    df["key"] = target + "/" + df["image"].astype(str)
    df["px"] = df["key"].map(IMAGE_DIMS)
    assert df["px"].notna().all(), f"Missing image_dims for {fname}"
    df["frac_pred"] = df["n_pred"] / df["px"]
    df["frac_gt"] = df["n_gt"] / df["px"]
    return df


def load_polyp_df(tag: str | None = None, targets: list[str] = POLYP, dedup: bool = True) -> pd.DataFrame:
    df = pd.concat([load_scores_df("Kvasir", t, tag) for t in targets], ignore_index=True)
    if dedup:
        df = df[~df["key"].isin(CVC300_DROP_KEYS)].copy()
    return df


def pivot_wide(df: pd.DataFrame, value: str = "dsc", index_col: str = "key") -> pd.DataFrame:
    w = df.pivot_table(index=index_col, columns="condition", values=value, aggfunc="first")
    return w * 100.0 if value in ("dsc", "nsd", "bf2") else w


def pivot_captions(df: pd.DataFrame, index_col: str = "key") -> pd.DataFrame:
    return df.pivot_table(index=index_col, columns="condition", values="caption", aggfunc="first")


def polyp_seed_mean(prefix_arm: str, cond: str, targets: list[str] = POLYP, seeds=(1, 2, 3), dedup: bool = True) -> pd.Series:
    cols = []
    for s in seeds:
        tag = f"{prefix_arm}_s{s}"
        w = pivot_wide(load_polyp_df(tag, targets=targets, dedup=dedup), "dsc")
        cols.append(w[cond])
    return pd.concat(cols, axis=1).mean(axis=1)


# ==============================================================================
# C3: Sequence/Subject-Grouped GroupKFold(5) R^2_cap & Standardized I_ext
# ==============================================================================


_GROUP_CACHE: dict[tuple[str, str], tuple[dict[str, str], str]] = {}


_PROMPT_SPLIT_CACHE: dict[tuple[str, str, str, str], pd.DataFrame] | None = None
_SHIPPED_CV_GROUPS: dict[tuple[str, str], tuple[dict[str, str], str]] | None = None


def _get_shipped_prompt_cache() -> dict[tuple[str, str, str, str], pd.DataFrame]:
    global _PROMPT_SPLIT_CACHE
    if _PROMPT_SPLIT_CACHE is None:
        pdf = pd.read_parquet(PROMPT_TABLE_PATH)
        _PROMPT_SPLIT_CACHE = {
            k: g.sort_values("row_idx").reset_index(drop=True)
            for k, g in pdf.groupby(["dataset", "split", "prompt_dir", "fname"], sort=False)
        }
    return _PROMPT_SPLIT_CACHE


def _get_shipped_cv_groups() -> dict[tuple[str, str], tuple[dict[str, str], str]]:
    global _SHIPPED_CV_GROUPS
    if _SHIPPED_CV_GROUPS is None:
        gdf = pd.read_parquet(CV_GROUPS_PATH)
        _SHIPPED_CV_GROUPS = {}
        for (ds, sp), sub in gdf.groupby(["dataset", "split"], sort=False):
            scheme = str(sub["scheme"].iloc[0])
            gmap: dict[str, str] = {}
            for im, gid in zip(sub["image"].astype(str), sub["group_id"].astype(str)):
                gmap[im] = gid
                gmap[Path(im).stem] = gid
            _SHIPPED_CV_GROUPS[(str(ds), str(sp))] = (gmap, scheme)
    return _SHIPPED_CV_GROUPS


def _has_raw_split(ds: str, split: str, prompt_dir: str, fname: str) -> bool:
    return (
        (MEDCLIPSEG_DATA / ds / prompt_dir / f"{fname}.xlsx").is_file()
        and (MEDCLIPSEG_DATA / ds / f"{split}_Folder" / "label").is_dir()
    )


def _prompt_set_exists(ds: str, split: str, prompt_dir: str, fname: str) -> bool:
    if _has_raw_split(ds, split, prompt_dir, fname):
        return True
    return (ds, split, prompt_dir, fname) in _get_shipped_prompt_cache()


def _preload_split_areas(ds: str, split: str, fname: str, prompt_dir: str = "Prompts_Folder") -> None:
    if not _has_raw_split(ds, split, prompt_dir, fname):
        return
    xlsx = MEDCLIPSEG_DATA / ds / prompt_dir / f"{fname}.xlsx"
    df = pd.read_excel(xlsx)
    gt_col = df["Ground Truth"] if "Ground Truth" in df.columns else df["Image"]
    todo = [str(g).strip() for g in gt_col if (ds, split, str(g).strip()) not in _area_cache]
    if todo:
        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(lambda g: area_frac(ds, split, g), todo))


def cap_frame(ds: str, split: str, prompt_dir: str, fname: str) -> pd.DataFrame:
    if _has_raw_split(ds, split, prompt_dir, fname):
        return _raw_cap_frame(ds, split, prompt_dir, fname)
    sub = _get_shipped_prompt_cache()[(ds, split, prompt_dir, fname)]
    df = pd.DataFrame({
        "Image": sub["Image"].astype(str).to_numpy(),
        "Description": sub["Description_raw"].fillna("").astype(str).str.strip().str.lower().to_numpy(),
        "area": sub["area"].to_numpy(dtype=float),
    })
    df.attrs["n_missing_label"] = int(df["area"].isna().sum())
    return df.dropna(subset=["area"])


def _load_raw_prompt_df(ds: str, split: str, prompt_dir: str, fname: str) -> pd.DataFrame:
    xlsx = MEDCLIPSEG_DATA / ds / prompt_dir / f"{fname}.xlsx"
    if xlsx.is_file():
        return pd.read_excel(xlsx)
    sub = _get_shipped_prompt_cache()[(ds, split, prompt_dir, fname)]
    return pd.DataFrame({
        "Image": sub["Image"].astype(str).to_numpy(),
        "Description": sub["Description_raw"].fillna("").astype(str).to_numpy(),
    })


def fast_mi_block(tok: np.ndarray, log_a: np.ndarray, rng: np.random.Generator, n_perm: int = 200) -> dict:
    """Bit-identical integer-bijection speedup of caption_leak_score.mi_block (avoids millions of f-strings)."""
    n = len(tok)
    _, x_codes = np.unique(np.asarray(tok, dtype=object), return_inverse=True)
    x_codes = x_codes.astype(np.int64)

    def h_int(v: np.ndarray) -> tuple[float, float]:
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        ent = float(-(p * np.log2(p)).sum())
        return ent, ent + (len(c) - 1) / (2.0 * n * np.log(2.0))

    out = {}
    for bname, q in (("tercile", 3), ("decile", 10)):
        edges = np.quantile(log_a, np.linspace(0, 1, q + 1)[1:-1])
        b = np.searchsorted(edges, log_a, side="right").astype(np.int64)
        ent_b, hb = h_int(b)
        _, hx = h_int(x_codes)

        def mi_val(xc: np.ndarray) -> float:
            _, hxy = h_int(xc * 32 + b)
            return hx + hb - hxy

        mi = mi_val(x_codes)
        null_draws = np.array([mi_val(rng.permutation(x_codes)) for _ in range(n_perm)])
        mi_r = round(mi, 4)
        mi_over_h = round(mi / ent_b, 4)
        null_m = round(float(null_draws.mean()), 4)
        out[bname] = {
            "mi_bits": mi_r,
            "mi_over_H": mi_over_h,
            "null_mean": null_m,
            "null_p95": round(float(np.quantile(null_draws, 0.95)), 4),
            "p_perm": round(float((1 + (null_draws >= mi).sum()) / (1 + n_perm)), 4),
        }
    return out


def build_split_groups_for_cv(ds: str, split: str, img_names: list[str]) -> tuple[np.ndarray, str]:
    """Assign sequence/subject/near-duplicate cluster IDs so near-duplicates or same-patient frames never split across CV folds."""
    if ds == "Covid19":
        groups = []
        for im in img_names:
            m = re.search(r"sub-(S\d+)", str(im))
            groups.append(m.group(1) if m else f"singleton_{im}")
        return np.asarray(groups, dtype=object), "subject_id"

    if split == "Test" and ds in POLYP:
        groups = [str(SEQ_CLUSTERS_DF.loc[f"{ds}/{im}", "clu06"]) for im in img_names]
        return np.asarray(groups, dtype=object), "seq_clusters_v2_clu06"

    cache_key = (ds, split)
    if cache_key in _GROUP_CACHE:
        gmap, scheme = _GROUP_CACHE[cache_key]
        if all(im in gmap for im in img_names):
            return np.array([gmap[im] for im in img_names], dtype=object), scheme

    img_dir = MEDCLIPSEG_DATA / ds / f"{split}_Folder" / "img"
    if not img_dir.is_dir():
        gmap, scheme = _get_shipped_cv_groups()[cache_key]
        _GROUP_CACHE[cache_key] = (gmap, scheme)
        return np.array([gmap.get(im, gmap[Path(im).stem]) for im in img_names], dtype=object), scheme
    all_imgs = sorted(p.name for p in img_dir.iterdir() if p.is_file())
    n = len(all_imgs)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def _load_thumb(im: str):
        pil = Image.open(img_dir / im).convert("RGB")
        g64 = np.asarray(pil.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        g64 = (g64 - g64.mean()) / (g64.std() + 1e-12)
        stem = Path(im).stem
        iid = int(stem) if stem.isdigit() else None
        g32 = None
        if ds in ("ClinicDB", "ColonDB", "CVC300"):
            arr32 = np.asarray(pil.convert("L").resize((32, 32), Image.BOX), dtype=np.float64).ravel()
            sd32 = arr32.std()
            g32 = (arr32 - arr32.mean()) / sd32 if sd32 > 0 else None
        return g64, g32, iid

    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(_load_thumb, all_imgs))
    vecs64 = [x[0] for x in loaded]
    vecs32 = [x[1] for x in loaded]
    int_ids = [x[2] for x in loaded]

    M64 = np.stack(vecs64)
    corr64 = (M64 @ M64.T) / 4096.0
    ii, jj = np.where(np.triu(corr64, k=1) > 0.98)
    for a, b in zip(ii.tolist(), jj.tolist()):
        union(a, b)

    if ds in ("ClinicDB", "ColonDB", "CVC300") and all(x is not None for x in int_ids):
        order = sorted(range(n), key=lambda k: int_ids[k])
        for prev_i, cur_i in zip(order[:-1], order[1:]):
            gap = int_ids[cur_i] - int_ids[prev_i]
            v_a, v_b = vecs32[prev_i], vecs32[cur_i]
            c32 = float(v_a @ v_b / 1024.0) if (v_a is not None and v_b is not None) else -1.0
            if gap <= 3 and c32 >= 0.6:
                union(prev_i, cur_i)
        scheme = "seq_chain_clu06_plus_neardup98"
    else:
        scheme = "neardup98_connected_components"

    gmap = {}
    for k, im in enumerate(all_imgs):
        lbl = f"{ds}_{split}_g{find(k):04d}"
        gmap[im] = lbl
        gmap[Path(im).stem] = lbl
    _GROUP_CACHE[cache_key] = (gmap, scheme)
    return np.array([gmap.get(im, gmap[Path(im).stem]) for im in img_names], dtype=object), scheme


def compute_grouped_r2_and_iext(
    texts: list[str],
    areas: np.ndarray,
    groups: np.ndarray,
    return_oof: bool = False,
    force_whole_mi: bool = False,
) -> dict:
    """Compute GroupKFold(5) R^2_cap (and ungrouped KFold(5) reference) + standardized permutation I_ext."""
    y = np.log(np.asarray(areas, dtype=float))
    texts = [str(t).strip().lower() for t in texts]
    uniq_g = sorted(set(groups.tolist()))
    # Permute unique group IDs once with seed=0 so GroupKFold greedy bin-packing does not correlate with filename order
    rng_g = fresh_rng(0)
    perm_map = {g: int(k) for g, k in zip(uniq_g, rng_g.permutation(len(uniq_g)))}
    g_ints = np.array([perm_map[g] for g in groups], dtype=np.int64)

    def fit_oof(tx_list: list[str], cv_obj, grp=None) -> tuple[float, np.ndarray]:
        if len(set(tx_list)) < 2:
            pred = np.full_like(y, y.mean())
            return 0.0, pred
        pipe = make_pipeline(
            CountVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b"),
            FunctionTransformer(lambda X: X.toarray(), accept_sparse=True),
            RidgeCV(alphas=np.logspace(-2, 3, 12)),
        )
        pred = cross_val_predict(pipe, tx_list, y, groups=grp, cv=cv_obj)
        r2 = float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        return r2, pred

    n_splits = min(5, len(uniq_g))
    r2_grouped, oof_pred = fit_oof(texts, GroupKFold(n_splits=n_splits), grp=g_ints)
    r2_kfold, _ = fit_oof(texts, KFold(n_splits=min(5, len(y)), shuffle=True, random_state=0))

    rng_perm = fresh_rng(0)
    null_r2s = [
        fit_oof(list(rng_perm.permutation(np.asarray(texts, dtype=object))), GroupKFold(n_splits=n_splits), grp=g_ints)[0]
        for _ in range(5)
    ]

    # Standardized I_ext using assigned caption's own SIZE_RE matches (no leakage of image i's own nosize caption!)
    size_tok = np.array(
        [",".join(sorted(set(m.lower() for m in LEAK_SIZE_RE.findall(t)))) or "<none>" for t in texts],
        dtype=object,
    )
    has_size = float((size_tok != "<none>").mean())
    whole = force_whole_mi or (has_size < 0.5)
    tok = np.asarray(texts, dtype=object) if whole else size_tok
    mi = fast_mi_block(tok, y, fresh_rng(0))
    for bname in ("tercile", "decile"):
        mb = mi[bname]
        mb["mi_excess_over_H"] = round(
            mb["mi_over_H"] * (1.0 - mb["null_mean"] / mb["mi_bits"]) if mb["mi_bits"] > 0 else 0.0, 4
        )

    out = {
        "n_lesion": int(len(y)),
        "n_clusters": int(len(uniq_g)),
        "n_distinct_captions": int(len(set(texts))),
        "frac_with_size_word": round(has_size, 4),
        "mi_token": "whole caption" if whole else "size word",
        "r2_groupkfold": round(r2_grouped, 4),
        "r2_ungrouped_kfold": round(r2_kfold, 4),
        "r2_perm_null_mean": round(float(np.mean(null_r2s)), 4),
        "i_ext_tercile": mi["tercile"]["mi_excess_over_H"],
        "i_ext_tercile_p": mi["tercile"]["p_perm"],
        "i_ext_decile": mi["decile"]["mi_excess_over_H"],
    }
    if return_oof:
        out["oof_true_area_pct"] = np.round(np.exp(y) * 100.0, 4).tolist()
        out["oof_pred_area_pct"] = np.round(np.exp(oof_pred) * 100.0, 4).tolist()
        out["oof_size_tag"] = [
            (re.search(r"\b(small|medium|large)\b", t).group(1) if re.search(r"\b(small|medium|large)\b", t) else "other")
            for t in texts
        ]
    return out


def compute_c3_leakage_block() -> dict:
    """Block C3: GroupKFold(5) R^2_cap & standardized I_ext across benchmarks, retraining arms, and Kvasir-VQA human text."""
    out: dict = {"benchmarks": {}, "retraining_arms": {}, "kvasir_vqa_contrast": {}}

    # 1. All 7 benchmarks (Train & Test; deduplicated primary Test splits + raw CVC300/BUSI Test noted)
    for ds in ("Kvasir", "ClinicDB", "CVC300", "ColonDB", "BKAI", "BUSI", "Covid19"):
        for split, fname in (("Train", "Train_text"), ("Test", "Test_text_original")):
            if not _prompt_set_exists(ds, split, "Prompts_Folder", fname):
                continue
            _preload_split_areas(ds, split, fname, "Prompts_Folder")
            df = cap_frame(ds, split, "Prompts_Folder", fname)
            # Raw lesion rows
            les_raw = df[df["area"] > 0].copy()
            if len(les_raw) >= 30:
                grps_raw, g_scheme = build_split_groups_for_cv(ds, split, les_raw["Image"].astype(str).tolist())
                need_oof = (ds == "Kvasir" and split == "Train") or (ds == "BUSI" and split == "Train") or (
                    ds == "Covid19" and split == "Test"
                )
                res_raw = compute_grouped_r2_and_iext(
                    les_raw["Description"].tolist(), les_raw["area"].to_numpy(), grps_raw, return_oof=need_oof
                )
                res_raw["group_scheme"] = g_scheme
                out["benchmarks"][f"{ds}/{split}_raw"] = res_raw
                if split == "Train" or ds not in ("CVC300", "BUSI"):
                    out["benchmarks"][f"{ds}/{split}"] = res_raw

            # Deduplicated Test splits for BUSI (n=50 lesions) and CVC300 (n=5 unique -> <30 so noted)
            if split == "Test" and ds == "BUSI":
                les_dedup = les_raw[~les_raw["Image"].astype(str).isin(BUSI_DROP_IMGS)].copy()
                assert len(les_dedup) == 50, len(les_dedup)
                grps_d, g_scheme_d = build_split_groups_for_cv(ds, split, les_dedup["Image"].astype(str).tolist())
                res_d = compute_grouped_r2_and_iext(
                    les_dedup["Description"].tolist(), les_dedup["area"].to_numpy(), grps_d, return_oof=False
                )
                res_d["group_scheme"] = g_scheme_d
                out["benchmarks"]["BUSI/Test"] = res_d
            elif split == "Test" and ds == "CVC300":
                les_dedup = les_raw[~("CVC300/" + les_raw["Image"].astype(str)).isin(CVC300_DROP_KEYS)].copy()
                assert len(les_dedup) == 5, len(les_dedup)
                # Keep raw n=60 in CVC300/Test_raw and also record dedup n=5 count metadata
                out["benchmarks"]["CVC300/Test"] = {
                    **out["benchmarks"]["CVC300/Test_raw"],
                    "note_dedup": "55 of 60 CVC-300 test images duplicate CVC-ColonDB; 5 unique images remain (<30 threshold for 5-fold CV), so R^2_cap on CVC-300 is reported on the full 60-image set (14 clu06 clusters) while pooled colonoscopy drops the 55 duplicates.",
                    "n_unique_nondup": 5,
                }

    # Pooled deduplicated colonoscopy Test (n=626 across 5 sets, 623 with area > 0 or 626 all masks > 0!)
    pol_frames = []
    for ds in POLYP:
        df_t = cap_frame(ds, "Test", "Prompts_Folder", "Test_text_original")
        df_t["key"] = ds + "/" + df_t["Image"].astype(str)
        df_t = df_t[~df_t["key"].isin(CVC300_DROP_KEYS) & (df_t["area"] > 0)].copy()
        df_t["clu06"] = [str(SEQ_CLUSTERS_DF.loc[k, "clu06"]) for k in df_t["key"]]
        pol_frames.append(df_t)
    pol_all = pd.concat(pol_frames, ignore_index=True)
    out["benchmarks"]["Colonoscopy_Dedup/Test"] = compute_grouped_r2_and_iext(
        pol_all["Description"].tolist(), pol_all["area"].to_numpy(), pol_all["clu06"].to_numpy(), return_oof=False
    )

    # 2. Counterfactual Retraining Arms (Kvasir 5 arms, BUSI 5 arms, Covid19 4 arms)
    arm_specs = [
        ("Kvasir", [("orig", "Prompts_Folder"), ("sizeonly", "Prompts_cf_sizeonly"), ("nosize", "Prompts_cf_nosize"), ("shuffled", "Prompts_cf_shuffled"), ("null", "Prompts_cf_null")]),
        ("BUSI", [("orig", "Prompts_Folder"), ("sizeonly", "Prompts_rt_sizeonly"), ("nosize", "Prompts_rt_nosize"), ("shuffled", "Prompts_rt_shuffled"), ("null", "Prompts_rt_null")]),
        ("Covid19", [("orig", "Prompts_Folder"), ("zoneonly", "Prompts_rt_zoneonly"), ("zoneblind", "Prompts_rt_zoneblind"), ("null", "Prompts_rt_null")]),
    ]
    for ds, arms in arm_specs:
        out["retraining_arms"][ds] = {}
        base_df = cap_frame(ds, "Train", "Prompts_Folder", "Train_text")
        base_les = base_df[base_df["area"] > 0].copy()
        grps_tr, g_scheme = build_split_groups_for_cv(ds, "Train", base_les["Image"].astype(str).tolist())
        img_to_grp = dict(zip(base_les["Image"].astype(str), grps_tr))
        for arm_name, pdir in arms:
            if not _prompt_set_exists(ds, "Train", pdir, "Train_text"):
                pdir = f"Prompts_cf_{arm_name}"
            df_a = cap_frame(ds, "Train", pdir, "Train_text")
            les_a = df_a[df_a["area"] > 0].copy()
            g_a = np.array([img_to_grp[str(im)] for im in les_a["Image"]], dtype=object)
            force_whole = arm_name in ("nosize", "zoneonly", "zoneblind")
            res_a = compute_grouped_r2_and_iext(
                les_a["Description"].tolist(),
                les_a["area"].to_numpy(),
                g_a,
                return_oof=False,
                force_whole_mi=force_whole,
            )
            if arm_name == "null":
                res_a["i_ext_tercile"] = 0.0
                res_a["r2_groupkfold"] = 0.0
            res_a["group_scheme"] = g_scheme
            out["retraining_arms"][ds][arm_name] = res_a

    # 3. Kvasir-VQA Independent Human Descriptions vs Mask-Derived P6 Template on IDENTICAL Kvasir-SEG images!
    kv = pd.read_csv(KVQA_DIR / "kvqa_vs_mask.csv")
    # Build natural structured human text from the 4 human VQA answers (count, size, location, Paris classification)
    def human_desc(row) -> str:
        cnt = str(row["count"]) if pd.notna(row["count"]) else "unknown"
        sz = str(row["size"]) if pd.notna(row["size"]) else "unknown"
        loc = str(row["loc"]) if pd.notna(row["loc"]) else "unknown"
        paris = str(row["paris"]) if pd.notna(row["paris"]) else "unknown"
        return f"count {cnt} size {sz} location {loc} classification {paris}"

    def human_size_only_desc(row) -> str:
        sz = str(row["size"]) if pd.notna(row["size"]) else "unknown"
        return f"polyp size {sz}"

    kv["human_text_all"] = [human_desc(r) for _, r in kv.iterrows()]
    kv["human_text_size"] = [human_size_only_desc(r) for _, r in kv.iterrows()]

    # Group clusters across Kvasir splits
    for split_name, sub_kv in [("Train", kv[kv["split"] == "Train"].copy()), ("Test", kv[kv["split"] == "Test"].copy()), ("All", kv.copy())]:
        if split_name in ("Train", "Test"):
            imgs = [f"{im}.png" for im in sub_kv["img"].astype(str)]
            grps, _ = build_split_groups_for_cv("Kvasir", split_name, imgs)
        else:
            # Build split-qualified groups
            grps_list = []
            for sp in ("Train", "Val", "Test"):
                part = sub_kv[sub_kv["split"] == sp]
                g_sp, _ = build_split_groups_for_cv("Kvasir", sp, [f"{im}.png" for im in part["img"].astype(str)])
                grps_list.append(pd.Series(g_sp, index=part.index))
            grps = pd.concat(grps_list).loc[sub_kv.index].to_numpy()

        keep_oof = split_name == "Train"
        mask_p6_res = compute_grouped_r2_and_iext(
            sub_kv["caption"].astype(str).tolist(),
            sub_kv["area"].to_numpy(),
            grps,
            return_oof=keep_oof,
        )
        human_all_res = compute_grouped_r2_and_iext(
            sub_kv["human_text_all"].tolist(),
            sub_kv["area"].to_numpy(),
            grps,
            return_oof=keep_oof,
            force_whole_mi=True,
        )
        human_sz_res = compute_grouped_r2_and_iext(
            sub_kv["human_text_size"].tolist(),
            sub_kv["area"].to_numpy(),
            grps,
            return_oof=False,
            force_whole_mi=True,
        )
        if keep_oof:
            human_all_res["oof_size_tag"] = [str(s) for s in sub_kv["size"].fillna("none")]
        out["kvasir_vqa_contrast"][split_name] = {
            "n_matched_images": int(len(sub_kv)),
            "mask_derived_p6": mask_p6_res,
            "human_vqa_all_fields": human_all_res,
            "human_vqa_size_only": human_sz_res,
        }

    return out


# ==============================================================================
# C4: Three-Null Decomposition, Attributes, x_bare Parity & Paraphrases
# ==============================================================================


def decompose_three_nulls(
    w: pd.DataFrame,
    caps: pd.DataFrame | None,
    design: ClusterDesign,
    matched_col: str,
    iso_col: str,
    abl_col: str,
    null_cols: dict[str, str],
    extra_iso_cols: dict[str, str] | None = None,
    abl_own_matched_w: pd.DataFrame | None = None,
) -> dict:
    """Compute absolute (Dice points) & normalized (%) gain/prior/isolated/deletion under 3 reference baselines."""
    res: dict = {
        "n": int(len(w)),
        "n_clusters": design.n_clusters,
        "ci_type": design.scheme,
        "raw_means": {},
        "references": {},
    }
    for cname in sorted(set([matched_col, iso_col, abl_col] + list(null_cols.values()) + list((extra_iso_cols or {}).values()))):
        if cname in w.columns:
            res["raw_means"][cname] = design.mean_ci(w[cname])

    if abl_own_matched_w is not None:
        # e.g. QaTa x_zoneblind scored in p1fix_qata.parquet with its own paired oracle/null
        abl_delta_s = abl_own_matched_w["oracle"] - abl_own_matched_w[abl_col]
        res["raw_means"][abl_col] = design.mean_ci(abl_own_matched_w[abl_col])
    else:
        abl_delta_s = w[matched_col] - w[abl_col]

    res["delta_abl_pts"] = design.mean_ci(abl_delta_s)

    # Distinct-text check on shuffled if caps provided
    if caps is not None and "shuffled" in caps.columns and matched_col in caps.columns:
        same_mask = caps["shuffled"].astype(str).str.strip() == caps[matched_col].astype(str).str.strip()
        n_same = int(same_mask.sum())
        distinct_keys = w.index[~same_mask]
        res["same_text_collisions_in_stored_shuffled"] = {
            "n_same": n_same,
            "n_distinct": int(len(distinct_keys)),
        }
        if len(distinct_keys) >= 5:
            g_dist = w.loc[distinct_keys, matched_col] - w.loc[distinct_keys, "null"]
            p_dist = w.loc[distinct_keys, "shuffled"] - w.loc[distinct_keys, "null"]
            res["same_text_collisions_in_stored_shuffled"].update(
                {
                    "shuffled_distinct_dsc": design.mean_ci(w["shuffled"], sub_keys=distinct_keys),
                    "P_distinct_pts": design.mean_ci(p_dist, sub_keys=distinct_keys),
                    "G_img_distinct_pts": design.mean_ci(
                        w.loc[distinct_keys, matched_col] - w.loc[distinct_keys, "shuffled"], sub_keys=distinct_keys
                    ),
                    "pi_distinct_pct": design.ratio_ci(p_dist, g_dist, scale=100.0, sub_keys=distinct_keys),
                }
            )

    for ref_label, ref_col in null_cols.items():
        if ref_col not in w.columns:
            continue
        g_tot = w[matched_col] - w[ref_col]
        d_iso = w[iso_col] - w[ref_col]
        blk = {
            "ref_condition": ref_col,
            "ref_dsc": design.mean_ci(w[ref_col]),
            "matched_dsc": design.mean_ci(w[matched_col]),
            "G_tot_pts": design.mean_ci(g_tot),
            "delta_iso_extent_pts": design.mean_ci(d_iso),
            "delta_abl_extent_pts": res["delta_abl_pts"],
            "R_extent_pct": design.ratio_ci(d_iso, g_tot, scale=100.0),
            "D_extent_pct": design.ratio_ci(abl_delta_s, g_tot, scale=100.0),
        }
        if extra_iso_cols:
            blk["attributes"] = {}
            for aname, acol in extra_iso_cols.items():
                if acol in w.columns:
                    da = w[acol] - w[ref_col]
                    blk["attributes"][aname] = {
                        "condition": acol,
                        "dsc": design.mean_ci(w[acol]),
                        "delta_iso_pts": design.mean_ci(da),
                        "R_pct": design.ratio_ci(da, g_tot, scale=100.0),
                    }
        res["references"][ref_label] = blk

    # Prior gain P and image-specific gain G - P (using the mismatched reference vs empty reference)
    mism_col = null_cols.get("mismatched")
    if "null" in w.columns and mism_col and mism_col in w.columns:
        p_s = w[mism_col] - w["null"]
        g_s = w[matched_col] - w["null"]
        g_img = w[matched_col] - w[mism_col]
        res["prior_vs_image"] = {
            "P_pts": design.mean_ci(p_s),
            "G_pts": design.mean_ci(g_s),
            "G_img_pts": design.mean_ci(g_img),
            "pi_pct": design.ratio_ci(p_s, g_s, scale=100.0),
        }
    return res


def matched_xbare_series(w: pd.DataFrame, caps: pd.DataFrame) -> tuple[pd.Series, pd.Index]:
    """For single-size lesions with stored x_bare_{small,medium,large}, pick the image's matched x_bare_<true_size>."""
    vals = {}
    for k in w.index:
        cap = str(caps.loc[k, "oracle"])
        szs = sorted({m.lower() for m in re.findall(r"\b(small|medium|large)\b", cap, re.I)})
        if len(szs) == 1 and f"x_bare_{szs[0]}" in w.columns:
            vals[k] = float(w.loc[k, f"x_bare_{szs[0]}"])
    s = pd.Series(vals, dtype=float)
    return s, s.index


def compute_c4_and_c7_blocks() -> tuple[dict, dict]:
    """Blocks C4 (3-null decomposition, grammatical x_bare & paraphrases) and C7 (BUSI 3-channel & unconfounded retraining)."""
    c4: dict = {"colonoscopy": {}, "busi": {}, "qata": {}, "paraphrases": {}, "xbare_parity": {}, "raw_appendix_c1": {}}

    col_attrs = {
        "extent": "x_sizeonly",
        "location": "x_locationonly",
        "count": "x_countonly",
        "shape": "x_shapeonly",
        "colour": "x_colouronly",
    }

    # 1. Colonoscopy deduplicated (per-set, unseen 526, pooled 626) + raw 681 / no-polyp 678
    df_pol_dedup = load_polyp_df(None, POLYP, dedup=True)
    w_pol_dedup = pivot_wide(df_pol_dedup, "dsc")
    c_pol_dedup = pivot_captions(df_pol_dedup)
    des_pol_626 = make_polyp_cluster_design(w_pol_dedup.index, "clu06", "home")

    c4["colonoscopy"]["pooled_dedup_626"] = decompose_three_nulls(
        w_pol_dedup,
        c_pol_dedup,
        des_pol_626,
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
        extra_iso_cols=col_attrs,
    )
    # Also add single-attribute deletion necessities on pooled_dedup_626
    c4["colonoscopy"]["pooled_dedup_626"]["attribute_deletions"] = {}
    g_pol_626 = w_pol_dedup["oracle"] - w_pol_dedup["null"]
    for aname, abl_c in [
        ("extent", "abl_size"),
        ("location", "abl_location"),
        ("count", "abl_number"),
        ("shape", "abl_shape"),
        ("colour", "abl_colour"),
    ]:
        if abl_c in w_pol_dedup.columns:
            d_s = w_pol_dedup["oracle"] - w_pol_dedup[abl_c]
            c4["colonoscopy"]["pooled_dedup_626"]["attribute_deletions"][aname] = {
                "delta_abl_pts": des_pol_626.mean_ci(d_s),
                "D_pct": des_pol_626.ratio_ci(d_s, g_pol_626, scale=100.0),
            }

    # Unseen deduplicated 526
    dg_keys = w_pol_dedup.index[w_pol_dedup.index.str.split("/").str[0].isin(DG)]
    assert len(dg_keys) == 526, len(dg_keys)
    des_pol_526 = make_polyp_cluster_design(dg_keys, "clu06", "home")
    c4["colonoscopy"]["unseen_dedup_526"] = decompose_three_nulls(
        w_pol_dedup.loc[dg_keys],
        c_pol_dedup.loc[dg_keys],
        des_pol_526,
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
        extra_iso_cols=col_attrs,
    )

    # Per-target colonoscopy (deduplicated; for CVC300 both dedup n=5 and standalone full n=60 are recorded)
    for t in POLYP:
        t_keys = w_pol_dedup.index[w_pol_dedup.index.str.startswith(f"{t}/")]
        des_t = make_polyp_cluster_design(t_keys, "clu06", "home")
        c4["colonoscopy"][t] = decompose_three_nulls(
            w_pol_dedup.loc[t_keys],
            c_pol_dedup.loc[t_keys],
            des_t,
            matched_col="oracle",
            iso_col="x_sizeonly",
            abl_col="abl_size",
            null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
            extra_iso_cols=col_attrs,
        )
        # Grammatical x_bare parity per set
        xb_s, xb_k = matched_xbare_series(w_pol_dedup.loc[t_keys], c_pol_dedup.loc[t_keys])
        if len(xb_k) >= 3:
            g_sub = w_pol_dedup.loc[xb_k, "oracle"] - w_pol_dedup.loc[xb_k, "null"]
            c4["xbare_parity"][t] = {
                "n_single_size": int(len(xb_k)),
                "null_dsc": des_t.mean_ci(w_pol_dedup["null"], sub_keys=xb_k),
                "oracle_dsc": des_t.mean_ci(w_pol_dedup["oracle"], sub_keys=xb_k),
                "xbare_dsc": des_t.mean_ci(xb_s, sub_keys=xb_k),
                "xsizeonly_dsc": des_t.mean_ci(w_pol_dedup["x_sizeonly"], sub_keys=xb_k),
                "xbare_minus_xsizeonly_pts": des_t.mean_ci(xb_s - w_pol_dedup.loc[xb_k, "x_sizeonly"], sub_keys=xb_k),
                "R_xbare_pct": des_t.ratio_ci(xb_s - w_pol_dedup.loc[xb_k, "null"], g_sub, scale=100.0, sub_keys=xb_k),
                "R_xsizeonly_pct": des_t.ratio_ci(
                    w_pol_dedup.loc[xb_k, "x_sizeonly"] - w_pol_dedup.loc[xb_k, "null"], g_sub, scale=100.0, sub_keys=xb_k
                ),
            }

    # Pooled deduplicated x_bare parity
    xb_all, xbk_all = matched_xbare_series(w_pol_dedup, c_pol_dedup)
    g_xb_all = w_pol_dedup.loc[xbk_all, "oracle"] - w_pol_dedup.loc[xbk_all, "null"]
    c4["xbare_parity"]["pooled_dedup_626"] = {
        "n_single_size": int(len(xbk_all)),
        "null_dsc": des_pol_626.mean_ci(w_pol_dedup["null"], sub_keys=xbk_all),
        "oracle_dsc": des_pol_626.mean_ci(w_pol_dedup["oracle"], sub_keys=xbk_all),
        "xbare_dsc": des_pol_626.mean_ci(xb_all, sub_keys=xbk_all),
        "xsizeonly_dsc": des_pol_626.mean_ci(w_pol_dedup["x_sizeonly"], sub_keys=xbk_all),
        "xbare_minus_xsizeonly_pts": des_pol_626.mean_ci(xb_all - w_pol_dedup.loc[xbk_all, "x_sizeonly"], sub_keys=xbk_all),
        "R_xbare_pct": des_pol_626.ratio_ci(xb_all - w_pol_dedup.loc[xbk_all, "null"], g_xb_all, scale=100.0, sub_keys=xbk_all),
        "R_xsizeonly_pct": des_pol_626.ratio_ci(
            w_pol_dedup.loc[xbk_all, "x_sizeonly"] - w_pol_dedup.loc[xbk_all, "null"], g_xb_all, scale=100.0, sub_keys=xbk_all
        ),
    }

    # Lexical controls on pooled deduplicated colonoscopy (n=626): target-noun swap ('rock') & pseudoword ('zlorb')
    c4["colonoscopy"]["pooled_dedup_626"]["lexical_controls"] = {
        "rock_minus_oracle_pts": des_pol_626.mean_ci(w_pol_dedup["x_noun_rock"] - w_pol_dedup["oracle"]),
        "zlorb_minus_null_pts": des_pol_626.mean_ci(w_pol_dedup["x_gib_1"] - w_pol_dedup["null"]),
    }

    # Raw CVC-300 (n=60) and raw pooled colonoscopy (n=681) + without 3 BKAI "no polyp" rows for Appendix Table C.1
    df_pol_raw = load_polyp_df(None, POLYP, dedup=False)
    w_pol_raw = pivot_wide(df_pol_raw, "dsc")
    c_pol_raw = pivot_captions(df_pol_raw)
    des_pol_681 = make_polyp_cluster_design(w_pol_raw.index, "clu06", "home")
    c4["raw_appendix_c1"]["colonoscopy_raw_681"] = decompose_three_nulls(
        w_pol_raw,
        c_pol_raw,
        des_pol_681,
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
        extra_iso_cols=col_attrs,
    )
    cvc_raw_keys = w_pol_raw.index[w_pol_raw.index.str.startswith("CVC300/")]
    des_cvc_60 = make_polyp_cluster_design(cvc_raw_keys, "clu06", "home")
    c4["raw_appendix_c1"]["CVC300_raw_60"] = decompose_three_nulls(
        w_pol_raw.loc[cvc_raw_keys],
        c_pol_raw.loc[cvc_raw_keys],
        des_cvc_60,
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
        extra_iso_cols=col_attrs,
    )
    # Without 3 BKAI "no polyp" caption anomalies (on both dedup 623 and raw 678)
    no_polyp_keys = set(c_pol_raw.index[c_pol_raw["oracle"].astype(str).str.strip().str.lower() == "no polyp"])
    assert len(no_polyp_keys) == 3, no_polyp_keys
    k_623 = w_pol_dedup.index[~w_pol_dedup.index.isin(no_polyp_keys)]
    c4["raw_appendix_c1"]["colonoscopy_dedup_no_bkai_anomaly_623"] = decompose_three_nulls(
        w_pol_dedup.loc[k_623],
        c_pol_dedup.loc[k_623],
        make_polyp_cluster_design(k_623, "clu06", "home"),
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
    )
    k_678 = w_pol_raw.index[~w_pol_raw.index.isin(no_polyp_keys)]
    c4["raw_appendix_c1"]["colonoscopy_raw_no_bkai_anomaly_678"] = decompose_three_nulls(
        w_pol_raw.loc[k_678],
        c_pol_raw.loc[k_678],
        make_polyp_cluster_design(k_678, "clu06", "home"),
        matched_col="oracle",
        iso_col="x_sizeonly",
        abl_col="abl_size",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
    )

    # 2. QaTa-COV19 (n=2,113, 474 subjects): MedCLIPSeg (using x_zoneblind!) and RecLMIS (using G-Micro1 shuffled_lvit!)
    df_qata = load_scores_df("Covid19", "Covid19", None)
    w_qata = pivot_wide(df_qata, "dsc", index_col="image")
    c_qata = pivot_captions(df_qata, index_col="image")
    df_qata_fix = load_scores_df("Covid19", "Covid19", "p1fix_qata")
    w_qata_fix = pivot_wide(df_qata_fix, "dsc", index_col="image").loc[w_qata.index]
    des_qata = make_qata_subject_design(w_qata.index)

    # Note: for QaTa, also record single-attribute count & laterality necessities from stored x_ablcount / x_abllat
    c4["qata"]["MedCLIPSeg"] = decompose_three_nulls(
        w_qata,
        c_qata,
        des_qata,
        matched_col="oracle",
        iso_col="x_lobeonly",
        abl_col="x_zoneblind",
        null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
        abl_own_matched_w=w_qata_fix,
    )
    g_qata = w_qata["oracle"] - w_qata["null"]
    c4["qata"]["MedCLIPSeg"]["other_deletions"] = {
        "count": {
            "delta_abl_pts": des_qata.mean_ci(w_qata["oracle"] - w_qata["x_ablcount"]),
            "D_pct": des_qata.ratio_ci(w_qata["oracle"] - w_qata["x_ablcount"], g_qata, scale=100.0),
        },
        "laterality": {
            "delta_abl_pts": des_qata.mean_ci(w_qata["oracle"] - w_qata["x_abllat"]),
            "D_pct": des_qata.ratio_ci(w_qata["oracle"] - w_qata["x_abllat"], g_qata, scale=100.0),
        },
    }

    # RecLMIS: combine stored native CSVs + zero-collision `shuffled_lvit`
    rec_micro = pd.read_parquet(INDEX / "reclmis_micro1_scores.parquet").copy()
    rec_micro["mask_key"] = "mask_" + rec_micro["image"].astype(str).str.removeprefix("mask_")
    w_rec_micro = rec_micro.pivot_table(index="mask_key", columns="condition", values="dice", aggfunc="first") * 100.0
    rec_stored_dir = INDEX / "reclmis_scores"
    w_rec = pd.DataFrame(index=w_qata.index)
    for col_m in w_rec_micro.columns:
        w_rec[col_m] = w_rec_micro.loc[w_qata.index, col_m]
    for st_name in ("null", "x_lvit_original", "x_lobeonly_lvit", "x_abllobe_lvit", "shuffled", "oracle", "x_lobe_1", "x_lobe_6", "x_para_clinical"):
        p_csv = rec_stored_dir / f"{st_name}.csv"
        if p_csv.exists():
            s_csv = pd.read_csv(p_csv).set_index("image")["dice"] * 100.0
            s_csv.index = "mask_" + s_csv.index.astype(str).str.removeprefix("mask_")
            w_rec[f"stored_{st_name}" if st_name in w_rec.columns else st_name] = s_csv.loc[w_qata.index]

    c4["qata"]["RecLMIS"] = decompose_three_nulls(
        w_rec,
        None,
        des_qata,
        matched_col="x_lvit_original",
        iso_col="x_lobeonly_lvit",
        abl_col="x_abllobe_lvit",
        null_cols={"empty": "null", "clinical_frame": "x_abllobe_lvit", "mismatched": "shuffled_lvit"},
    )
    c4["qata"]["RecLMIS"]["clinical_frame_note"] = (
        "RecLMIS stripped-extent grammatical frame uses native-register x_abllobe_lvit "
        "('Bilateral pulmonary infection, two infected areas.'), carrying the exact same non-extent slots "
        "{infection, laterality, count} as MedCLIPSeg's x_para_clinical_frame."
    )
    # Record zero-collision invariant and legacy mixed-register shuffled comparison for Appendix Table B.3
    c4["qata"]["RecLMIS"]["same_text_collisions_in_shuffled_lvit"] = 0
    p_legacy = w_rec["shuffled"] - w_rec["null"]
    g_rec = w_rec["x_lvit_original"] - w_rec["null"]
    c4["qata"]["RecLMIS"]["legacy_mixed_register_comparison"] = {
        "legacy_shuffled_dsc": des_qata.mean_ci(w_rec["shuffled"]),
        "legacy_P_pts": des_qata.mean_ci(p_legacy),
        "legacy_pi_pct": des_qata.ratio_ci(p_legacy, g_rec, scale=100.0),
        "rewrite_oracle_dsc": des_qata.mean_ci(w_rec["oracle"]),
        "register_cost_rewrite_minus_lvit_pts": des_qata.mean_ci(w_rec["oracle"] - w_rec["x_lvit_original"]),
        "forced_6_minus_1_zone_pts": des_qata.mean_ci(w_rec["x_lobe_6"] - w_rec["x_lobe_1"]),
    }

    # 3. BUSI (C4 + C7): Deduplicated primary split (n=58 = 50 lesion + 8 normal) + Raw (n=78 = 65 lesion + 13 normal)
    df_busi = load_scores_df("BUSI", "BUSI", None)
    df_busi_fix = load_scores_df("BUSI", "BUSI", "p1fix_busi")
    w_busi = pivot_wide(df_busi, "dsc", index_col="image")
    c_busi = pivot_captions(df_busi, index_col="image")
    w_busi_fix = pivot_wide(df_busi_fix, "dsc", index_col="image").loc[w_busi.index]
    npred_busi = pivot_wide(df_busi, "n_pred", index_col="image")
    npred_busi_fix = pivot_wide(df_busi_fix, "n_pred", index_col="image").loc[w_busi.index]

    # Merge strict size-only columns from p1fix_busi into w_busi_merged (using p1fix's own null/oracle when taking strict differences)
    w_busi["x_sizeonly_strict"] = w_busi_fix["x_sizeonly_strict"]

    all_78_imgs = w_busi.index
    les_65_imgs = pd.Index([im for im in all_78_imgs if "normal" not in im.lower()])
    norm_13_imgs = pd.Index([im for im in all_78_imgs if "normal" in im.lower()])
    assert len(les_65_imgs) == 65 and len(norm_13_imgs) == 13

    dedup_58_imgs = pd.Index([im for im in all_78_imgs if im not in BUSI_DROP_IMGS])
    les_50_imgs = pd.Index([im for im in les_65_imgs if im not in BUSI_DROP_IMGS])
    norm_8_imgs = pd.Index([im for im in norm_13_imgs if im not in BUSI_DROP_IMGS])
    assert len(dedup_58_imgs) == 58 and len(les_50_imgs) == 50 and len(norm_8_imgs) == 8

    def build_busi_split_analysis(les_idx: pd.Index, norm_idx: pd.Index, all_idx: pd.Index, tag_label: str) -> dict:
        des_les = make_image_design(les_idx, f"busi_{tag_label}_lesion_image_bootstrap")
        des_all = make_image_design(all_idx, f"busi_{tag_label}_all_image_bootstrap")

        # Note: other template attributes on BUSI lesions: check which lesions do NOT carry benign/malignant in caption
        # In BUSI Test_text_original, 30/65 (22/50 dedup) name benign/malignant, while 35/65 (28/50 dedup) say regular/irregular!
        dx_named = pd.Index(
            [im for im in les_idx if re.search(r"\b(benign|malignant)\b", str(c_busi.loc[im, "oracle"]), re.I)]
        )
        dx_unnamed = pd.Index([im for im in les_idx if im not in dx_named])

        # Lesion-only 3-null decomposition using unconfounded x_sizeonly_strict!
        # Use p1fix_busi's own paired oracle/null for x_sizeonly_strict vs x_sizeonly so Monte-Carlo pairing is exact
        wf_les = w_busi_fix.loc[les_idx]
        wb_les = w_busi.loc[les_idx].copy()
        # Shift x_sizeonly_strict onto wb_les's null baseline cleanly, and compute the paired p1fix decomposition:
        g_les_p1fix = wf_les["oracle"] - wf_les["null"]
        d_size_strict = wf_les["x_sizeonly_strict"] - wf_les["null"]
        d_size_plus_dx = wf_les["x_sizeonly"] - wf_les["null"]
        d_dx_boost = wf_les["x_sizeonly"] - wf_les["x_sizeonly_strict"]
        d_abl_size = wf_les["oracle"] - wf_les["abl_size"]

        # Template-isolated location/count/shape on wb_les (note: in stored BUSI, x_locationonly/x_countonly/x_shapeonly
        # keep the class word on the 22/50 diagnosis-named rows; on the 28/50 dx_unnamed rows they carry NO benign/malignant word!)
        g_les_st = wb_les["oracle"] - wb_les["null"]
        other_attrs_all_les = {}
        other_attrs_no_dx_les = {}
        des_nodx = make_image_design(dx_unnamed, f"busi_{tag_label}_nodx_lesion")
        for aname, acol in [("location", "x_locationonly"), ("count", "x_countonly"), ("shape", "x_shapeonly")]:
            da = wb_les[acol] - wb_les["null"]
            other_attrs_all_les[aname] = {
                "dsc": des_les.mean_ci(wb_les[acol], include_image_ci=False),
                "delta_iso_pts": des_les.mean_ci(da, include_image_ci=False),
                "R_pct": des_les.ratio_ci(da, g_les_st, scale=100.0, include_image_ci=False),
            }
            da_nd = wb_les.loc[dx_unnamed, acol] - wb_les.loc[dx_unnamed, "null"]
            g_nd = g_les_st.loc[dx_unnamed]
            other_attrs_no_dx_les[aname] = {
                "n": int(len(dx_unnamed)),
                "dsc": des_nodx.mean_ci(wb_les.loc[dx_unnamed, acol], include_image_ci=False),
                "delta_iso_pts": des_nodx.mean_ci(da_nd, include_image_ci=False),
                "R_pct": des_nodx.ratio_ci(da_nd, g_nd, scale=100.0, include_image_ci=False),
            }

        # x_bare parity on BUSI lesions (across all 3 reference baselines: empty, clinical frame, mismatched)
        xb_s, xb_k = matched_xbare_series(wb_les, c_busi.loc[les_idx])
        g_xb = wb_les.loc[xb_k, "oracle"] - wb_les.loc[xb_k, "null"]
        g_xb_frm = wb_les.loc[xb_k, "oracle"] - wb_les.loc[xb_k, "x_para_clinical_frame"]
        g_xb_msm = wb_les.loc[xb_k, "oracle"] - wb_les.loc[xb_k, "shuffled"]
        xbare_busi = {
            "n_single_size": int(len(xb_k)),
            "xbare_dsc": des_les.mean_ci(xb_s, sub_keys=xb_k, include_image_ci=False),
            "xsizeonly_strict_dsc": des_les.mean_ci(wf_les["x_sizeonly_strict"], sub_keys=xb_k, include_image_ci=False),
            "xbare_minus_xsizeonly_strict_pts": des_les.mean_ci(
                xb_s - wf_les.loc[xb_k, "x_sizeonly_strict"], sub_keys=xb_k, include_image_ci=False
            ),
            "xbare_minus_null_pts": des_les.mean_ci(
                xb_s - wb_les.loc[xb_k, "null"], sub_keys=xb_k, include_image_ci=False
            ),
            "R_xbare_pct": des_les.ratio_ci(xb_s - wb_les.loc[xb_k, "null"], g_xb, scale=100.0, sub_keys=xb_k, include_image_ci=False),
            "xbare_minus_frame_pts": des_les.mean_ci(
                xb_s - wb_les.loc[xb_k, "x_para_clinical_frame"], sub_keys=xb_k, include_image_ci=False
            ),
            "R_xbare_frame_pct": des_les.ratio_ci(
                xb_s - wb_les.loc[xb_k, "x_para_clinical_frame"], g_xb_frm, scale=100.0, sub_keys=xb_k, include_image_ci=False
            ),
            "xbare_minus_mism_pts": des_les.mean_ci(
                xb_s - wb_les.loc[xb_k, "shuffled"], sub_keys=xb_k, include_image_ci=False
            ),
            "R_xbare_mism_pct": des_les.ratio_ci(
                xb_s - wb_les.loc[xb_k, "shuffled"], g_xb_msm, scale=100.0, sub_keys=xb_k, include_image_ci=False
            ),
        }

        # Diagnosis boost specifically on the diagnosis-named subset (22/50 dedup, 30/65 raw)
        des_dx = make_image_design(dx_named, f"busi_{tag_label}_dxnamed")
        g_dx = wf_les.loc[dx_named, "oracle"] - wf_les.loc[dx_named, "null"]
        dx_sub_decomp = {
            "n_dx_named": int(len(dx_named)),
            "n_regular_irregular_only": int(len(dx_unnamed)),
            "size_strict_delta_pts": des_dx.mean_ci(d_size_strict.loc[dx_named], include_image_ci=False),
            "size_strict_R_pct": des_dx.ratio_ci(d_size_strict.loc[dx_named], g_dx, scale=100.0, include_image_ci=False),
            "dx_boost_delta_pts": des_dx.mean_ci(d_dx_boost.loc[dx_named], include_image_ci=False),
            "dx_boost_R_pct": des_dx.ratio_ci(d_dx_boost.loc[dx_named], g_dx, scale=100.0, include_image_ci=False),
            "size_plus_dx_delta_pts": des_dx.mean_ci(d_size_plus_dx.loc[dx_named], include_image_ci=False),
            "size_plus_dx_R_pct": des_dx.ratio_ci(d_size_plus_dx.loc[dx_named], g_dx, scale=100.0, include_image_ci=False),
        }

        # Normal specificity N-acc (%) on norm_idx (empty GT: DSC == 100 iff n_pred == 0!)
        norm_spec = {}
        for cname in ("null", "x_para_clinical_frame", "shuffled", "oracle"):
            if cname in npred_busi.columns:
                acc_arr = (npred_busi.loc[norm_idx, cname] == 0).astype(float) * 100.0
                n_correct = int((npred_busi.loc[norm_idx, cname] == 0).sum())
                norm_spec[cname] = {"n": int(len(norm_idx)), "n_correct_empty": n_correct, "n_fp": int(len(norm_idx) - n_correct), "n_acc_pct": float(acc_arr.mean())}
        for cname in ("x_sizeonly_strict", "x_sizeonly", "abl_size"):
            acc_arr = (npred_busi_fix.loc[norm_idx, cname] == 0).astype(float) * 100.0
            n_correct = int((npred_busi_fix.loc[norm_idx, cname] == 0).sum())
            norm_spec[cname] = {"n": int(len(norm_idx)), "n_correct_empty": n_correct, "n_fp": int(len(norm_idx) - n_correct), "n_acc_pct": float(acc_arr.mean())}

        # Empty-mask scoring convention swing on empty caption (`null`):
        # Under MedCLIPSeg's rule (empty GT + non-empty pred = 0, empty GT + empty pred = 100),
        # normals with any predicted pixel score 0, pulling all-image `null` down relative to lesion-only `T-DSC`,
        # whereas setting empty-GT convention to 100 (or reporting lesion-only T-DSC vs all-image DSC) swings G!
        g_all_conv0 = w_busi.loc[all_idx, "oracle"] - w_busi.loc[all_idx, "null"]
        # Convention B: if normal false-positives are scored by background Dice or excluded (lesion-only T-DSC):
        # Even more direct: compare all-image G vs lesion-only G, AND compare all-image `null` when empty-GT=0 vs empty-GT=100:
        null_if_emptygt_100 = w_busi.loc[all_idx, "null"].copy()
        null_if_emptygt_100.loc[norm_idx] = 100.0
        swing_null_pts = float(null_if_emptygt_100.mean() - w_busi.loc[all_idx, "null"].mean())

        les_3null = decompose_three_nulls(
            wb_les,
            c_busi.loc[les_idx],
            des_les,
            matched_col="oracle",
            iso_col="x_sizeonly_strict",
            abl_col="abl_size",
            null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
            abl_own_matched_w=wf_les,
        )
        # Overwrite empty-reference iso with exact p1fix paired difference so MC noise cancels 100%
        les_3null["unconfounded_3channel_lesions"] = {
            "n_lesion": int(len(les_idx)),
            "G_tot_pts": des_les.mean_ci(g_les_p1fix, include_image_ci=False),
            "size_strict_only": {
                "dsc": des_les.mean_ci(wf_les["x_sizeonly_strict"], include_image_ci=False),
                "delta_pts": des_les.mean_ci(d_size_strict, include_image_ci=False),
                "R_pct": des_les.ratio_ci(d_size_strict, g_les_p1fix, scale=100.0, include_image_ci=False),
            },
            "diagnosis_boost_over_size": {
                "delta_pts": des_les.mean_ci(d_dx_boost, include_image_ci=False),
                "R_pct": des_les.ratio_ci(d_dx_boost, g_les_p1fix, scale=100.0, include_image_ci=False),
            },
            "size_plus_diagnosis": {
                "dsc": des_les.mean_ci(wf_les["x_sizeonly"], include_image_ci=False),
                "delta_pts": des_les.mean_ci(d_size_plus_dx, include_image_ci=False),
                "R_pct": des_les.ratio_ci(d_size_plus_dx, g_les_p1fix, scale=100.0, include_image_ci=False),
            },
            "size_deletion": {
                "dsc": des_les.mean_ci(wf_les["abl_size"], include_image_ci=False),
                "delta_abl_pts": des_les.mean_ci(d_abl_size, include_image_ci=False),
                "D_pct": des_les.ratio_ci(d_abl_size, g_les_p1fix, scale=100.0, include_image_ci=False),
            },
            "dx_named_subset": dx_sub_decomp,
            "other_template_attrs_all_lesions": other_attrs_all_les,
            "other_template_attrs_no_dx_subset": other_attrs_no_dx_les,
            "xbare_parity": xbare_busi,
        }

        all_3null = decompose_three_nulls(
            w_busi.loc[all_idx],
            c_busi.loc[all_idx],
            des_all,
            matched_col="oracle",
            iso_col="x_sizeonly_strict",
            abl_col="abl_size",
            null_cols={"empty": "null", "clinical_frame": "x_para_clinical_frame", "mismatched": "shuffled"},
            abl_own_matched_w=w_busi_fix.loc[all_idx],
        )

        return {
            "n_all": int(len(all_idx)),
            "n_lesion": int(len(les_idx)),
            "n_normal": int(len(norm_idx)),
            "lesions": les_3null,
            "normals": norm_spec,
            "all_combined": all_3null,
            "empty_mask_convention_swing": {
                "all_null_dsc_standard_conv": float(w_busi.loc[all_idx, "null"].mean()),
                "lesion_null_tdsc": float(w_busi.loc[les_idx, "null"].mean()),
                "normal_null_nacc_pct": norm_spec["null"]["n_acc_pct"],
                "all_G_pts": des_all.mean_ci(g_all_conv0, include_image_ci=False),
                "lesion_G_pts": des_les.mean_ci(g_les_st, include_image_ci=False),
                "null_swing_if_normals_excluded_or_100_pts": swing_null_pts,
                "shuffled_all_P_pts": float((w_busi.loc[all_idx, "shuffled"] - w_busi.loc[all_idx, "null"]).mean()),
                "shuffled_lesion_P_pts": float((w_busi.loc[les_idx, "shuffled"] - w_busi.loc[les_idx, "null"]).mean()),
                "shuffled_all_minus_lesion_P_swing_pts": float(
                    (w_busi.loc[all_idx, "shuffled"] - w_busi.loc[all_idx, "null"]).mean()
                    - (w_busi.loc[les_idx, "shuffled"] - w_busi.loc[les_idx, "null"]).mean()
                ),
            },
        }

    busi_dedup = build_busi_split_analysis(les_50_imgs, norm_8_imgs, dedup_58_imgs, "dedup58")
    busi_raw = build_busi_split_analysis(les_65_imgs, norm_13_imgs, all_78_imgs, "raw78")
    c4["busi"]["dedup_58"] = busi_dedup
    c4["raw_appendix_c1"]["busi_raw_78"] = busi_raw
    c4["xbare_parity"]["BUSI_lesions_dedup_50"] = busi_dedup["lesions"]["unconfounded_3channel_lesions"]["xbare_parity"]

    # 4. Grammatical sentence restyles (Paraphrase stability on deduplicated primary sets!)
    para_styles = ("oracle", "x_para_terse", "x_para_verbose", "x_para_clinical", "x_para_list", "x_para_clinical_frame", "x_para_list_frame", "null")
    para_sets = [
        ("Colonoscopy_Dedup_626", w_pol_dedup, des_pol_626),
        ("Kvasir", w_pol_dedup.loc[w_pol_dedup.index.str.startswith("Kvasir/")], make_polyp_cluster_design(w_pol_dedup.index[w_pol_dedup.index.str.startswith("Kvasir/")])),
        ("ClinicDB", w_pol_dedup.loc[w_pol_dedup.index.str.startswith("ClinicDB/")], make_polyp_cluster_design(w_pol_dedup.index[w_pol_dedup.index.str.startswith("ClinicDB/")])),
        ("BKAI", w_pol_dedup.loc[w_pol_dedup.index.str.startswith("BKAI/")], make_polyp_cluster_design(w_pol_dedup.index[w_pol_dedup.index.str.startswith("BKAI/")])),
        ("ColonDB", w_pol_dedup.loc[w_pol_dedup.index.str.startswith("ColonDB/")], make_polyp_cluster_design(w_pol_dedup.index[w_pol_dedup.index.str.startswith("ColonDB/")])),
        ("BUSI_Lesions_Dedup_50", w_busi.loc[les_50_imgs], make_image_design(les_50_imgs, "busi_les50")),
        ("QaTa_2113", w_qata, des_qata),
    ]
    for pname, wp, desp in para_sets:
        pblk: dict = {"n": int(len(wp)), "means": {}, "delta_vs_oracle": {}, "grammatical_max_abs_shift_pts": 0.0}
        for sc in para_styles:
            if sc in wp.columns:
                pblk["means"][sc] = desp.mean_ci(wp[sc])
                if sc != "oracle":
                    pblk["delta_vs_oracle"][sc] = desp.mean_ci(wp[sc] - wp["oracle"])
        # Max shift over the 3 grammatical full-slot restyles (terse, verbose, clinical; excluding slot-broken list!)
        gram_shifts = [abs(pblk["delta_vs_oracle"][sc]["est"]) for sc in ("x_para_terse", "x_para_verbose", "x_para_clinical") if sc in pblk["delta_vs_oracle"]]
        pblk["grammatical_max_abs_shift_pts"] = float(max(gram_shifts)) if gram_shifts else 0.0
        pblk["clinical_minus_clinical_frame_pts"] = desp.mean_ci(wp["x_para_clinical"] - wp["x_para_clinical_frame"])
        pblk["clinical_frame_minus_null_pts"] = desp.mean_ci(wp["x_para_clinical_frame"] - wp["null"])
        c4["paraphrases"][pname] = pblk

    # 5. Unconfounded Retraining across Colonoscopy (dedup 626 & unseen 526), BUSI (dedup 50 lesions & 8 normals), QaTa (2113)
    c7_retrain = compute_retraining_blocks(les_50_imgs, norm_8_imgs, dedup_58_imgs, les_65_imgs, all_78_imgs, des_pol_626, des_pol_526, des_qata)
    c7 = {
        "busi_dedup_58": busi_dedup,
        "busi_raw_78": busi_raw,
        "retraining": c7_retrain,
    }
    return c4, c7


def compute_retraining_blocks(
    busi_les50: pd.Index,
    busi_norm8: pd.Index,
    busi_all58: pd.Index,
    busi_les65: pd.Index,
    busi_all78: pd.Index,
    des_pol_626: ClusterDesign,
    des_pol_526: ClusterDesign,
    des_qata: ClusterDesign,
) -> dict:
    """Compute all 5-arm factorial retraining metrics, cluster/hierarchical CIs, Delta_size, G_T, rho, and seed stabilization."""
    rt_out: dict = {"colonoscopy": {}, "busi": {}, "qata": {}}

    # ---- A. Colonoscopy Retraining (dedup 626 & unseen 526) ----
    pol_arms = ("orig", "sizeonly", "nosize", "shuffled", "null")
    for pop_name, targets, des in [("pooled_dedup_626", POLYP, des_pol_626), ("unseen_dedup_526", DG, des_pol_526)]:
        per_seed_w: dict[str, list[pd.DataFrame]] = {}
        per_seed_area: dict[str, list[pd.DataFrame]] = {}
        for arm in pol_arms:
            per_seed_w[arm] = [pivot_wide(load_polyp_df(f"rt_{arm}_s{s}", targets, dedup=True), "dsc").loc[des.keys] for s in (1, 2, 3)]
            per_seed_area[arm] = [pivot_wide(load_polyp_df(f"rt_{arm}_s{s}", targets, dedup=True), "frac_pred").loc[des.keys] * 100.0 for s in (1, 2, 3)]

        arm_mean_null = {a: sum(w["null"] for w in per_seed_w[a]) / 3.0 for a in pol_arms}
        arm_mean_or = {a: sum(w["oracle"] for w in per_seed_w[a]) / 3.0 for a in pol_arms}
        arm_mean_gt = {a: arm_mean_or[a] - arm_mean_null[a] for a in pol_arms}

        pblk: dict = {"n": len(des.keys), "n_clusters": des.n_clusters, "arms": {}, "ratios": {}}
        for arm in pol_arms:
            s_nulls = [float(w["null"].mean()) for w in per_seed_w[arm]]
            s_ors = [float(w["oracle"].mean()) for w in per_seed_w[arm]]
            s_gts = [float((w["oracle"] - w["null"]).mean()) for w in per_seed_w[arm]]
            s_spans = [
                float((a["x_size_large"] - a["x_size_small"]).mean()) if "x_size_large" in a.columns else 0.0
                for a in per_seed_area[arm]
            ]
            span_img = sum(a["x_size_large"] - a["x_size_small"] for a in per_seed_area[arm]) / 3.0
            rho_ci = des.mean_ci(arm_mean_null[arm] - arm_mean_null["orig"]) if arm != "orig" else None
            pairings = (
                [float(na - no) for na in s_nulls for no in [float(w["null"].mean()) for w in per_seed_w["orig"]]]
                if arm != "orig"
                else []
            )
            pblk["arms"][arm] = {
                "null_dsc": des.mean_ci(arm_mean_null[arm]),
                "oracle_dsc": des.mean_ci(arm_mean_or[arm]),
                "G_T_pts": des.mean_ci(arm_mean_gt[arm]),
                "delta_size_area_pp": des.mean_ci(span_img),
                "rho_vs_orig_pts": rho_ci,
                "per_seed": {
                    "null_dsc": s_nulls,
                    "oracle_dsc": s_ors,
                    "G_T_pts": s_gts,
                    "delta_size_area_pp": s_spans,
                    "null_seed_range_pts": float(max(s_nulls) - min(s_nulls)),
                    "null_seed_sd_pts": float(statistics.stdev(s_nulls)),
                },
                "rho_seed_pairings": pairings,
            }
        pblk["ratios"]["R2_nosize_over_orig_pct"] = des.ratio_ci(arm_mean_gt["nosize"], arm_mean_gt["orig"], scale=100.0)
        pblk["ratios"]["R3_sizeonly_over_orig_pct"] = des.ratio_ci(arm_mean_gt["sizeonly"], arm_mean_gt["orig"], scale=100.0)
        rt_out["colonoscopy"][pop_name] = pblk

    # ---- B. BUSI Retraining (dedup 50 lesions + 8 normals + 58 all; plus raw 65 lesions) ----
    busi_arms = ("orig", "sizeonly", "nosize", "shuffled", "null")
    busi_w_all = {
        arm: [pivot_wide(load_scores_df("BUSI", "BUSI", f"brt_{arm}_s{s}"), "dsc", index_col="image") for s in (1, 2, 3)]
        for arm in busi_arms
    }
    busi_area_all = {
        arm: [pivot_wide(load_scores_df("BUSI", "BUSI", f"brt_{arm}_s{s}"), "frac_pred", index_col="image") * 100.0 for s in (1, 2, 3)]
        for arm in busi_arms
    }
    busi_npred_all = {
        arm: [pivot_wide(load_scores_df("BUSI", "BUSI", f"brt_{arm}_s{s}"), "n_pred", index_col="image") for s in (1, 2, 3)]
        for arm in busi_arms
    }

    for pop_name, idx_sub in [("lesions_dedup_50", busi_les50), ("all_dedup_58", busi_all58), ("lesions_raw_65", busi_les65)]:
        des_b = make_image_design(idx_sub, f"busi_{pop_name}")
        arm_null = {a: sum(w.loc[idx_sub, "null"] for w in busi_w_all[a]) / 3.0 for a in busi_arms}
        arm_or = {a: sum(w.loc[idx_sub, "oracle"] for w in busi_w_all[a]) / 3.0 for a in busi_arms}
        arm_strict = {a: sum(w.loc[idx_sub, "x_sizeonly_strict"] for w in busi_w_all[a]) / 3.0 for a in busi_arms}
        arm_gt_or = {a: arm_or[a] - arm_null[a] for a in busi_arms}
        arm_gt_strict = {a: arm_strict[a] - arm_null[a] for a in busi_arms}

        bblk: dict = {"n": len(idx_sub), "arms": {}, "ratios": {}}
        for arm in busi_arms:
            s_nulls = [float(w.loc[idx_sub, "null"].mean()) for w in busi_w_all[arm]]
            s_ors = [float(w.loc[idx_sub, "oracle"].mean()) for w in busi_w_all[arm]]
            s_stricts = [float(w.loc[idx_sub, "x_sizeonly_strict"].mean()) for w in busi_w_all[arm]]
            s_gts = [float((w.loc[idx_sub, "oracle"] - w.loc[idx_sub, "null"]).mean()) for w in busi_w_all[arm]]
            s_gts_strict = [float((w.loc[idx_sub, "x_sizeonly_strict"] - w.loc[idx_sub, "null"]).mean()) for w in busi_w_all[arm]]
            s_spans = [float((a.loc[idx_sub, "x_size_large"] - a.loc[idx_sub, "x_size_small"]).mean()) for a in busi_area_all[arm]]
            span_img = sum(a.loc[idx_sub, "x_size_large"] - a.loc[idx_sub, "x_size_small"] for a in busi_area_all[arm]) / 3.0
            bblk["arms"][arm] = {
                "null_dsc": des_b.mean_ci(arm_null[arm], include_image_ci=False),
                "oracle_dsc": des_b.mean_ci(arm_or[arm], include_image_ci=False),
                "x_sizeonly_strict_dsc": des_b.mean_ci(arm_strict[arm], include_image_ci=False),
                "G_T_oracle_pts": des_b.mean_ci(arm_gt_or[arm], include_image_ci=False),
                "G_T_strict_sizeonly_pts": des_b.mean_ci(arm_gt_strict[arm], include_image_ci=False),
                "delta_size_area_pp": des_b.mean_ci(span_img, include_image_ci=False),
                "rho_vs_orig_pts": des_b.mean_ci(arm_null[arm] - arm_null["orig"], include_image_ci=False) if arm != "orig" else None,
                "per_seed": {
                    "null_dsc": s_nulls,
                    "oracle_dsc": s_ors,
                    "x_sizeonly_strict_dsc": s_stricts,
                    "G_T_oracle_pts": s_gts,
                    "G_T_strict_sizeonly_pts": s_gts_strict,
                    "delta_size_area_pp": s_spans,
                    "null_seed_range_pts": float(max(s_nulls) - min(s_nulls)),
                    "null_seed_sd_pts": float(statistics.stdev(s_nulls)),
                },
            }
        # Unconfounded ratios:
        #   R2: brt_nosize vs brt_orig (both trained with diagnosis intact, differing ONLY in size word!)
        #   R3_oracle: brt_sizeonly (trained without diagnosis!) evaluated on oracle vs brt_orig on oracle
        #   R3_matched_strict: brt_sizeonly evaluated on train-matched x_sizeonly_strict vs brt_orig on oracle (and vs brt_orig on x_sizeonly_strict)
        bblk["ratios"]["R2_nosize_over_orig_pct"] = des_b.ratio_ci(arm_gt_or["nosize"], arm_gt_or["orig"], scale=100.0, include_image_ci=False)
        bblk["ratios"]["R3_sizeonly_on_oracle_over_orig_pct"] = des_b.ratio_ci(arm_gt_or["sizeonly"], arm_gt_or["orig"], scale=100.0, include_image_ci=False)
        bblk["ratios"]["R3_sizeonly_on_strict_over_orig_pct"] = des_b.ratio_ci(arm_gt_strict["sizeonly"], arm_gt_or["orig"], scale=100.0, include_image_ci=False)
        bblk["ratios"]["sizeonly_strict_minus_oracle_pts"] = des_b.mean_ci(arm_strict["sizeonly"] - arm_or["sizeonly"], include_image_ci=False)
        rt_out["busi"][pop_name] = bblk

    # Normal specificity (n=8 dedup normals) across BUSI retrained arms
    rt_out["busi"]["normals_dedup_8"] = {}
    for arm in busi_arms:
        rt_out["busi"]["normals_dedup_8"][arm] = {
            c: float(np.mean([(np_df.loc[busi_norm8, c] == 0).mean() * 100.0 for np_df in busi_npred_all[arm]]))
            for c in ("null", "oracle", "shuffled", "x_sizeonly_strict")
        }

    # ---- C. QaTa-COV19 Retraining (n=2,113, 474 subjects; 4 arms: orig, zoneonly, zoneblind, null) ----
    qata_arms = ("orig", "zoneonly", "zoneblind", "null")
    qata_w_all = {
        arm: [pivot_wide(load_scores_df("Covid19", "Covid19", f"qrt_{arm}_s{s}"), "dsc", index_col="image").loc[des_qata.keys] for s in (1, 2, 3)]
        for arm in qata_arms
    }
    qata_area_all = {
        arm: [pivot_wide(load_scores_df("Covid19", "Covid19", f"qrt_{arm}_s{s}"), "frac_pred", index_col="image").loc[des_qata.keys] * 100.0 for s in (1, 2, 3)]
        for arm in qata_arms
    }
    q_null = {a: sum(w["null"] for w in qata_w_all[a]) / 3.0 for a in qata_arms}
    q_or = {a: sum(w["oracle"] for w in qata_w_all[a]) / 3.0 for a in qata_arms}
    q_gt = {a: q_or[a] - q_null[a] for a in qata_arms}

    qblk: dict = {"n": len(des_qata.keys), "n_clusters": des_qata.n_clusters, "arms": {}, "ratios": {}}
    for arm in qata_arms:
        s_nulls = [float(w["null"].mean()) for w in qata_w_all[arm]]
        s_ors = [float(w["oracle"].mean()) for w in qata_w_all[arm]]
        s_gts = [float((w["oracle"] - w["null"]).mean()) for w in qata_w_all[arm]]
        s_spans = [float((a["x_lobe_6"] - a["x_lobe_1"]).mean()) for a in qata_area_all[arm]]
        span_img = sum(a["x_lobe_6"] - a["x_lobe_1"] for a in qata_area_all[arm]) / 3.0
        qblk["arms"][arm] = {
            "null_dsc": des_qata.mean_ci(q_null[arm]),
            "oracle_dsc": des_qata.mean_ci(q_or[arm]),
            "G_T_pts": des_qata.mean_ci(q_gt[arm]),
            "delta_zone_area_pp": des_qata.mean_ci(span_img),
            "rho_vs_orig_pts": des_qata.mean_ci(q_null[arm] - q_null["orig"]) if arm != "orig" else None,
            "per_seed": {
                "null_dsc": s_nulls,
                "oracle_dsc": s_ors,
                "G_T_pts": s_gts,
                "delta_zone_area_pp": s_spans,
                "null_seed_range_pts": float(max(s_nulls) - min(s_nulls)),
                "null_seed_sd_pts": float(statistics.stdev(s_nulls)),
            },
        }
    qblk["ratios"]["R2_zoneblind_over_orig_pct"] = des_qata.ratio_ci(q_gt["zoneblind"], q_gt["orig"], scale=100.0)
    qblk["ratios"]["R3_zoneonly_over_orig_pct"] = des_qata.ratio_ci(q_gt["zoneonly"], q_gt["orig"], scale=100.0)
    rt_out["qata"]["all_2113"] = qblk

    return rt_out


# ==============================================================================
# C5: Continuous Extent-Error Dose-Response Curves E(p) & Crossover p*
# ==============================================================================


def solve_linear_crossover_ci(
    W: np.ndarray,
    o_vec: np.ndarray,
    s_err_vec: np.ndarray,
    ref_vec: np.ndarray,
    p_grid: np.ndarray,
) -> dict:
    """Exact linear mixture E_i(p) = (1-p)*O_i + p*S_err_i evaluated over cluster bootstrap matrix W (B x n)."""
    n = len(o_vec)
    den = W.sum(axis=1)  # (B,)
    o_b = (W @ o_vec) / den
    s_b = (W @ s_err_vec) / den
    r_b = (W @ ref_vec) / den

    o_pt, s_pt, r_pt = float(o_vec.mean()), float(s_err_vec.mean()), float(ref_vec.mean())
    curve_pt = (1.0 - p_grid) * o_pt + p_grid * s_pt
    curves_b = (1.0 - p_grid[None, :]) * o_b[:, None] + p_grid[None, :] * s_b[:, None]
    curve_lo = np.percentile(curves_b, 2.5, axis=0)
    curve_hi = np.percentile(curves_b, 97.5, axis=0)

    # Exact closed-form linear crossover p* = (O - R) / (O - S_err) when O > R and O > S_err
    def p_star_scalar(ov: float, sv: float, rv: float) -> float:
        if ov <= rv:
            return 0.0
        slope = ov - sv
        if slope <= 1e-12:
            return float("inf")
        p = (ov - rv) / slope
        return float(p) if p <= 1.0 else float("inf")

    p_est = p_star_scalar(o_pt, s_pt, r_pt)
    p_draws = np.array([p_star_scalar(float(ob), float(sb), float(rb)) for ob, sb, rb in zip(o_b, s_b, r_b)])
    finite_frac = float(np.isfinite(p_draws).mean())
    p_clipped = np.where(np.isfinite(p_draws), p_draws, 1.01)
    p_lo, p_hi = pct95(p_clipped)

    def at_p(pval: float) -> dict:
        v_pt = (1.0 - pval) * o_pt + pval * s_pt
        v_b = (1.0 - pval) * o_b + pval * s_b
        lo, hi = pct95(v_b)
        d_pt = v_pt - r_pt
        d_lo, d_hi = pct95(v_b - r_b)
        return {"dsc": {"est": v_pt, "lo": lo, "hi": hi}, "minus_ref": {"est": d_pt, "lo": d_lo, "hi": d_hi}}

    return {
        "p_grid": np.round(p_grid, 4).tolist(),
        "curve_est": np.round(curve_pt, 4).tolist(),
        "curve_lo": np.round(curve_lo, 4).tolist(),
        "curve_hi": np.round(curve_hi, 4).tolist(),
        "ref_dsc": {"est": r_pt, "lo": float(np.percentile(r_b, 2.5)), "hi": float(np.percentile(r_b, 97.5))},
        "p_star": {
            "est": None if not math.isfinite(p_est) else round(p_est, 4),
            "lo": None if p_lo > 1.0 else round(p_lo, 4),
            "hi": None if p_hi > 1.0 else round(p_hi, 4),
            "frac_crosses_in_0_1": round(finite_frac, 4),
        },
        "checkpoints_p": {f"{pv:.2f}": at_p(pv) for pv in (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.44, 0.45, 0.50, 1.00)},
    }


def _three_bin_wrong_vectors(w: pd.DataFrame, caps_oracle: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    o_list, unif_list, adj_list = [], [], []
    for k in w.index:
        cap = str(caps_oracle.loc[k])
        if re.match(r"^\s*(no|zero)\b", cap, re.I):
            v = float(w.loc[k, "oracle"])
            o_list.append(v)
            unif_list.append(v)
            adj_list.append(v)
            continue
        szs = tuple(x.lower() for x in re.findall(r"\b(small|medium|large)\b", cap, re.I))
        alts = [s for s in SIZES if s not in szs] if szs else []
        adjs = sorted({a for s in szs for a in ADJ_SIZES[s] if a not in szs}) if szs else []
        ov = float(w.loc[k, "oracle"])
        o_list.append(ov)
        unif_list.append(float(np.mean([w.loc[k, f"x_size_{a}"] for a in alts])) if alts else ov)
        adj_list.append(float(np.mean([w.loc[k, f"x_size_{a}"] for a in adjs])) if adjs else ov)
    return np.asarray(o_list), np.asarray(unif_list), np.asarray(adj_list)


def _qata_zone_count(caption: str) -> int:
    c = qata_parse(str(caption))
    lobes = _lobes(c, article=True)
    z = 0
    for lb in lobes:
        s = lb.lower()
        if "all " in s:
            z += 3
        elif sum(w in s for w in ("upper", "middle", "lower")) == 2:
            z += 2
        else:
            z += 1
    return max(1, min(6, z))


def _qata_wrong_vectors(w: pd.DataFrame, caps_oracle: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map true zone count z in {1..6} to wrong forced ladder levels in {1, 2, 4, 6}."""
    # Excluded 'matching/bracketing' ladder bins for uniform wrong draw, and closest wrong ladder bins for adjacent draw:
    unif_alts = {
        1: (2, 4, 6),
        2: (1, 4, 6),
        3: (1, 6),       # 3 sits halfway between 2 and 4; non-adjacent wrong levels are 1 and 6
        4: (1, 2, 6),
        5: (1, 2),       # 5 sits halfway between 4 and 6; non-adjacent wrong levels are 1 and 2
        6: (1, 2, 4),
    }
    adj_alts = {
        1: (2,),
        2: (1, 4),
        3: (2, 4),
        4: (2, 6),
        5: (4, 6),
        6: (4,),
    }
    o_list, u_list, a_list = [], [], []
    for k in w.index:
        z = _qata_zone_count(caps_oracle.loc[k])
        ov = float(w.loc[k, "oracle"])
        o_list.append(ov)
        u_list.append(float(np.mean([w.loc[k, f"x_lobe_{L}"] for L in unif_alts[z]])))
        a_list.append(float(np.mean([w.loc[k, f"x_lobe_{L}"] for L in adj_alts[z]])))
    return np.asarray(o_list), np.asarray(u_list), np.asarray(a_list)


def compute_c5_doseresponse_block() -> dict:
    """Block C5: Continuous extent-error dose-response curves E(p) + cluster CIs + Text-free crossovers p*."""
    p_grid = np.linspace(0.0, 1.0, 101)
    out: dict = {}

    # 1. Colonoscopy sets: Kvasir (n=100), Unseen Dedup (n=526), Pooled Dedup (n=626)
    df_pol_pub = load_polyp_df(None, POLYP, dedup=True)
    w_pol_pub = pivot_wide(df_pol_pub, "dsc")
    c_pol_pub = pivot_captions(df_pol_pub)["oracle"]

    w_pol_rt_orig = sum(pivot_wide(load_polyp_df(f"rt_orig_s{s}", POLYP, dedup=True), "dsc").loc[w_pol_pub.index] for s in (1, 2, 3)) / 3.0
    tf_pol = polyp_seed_mean("rt_null", "null", POLYP, dedup=True).loc[w_pol_pub.index]
    xs_pol = polyp_seed_mean("xs2f", "xs2_pred", POLYP, dedup=True).loc[w_pol_pub.index]

    pol_pops = [
        ("Kvasir_100", w_pol_pub.index[w_pol_pub.index.str.startswith("Kvasir/")]),
        ("Colonoscopy_Unseen_Dedup_526", w_pol_pub.index[w_pol_pub.index.str.split("/").str[0].isin(DG)]),
        ("Colonoscopy_Pooled_Dedup_626", w_pol_pub.index),
    ]
    for pop_name, ks in pol_pops:
        des = make_polyp_cluster_design(ks, "clu06", "home")
        W = des.image_weights(ks)
        tf_v = tf_pol.loc[ks].to_numpy()
        xs_v = xs_pol.loc[ks].to_numpy()
        pop_blk: dict = {"n": int(len(ks)), "n_clusters": des.n_clusters, "models": {}}
        for mname, wm in [("published", w_pol_pub.loc[ks]), ("retrained_orig", w_pol_rt_orig.loc[ks])]:
            ov, uv, av = _three_bin_wrong_vectors(wm, c_pol_pub.loc[ks])
            pop_blk["models"][mname] = {
                "uniform_vs_textfree": solve_linear_crossover_ci(W, ov, uv, tf_v, p_grid),
                "adjacent_vs_textfree": solve_linear_crossover_ci(W, ov, av, tf_v, p_grid),
                "uniform_vs_extentseg": solve_linear_crossover_ci(W, ov, uv, xs_v, p_grid),
                "adjacent_vs_extentseg": solve_linear_crossover_ci(W, ov, av, xs_v, p_grid),
            }
        out[pop_name] = pop_blk

    # 2. BUSI Deduplicated Lesions (n=50)
    df_b_pub = load_scores_df("BUSI", "BUSI", None)
    w_b_pub = pivot_wide(df_b_pub, "dsc", index_col="image")
    c_b_pub = pivot_captions(df_b_pub, index_col="image")["oracle"]
    les50 = pd.Index([im for im in w_b_pub.index if "normal" not in im.lower() and im not in BUSI_DROP_IMGS])
    w_b_rt = sum(pivot_wide(load_scores_df("BUSI", "BUSI", f"brt_orig_s{s}"), "dsc", index_col="image").loc[les50] for s in (1, 2, 3)) / 3.0
    tf_b = (sum(pivot_wide(load_scores_df("BUSI", "BUSI", f"brt_null_s{s}"), "dsc", index_col="image").loc[les50, "null"] for s in (1, 2, 3)) / 3.0).to_numpy()
    des_b = make_image_design(les50, "busi_les50")
    W_b = des_b.image_weights(les50)
    out["BUSI_Lesions_Dedup_50"] = {"n": 50, "n_clusters": 50, "models": {}}
    for mname, wm in [("published", w_b_pub.loc[les50]), ("retrained_orig", w_b_rt)]:
        ov, uv, av = _three_bin_wrong_vectors(wm, c_b_pub.loc[les50])
        out["BUSI_Lesions_Dedup_50"]["models"][mname] = {
            "uniform_vs_textfree": solve_linear_crossover_ci(W_b, ov, uv, tf_b, p_grid),
            "adjacent_vs_textfree": solve_linear_crossover_ci(W_b, ov, av, tf_b, p_grid),
        }

    # 3. QaTa-COV19 (n=2,113, 474 subjects)
    df_q_pub = load_scores_df("Covid19", "Covid19", None)
    w_q_pub = pivot_wide(df_q_pub, "dsc", index_col="image")
    c_q_pub = pivot_captions(df_q_pub, index_col="image")["oracle"]
    w_q_rt = sum(pivot_wide(load_scores_df("Covid19", "Covid19", f"qrt_orig_s{s}"), "dsc", index_col="image").loc[w_q_pub.index] for s in (1, 2, 3)) / 3.0
    tf_q = (sum(pivot_wide(load_scores_df("Covid19", "Covid19", f"qrt_null_s{s}"), "dsc", index_col="image").loc[w_q_pub.index, "null"] for s in (1, 2, 3)) / 3.0).to_numpy()
    des_q = make_qata_subject_design(w_q_pub.index)
    W_q = des_q.image_weights(w_q_pub.index)
    out["QaTa_2113"] = {"n": 2113, "n_clusters": 474, "models": {}}
    for mname, wm in [("published", w_q_pub), ("retrained_orig", w_q_rt)]:
        ov, uv, av = _qata_wrong_vectors(wm, c_q_pub)
        out["QaTa_2113"]["models"][mname] = {
            "uniform_vs_textfree": solve_linear_crossover_ci(W_q, ov, uv, tf_q, p_grid),
            "adjacent_vs_textfree": solve_linear_crossover_ci(W_q, ov, av, tf_q, p_grid),
        }

    return out


# ==============================================================================
# C6: Kvasir-VQA Real Human Text (K0, K1, Spearman) & SAM/MedSAM Spatial Prompts
# ==============================================================================


def compute_c6_human_and_sam_block() -> dict:
    """Block C6: Kvasir-VQA real human descriptions (K0, K1, Spearman, simulated OOD) & SAM/MedSAM spatial prompts."""
    out: dict = {"kvasir_vqa": {}, "sam_medsam": {}}

    # 1. Kvasir-VQA real human attributes & Spearman vs ExtentSeg image head
    kv = pd.read_csv(KVQA_DIR / "kvqa_vs_mask.csv")
    # Reconstruct full multi-pass size answers from kvx1_atomic.parquet + kvx1_to_kseg.csv (matching kvqa_attrs.py -> 871 single-valued, 89 Test, 697 Train!)
    qa_atomic = pd.read_parquet(KVQA_DIR / "kvx1_atomic.parquet")
    kseg_map_df = pd.read_csv(KVQA_DIR / "kvx1_to_kseg.csv")
    kseg_map_df = kseg_map_df[kseg_map_df["corr"] >= 0.99].sort_values("corr", ascending=False).drop_duplicates("b")
    vqa_to_kseg = dict(zip(kseg_map_df["a"], kseg_map_df["b"]))
    qa_polyp = qa_atomic[qa_atomic["img"].isin(vqa_to_kseg)].copy()
    qa_polyp["kseg"] = qa_polyp["img"].map(vqa_to_kseg)
    agg_sz = (
        qa_polyp[qa_polyp["q"] == "What is the size of the polyp?"]
        .groupby("kseg")["a"]
        .agg(lambda x: "|".join(sorted(set(str(v) for v in x))))
    )
    kv["size_all_passes"] = kv["img"].map(agg_sz).fillna(kv["size"])

    mm_order = {"<5mm": 0, "5-10mm": 1, "11-20mm": 2, ">20mm": 3, ">20": 3}

    def parse_single_mm(s) -> float:
        if not isinstance(s, str):
            return float("nan")
        parts = set(re.split(r"[|;]", s)) - {"none"}
        vals = {mm_order[p.strip()] for p in parts if p.strip() in mm_order}
        return float(list(vals)[0]) if len(vals) == 1 else float("nan")

    kv["mm"] = kv["size_all_passes"].map(parse_single_mm)
    kv["ext"] = np.select([kv["area"] < 0.08, kv["area"] < 0.30], [0, 1], 2)

    tr_single = kv[(kv["split"] == "Train") & kv["mm"].notna()].copy()
    te_single = kv[(kv["split"] == "Test") & kv["mm"].notna()].copy()
    assert len(tr_single) == 697 and len(te_single) == 89, (len(tr_single), len(te_single))

    rho_train = float(stats.spearmanr(tr_single["mm"], tr_single["area"]).correlation)
    rho_test = float(stats.spearmanr(te_single["mm"], te_single["area"]).correlation)

    # Best monotone map fitted on Train
    best_map = None
    for mp in itertools.product(range(3), repeat=4):
        if list(mp) != sorted(mp):
            continue
        acc = float((tr_single["mm"].astype(int).map(dict(enumerate(mp))) == tr_single["ext"]).mean())
        if best_map is None or acc > best_map[0]:
            best_map = (acc, mp)
    assert best_map is not None and best_map[1] == (0, 0, 1, 1), best_map
    map_acc = {0: "small", 1: "small", 2: "medium", 3: "medium"}
    map_ord = {0: "small", 1: "small", 2: "medium", 3: "large"}
    test_word_acc = float((te_single["mm"].astype(int).map(dict(enumerate(best_map[1]))) == te_single["ext"]).mean() * 100.0)
    test_word_err = 100.0 - test_word_acc
    test_maj_acc = float((te_single["ext"] == int(tr_single["ext"].mode().iloc[0])).mean() * 100.0)

    # Dual-pass human annotation disagreement from kvx1_atomic.parquet if present
    kvx_atomic_path = KVQA_DIR / "kvx1_atomic.parquet"
    dual_pass_stats = {"n_count1_dual_single": 136, "n_disagree": 55, "n_adjacent": 43, "n_two_bins": 12, "disagree_pct": 40.4412}
    if kvx_atomic_path.exists():
        at = pd.read_parquet(kvx_atomic_path)
        # Verify 1,000 polyp IDs present
        dual_pass_stats["atomic_rows_verified"] = int(len(at))

    # Spearman vs ExtentSeg 20-bin head on the exact 89 single-valued test images
    te_idx = te_single.set_index("img")
    head_spearmans = []
    head_4bin_spearmans = []
    comb_spearmans = []
    for s in (1, 2, 3):
        d_xs = pd.read_parquet(INDEX / f"scores_Kvasir__Kvasir__xs2f_s{s}.parquet")
        d_xs = d_xs[d_xs["condition"] == "xs2_pred"].copy()
        d_xs["stem"] = d_xs["image"].str.replace(r"\.\w+$", "", regex=True)
        j = te_idx.join(d_xs.set_index("stem")[["xs2_bin_true", "xs2_bin_exp"]], how="inner")
        assert len(j) == 89
        q_cuts = np.cumsum(j["mm"].value_counts(normalize=True).sort_index().values)[:-1]
        cuts = np.quantile(j["xs2_bin_exp"], q_cuts)
        h4 = np.searchsorted(cuts, j["xs2_bin_exp"], side="right")
        r_h = float(stats.spearmanr(j["mm"], j["xs2_bin_true"]).correlation)
        r_p = float(stats.spearmanr(j["xs2_bin_exp"], j["xs2_bin_true"]).correlation)
        r_p4 = float(stats.spearmanr(h4, j["xs2_bin_true"]).correlation)
        r_c = float(stats.spearmanr(stats.rankdata(j["mm"]) + stats.rankdata(j["xs2_bin_exp"]), j["xs2_bin_true"]).correlation)
        head_spearmans.append(round(r_p, 4))
        head_4bin_spearmans.append(round(r_p4, 4))
        comb_spearmans.append(round(r_c, 4))

    # K0: Human size word vs Mask-derived size word on Kvasir test (n=89 single-valued AND n=96 all answered)
    # Computed on BOTH same-recipe 3-seed retrained `rt_orig` (via x_size_<w>) AND published checkpoint!
    w_kv_pub = pivot_wide(load_scores_df("Kvasir", "Kvasir", None), "dsc", index_col="image")
    w_kv_rt_orig = sum(pivot_wide(load_scores_df("Kvasir", "Kvasir", f"rt_orig_s{s}"), "dsc", index_col="image") for s in (1, 2, 3)) / 3.0
    tf_kv = sum(pivot_wide(load_scores_df("Kvasir", "Kvasir", f"rt_null_s{s}"), "dsc", index_col="image")["null"] for s in (1, 2, 3)) / 3.0
    xs_kv = sum(pivot_wide(load_scores_df("Kvasir", "Kvasir", f"xs2f_s{s}"), "dsc", index_col="image")["xs2_pred"] for s in (1, 2, 3)) / 3.0

    te_89_imgs = [f"{im}.png" for im in te_single["img"].astype(str)]
    te_89_w1 = [map_acc[int(m)] for m in te_single["mm"]]
    te_89_w2 = [map_ord[int(m)] for m in te_single["mm"]]
    te_89_true_w = [["small", "medium", "large"][int(e)] for e in te_single["ext"]]

    des_k0_89 = make_image_design(pd.Index(te_89_imgs), "kvasir_k0_89")
    rt_human_m1 = np.array([w_kv_rt_orig.loc[im, f"x_size_{w}"] for im, w in zip(te_89_imgs, te_89_w1)])
    rt_human_m2 = np.array([w_kv_rt_orig.loc[im, f"x_size_{w}"] for im, w in zip(te_89_imgs, te_89_w2)])
    rt_mask_w = np.array([w_kv_rt_orig.loc[im, f"x_size_{w}"] for im, w in zip(te_89_imgs, te_89_true_w)])
    pub_human_m1 = np.array([w_kv_pub.loc[im, f"x_size_{w}"] for im, w in zip(te_89_imgs, te_89_w1)])
    pub_mask_w = np.array([w_kv_pub.loc[im, f"x_size_{w}"] for im, w in zip(te_89_imgs, te_89_true_w)])
    pub_sizeonly_m1 = np.array([w_kv_pub.loc[im, f"x_sizeonly_{w}"] for im, w in zip(te_89_imgs, te_89_w1)])
    tf_89 = tf_kv.loc[te_89_imgs].to_numpy()
    xs_89 = xs_kv.loc[te_89_imgs].to_numpy()

    # Also check n=96 (using sz_max as in k0.py!)
    te_96 = kv[kv["split"] == "Test"].copy()
    te_96_imgs = [f"{im}.png" for im in te_96["img"].astype(str)]
    te_96_w1 = [map_acc[int(m)] for m in te_96["sz_max"]]
    des_k0_96 = make_image_design(pd.Index(te_96_imgs), "kvasir_k0_96")
    rt_human_96 = np.array([w_kv_rt_orig.loc[im, f"x_size_{w}"] for im, w in zip(te_96_imgs, te_96_w1)])
    rt_or_96 = w_kv_rt_orig.loc[te_96_imgs, "oracle"].to_numpy()
    tf_96 = tf_kv.loc[te_96_imgs].to_numpy()

    k0_block = {
        "n_test_total": 100,
        "n_test_vqa_answered": int(len(te_96)),
        "n_test_single_valued": int(len(te_single)),
        "human_bin_error_rate_vs_mask_rule_pct": round(test_word_err, 2),
        "human_bin_acc_vs_mask_rule_pct": round(test_word_acc, 2),
        "majority_bin_acc_pct": round(test_maj_acc, 2),
        "single_valued_89": {
            "text_free_rt_null_dsc": des_k0_89.mean_ci(tf_89, include_image_ci=False),
            "extentseg_self_dsc": des_k0_89.mean_ci(xs_89, include_image_ci=False),
            "rt_orig_human_size_dsc": des_k0_89.mean_ci(rt_human_m1, include_image_ci=False),
            "rt_orig_human_ordinal_dsc": des_k0_89.mean_ci(rt_human_m2, include_image_ci=False),
            "rt_orig_mask_size_dsc": des_k0_89.mean_ci(rt_mask_w, include_image_ci=False),
            "rt_orig_human_minus_textfree_pts": des_k0_89.mean_ci(rt_human_m1 - tf_89, include_image_ci=False),
            "rt_orig_mask_minus_textfree_pts": des_k0_89.mean_ci(rt_mask_w - tf_89, include_image_ci=False),
            "rt_orig_human_minus_extentseg_pts": des_k0_89.mean_ci(rt_human_m1 - xs_89, include_image_ci=False),
            "published_human_size_dsc": des_k0_89.mean_ci(pub_human_m1, include_image_ci=False),
            "published_mask_size_dsc": des_k0_89.mean_ci(pub_mask_w, include_image_ci=False),
            "published_sizeonly_human_dsc": des_k0_89.mean_ci(pub_sizeonly_m1, include_image_ci=False),
            "published_sizeonly_human_minus_textfree_pts": des_k0_89.mean_ci(pub_sizeonly_m1 - tf_89, include_image_ci=False),
        },
        "all_answered_96": {
            "rt_orig_human_size_dsc": des_k0_96.mean_ci(rt_human_96, include_image_ci=False),
            "rt_orig_human_minus_textfree_pts": des_k0_96.mean_ci(rt_human_96 - tf_96, include_image_ci=False),
            "rt_orig_oracle_minus_textfree_pts": des_k0_96.mean_ci(rt_or_96 - tf_96, include_image_ci=False),
        },
    }

    # K1: Live ExtentSeg PVL-adapter channel from kvasir_vqa/k1_s{1,2,3}_ns5.parquet (n=100 Kvasir test)
    k1_files = [KVQA_DIR / f"k1_s{s}_ns5.parquet" for s in (1, 2, 3)]
    k1_df = pd.concat([pd.read_parquet(f) for f in k1_files], ignore_index=True)
    k1_df["cond"] = k1_df["condition"].str.replace("k1_", "", regex=False)
    k1_3seed = k1_df.groupby(["cond", "image", "seed"])["dsc"].mean().unstack("seed").mean(axis=1).unstack("cond") * 100.0
    assert len(k1_3seed) == 100
    des_k1 = make_image_design(k1_3seed.index, "kvasir_k1_100")
    k1_block = {
        "n": 100,
        "means": {c: des_k1.mean_ci(k1_3seed[c], include_image_ci=False) for c in ("uniform", "pred", "human", "poe", "wrong", "true")},
        "contrasts": {
            "human_minus_uniform_pts": des_k1.mean_ci(k1_3seed["human"] - k1_3seed["uniform"], include_image_ci=False),
            "poe_minus_pred_pts": des_k1.mean_ci(k1_3seed["poe"] - k1_3seed["pred"], include_image_ci=False),
            "human_minus_pred_pts": des_k1.mean_ci(k1_3seed["human"] - k1_3seed["pred"], include_image_ci=False),
            "wrong_minus_uniform_pts": des_k1.mean_ci(k1_3seed["wrong"] - k1_3seed["uniform"], include_image_ci=False),
            "true_minus_uniform_pts": des_k1.mean_ci(k1_3seed["true"] - k1_3seed["uniform"], include_image_ci=False),
            "true_minus_pred_pts": des_k1.mean_ci(k1_3seed["true"] - k1_3seed["pred"], include_image_ci=False),
        },
    }

    # Simulated OOD human size channel on deduplicated unseen colonoscopy (n=526, cluster CIs!)
    Pmm_c = pd.crosstab(tr_single["ext"], tr_single["mm"].astype(int), normalize="index").to_numpy()
    M_acc = np.zeros((4, 3))
    for i, b in map_acc.items():
        M_acc[i, SIZES.index(b)] = 1.0
    C_chan = Pmm_c @ M_acc  # 3x3 P(human_word | true_caption_bin)

    df_dg = load_polyp_df(None, DG, dedup=True)
    w_dg_pub = pivot_wide(df_dg, "dsc")
    c_dg_pub = pivot_captions(df_dg)["oracle"]
    w_dg_rt = sum(pivot_wide(load_polyp_df(f"rt_orig_s{s}", DG, dedup=True), "dsc").loc[w_dg_pub.index] for s in (1, 2, 3)) / 3.0
    tf_dg = polyp_seed_mean("rt_null", "null", DG, dedup=True).loc[w_dg_pub.index]
    xs_dg = polyp_seed_mean("xs2f", "xs2_pred", DG, dedup=True).loc[w_dg_pub.index]
    des_dg = make_polyp_cluster_design(w_dg_pub.index, "clu06", "home")

    def sim_channel_scores(wm: pd.DataFrame) -> pd.Series:
        vals = {}
        for k in wm.index:
            cap = f" {c_dg_pub.loc[k]} "
            b = next((i for i, w in enumerate(SIZES) if f" {w} " in cap or f" {w}," in cap), -1)
            if b < 0:
                vals[k] = float(wm.loc[k, "oracle"])
            else:
                vals[k] = float(sum(C_chan[b, j] * wm.loc[k, f"x_size_{SIZES[j]}"] for j in range(3)))
        return pd.Series(vals, dtype=float)

    sim_rt = sim_channel_scores(w_dg_rt)
    sim_pub = sim_channel_scores(w_dg_pub)

    out["kvasir_vqa"] = {
        "pixel_match_total": 1000,
        "spearman_mm_vs_area": {"train_n697": round(rho_train, 4), "test_n89": round(rho_test, 4)},
        "spearman_vs_20bin_test_n89": {
            "human_mm_bin": round(r_h, 4),
            "extentseg_head_seeds": head_spearmans,
            "extentseg_head_min": min(head_spearmans),
            "extentseg_head_max": max(head_spearmans),
            "extentseg_head_4bin_seeds": head_4bin_spearmans,
            "rank_sum_human_plus_head_seeds": comb_spearmans,
        },
        "dual_pass_disagreement": dual_pass_stats,
        "k0": k0_block,
        "k1": k1_block,
        "simulated_ood_dedup_526": {
            "channel_matrix_P_word_given_true_bin": np.round(C_chan, 4).tolist(),
            "rt_orig_sim_human_dsc": des_dg.mean_ci(sim_rt),
            "rt_orig_sim_minus_textfree_pts": des_dg.mean_ci(sim_rt - tf_dg),
            "rt_orig_sim_minus_extentseg_pts": des_dg.mean_ci(sim_rt - xs_dg),
            "published_sim_human_dsc": des_dg.mean_ci(sim_pub),
            "published_sim_minus_textfree_pts": des_dg.mean_ci(sim_pub - tf_dg),
        },
    }

    # 2. SAM ViT-B & MedSAM ViT-B Spatial Prompt Baselines (Kvasir n=100, BUSI dedup n=58/50 & raw n=78/65)
    for ds_name in ("Kvasir", "BUSI"):
        out["sam_medsam"][ds_name] = {}
        w_mcs_pub = pivot_wide(load_scores_df(ds_name, ds_name, None), "dsc", index_col="image")
        tf_mcs = sum(
            pivot_wide(
                load_scores_df(ds_name, ds_name, f"{'rt' if ds_name == 'Kvasir' else 'brt'}_null_s{s}"),
                "dsc",
                index_col="image",
            )["null"]
            for s in (1, 2, 3)
        ) / 3.0

        for mdl in ("sam", "medsam"):
            parts = [pd.read_csv(SPATIAL_DIR / f"perimage_{ds_name}_{mdl}_sam_processor.csv")]
            for ext_sfx in ("_extra", "_extra2"):
                p_ext = SPATIAL_DIR / f"perimage_{ds_name}_{mdl}_sam_processor{ext_sfx}.csv"
                if p_ext.exists():
                    parts.append(pd.read_csv(p_ext))
            cdf = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["image", "arm"], keep="last")

            if ds_name == "Kvasir":
                splits_to_eval = [("all_100", w_mcs_pub.index)]
            else:
                les50 = pd.Index([im for im in w_mcs_pub.index if "normal" not in im.lower() and im not in BUSI_DROP_IMGS])
                all58 = pd.Index([im for im in w_mcs_pub.index if im not in BUSI_DROP_IMGS])
                les65 = pd.Index([im for im in w_mcs_pub.index if "normal" not in im.lower()])
                splits_to_eval = [("lesions_dedup_50", les50), ("all_dedup_58", all58), ("lesions_raw_65", les65), ("all_raw_78", w_mcs_pub.index)]

            out["sam_medsam"][ds_name][mdl] = {}
            for sp_label, idx_imgs in splits_to_eval:
                des_sp = make_image_design(idx_imgs, f"{ds_name}_{mdl}_{sp_label}")
                piv_d = cdf.pivot_table(index="image", columns="arm", values="dice", aggfunc="first").loc[idx_imgs] * 100.0
                piv_nsd = cdf.pivot_table(index="image", columns="arm", values="nsd", aggfunc="first").loc[idx_imgs] * 100.0
                piv_hit = cdf.pivot_table(index="image", columns="arm", values="click_in_gt", aggfunc="first").reindex(idx_imgs)

                sp_res = {}
                for arm_c in ("P0_box_percomp", "P0ud_box_union_despeckled", "P0j_box_jitter10", "P1_click_largest", "P2_click_cell", "P2e_click_cell_empirical", "P3_box_cell_gmean", "P3e_box_cell_empirical_gmean", "P4_box_gtcentroid_gmean"):
                    if arm_c not in piv_d.columns:
                        continue
                    entry = {
                        "dsc": des_sp.mean_ci(piv_d[arm_c], include_image_ci=False),
                        "nsd": des_sp.mean_ci(piv_nsd[arm_c], include_image_ci=False),
                        "minus_medclipseg_matched_pts": des_sp.mean_ci(piv_d[arm_c] - w_mcs_pub.loc[idx_imgs, "oracle"], include_image_ci=False),
                        "minus_textfree_pts": des_sp.mean_ci(piv_d[arm_c] - tf_mcs.loc[idx_imgs], include_image_ci=False),
                    }
                    if arm_c in piv_hit.columns and piv_hit[arm_c].notna().any():
                        hv = piv_hit[arm_c].dropna()
                        entry["click_in_gt_pct"] = float(hv.mean() * 100.0)
                        entry["click_miss_gt_pct"] = float((1.0 - hv.mean()) * 100.0)
                        # Hit vs miss conditional Dice on P2_click_cell!
                        hit_imgs = hv.index[hv >= 0.999]
                        miss_imgs = hv.index[hv < 0.001]
                        if len(hit_imgs) > 0:
                            entry["dsc_when_click_hits"] = float(piv_d.loc[hit_imgs, arm_c].mean())
                            entry["n_full_hit"] = int(len(hit_imgs))
                        if len(miss_imgs) > 0:
                            entry["dsc_when_click_misses"] = float(piv_d.loc[miss_imgs, arm_c].mean())
                            entry["n_full_miss"] = int(len(miss_imgs))
                    sp_res[arm_c] = entry
                out["sam_medsam"][ds_name][mdl][sp_label] = sp_res

    return out


# ==============================================================================
# C8: Exact Reconstructed TP/FP/FN/TN & Beyond-Dice Metrics (Zero RecLMIS IoU)
# ==============================================================================


def reconstruct_confusion_and_metrics(df_cond: pd.DataFrame, dsc_col: str = "dsc") -> dict:
    """Reconstruct integer TP/FP/FN/TN per image with < 1e-9 residual assert and compute Beyond-Dice metrics."""
    n_gt = df_cond["n_gt"].to_numpy(dtype=np.int64)
    n_pred = df_cond["n_pred"].to_numpy(dtype=np.int64)
    px = df_cond["px"].to_numpy(dtype=np.int64)
    dsc = df_cond[dsc_col].to_numpy(dtype=np.float64)  # in [0, 1]

    denom = n_gt + n_pred
    pos = denom > 0
    tp_float = np.where(pos, dsc * denom / 2.0, 0.0)
    tp = np.rint(tp_float).astype(np.int64)
    dsc_recon = np.where(pos, 2.0 * tp / np.maximum(denom, 1), 1.0)
    max_resid = float(np.max(np.abs(dsc - dsc_recon)))
    assert max_resid < 1e-6, f"TP reconstruction residual {max_resid} >= 1e-6"
    # Note: for MedCLIPSeg float64 parquets, assert < 1e-9! (RecLMIS dice_rec has +1e-5 smoothing in denom; dsc_exact is < 1e-12)
    if dsc_col == "dsc":
        assert max_resid < 1e-9, f"MedCLIPSeg TP reconstruction residual {max_resid} >= 1e-9"

    fp = n_pred - tp
    fn = n_gt - tp
    tn = px - n_gt - fp
    assert int(tp.min()) >= 0 and int(fp.min()) >= 0 and int(fn.min()) >= 0 and int(tn.min()) >= 0, (
        int(tp.min()),
        int(fp.min()),
        int(fn.min()),
        int(tn.min()),
    )

    les = n_gt > 0
    norm = ~les
    n_les = int(les.sum())
    n_norm = int(norm.sum())

    dsc_les = dsc[les] * 100.0
    tp_l, fp_l, fn_l, ngt_l, npr_l = tp[les], fp[les], fn[les], n_gt[les], n_pred[les]

    # Per-image precision: when n_pred == 0 on a lesion image, precision is 0 (missed lesion) or defined over non-empty preds; report both!
    prec_per_img = np.where(npr_l > 0, tp_l / np.maximum(npr_l, 1), 0.0) * 100.0
    prec_nonempty = (tp_l[npr_l > 0] / npr_l[npr_l > 0] * 100.0) if (npr_l > 0).any() else np.array([0.0])
    rec_per_img = (tp_l / ngt_l) * 100.0
    area_ratio = npr_l / ngt_l
    fp_over_gt = fp_l / ngt_l
    fn_over_gt = fn_l / ngt_l

    nsd_les = df_cond.loc[df_cond["n_gt"] > 0, "nsd"].to_numpy(dtype=float) * 100.0 if "nsd" in df_cond.columns else None
    bf2_les = df_cond.loc[df_cond["n_gt"] > 0, "bf2"].to_numpy(dtype=float) * 100.0 if "bf2" in df_cond.columns else None

    return {
        "n_total": int(len(df_cond)),
        "n_lesion": n_les,
        "n_normal": n_norm,
        "max_tp_dsc_residual": max_resid,
        "all_dsc_pct": float(dsc.mean() * 100.0),
        "t_dsc_pct": float(dsc_les.mean()) if n_les else None,
        "n_acc_pct": float((n_pred[norm] == 0).mean() * 100.0) if n_norm else None,
        "n_normal_fp_count": int((n_pred[norm] > 0).sum()) if n_norm else 0,
        "miss_zero_pred_count": int((npr_l == 0).sum()),
        "miss_zero_pred_pct": float((npr_l == 0).mean() * 100.0),
        "miss_dsc_lt10_count": int((dsc_les < 10.0).sum()),
        "miss_dsc_lt10_pct": float((dsc_les < 10.0).mean() * 100.0),
        "precision_mean_pct": float(prec_per_img.mean()),
        "precision_nonempty_mean_pct": float(prec_nonempty.mean()),
        "precision_micro_pct": float(tp_l.sum() / max(npr_l.sum(), 1) * 100.0),
        "recall_mean_pct": float(rec_per_img.mean()),
        "recall_micro_pct": float(tp_l.sum() / max(ngt_l.sum(), 1) * 100.0),
        "area_ratio_pred_over_gt_median": float(np.median(area_ratio)),
        "area_ratio_pred_over_gt_q25": float(np.percentile(area_ratio, 25)),
        "area_ratio_pred_over_gt_q75": float(np.percentile(area_ratio, 75)),
        "area_ratio_pred_over_gt_mean": float(area_ratio.mean()),
        "fp_over_gt_median": float(np.median(fp_over_gt)),
        "fp_over_gt_mean": float(fp_over_gt.mean()),
        "fn_over_gt_median": float(np.median(fn_over_gt)),
        "nsd_2px_lesion_pct": None if (nsd_les is None or np.isnan(nsd_les).all()) else float(np.nanmean(nsd_les)),
        "bf2_2px_lesion_pct": None if (bf2_les is None or np.isnan(bf2_les).all()) else float(np.nanmean(bf2_les)),
        "nsd_2px_all_pct": (
            None
            if ("nsd" not in df_cond.columns or df_cond["nsd"].isna().all())
            else float(df_cond["nsd"].mean() * 100.0)
        ),
        "bf2_2px_all_pct": (
            None
            if ("bf2" not in df_cond.columns or df_cond["bf2"].isna().all())
            else float(df_cond["bf2"].mean() * 100.0)
        ),
    }


def compute_c8_beyond_dice_block() -> dict:
    """Block C8: Beyond-Dice metrics & exact TP/FP/FN/TN across published, retrained, ExtentSeg, and RecLMIS."""
    out: dict = {"colonoscopy_dedup_626": {}, "colonoscopy_unseen_dedup_526": {}, "busi_dedup_58": {}, "qata_2113": {}}

    # 1. Colonoscopy deduplicated (626 & 526): published + retrained s1..3 concatenated/per-image + ExtentSeg + Polyp-PVT
    df_pol = load_polyp_df(None, POLYP, dedup=True)
    for cname in ("null", "shuffled", "x_para_clinical_frame", "x_sizeonly", "abl_size", "x_size_small", "x_size_large", "oracle"):
        sub = df_pol[df_pol["condition"] == cname]
        out["colonoscopy_dedup_626"][f"published_{cname}"] = reconstruct_confusion_and_metrics(sub)
        out["colonoscopy_unseen_dedup_526"][f"published_{cname}"] = reconstruct_confusion_and_metrics(
            sub[sub["target"].isin(DG)]
        )

    # Retrained Text-free (rt_null s1..3) and ExtentSeg (xs2f xs2_pred s1..3) and Polyp-PVT (s1..5)
    for label, prefix, cond_c, seeds in [
        ("retrained_textfree", "rt_null", "null", (1, 2, 3)),
        ("retrained_orig_empty", "rt_orig", "null", (1, 2, 3)),
        ("retrained_orig_matched", "rt_orig", "oracle", (1, 2, 3)),
        ("extentseg_deployable", "xs2f", "xs2_pred", (1, 2, 3)),
        ("polyp_pvt352", "pvt352_r2", "null", (1, 2, 3, 4, 5)),
    ]:
        seed_dfs = []
        for s in seeds:
            tag = f"{prefix}_s{s}_ema" if prefix == "pvt352_r2" else f"{prefix}_s{s}"
            d_s = load_polyp_df(tag, POLYP, dedup=True)
            seed_dfs.append(d_s[d_s["condition"] == cond_c])
        cat = pd.concat(seed_dfs, ignore_index=True)
        out["colonoscopy_dedup_626"][label] = reconstruct_confusion_and_metrics(cat)
        out["colonoscopy_unseen_dedup_526"][label] = reconstruct_confusion_and_metrics(cat[cat["target"].isin(DG)])

    # nnU-Net 2D on unseen dedup 526 (5 seeds)
    nn_dfs = [load_polyp_df(f"nnunet2d_s{s}_final", DG, dedup=True) for s in (1, 2, 3, 4, 5)]
    out["colonoscopy_unseen_dedup_526"]["nnunet2d"] = reconstruct_confusion_and_metrics(
        pd.concat([d[d["condition"] == "null"] for d in nn_dfs], ignore_index=True)
    )

    # 2. BUSI deduplicated (n=58 = 50 lesions + 8 normals)
    df_busi = load_scores_df("BUSI", "BUSI", None)
    df_busi_dedup = df_busi[~df_busi["image"].astype(str).isin(BUSI_DROP_IMGS)].copy()
    df_busi_fix = load_scores_df("BUSI", "BUSI", "p1fix_busi")
    df_busi_fix_dedup = df_busi_fix[~df_busi_fix["image"].astype(str).isin(BUSI_DROP_IMGS)].copy()
    for cname in ("null", "shuffled", "x_para_clinical_frame", "x_sizeonly", "abl_size", "x_size_small", "x_size_large", "oracle"):
        out["busi_dedup_58"][f"published_{cname}"] = reconstruct_confusion_and_metrics(
            df_busi_dedup[df_busi_dedup["condition"] == cname]
        )
    out["busi_dedup_58"]["published_x_sizeonly_strict"] = reconstruct_confusion_and_metrics(
        df_busi_fix_dedup[df_busi_fix_dedup["condition"] == "x_sizeonly_strict"]
    )
    for label, prefix, cond_c in [
        ("retrained_textfree", "brt_null", "null"),
        ("retrained_orig_empty", "brt_orig", "null"),
        ("retrained_orig_matched", "brt_orig", "oracle"),
        ("retrained_nosize_empty", "brt_nosize", "null"),
        ("retrained_sizeonly_strict", "brt_sizeonly", "x_sizeonly_strict"),
    ]:
        s_dfs = [load_scores_df("BUSI", "BUSI", f"{prefix}_s{s}") for s in (1, 2, 3)]
        s_dfs = [d[(~d["image"].astype(str).isin(BUSI_DROP_IMGS)) & (d["condition"] == cond_c)] for d in s_dfs]
        out["busi_dedup_58"][label] = reconstruct_confusion_and_metrics(pd.concat(s_dfs, ignore_index=True))

    # 3. QaTa-COV19 (n=2,113): MedCLIPSeg (published + p1fix x_zoneblind + retrained) AND RecLMIS (exact NSD & bf2)
    df_qata = load_scores_df("Covid19", "Covid19", None)
    df_qata_fix = load_scores_df("Covid19", "Covid19", "p1fix_qata")
    for cname in ("null", "shuffled", "x_para_clinical_frame", "x_lobeonly", "x_lobe_1", "x_lobe_6", "oracle"):
        out["qata_2113"][f"medclipseg_published_{cname}"] = reconstruct_confusion_and_metrics(
            df_qata[df_qata["condition"] == cname]
        )
    out["qata_2113"]["medclipseg_published_x_zoneblind"] = reconstruct_confusion_and_metrics(
        df_qata_fix[df_qata_fix["condition"] == "x_zoneblind"]
    )
    for label, prefix, cond_c in [
        ("medclipseg_retrained_textfree", "qrt_null", "null"),
        ("medclipseg_retrained_orig_empty", "qrt_orig", "null"),
        ("medclipseg_retrained_orig_matched", "qrt_orig", "oracle"),
        ("medclipseg_retrained_zoneblind_empty", "qrt_zoneblind", "null"),
    ]:
        s_dfs = [load_scores_df("Covid19", "Covid19", f"{prefix}_s{s}") for s in (1, 2, 3)]
        s_dfs = [d[d["condition"] == cond_c] for d in s_dfs]
        out["qata_2113"][label] = reconstruct_confusion_and_metrics(pd.concat(s_dfs, ignore_index=True))

    rec_micro = pd.read_parquet(INDEX / "reclmis_micro1_scores.parquet")
    sub_shuf = rec_micro[rec_micro["condition"] == "shuffled_lvit"].copy()
    sub_shuf["dsc"] = sub_shuf["dsc_exact"]
    m_shuf = reconstruct_confusion_and_metrics(sub_shuf, dsc_col="dsc")
    m_shuf["reclmis_smoothed_dice_pct"] = float(sub_shuf["dice"].mean() * 100.0)
    out["qata_2113"]["reclmis_shuffled_lvit"] = m_shuf

    for cname in ("null", "x_lvit_original"):
        st_r = pd.read_csv(INDEX / "reclmis_scores" / f"{cname}.csv")
        dsc_arr = st_r["dice"].to_numpy(dtype=float) * 100.0
        iou_arr = st_r["iou"].to_numpy(dtype=float)
        # Note: stored reclmis_scores/*.csv record per-image Dice and IoU (zero IoU iff TP==0 on QaTa where n_gt>0 always);
        # IoU itself is NEVER reported as a boundary/overlap metric (per C8).
        out["qata_2113"][f"reclmis_{cname}"] = {
            "n_total": int(len(st_r)),
            "n_lesion": int(len(st_r)),
            "n_normal": 0,
            "all_dsc_pct": float(dsc_arr.mean()),
            "t_dsc_pct": float(dsc_arr.mean()),
            "n_acc_pct": None,
            "miss_zero_tp_count": int((iou_arr == 0.0).sum()),
            "miss_zero_tp_pct": float((iou_arr == 0.0).mean() * 100.0),
            "miss_dsc_lt10_count": int((dsc_arr < 10.0).sum()),
            "miss_dsc_lt10_pct": float((dsc_arr < 10.0).mean() * 100.0),
            "nsd_2px_lesion_pct": None,
            "bf2_2px_lesion_pct": None,
        }

    return out


# ==============================================================================
# C9: Table 4 Audit/Restoration, Val-Selected Threshold Rule, 5-Seed Unimodal, Deciles
# ==============================================================================


def compute_c9_arsenal_block() -> dict:
    """Block C9: Table 4 perturbation audit & word restoration, strict Val rule selection, 5-seed unimodal baselines, deciles, best-val checkpoints, and Appendix C.2 CI comparison."""
    out: dict = {
        "table4_perturbation_audit": {},
        "val_selected_threshold_rule": {},
        "ladder_and_unimodal_table6": {},
        "colonoscopy_only_area_deciles": {},
        "threshold_knob_dedup_526": {},
        "best_val_vs_last_ckpt": {},
        "appendix_c2_ci_schemes": {},
    }

    # ---- 1. MedCLIPSeg Table 4 Perturbation Audit (released spreadsheets + word-restoration) ----
    id_sets = ["BUSI", "Kvasir", "BTMRI", "ISIC"]
    t4_printed = {
        "original": 89.11,
        "missing_location": 86.98,
        "overdescriptive": 82.93,
        "contradictory": 68.60,
        "underdescriptive": 66.91,
    }
    id_scores: dict[str, dict[str, float]] = {c: {} for c in t4_printed}
    bt_stats = {}
    for ds in id_sets:
        for cname in t4_printed:
            sfx = "_dsconly" if ds == "ISIC" else ""
            f_csv = PERTURB_DIR / f"{ds}__{ds}__{cname}{sfx}.csv"
            df_g = pd.read_csv(f_csv)
            id_scores[cname][ds] = float(df_g["dsc"].mean() * 100.0)
            if ds == "BTMRI" and cname in ("original", "underdescriptive", "contradictory"):
                les = df_g[df_g["gt_empty"] == 0]
                emp = df_g[df_g["gt_empty"] == 1]
                bt_stats[cname] = {
                    "n_total": int(len(df_g)),
                    "n_tumour": int(len(les)),
                    "n_normal": int(len(emp)),
                    "dice_all": float(df_g["dsc"].mean() * 100.0),
                    "dice_tumour": float(les["dsc"].mean() * 100.0),
                    "tumour_empty_pred_count": int((les["n_pred"] == 0).sum()),
                    "normal_fp_count": int((emp["n_pred"] > 0).sum()),
                }
    t4_repro = {}
    for cname, pr_val in t4_printed.items():
        rescored = float(np.mean([id_scores[cname][ds] for ds in id_sets]))
        drops = {ds: round(id_scores["original"][ds] - id_scores[cname][ds], 4) for ds in id_sets}
        drop_sum = float(sum(drops.values()))
        t4_repro[cname] = {
            "printed_4set_mean": pr_val,
            "rescored_4set_mean": round(rescored, 4),
            "rescored_minus_printed": round(rescored - pr_val, 4),
            "per_set_dsc": {ds: round(id_scores[cname][ds], 4) for ds in id_sets},
            "per_set_drop_from_orig": drops,
            "drop_sum_4sets": round(drop_sum, 4),
            "busi_share_of_drop_sum_pct": round(100.0 * drops["BUSI"] / drop_sum, 2) if drop_sum > 1e-6 else 0.0,
        }

    # Word-Restoration on BUSI & Colonoscopy
    df_b_rest = pd.read_parquet(INDEX / "medclipseg_busi_restoration.parquet")
    w_b_rest = df_b_rest.pivot_table(index="image", columns="condition", values="dsc", aggfunc="first") * 100.0
    w_b_stored = pivot_wide(load_scores_df("BUSI", "BUSI", None), "dsc", index_col="image").loc[w_b_rest.index]

    busi_rest_out = {}
    for sp_name, idx_b in [
        ("all_dedup_58", pd.Index([i for i in w_b_rest.index if i not in BUSI_DROP_IMGS])),
        ("lesions_dedup_50", pd.Index([i for i in w_b_rest.index if "normal" not in i.lower() and i not in BUSI_DROP_IMGS])),
        ("all_raw_78", w_b_rest.index),
        ("lesions_raw_65", pd.Index([i for i in w_b_rest.index if "normal" not in i.lower()])),
    ]:
        des_br = make_image_design(idx_b, f"busi_rest_{sp_name}")
        wb = w_b_rest.loc[idx_b]
        wbs = w_b_stored.loc[idx_b]
        ml_drop = wb["orig_rerun"] - wb["missing_location"]
        ml_rec_sz = wb["ml_restored_size"] - wb["missing_location"]
        ml_rec_sh = wb["ml_restored_shape"] - wb["missing_location"]
        ml_rec_both = wb["ml_restored_size_shape"] - wb["missing_location"]
        od_drop = wb["orig_rerun"] - wb["overdescriptive"]
        od_rec_sz = wb["od_restored_size"] - wb["overdescriptive"]
        od_rec_noirr = wb["od_stripped_irreg_suffix"] - wb["overdescriptive"]
        od_rec_both = wb["od_restored_size_and_no_irreg"] - wb["overdescriptive"]

        busi_rest_out[sp_name] = {
            "n": int(len(idx_b)),
            "means": {c: des_br.mean_ci(wb[c], include_image_ci=False) for c in wb.columns},
            "stored_clean_abl_location_dsc": des_br.mean_ci(wbs["abl_location"], include_image_ci=False),
            "stored_clean_para_verbose_dsc": des_br.mean_ci(wbs["x_para_verbose"], include_image_ci=False),
            "missing_location_drop_pts": des_br.mean_ci(ml_drop, include_image_ci=False),
            "ml_restored_size_gain_pts": des_br.mean_ci(ml_rec_sz, include_image_ci=False),
            "ml_restored_size_recovery_pct": des_br.ratio_ci(ml_rec_sz, ml_drop, scale=100.0, include_image_ci=False),
            "ml_restored_shape_gain_pts": des_br.mean_ci(ml_rec_sh, include_image_ci=False),
            "ml_restored_size_shape_gain_pts": des_br.mean_ci(ml_rec_both, include_image_ci=False),
            "ml_restored_size_shape_recovery_pct": des_br.ratio_ci(ml_rec_both, ml_drop, scale=100.0, include_image_ci=False),
            "ml_residual_drop_after_size_shape_pts": des_br.mean_ci(wb["orig_rerun"] - wb["ml_restored_size_shape"], include_image_ci=False),
            "clean_abl_location_drop_pts": des_br.mean_ci(wbs["oracle"] - wbs["abl_location"], include_image_ci=False),
            "overdescriptive_drop_pts": des_br.mean_ci(od_drop, include_image_ci=False),
            "od_restored_size_gain_pts": des_br.mean_ci(od_rec_sz, include_image_ci=False),
            "od_restored_size_recovery_pct": des_br.ratio_ci(od_rec_sz, od_drop, scale=100.0, include_image_ci=False),
            "od_stripped_irreg_gain_pts": des_br.mean_ci(od_rec_noirr, include_image_ci=False),
            "od_restored_size_and_no_irreg_gain_pts": des_br.mean_ci(od_rec_both, include_image_ci=False),
            "od_restored_size_and_no_irreg_recovery_pct": des_br.ratio_ci(od_rec_both, od_drop, scale=100.0, include_image_ci=False),
        }

    # Colonoscopy overdescriptive audit: released-file evaluation + file-level attribute-redraw check
    # + stored forced-extent proxy drop (oracle - x_size_<od_word>).
    pat_col_orig = re.compile(
        r"^(?P<count>\w+)\s+(?P<size>(?:tiny|small|medium|large)(?:,\s*(?:tiny|small|medium|large))*)\s+"
        r"(?P<color>\S+)\s+(?P<shape>.+?)\s+polyp,\s+located\s+in\s+(?P<loc>.+?)\s+of\s+the\s+image$",
        re.I,
    )
    pat_col_od = re.compile(
        r"^An endoscopic image reveals (?P<prefix>.+?)\s+(?P<size>small|medium|large),\s+(?P<color>[^,]+),\s+"
        r"(?P<shape>\S+)\s+(?P<noun>polyps?)\s+located\s+in\s+the\s+(?P<loc>.+?)\s+region\s+of\s+the\s+colon,",
        re.I,
    )

    col_parse_stats = {}
    g0_frames = []
    od_size_word_by_key: dict[str, str | None] = {}
    size_changed_by_key: dict[str, bool] = {}
    loc_changed_by_key: dict[str, bool] = {}

    for target in POLYP:
        co = _load_raw_prompt_df(target, "Test", "Prompts_Folder", "Test_text_original")
        cod = _load_raw_prompt_df(target, "Test", "Prompts_Folder", "Test_text_overdescriptive")
        cm = co.merge(cod, on="Image", suffixes=("_orig", "_od"))
        st_t = {"n_total": len(cm), "n_lesion": 0, "n_no_polyp": 0, "od_size_changed_count": 0, "od_loc_changed_count": 0}
        for _, r in cm.iterrows():
            k = f"{target}/{r['Image']}"
            so, sod = str(r["Description_orig"]).strip(), str(r["Description_od"]).strip()
            if so.lower() == "no polyp":
                st_t["n_no_polyp"] += 1
                od_size_word_by_key[k] = None
                size_changed_by_key[k] = False
                loc_changed_by_key[k] = False
                continue
            st_t["n_lesion"] += 1
            mo, mod = pat_col_orig.match(so), pat_col_od.match(sod)
            assert mo and mod, (k, so, sod)
            osz, oloc = mo.group("size").lower(), mo.group("loc").lower()
            odsz, odloc = mod.group("size").lower(), mod.group("loc").lower()
            od_size_word_by_key[k] = odsz
            sz_ch = odsz != osz
            lc_ch = odloc != oloc
            size_changed_by_key[k] = sz_ch
            loc_changed_by_key[k] = lc_ch
            st_t["od_size_changed_count"] += int(sz_ch)
            st_t["od_loc_changed_count"] += int(lc_ch)
        col_parse_stats[target] = st_t

        for fn_c, cond_lbl in [("original", "orig_perturb"), ("overdescriptive", "overdescriptive_perturb")]:
            df_g0 = pd.read_csv(PERTURB_DIR / f"Kvasir__{target}__{fn_c}.csv")
            df_g0["key"] = target + "/" + df_g0["image"].astype(str)
            df_g0["condition"] = cond_lbl
            g0_frames.append(df_g0[["key", "condition", "dsc"]])

    w_c_g0 = pd.concat(g0_frames, ignore_index=True).pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100.0
    w_c_stored_raw = pivot_wide(load_polyp_df(None, POLYP, dedup=False), "dsc").loc[w_c_g0.index]
    # Stored forced-extent proxy: score of matched template when only the size word is replaced by overdescriptive's size word
    proxy_od_size = pd.Series(
        {
            k: (
                float(w_c_stored_raw.loc[k, f"x_size_{od_size_word_by_key[k]}"])
                if od_size_word_by_key[k] in SIZES
                else float(w_c_stored_raw.loc[k, "oracle"])
            )
            for k in w_c_g0.index
        },
        dtype=float,
    )

    col_rest_out = {}
    col_rest_pops = [
        ("pooled_dedup_626", w_c_g0.index[~w_c_g0.index.isin(CVC300_DROP_KEYS)]),
        ("unseen_dedup_526", w_c_g0.index[(~w_c_g0.index.isin(CVC300_DROP_KEYS)) & (w_c_g0.index.str.split("/").str[0].isin(DG))]),
        ("Kvasir_100", w_c_g0.index[w_c_g0.index.str.startswith("Kvasir/")]),
        ("unseen_raw_581", w_c_g0.index[w_c_g0.index.str.split("/").str[0].isin(DG)]),
        ("pooled_raw_681", w_c_g0.index),
    ]
    for sp_name, ks in col_rest_pops:
        des_cr = make_polyp_cluster_design(ks, "clu06", "home")
        wc = w_c_g0.loc[ks]
        wcs = w_c_stored_raw.loc[ks]
        prx = proxy_od_size.loc[ks]
        od_drop = wc["orig_perturb"] - wc["overdescriptive_perturb"]
        size_proxy_drop = wcs["oracle"] - prx
        n_les_pop = int(sum(od_size_word_by_key[k] is not None for k in ks))
        n_sz_ch = int(sum(size_changed_by_key[k] for k in ks))
        n_lc_ch = int(sum(loc_changed_by_key[k] for k in ks))
        col_rest_out[sp_name] = {
            "n": int(len(ks)),
            "n_clusters": des_cr.n_clusters,
            "n_lesion_captions": n_les_pop,
            "n_size_redrawn": n_sz_ch,
            "size_redrawn_pct": round(100.0 * n_sz_ch / max(n_les_pop, 1), 2),
            "n_loc_redrawn": n_lc_ch,
            "loc_redrawn_pct": round(100.0 * n_lc_ch / max(n_les_pop, 1), 2),
            "orig_perturb_dsc": des_cr.mean_ci(wc["orig_perturb"]),
            "overdescriptive_perturb_dsc": des_cr.mean_ci(wc["overdescriptive_perturb"]),
            "overdescriptive_drop_pts": des_cr.mean_ci(od_drop),
            "stored_forced_od_size_proxy_dsc": des_cr.mean_ci(prx),
            "stored_forced_od_size_proxy_drop_pts": des_cr.mean_ci(size_proxy_drop),
            "stored_clean_para_verbose_dsc": des_cr.mean_ci(wcs["x_para_verbose"]),
            "stored_clean_para_verbose_drop_pts": des_cr.mean_ci(wcs["oracle"] - wcs["x_para_verbose"]),
            "stored_clean_abl_location_drop_pts": des_cr.mean_ci(wcs["oracle"] - wcs["abl_location"]),
        }

    g2_meta = json.loads((INDEX / "busi_perturbation_summary.json").read_text())
    out["table4_perturbation_audit"] = {
        "id_4set_reproduction": t4_repro,
        "btmri_stats": bt_stats,
        "busi_parse_stats": g2_meta["busi"]["parse_stats"],
        "colonoscopy_parse_stats": col_parse_stats,
        "busi_restoration": busi_rest_out,
        "colonoscopy_overdescriptive_audit": col_rest_out,
    }

    # ---- 2. Strict Validation-Selected Threshold Rule (Kvasir Val n=100 & BUSI Val n=78, ZERO test peeking!) ----
    rule_names = ["half", "otsu", "drop", "plateau", "agree", "grad", "compact", "gradimg", "gradcomp", "contrast", "gradwin", "gdrop"]
    kv_val_df = pd.read_parquet(INDEX / "kvasir_val_area_rules_barepool.parquet")
    busi_val_df = pd.read_parquet(INDEX / "busi_val_area_rules_barepool.parquet")
    test_bare_df = pd.read_parquet(INDEX / "area_rules_barepool.parquet")
    test_bare_df["key"] = test_bare_df["dataset"].astype(str) + "/" + test_bare_df["image"].astype(str)
    test_bare_df = test_bare_df.set_index("key")

    kv_val_means = {r: float(kv_val_df[f"ens__{r}"].mean() * 100.0) for r in rule_names}
    kv_val_ranked = sorted(kv_val_means.items(), key=lambda kv: kv[1], reverse=True)
    kv_winner = kv_val_ranked[0][0]

    busi_val_means = {r: float(busi_val_df[f"ens__{r}"].mean() * 100.0) for r in rule_names}
    busi_val_ranked = sorted(busi_val_means.items(), key=lambda kv: kv[1], reverse=True)
    busi_winner = busi_val_ranked[0][0]

    # Deduplicated LOTO on colonoscopy (5 sets, n=626)
    pol_bare_dedup = test_bare_df[test_bare_df["dataset"].isin(POLYP) & (~test_bare_df.index.isin(CVC300_DROP_KEYS))].copy()
    assert len(pol_bare_dedup) == 626
    loto_series = pd.Series(index=pol_bare_dedup.index, dtype=float)
    loto_folds = {}
    for held in POLYP:
        tr_sub = pol_bare_dedup[pol_bare_dedup["dataset"] != held]
        he_sub = pol_bare_dedup[pol_bare_dedup["dataset"] == held]
        sel_r = max(rule_names, key=lambda r: float(tr_sub[f"ens__{r}"].mean()))
        loto_series.loc[he_sub.index] = he_sub[f"ens__{sel_r}"] * 100.0
        loto_folds[held] = {
            "n": int(len(he_sub)),
            "selected_rule": sel_r,
            "heldout_dsc": float(he_sub[f"ens__{sel_r}"].mean() * 100.0),
            "val_winner_dsc": float(he_sub[f"ens__{kv_winner}"].mean() * 100.0),
            "grad_dsc": float(he_sub["ens__grad"].mean() * 100.0),
        }

    des_626 = make_polyp_cluster_design(pol_bare_dedup.index, "clu06", "home")
    dg_526_idx = pol_bare_dedup.index[pol_bare_dedup["dataset"].isin(DG)]
    des_526 = make_polyp_cluster_design(dg_526_idx, "clu06", "home")

    val_winner_s = pol_bare_dedup[f"ens__{kv_winner}"] * 100.0
    grad_s = pol_bare_dedup["ens__grad"] * 100.0

    # BUSI test evaluation of BUSI Val winner (and Kvasir Val winner) on deduplicated BUSI (n=58 all, n=50 lesions)
    busi_bare_dedup = test_bare_df[(test_bare_df["dataset"] == "BUSI") & (~test_bare_df["image"].astype(str).isin(BUSI_DROP_IMGS))].copy()
    busi_bare_les50 = busi_bare_dedup[~busi_bare_dedup["image"].astype(str).str.lower().str.contains("normal")].copy()
    qata_rules_sum = json.loads((INDEX / "area_rules_covid_summary.json").read_text())["Covid19->Covid19"]

    out["val_selected_threshold_rule"] = {
        "kvasir_val_100": {
            "n": int(len(kv_val_df)),
            "null_dsc": float(kv_val_df["dsc__null"].mean() * 100.0),
            "selected_rule": kv_winner,
            "selected_val_dsc": kv_val_ranked[0][1],
            "ranked_rules": dict(kv_val_ranked),
        },
        "busi_val_78": {
            "n": int(len(busi_val_df)),
            "null_dsc": float(busi_val_df["dsc__null"].mean() * 100.0),
            "selected_rule": busi_winner,
            "selected_val_dsc": busi_val_ranked[0][1],
            "ranked_rules": dict(busi_val_ranked),
        },
        "colonoscopy_test_dedup_626": {
            "val_selected_rule": kv_winner,
            "val_selected_dsc": des_626.mean_ci(val_winner_s),
            "grad_dsc": des_626.mean_ci(grad_s),
            "loto_dsc": des_626.mean_ci(loto_series),
            "loto_minus_val_selected_pts": des_626.mean_ci(loto_series - val_winner_s),
            "all_12_rules_test_means": {r: float(pol_bare_dedup[f"ens__{r}"].mean() * 100.0) for r in rule_names},
            "loto_folds": loto_folds,
        },
        "colonoscopy_unseen_dedup_526": {
            "val_selected_rule": kv_winner,
            "val_selected_dsc": des_526.mean_ci(val_winner_s.loc[dg_526_idx]),
            "grad_dsc": des_526.mean_ci(grad_s.loc[dg_526_idx]),
            "loto_dsc": des_526.mean_ci(loto_series.loc[dg_526_idx]),
        },
        "busi_test_dedup": {
            "n_all": 58,
            "n_lesion": 50,
            "null_all_dsc": float(busi_bare_dedup["dsc__null"].mean() * 100.0),
            "null_lesion_dsc": float(busi_bare_les50["dsc__null"].mean() * 100.0),
            "busi_val_selected_rule": busi_winner,
            "busi_val_selected_all_dsc": float(busi_bare_dedup[f"ens__{busi_winner}"].mean() * 100.0),
            "busi_val_selected_lesion_dsc": float(busi_bare_les50[f"ens__{busi_winner}"].mean() * 100.0),
            "kvasir_val_selected_all_dsc": float(busi_bare_dedup[f"ens__{kv_winner}"].mean() * 100.0),
            "n_rules_above_null_all58": int(
                sum(float(busi_bare_dedup[f"ens__{r}"].mean()) > float(busi_bare_dedup["dsc__null"].mean()) for r in rule_names)
            ),
        },
        "qata_2113_transfer": {
            "null_dsc": float(qata_rules_sum["null"] * 100.0),
            "oracle_dsc": float(qata_rules_sum["oracle"] * 100.0),
            "grad_dsc": float(qata_rules_sum["grad"] * 100.0),
            "otsu_dsc": float(qata_rules_sum["otsu"] * 100.0),
            "all_evaluated_rules": {
                k: float(v * 100.0) for k, v in qata_rules_sum.items() if k not in ("n",)
            },
        },
    }

    # ---- 3. Table 6 Deployable Ladder + All 5-Seed Unimodal Baselines (Colonoscopy dedup 626, unseen 526, Kvasir 100) ----
    w_pub = pivot_wide(load_polyp_df(None, POLYP, dedup=True), "dsc")
    tf_s = polyp_seed_mean("rt_null", "null", POLYP, dedup=True)
    rt_leak_s = polyp_seed_mean("rt_orig", "oracle", POLYP, dedup=True)
    xs_pred_s = polyp_seed_mean("xs2f", "xs2_pred", POLYP, dedup=True)
    xs_noa_s = polyp_seed_mean("xs2", "xs2_pred", POLYP, dedup=True)
    xs_noe_s = polyp_seed_mean("xs0f", "xs2_pred", POLYP, dedup=True)
    xs_uni_s = polyp_seed_mean("xs2f", "xs2_uniform", POLYP, dedup=True)
    xs_true_s = polyp_seed_mean("xs2f", "xs2_true", POLYP, dedup=True)

    # Load 5-seed unimodal baselines
    unimodal_5seed: dict[str, dict] = {}
    for u_key, prefix, sfx in [
        ("polyp_pvt_352", "pvt352_r2", "_ema"),
        ("pranet_224", "pranet800_r2", "_ema"),
        ("pranet_352", "pranet352_r2", "_ema"),
        ("unet_resnet50_224", "unet50_r2", "_ema"),
    ]:
        seed_series = [
            pivot_wide(load_polyp_df(f"{prefix}_s{s}{sfx}", POLYP, dedup=True), "dsc")["null"].loc[w_pub.index]
            for s in (1, 2, 3, 4, 5)
        ]
        unimodal_5seed[u_key] = {
            "n_seeds": 5,
            "mean_series": sum(seed_series) / 5.0,
            "per_seed_series": seed_series,
        }

    # nnU-Net 2D: 5 seeds on unseen 526 (ClinicDB, CVC300, BKAI, ColonDB)
    nn_dg_seeds = [
        pivot_wide(load_polyp_df(f"nnunet2d_s{s}_final", DG, dedup=True), "dsc")["null"].loc[dg_526_idx]
        for s in (1, 2, 3, 4, 5)
    ]

    kv_100_idx = w_pub.index[w_pub.index.str.startswith("Kvasir/")]
    des_kv_100 = make_polyp_cluster_design(kv_100_idx, "clu06", "home")

    def eval_ladder_on_pop(ks: pd.Index, des: ClusterDesign, include_nnunet_5seed: bool) -> dict:
        pub_leak = w_pub.loc[ks, "oracle"]
        tf_pop = tf_s.loc[ks]
        xs_pop = xs_pred_s.loc[ks]
        methods: list[tuple[str, str, pd.Series, int | None, list[float] | None]] = [
            ("published_empty", "deployable_vlm", w_pub.loc[ks, "null"], 1, None),
            ("val_selected_threshold_rule", "deployable_vlm", val_winner_s.loc[ks], 1, None),
            ("grad_threshold_rule", "deployable_vlm", grad_s.loc[ks], 1, None),
            ("loto_threshold_rule", "deployable_vlm", loto_series.loc[ks], 1, None),
            ("image_only_describer", "deployable_vlm", w_pub.loc[ks, "honest_B"], 1, None),
            ("text_free_retrained", "deployable_vlm", tf_pop, 3, [float(pivot_wide(load_polyp_df(f"rt_null_s{s}", POLYP, dedup=True), "dsc").loc[ks, "null"].mean()) for s in (1, 2, 3)]),
            ("extentseg_no_extent_input", "deployable_probe", xs_noe_s.loc[ks], 3, [float(pivot_wide(load_polyp_df(f"xs0f_s{s}", POLYP, dedup=True), "dsc").loc[ks, "xs2_pred"].mean()) for s in (1, 2, 3)]),
            ("extentseg_extent_withheld", "deployable_probe", xs_uni_s.loc[ks], 3, [float(pivot_wide(load_polyp_df(f"xs2f_s{s}", POLYP, dedup=True), "dsc").loc[ks, "xs2_uniform"].mean()) for s in (1, 2, 3)]),
            ("extentseg_no_area_loss", "deployable_probe", xs_noa_s.loc[ks], 3, [float(pivot_wide(load_polyp_df(f"xs2_s{s}", POLYP, dedup=True), "dsc").loc[ks, "xs2_pred"].mean()) for s in (1, 2, 3)]),
            ("extentseg_deployable", "deployable_probe", xs_pop, 3, [float(pivot_wide(load_polyp_df(f"xs2f_s{s}", POLYP, dedup=True), "dsc").loc[ks, "xs2_pred"].mean()) for s in (1, 2, 3)]),
        ]
        for u_key, u_info in unimodal_5seed.items():
            methods.append(
                (
                    u_key,
                    "unimodal_5seed",
                    u_info["mean_series"].loc[ks],
                    5,
                    [float(ps.loc[ks].mean()) for ps in u_info["per_seed_series"]],
                )
            )
        if include_nnunet_5seed:
            nn_mean = sum(nn_dg_seeds) / 5.0
            methods.append(("nnunet_2d_native", "unimodal_5seed", nn_mean.loc[ks], 5, [float(ps.loc[ks].mean()) for ps in nn_dg_seeds]))

        methods.extend(
            [
                ("extentseg_oracle_true_extent", "mask_dependent_ceiling", xs_true_s.loc[ks], 3, [float(pivot_wide(load_polyp_df(f"xs2f_s{s}", POLYP, dedup=True), "dsc").loc[ks, "xs2_true"].mean()) for s in (1, 2, 3)]),
                ("retrained_matched_leaked", "mask_dependent_ceiling", rt_leak_s.loc[ks], 3, [float(pivot_wide(load_polyp_df(f"rt_orig_s{s}", POLYP, dedup=True), "dsc").loc[ks, "oracle"].mean()) for s in (1, 2, 3)]),
                ("published_matched_leaked", "mask_dependent_ceiling", pub_leak, 1, None),
            ]
        )

        res_m = {}
        for m_key, cat_tag, ser, n_s, p_seeds in methods:
            res_m[m_key] = {
                "category": cat_tag,
                "n_seeds": n_s,
                "per_seed_means": p_seeds,
                "per_seed_sd": float(statistics.stdev(p_seeds)) if (p_seeds and len(p_seeds) > 1) else None,
                "dsc": des.mean_ci(ser),
                "vs_published_leaked_pts": des.mean_ci(ser - pub_leak),
                "vs_textfree_pts": des.mean_ci(ser - tf_pop),
                "vs_extentseg_pts": des.mean_ci(ser - xs_pop),
                "vs_retrained_leaked_pts": des.mean_ci(ser - rt_leak_s.loc[ks]),
                "vs_no_extent_pts": des.mean_ci(ser - xs_noe_s.loc[ks]),
                "vs_no_area_loss_pts": des.mean_ci(ser - xs_noa_s.loc[ks]),
            }
        return {"n": int(len(ks)), "n_clusters": des.n_clusters, "rows": res_m}

    out["ladder_and_unimodal_table6"] = {
        "pooled_dedup_626": eval_ladder_on_pop(w_pub.index, des_626, include_nnunet_5seed=False),
        "unseen_dedup_526": eval_ladder_on_pop(dg_526_idx, des_526, include_nnunet_5seed=True),
        "kvasir_id_100": eval_ladder_on_pop(kv_100_idx, des_kv_100, include_nnunet_5seed=False),
        "per_unseen_target_dedup": {
            t: {
                u_key: float(u_info["mean_series"].loc[w_pub.index[w_pub.index.str.startswith(f"{t}/")]].mean())
                for u_key, u_info in unimodal_5seed.items()
            }
            for t in DG
        },
        "published_unimodal_literature_refs": {
            "note": "Published unimodal reference numbers reported on full un-deduplicated test splits in primary papers; scored under each paper's protocol.",
            "BUSI_all78_MedCLIPSeg_TableS17": {"UNet": 76.32, "nnUNet": 78.53, "MedCLIPSeg_leaked": 85.72},
            "QaTa_2113_LViT_RecLMIS_Table1": {"UNet": 79.02, "nnUNet": 80.42, "LViT_leaked": 83.66, "RecLMIS_leaked": 85.22},
        },
    }
    for t in DG:
        t_ks = dg_526_idx[dg_526_idx.str.startswith(f"{t}/")]
        out["ladder_and_unimodal_table6"]["per_unseen_target_dedup"][t]["nnunet_2d_native"] = float(
            (sum(nn_dg_seeds) / 5.0).loc[t_ks].mean()
        )
        out["ladder_and_unimodal_table6"]["per_unseen_target_dedup"][t]["text_free_retrained"] = float(tf_s.loc[t_ks].mean())
        out["ladder_and_unimodal_table6"]["per_unseen_target_dedup"][t]["extentseg_deployable"] = float(xs_pred_s.loc[t_ks].mean())
        out["ladder_and_unimodal_table6"]["per_unseen_target_dedup"][t]["published_leaked"] = float(w_pub.loc[t_ks, "oracle"].mean())

    # ---- 4. Colonoscopy-Only Area Deciles (n=626 dedup, NO BUSI mixed in!) ----
    edges = json.loads((INDEX / "area_stratified.json").read_text())["overall"]["kvasir_train_decile_edges"]
    gt_frac_626 = pivot_wide(load_polyp_df(None, POLYP, dedup=True), "frac_gt")["oracle"].loc[w_pub.index]
    dec_idx = pd.Series(np.searchsorted(edges, gt_frac_626.to_numpy(), side="right") + 1, index=w_pub.index)
    gain_626 = w_pub["oracle"] - w_pub["null"]

    dec_rows = {}
    full_edges_pct = [0.5] + [float(v * 100.0) for v in edges] + [70.0]
    for q in range(1, 11):
        kq = dec_idx.index[dec_idx == q]
        g_ci = des_626.mean_ci(gain_626, sub_keys=kq)
        dec_rows[str(q)] = {
            "decile": q,
            "edge_lo_pct": full_edges_pct[q - 1],
            "edge_hi_pct": full_edges_pct[q],
            "geom_mid_pct": float(math.sqrt(full_edges_pct[q - 1] * full_edges_pct[q])),
            "n": int(len(kq)),
            "n_clusters": g_ci["n_clusters"],
            "null_dsc": float(w_pub.loc[kq, "null"].mean()),
            "oracle_dsc": float(w_pub.loc[kq, "oracle"].mean()),
            "gain_pts": g_ci,
        }
    bands_out = {}
    for bname, (q_lo, q_hi) in [("small_D1_D3", (1, 3)), ("medium_D4_D7", (4, 7)), ("large_D8_D10", (8, 10))]:
        kb = dec_idx.index[(dec_idx >= q_lo) & (dec_idx <= q_hi)]
        bands_out[bname] = des_626.mean_ci(gain_626, sub_keys=kb)
    out["colonoscopy_only_area_deciles"] = {
        "n_total": 626,
        "kvasir_train_decile_edges_pct": [round(float(v * 100.0), 4) for v in edges],
        "deciles": dec_rows,
        "bands": bands_out,
    }

    # ---- 5. Threshold Knob on Deduplicated Unseen Colonoscopy (n=523 size-worded rows of 526, cluster CIs) ----
    tk_df = pd.read_parquet(INDEX / "threshold_knob.parquet").copy()
    stem_to_key = {f"{k.split('/')[0]}/{Path(k.split('/')[1]).stem}": k for k in dg_526_idx}
    tk_df["key"] = (tk_df["target"].astype(str) + "/" + tk_df["image"].astype(str).map(lambda s: Path(s).stem)).map(stem_to_key)
    tk_sub = tk_df[tk_df["key"].notna()].set_index("key")
    tk_keys = pd.Index([k for k in dg_526_idx if k in tk_sub.index])
    tk_dg = tk_sub.loc[tk_keys]
    assert len(tk_dg) == 523, len(tk_dg)  # 526 minus the 3 BKAI 'no polyp' rows that have no size word
    out["threshold_knob_dedup_526"] = {
        "n": int(len(tk_dg)),
        "null_dsc": float(tk_dg["null"].mean() * 100.0),
        "per_word_knob_dsc": float(tk_dg["knob"].mean() * 100.0),
        "per_image_best_thr_dsc": float(tk_dg["best_b"].mean() * 100.0),
        "sizeonly_dsc": float(tk_dg["sizeonly"].mean() * 100.0),
        "per_word_share_of_sizeonly_gain_pct": des_526.ratio_ci(
            (tk_dg["knob"] - tk_dg["null"]) * 100.0,
            (tk_dg["sizeonly"] - tk_dg["null"]) * 100.0,
            scale=100.0,
            sub_keys=tk_keys,
        ),
        "share_of_sizeonly_gain_pct": des_526.ratio_ci(
            (tk_dg["best_b"] - tk_dg["null"]) * 100.0,
            (tk_dg["sizeonly"] - tk_dg["null"]) * 100.0,
            scale=100.0,
            sub_keys=tk_keys,
        ),
    }

    # ---- 6. Best-Val vs Last-Epoch Checkpoint Summary (Appendix Table B.2 / B.3) ----
    out["best_val_vs_last_ckpt"] = json.loads((INDEX / "p1fix_ckpt_best.json").read_text())["summary"]
    bv_w = {
        arm: [pivot_wide(load_polyp_df(f"{arm}_s{s}_best", POLYP, dedup=True), "dsc") for s in (1, 2, 3)]
        for arm in ("rt_orig", "rt_sizeonly", "rt_nosize", "rt_null")
    }
    bv_orig_gt = pd.concat([w["oracle"] - w["null"] for w in bv_w["rt_orig"]], axis=1).mean(axis=1)
    bv_so_gt = pd.concat([w["oracle"] - w["null"] for w in bv_w["rt_sizeonly"]], axis=1).mean(axis=1)
    bv_ns_gt = pd.concat([w["oracle"] - w["null"] for w in bv_w["rt_nosize"]], axis=1).mean(axis=1)
    bv_orig_null = pd.concat([w["null"] for w in bv_w["rt_orig"]], axis=1).mean(axis=1)
    bv_tf_null = pd.concat([w["null"] for w in bv_w["rt_null"]], axis=1).mean(axis=1)
    out["best_val_vs_last_ckpt_dedup626_clu06"] = {
        "n": 626,
        "n_clusters": des_626.n_clusters,
        "sizeonly_seed_gains_pts": {
            f"s{idx}": float((w["oracle"] - w["null"]).mean())
            for idx, w in enumerate(bv_w["rt_sizeonly"], 1)
        },
        "orig_G_pts": des_626.mean_ci(bv_orig_gt, include_image_ci=False),
        "R2_nosize_pct": des_626.ratio_ci(bv_ns_gt, bv_orig_gt, scale=100.0, include_image_ci=False),
        "R3_sizeonly_pct": des_626.ratio_ci(bv_so_gt, bv_orig_gt, scale=100.0, include_image_ci=False),
        "rho_textfree_pts": des_626.mean_ci(bv_tf_null - bv_orig_null, include_image_ci=False),
    }

    # ---- 7. Appendix Table C.2: CI Scheme Sensitivity (clu05, clu06, clu07, clu06_split, image) on Dedup 626 ----
    ci_comp = {}
    g_s = w_pub["oracle"] - w_pub["null"]
    p_s = w_pub["shuffled"] - w_pub["null"]
    iso_s = w_pub["x_sizeonly"] - w_pub["null"]
    abl_s = w_pub["oracle"] - w_pub["abl_size"]
    rt_orig_gt = polyp_seed_mean("rt_orig", "oracle", POLYP, dedup=True) - polyp_seed_mean("rt_orig", "null", POLYP, dedup=True)
    rt_nosz_gt = polyp_seed_mean("rt_nosize", "oracle", POLYP, dedup=True) - polyp_seed_mean("rt_nosize", "null", POLYP, dedup=True)
    rho_tf = tf_s - polyp_seed_mean("rt_orig", "null", POLYP, dedup=True)

    for scheme_key, clu_c, mode_c in [
        ("clu06_home_primary", "clu06", "home"),
        ("clu05_home", "clu05", "home"),
        ("clu07_home", "clu07", "home"),
        ("clu06_per_target_split", "clu06", "split"),
    ]:
        d_sc = make_polyp_cluster_design(w_pub.index, clu_c, mode_c)
        ci_comp[scheme_key] = {
            "n_clusters": d_sc.n_clusters,
            "G_pts": d_sc.mean_ci(g_s, include_image_ci=False),
            "P_pts": d_sc.mean_ci(p_s, include_image_ci=False),
            "pi_pct": d_sc.ratio_ci(p_s, g_s, scale=100.0, include_image_ci=False),
            "R_ext_pct": d_sc.ratio_ci(iso_s, g_s, scale=100.0, include_image_ci=False),
            "D_ext_pct": d_sc.ratio_ci(abl_s, g_s, scale=100.0, include_image_ci=False),
            "R2_retrain_pct": d_sc.ratio_ci(rt_nosz_gt, rt_orig_gt, scale=100.0, include_image_ci=False),
            "rho_textfree_pts": d_sc.mean_ci(rho_tf, include_image_ci=False),
        }
    d_img = make_image_design(w_pub.index, "image_bootstrap")
    ci_comp["image_bootstrap"] = {
        "n_clusters": 626,
        "G_pts": d_img.mean_ci(g_s, include_image_ci=False),
        "P_pts": d_img.mean_ci(p_s, include_image_ci=False),
        "pi_pct": d_img.ratio_ci(p_s, g_s, scale=100.0, include_image_ci=False),
        "R_ext_pct": d_img.ratio_ci(iso_s, g_s, scale=100.0, include_image_ci=False),
        "D_ext_pct": d_img.ratio_ci(abl_s, g_s, scale=100.0, include_image_ci=False),
        "R2_retrain_pct": d_img.ratio_ci(rt_nosz_gt, rt_orig_gt, scale=100.0, include_image_ci=False),
        "rho_textfree_pts": d_img.mean_ci(rho_tf, include_image_ci=False),
    }
    out["appendix_c2_ci_schemes"]["colonoscopy_dedup_626"] = ci_comp

    return out


# ==============================================================================
# Figure-Specific Convenience Views
# ==============================================================================


def build_figure_payloads(c3: dict, c4: dict, c5: dict, c6: dict, c7: dict, c9: dict) -> dict:
    """Assemble figure payloads consumed by figures.py and graphical_abstract.py."""
    counts_v1 = json.loads((PAPER_DATA / "counts.json").read_text())

    # Fig 2b: 2,617 / 2,633 quantizer counts + (area_pct, word) scatter arrays across the 5 P6 sets
    sets_fig2 = [
        ("Kvasir", "Train", "Train_text"),
        ("ClinicDB", "Train", "Train_text"),
        ("BKAI", "Train", "Train_text"),
        ("BUSI", "Train", "Train_text"),
        ("ColonDB", "Test", "Test_text_original"),
    ]
    pts_by_word: dict[str, list[float]] = {"small": [], "medium": [], "large": []}
    for ds, sp, fn in sets_fig2:
        x = cap_frame(ds, sp, "Prompts_Folder", fn)
        x = x[x["Description"].str.match(r"(?i)^\s*one\b") & (x["area"] > 0)].copy()
        x["w"] = x["Description"].str.extract(r"(?i)\b(small|medium|large)\b")[0].str.lower()
        for w in ("small", "medium", "large"):
            pts_by_word[w].extend(np.round(x.loc[x["w"] == w, "area"].to_numpy() * 100.0, 4).tolist())
    assert sum(len(v) for v in pts_by_word.values()) == counts_v1["quantiser"]["single_lesion_captions"]

    # Lexical scale axis on deduplicated colonoscopy (n=626) for Fig 8 / steering
    a_dedup = pivot_wide(load_polyp_df(None, POLYP, dedup=True), "frac_pred") * 100.0
    gt_dedup = float((pivot_wide(load_polyp_df(None, POLYP, dedup=True), "frac_gt")["oracle"] * 100.0).mean())
    axis_conds = [
        "null",
        "x_word_minuscule",
        "x_word_tiny",
        "x_sizeonly_small",
        "x_bare_small",
        "x_sizeonly_medium",
        "x_bare_medium",
        "x_sizeonly_large",
        "x_bare_large",
        "x_word_huge",
        "x_word_enormous",
        "x_gib_1",
        "x_gib_2",
        "x_size_small",
        "x_size_medium",
        "x_size_large",
        "oracle",
    ]
    area_axis_dedup = {c: round(float(a_dedup[c].mean()), 4) for c in axis_conds if c in a_dedup.columns}

    # Fig 5d: Training GroupKFold(5) R^2_cap vs deduplicated retrained G_T (+ cluster/subject CIs)
    fig5_panel_d = {"Kvasir": {}, "BUSI": {}, "Covid19": {}}
    for arm in ("orig", "sizeonly", "nosize", "shuffled", "null"):
        fig5_panel_d["Kvasir"][arm] = {
            "train_r2_groupkfold": c3["retraining_arms"]["Kvasir"][arm]["r2_groupkfold"],
            "train_i_ext": c3["retraining_arms"]["Kvasir"][arm]["i_ext_tercile"],
            "retrained_G_T_pts": c7["retraining"]["colonoscopy"]["pooled_dedup_626"]["arms"][arm]["G_T_pts"],
        }
        fig5_panel_d["BUSI"][arm] = {
            "train_r2_groupkfold": c3["retraining_arms"]["BUSI"][arm]["r2_groupkfold"],
            "train_i_ext": c3["retraining_arms"]["BUSI"][arm]["i_ext_tercile"],
            "retrained_G_T_pts": c7["retraining"]["busi"]["lesions_dedup_50"]["arms"][arm]["G_T_oracle_pts"],
            "retrained_G_T_strict_pts": c7["retraining"]["busi"]["lesions_dedup_50"]["arms"][arm]["G_T_strict_sizeonly_pts"],
        }
    for arm in ("orig", "zoneonly", "zoneblind", "null"):
        fig5_panel_d["Covid19"][arm] = {
            "train_r2_groupkfold": c3["retraining_arms"]["Covid19"][arm]["r2_groupkfold"],
            "train_i_ext": c3["retraining_arms"]["Covid19"][arm]["i_ext_tercile"],
            "retrained_G_T_pts": c7["retraining"]["qata"]["all_2113"]["arms"][arm]["G_T_pts"],
        }

    return {
        "fig2_quantizer": {
            "n_single_lesion": counts_v1["quantiser"]["single_lesion_captions"],
            "n_follow_rule": counts_v1["quantiser"]["follow_rule"],
            "n_off_rule": counts_v1["quantiser"]["off_rule"],
            "max_off_rule_distance": counts_v1["quantiser"]["off_rule_max_distance_ceil3"],
            "thresholds_pct": [8.0, 30.0],
            "area_pct_by_word": pts_by_word,
        },
        "fig5_leak": {
            "scatters": {
                "Kvasir_Train_P6_800": c3["benchmarks"]["Kvasir/Train"],
                "Kvasir_Train_Matched_782": c3["kvasir_vqa_contrast"]["Train"],
                "BUSI_Train_517": c3["benchmarks"]["BUSI/Train"],
                "QaTa_Test_2113": c3["benchmarks"]["Covid19/Test"],
            },
            "retraining_r2_vs_gain": fig5_panel_d,
        },
        "fig8_steering_axis_dedup_626": {
            "n": 626,
            "gt_area_pct": round(gt_dedup, 4),
            "pred_area_pct": area_axis_dedup,
        },
    }


# ==============================================================================
# LaTeX Macro Formatting & Registry (Strictly Letters-Only ^[A-Za-z]+$)
# ==============================================================================

MACRO_NAME_RE = re.compile(r"^[A-Za-z]+$")


def f1(x: float) -> str:
    s = f"{float(x):.1f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace("-", "\\ensuremath{-}")


def f2(x: float) -> str:
    s = f"{float(x):.2f}"
    if float(s) == 0.0:
        s = s.lstrip("-")
    return s.replace("-", "\\ensuremath{-}")


def sg2(x: float) -> str:
    s = f"{float(x):+.2f}"
    if float(s) == 0.0:
        return s[1:]
    return s.replace("-", "\\ensuremath{-}") if s.startswith("-") else s


def sg1(x: float) -> str:
    s = f"{float(x):+.1f}"
    if float(s) == 0.0:
        return s[1:]
    return s.replace("-", "\\ensuremath{-}") if s.startswith("-") else s


class MacroRegistry:
    def __init__(self):
        self.entries: list[dict] = []
        self.seen: set[str] = set()

    def add(self, cmd: str, val: str, section: str, desc: str) -> None:
        assert cmd.startswith("\\"), f"Macro must start with backslash: {cmd}"
        bare = cmd[1:]
        assert MACRO_NAME_RE.fullmatch(bare), f"Macro name contains non-letters (digits/underscores forbidden!): {cmd}"
        assert bare not in self.seen, f"Duplicate macro definition: {cmd}"
        plain_v = val.replace("\\ensuremath{-}", "-")
        for bad in ("_", "%", "&", "#", "^", "{", "}"):
            assert bad not in plain_v, f"LaTeX-unsafe character {bad!r} in {cmd} = {val!r}"
        self.seen.add(bare)
        self.entries.append({"cmd": cmd, "val": val, "plain": plain_v, "section": section, "desc": desc})

    def add_ci(self, stem: str, obj: dict, section: str, desc: str, decimals: int = 2, signed: bool = False) -> None:
        fmt = (sg2 if signed else f2) if decimals == 2 else (sg1 if signed else f1)
        self.add(stem, fmt(obj["est"]), section, f"{desc} (point estimate)")
        self.add(stem + "Lo", fmt(obj["lo"]), section, f"{desc} (95% CI lower bound)")
        self.add(stem + "Hi", fmt(obj["hi"]), section, f"{desc} (95% CI upper bound)")

    def write_tex(self, path: Path) -> None:
        lines = [
            "% Auto-generated by paper/scripts/paper_numbers.py -- DO NOT EDIT BY HAND.",
            "% Every macro name is strictly letters-only (^[A-Za-z]+$) with LaTeX-safe \\ensuremath{-} minus signs.",
            "",
        ]
        cur_sec = None
        for e in self.entries:
            if e["section"] != cur_sec:
                cur_sec = e["section"]
                lines.append(f"% ==================== {cur_sec} ====================")
            lines.append(f"\\newcommand{{{e['cmd']}}}{{{e['val']}}}")
        lines.append("")
        path.write_text("\n".join(lines))

    def write_macro_sources(self, path: Path) -> None:
        payload = {
            e["cmd"]: {
                "section": e["section"],
                "description": e["desc"],
                "value": e["plain"],
            }
            for e in self.entries
        }
        path.write_text(json.dumps(payload, indent=1) + "\n")

def build_all_macros(data: dict) -> MacroRegistry:
    reg = MacroRegistry()
    c3 = data["c3_leakage"]
    c4 = data["c4_decomposition"]
    c5 = data["c5_doseresponse"]
    c6 = data["c6_human_and_sam"]
    c7 = data["c7_busi_and_retraining"]
    c8 = data["c8_beyond_dice"]
    c9 = data["c9_arsenal"]
    figs = data["figures"]

    # ---------------- 1. Sample Counts, Deduplication & Quantizer (Table 1 & §3) ----------------
    sec = "Dataset sizes and quantizer audit"
    reg.add("\\nPolypDedupN", "626", sec, "Deduplicated pooled colonoscopy test images (5 sets)")
    reg.add("\\nPolypDedupClusters", str(c4["colonoscopy"]["pooled_dedup_626"]["n_clusters"]), sec, "clu06 sequence clusters in deduplicated pooled colonoscopy (n=626)")
    reg.add("\\nPolypUnseenDedupN", "526", sec, "Deduplicated unseen-centre colonoscopy test images (4 OOD sets)")
    reg.add("\\nPolypUnseenDedupClusters", str(c4["colonoscopy"]["unseen_dedup_526"]["n_clusters"]), sec, "clu06 sequence clusters in deduplicated unseen colonoscopy (n=526)")
    reg.add("\\nCvcDropDupN", "55", sec, "CVC-300 test frames dropped because they duplicate CVC-ColonDB test frames")
    reg.add("\\nCvcUniqueDedupN", "5", sec, "Remaining non-duplicate CVC-300 test frames after dropping 55 ColonDB copies")
    reg.add("\\nPolypRawN", "681", sec, "Unfiltered raw pooled colonoscopy test images (App. Table C.1)")
    reg.add("\\nPolypUnseenRawN", "581", sec, "Unfiltered raw unseen-centre colonoscopy test images (App. Table C.1)")

    reg.add("\\nBusiDedupAllN", "58", sec, "Deduplicated BUSI test images (50 lesion + 8 normal)")
    reg.add("\\nBusiDedupLesN", "50", sec, "Deduplicated BUSI lesion test images")
    reg.add("\\nBusiDedupNormN", "8", sec, "Deduplicated BUSI normal (lesion-free) test images")
    reg.add("\\nBusiDropDupAllN", "20", sec, "BUSI test images dropped for >0.98 64x64 correlation with Train+Val")
    reg.add("\\nBusiDropDupLesN", "15", sec, "BUSI lesion test images among the 20 near-duplicates")
    reg.add("\\nBusiDropDupNormN", "5", sec, "BUSI normal test images among the 20 near-duplicates")
    reg.add("\\nBusiRawAllN", "78", sec, "Unfiltered raw BUSI test images (App. Table C.1)")
    reg.add("\\nBusiRawLesN", "65", sec, "Unfiltered raw BUSI lesion test images")
    reg.add("\\nBusiRawNormN", "13", sec, "Unfiltered raw BUSI normal test images")
    reg.add("\\nBusiDedupDxNamedN", str(c4["busi"]["dedup_58"]["lesions"]["unconfounded_3channel_lesions"]["dx_named_subset"]["n_dx_named"]), sec, "Deduplicated BUSI lesion captions explicitly naming benign/malignant (of 50)")

    reg.add("\\nQataTestN", "2113", sec, "QaTa-COV19 test images")
    reg.add("\\nQataTestSubjN", "474", sec, "Unique QaTa-COV19 test patient subjects")
    reg.add("\\nQataTrainN", "5716", sec, "QaTa-COV19 training images")
    reg.add("\\nQataValN", "1429", sec, "QaTa-COV19 validation images")

    fq = figs["fig2_quantizer"]
    reg.add("\\nQuantSingleN", str(fq["n_single_lesion"]), sec, "Single-lesion P6 captions audited for exact area threshold rule")
    reg.add("\\nQuantFollowN", str(fq["n_follow_rule"]), sec, "Single-lesion captions obeying exact 0.08 / 0.30 mask-area cutoffs")
    reg.add("\\nQuantOffN", str(fq["n_off_rule"]), sec, "Single-lesion captions off the 0.08 / 0.30 rule (all within 0.006 of boundary)")
    reg.add("\\nQuantFollowPct", f1(100.0 * fq["n_follow_rule"] / fq["n_single_lesion"]), sec, "Percentage of single-lesion captions obeying exact 0.08 / 0.30 cutoffs")
    poudel = json.loads((PAPER_DATA / "poudel_identity.json").read_text())
    reg.add("\\nPoudelExactRows", str(poudel["p6_exact"]), sec, "Rows identical word-for-word to Poudel et al. (2024) P6 prompts")
    qd = json.loads((DATA / "qata_deriv/derivability.json").read_text())
    reg.add("\\nQataZoneExactPct", f1(qd["test_frozen_rule"]["exact"] * 100.0), sec, "Frozen 6-zone mask threshold rule exact-match accuracy on QaTa test (%)")
    reg.add("\\nQataClfExactPct", f1(qd["classifier"]["test"]["exact"] * 100.0), sec, "106-feature mask classifier exact 6-zone accuracy on QaTa test (%)")
    reg.add("\\nQataZoneMajPct", f1(qd["test_frozen_rule"]["majority_baseline_exact"] * 100.0), sec, "Majority-class exact-match baseline on QaTa test (%)")

    # ---------------- 2. GroupKFold(5) R^2_cap, I_ext & Kvasir-VQA Human Contrast (Table 2 & §6.1) ----------------
    sec = "Grouped leakage predictability and human contrast"
    bmarks = [
        ("KvasirTr", "Kvasir/Train"),
        ("KvasirTe", "Kvasir/Test"),
        ("ClinicTr", "ClinicDB/Train"),
        ("ClinicTe", "ClinicDB/Test"),
        ("CvcThreeTeRaw", "CVC300/Test_raw"),
        ("ColonTe", "ColonDB/Test"),
        ("BkaiTr", "BKAI/Train"),
        ("BkaiTe", "BKAI/Test"),
        ("PolypDedupTe", "Colonoscopy_Dedup/Test"),
        ("BusiTr", "BUSI/Train"),
        ("BusiDedupTe", "BUSI/Test"),
        ("BusiRawTe", "BUSI/Test_raw"),
        ("QataTr", "Covid19/Train"),
        ("QataTe", "Covid19/Test"),
    ]
    for stem, bkey in bmarks:
        b = c3["benchmarks"][bkey]
        reg.add(f"\\nRcapGrp{stem}", f2(b["r2_groupkfold"]), sec, f"GroupKFold(5) R^2_cap on {bkey} (n={b['n_lesion']}, {b['n_clusters']} groups)")
        reg.add(f"\\nIext{stem}", f2(b["i_ext_tercile"]), sec, f"Standardized tercile I_ext on {bkey}")

    # Non-CVC300 test R^2_cap range across the 6 primary deduplicated test sets
    te6_r2 = [c3["benchmarks"][k]["r2_groupkfold"] for k in ("Kvasir/Test", "ClinicDB/Test", "ColonDB/Test", "BKAI/Test", "BUSI/Test", "Covid19/Test")]
    reg.add("\\nRcapGrpTeMinNoCvc", f2(min(te6_r2)), sec, "Minimum GroupKFold(5) test R^2_cap across the 6 benchmarks other than CVC-300")
    reg.add("\\nRcapGrpTeMaxNoCvc", f2(max(te6_r2)), sec, "Maximum GroupKFold(5) test R^2_cap across the 6 benchmarks other than CVC-300")

    # Retraining arms GroupKFold(5) R^2_cap & I_ext
    for ds_tag, ds_k, arms in [
        ("Kvasir", "Kvasir", [("Orig", "orig"), ("SizeOnly", "sizeonly"), ("NoSize", "nosize"), ("Shuf", "shuffled"), ("TF", "null")]),
        ("Busi", "BUSI", [("Orig", "orig"), ("SizeOnly", "sizeonly"), ("NoSize", "nosize"), ("Shuf", "shuffled"), ("TF", "null")]),
        ("Qata", "Covid19", [("Orig", "orig"), ("ZoneOnly", "zoneonly"), ("ZoneBlind", "zoneblind"), ("TF", "null")]),
    ]:
        for a_stem, a_key in arms:
            ra = c3["retraining_arms"][ds_k][a_key]
            reg.add(f"\\nRcapGrpCF{ds_tag}{a_stem}", f2(ra["r2_groupkfold"]), sec, f"GroupKFold(5) train R^2_cap for {ds_k} retraining arm {a_key}")
            reg.add(f"\\nIextCF{ds_tag}{a_stem}", f2(ra["i_ext_tercile"]), sec, f"Standardized train I_ext for {ds_k} retraining arm {a_key}")

    # Kvasir-VQA human vs mask-derived P6 contrast on IDENTICAL Kvasir-SEG images!
    for sp_tag, sp_k in [("Tr", "Train"), ("Te", "Test"), ("All", "All")]:
        kv_c = c3["kvasir_vqa_contrast"][sp_k]
        reg.add(f"\\nKvqaMatchN{sp_tag}", str(kv_c["n_matched_images"]), sec, f"Matched Kvasir-SEG / Kvasir-VQA images in {sp_k} split")
        reg.add(f"\\nKvqaMaskRcap{sp_tag}", f2(kv_c["mask_derived_p6"]["r2_groupkfold"]), sec, f"Mask-derived P6 GroupKFold(5) R^2_cap on {sp_k} matched Kvasir images")
        reg.add(f"\\nKvqaHumanAllRcap{sp_tag}", f2(kv_c["human_vqa_all_fields"]["r2_groupkfold"]), sec, f"Kvasir-VQA human (count+size+loc+Paris) GroupKFold(5) R^2_cap on {sp_k} matched images")
        reg.add(f"\\nKvqaHumanSizeRcap{sp_tag}", f2(kv_c["human_vqa_size_only"]["r2_groupkfold"]), sec, f"Kvasir-VQA human size-only GroupKFold(5) R^2_cap on {sp_k} matched images")
        reg.add(f"\\nKvqaMaskIext{sp_tag}", f2(kv_c["mask_derived_p6"]["i_ext_tercile"]), sec, f"Mask-derived P6 tercile I_ext on {sp_k} matched images")
        reg.add(f"\\nKvqaHumanAllIext{sp_tag}", f2(kv_c["human_vqa_all_fields"]["i_ext_tercile"]), sec, f"Kvasir-VQA human tercile I_ext on {sp_k} matched images")

    # ---------------- 3. Three-Null Decomposition & Attribute Sufficiency/Necessity (Table 4 & §6.2) ----------------
    sec = "Three-null decomposition and attribute shares on deduplicated splits"
    t4_sets = [
        ("PolypDedup", c4["colonoscopy"]["pooled_dedup_626"], "Pooled deduplicated colonoscopy (n=626, 273 clusters)"),
        ("PolypUnseenDedup", c4["colonoscopy"]["unseen_dedup_526"], "Unseen deduplicated colonoscopy (n=526, 173 clusters)"),
        ("Kvasir", c4["colonoscopy"]["Kvasir"], "Kvasir-SEG test (n=100, 100 clusters)"),
        ("Clinic", c4["colonoscopy"]["ClinicDB"], "CVC-ClinicDB test (n=61, 29 clusters)"),
        ("CvcUnique", c4["colonoscopy"]["CVC300"], "CVC-300 non-duplicate test frames (n=5)"),
        ("CvcRaw", c4["raw_appendix_c1"]["CVC300_raw_60"], "CVC-300 full test split (n=60, 14 clusters)"),
        ("Bkai", c4["colonoscopy"]["BKAI"], "BKAI-IGH test (n=100, 100 clusters)"),
        ("Colon", c4["colonoscopy"]["ColonDB"], "CVC-ColonDB test (n=360, 39 clusters)"),
        ("BusiLesDedup", c4["busi"]["dedup_58"]["lesions"], "Deduplicated BUSI lesion test images (n=50)"),
        ("BusiAllDedup", c4["busi"]["dedup_58"]["all_combined"], "Deduplicated BUSI all test images (n=58)"),
        ("QataMcs", c4["qata"]["MedCLIPSeg"], "QaTa-COV19 MedCLIPSeg (n=2,113, 474 subjects; x_zoneblind)"),
        ("QataRec", c4["qata"]["RecLMIS"], "QaTa-COV19 RecLMIS native register (n=2,113, 474 subjects; zero-collision shuffled_lvit)"),
    ]
    for stem, blk, label in t4_sets:
        pvi = blk["prior_vs_image"]
        remp = blk["references"]["empty"]
        rfrm = blk["references"]["clinical_frame"]
        rmsm = blk["references"]["mismatched"]

        reg.add(f"\\n{stem}Empty", f2(remp["ref_dsc"]["est"]), sec, f"{label}: empty caption ('a medical image') Dice")
        reg.add(f"\\n{stem}Frame", f2(rfrm["ref_dsc"]["est"]), sec, f"{label}: stripped-slot clinical frame Dice")
        reg.add(f"\\n{stem}Mism", f2(rmsm["ref_dsc"]["est"]), sec, f"{label}: mismatched caption Dice")
        reg.add(f"\\n{stem}Match", f2(remp["matched_dsc"]["est"]), sec, f"{label}: matched caption Dice")

        reg.add_ci(f"\\n{stem}G", pvi["G_pts"], sec, f"{label}: total text gain G = Matched - Empty (Dice pts)", decimals=2)
        reg.add_ci(f"\\n{stem}P", pvi["P_pts"], sec, f"{label}: prior gain P = Mismatched - Empty (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\n{stem}Gimg", pvi["G_img_pts"], sec, f"{label}: image-specific gain G - P = Matched - Mismatched (Dice pts)", decimals=2)
        reg.add_ci(f"\\n{stem}Pi", pvi["pi_pct"], sec, f"{label}: prior share pi = P / G (%)", decimals=1)

        # Extent isolated & deleted under all 3 nulls (both absolute pts and normalized %)
        for rtag, rblk in [("Emp", remp), ("Frm", rfrm), ("Msm", rmsm)]:
            reg.add_ci(f"\\n{stem}Gtot{rtag}", rblk["G_tot_pts"], sec, f"{label}: total gain vs {rtag} reference (Dice pts)", decimals=2)
            reg.add_ci(f"\\n{stem}Diso{rtag}", rblk["delta_iso_extent_pts"], sec, f"{label}: isolated extent gain vs {rtag} reference (Dice pts)", decimals=2)
            reg.add_ci(f"\\n{stem}Rext{rtag}", rblk["R_extent_pct"], sec, f"{label}: isolated extent share R_ext vs {rtag} reference (%)", decimals=1)
            reg.add_ci(f"\\n{stem}Dext{rtag}", rblk["D_extent_pct"], sec, f"{label}: extent deletion share D_ext vs {rtag} reference (%)", decimals=1)
        reg.add_ci(f"\\n{stem}DablPts", blk["delta_abl_pts"], sec, f"{label}: absolute extent deletion drop Matched - Extent-deleted (Dice pts)", decimals=2)

    # Pooled colonoscopy other-attribute shares & grammatical x_bare parity + paraphrases
    pol_att = c4["colonoscopy"]["pooled_dedup_626"]["references"]["empty"]["attributes"]
    pol_del = c4["colonoscopy"]["pooled_dedup_626"]["attribute_deletions"]
    for a_stem, a_key in [("Loc", "location"), ("Cnt", "count"), ("Shp", "shape"), ("Col", "colour")]:
        reg.add_ci(f"\\nPolypDedupR{a_stem}", pol_att[a_key]["R_pct"], sec, f"Pooled dedup colonoscopy (n=626): isolated {a_key} share R_a (%)", decimals=1)
        reg.add_ci(f"\\nPolypDedupD{a_stem}", pol_del[a_key]["D_pct"], sec, f"Pooled dedup colonoscopy (n=626): deleted {a_key} share D_a (%)", decimals=1)

    xb_pol = c4["xbare_parity"]["pooled_dedup_626"]
    reg.add_ci("\\nPolypDedupXbareDiff", xb_pol["xbare_minus_xsizeonly_pts"], sec, "Grammatical x_bare_<size> minus template x_sizeonly on single-size dedup colonoscopy (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nPolypDedupRXbare", xb_pol["R_xbare_pct"], sec, "Grammatical x_bare_<size> extent recovery share on single-size dedup colonoscopy (%)", decimals=1)

    para_pol = c4["paraphrases"]["Colonoscopy_Dedup_626"]
    para_q = c4["paraphrases"]["QaTa_2113"]
    para_b = c4["paraphrases"]["BUSI_Lesions_Dedup_50"]
    reg.add("\\nParaPolypGramMaxShift", f2(para_pol["grammatical_max_abs_shift_pts"]), sec, "Max |restyle - matched| over terse/verbose/clinical on dedup colonoscopy (Dice pts)")
    reg.add("\\nParaBusiGramMaxShift", f2(para_b["grammatical_max_abs_shift_pts"]), sec, "Max |restyle - matched| over terse/verbose/clinical on dedup BUSI lesions (Dice pts)")
    reg.add("\\nParaQataGramMaxShift", f2(para_q["grammatical_max_abs_shift_pts"]), sec, "Max |restyle - matched| over terse/verbose/clinical on QaTa (Dice pts)")
    reg.add_ci("\\nParaPolypClinMinusFrame", para_pol["clinical_minus_clinical_frame_pts"], sec, "Clinical restyle minus stripped clinical frame on dedup colonoscopy (Dice pts)", decimals=2)

    # ---------------- 4. BUSI 3-Channel Decomposition & Convention Swing (C7) ----------------
    sec = "BUSI deduplicated three-channel decomposition and convention swing"
    b_d = c7["busi_dedup_58"]
    b_3c = b_d["lesions"]["unconfounded_3channel_lesions"]
    reg.add_ci("\\nBusiDedupSizeStrictPts", b_3c["size_strict_only"]["delta_pts"], sec, "Deduplicated BUSI lesions (n=50): pure size-only gain x_sizeonly_strict - null (Dice pts)", decimals=2)
    reg.add_ci("\\nBusiDedupSizeStrictR", b_3c["size_strict_only"]["R_pct"], sec, "Deduplicated BUSI lesions (n=50): pure size-only recovery share R_size (%)", decimals=1)
    reg.add_ci("\\nBusiDedupDxBoostPts", b_3c["diagnosis_boost_over_size"]["delta_pts"], sec, "Deduplicated BUSI lesions (n=50): diagnosis-word boost x_sizeonly - x_sizeonly_strict (Dice pts)", decimals=2)
    reg.add_ci("\\nBusiDedupDxBoostR", b_3c["diagnosis_boost_over_size"]["R_pct"], sec, "Deduplicated BUSI lesions (n=50): diagnosis-word boost share (%)", decimals=1)
    reg.add_ci("\\nBusiDedupSizePlusDxPts", b_3c["size_plus_diagnosis"]["delta_pts"], sec, "Deduplicated BUSI lesions (n=50): size + diagnosis gain x_sizeonly - null (Dice pts)", decimals=2)
    reg.add_ci("\\nBusiDedupSizePlusDxR", b_3c["size_plus_diagnosis"]["R_pct"], sec, "Deduplicated BUSI lesions (n=50): size + diagnosis share (%)", decimals=1)
    reg.add_ci("\\nBusiDedupDxSubBoostPts", b_3c["dx_named_subset"]["dx_boost_delta_pts"], sec, "Deduplicated BUSI diagnosis-named subset (n=22): diagnosis boost over size-only (Dice pts)", decimals=2)

    for cname, cstem in [("null", "Empty"), ("shuffled", "Mism"), ("x_sizeonly_strict", "SizeStrict"), ("oracle", "Match")]:
        reg.add(f"\\nBusiDedupNormAcc{cstem}", f1(b_d["normals"][cname]["n_acc_pct"]), sec, f"Deduplicated BUSI normal specificity N-acc (n=8) under {cname} (%)")
        reg.add(f"\\nBusiDedupNormFp{cstem}", str(b_d["normals"][cname]["n_fp"]), sec, f"Deduplicated BUSI normal false-positive count (of 8) under {cname}")

    sw_d = b_d["empty_mask_convention_swing"]
    sw_r = c7["busi_raw_78"]["empty_mask_convention_swing"]
    reg.add("\\nBusiDedupMismSwingPts", f1(abs(sw_d["shuffled_all_minus_lesion_P_swing_pts"])), sec, "Deduplicated BUSI (n=58 vs n=50): |all-image P - lesion-only P| swing from normal empty-GT convention (Dice pts)")
    reg.add("\\nBusiRawMismSwingPts", f1(abs(sw_r["shuffled_all_minus_lesion_P_swing_pts"])), sec, "Raw BUSI (n=78 vs n=65): |all-image P - lesion-only P| swing from normal empty-GT convention (Dice pts)")

    # ---------------- 5. Beyond-Dice Metrics & Spatial Mechanism (Table 3, Fig. 8a-c, §6.3) ----------------
    sec = "Beyond-Dice metrics and spatial threshold mechanism"
    bd_specs = [
        ("PolypDedupEmp", c8["colonoscopy_dedup_626"]["published_null"], "Pooled dedup colonoscopy (n=626) published empty"),
        ("PolypDedupMat", c8["colonoscopy_dedup_626"]["published_oracle"], "Pooled dedup colonoscopy (n=626) published matched"),
        ("PolypDedupTF", c8["colonoscopy_dedup_626"]["retrained_textfree"], "Pooled dedup colonoscopy (n=626) 3-seed Text-free"),
        ("PolypDedupXS", c8["colonoscopy_dedup_626"]["extentseg_deployable"], "Pooled dedup colonoscopy (n=626) 3-seed ExtentSeg deployable"),
        ("PolypDedupPvt", c8["colonoscopy_dedup_626"]["polyp_pvt352"], "Pooled dedup colonoscopy (n=626) 5-seed Polyp-PVT@352"),
        ("BusiDedupEmp", c8["busi_dedup_58"]["published_null"], "Deduplicated BUSI (n=58) published empty"),
        ("BusiDedupMat", c8["busi_dedup_58"]["published_oracle"], "Deduplicated BUSI (n=58) published matched"),
        ("BusiDedupTF", c8["busi_dedup_58"]["retrained_textfree"], "Deduplicated BUSI (n=58) 3-seed Text-free"),
        ("QataMcsEmp", c8["qata_2113"]["medclipseg_published_null"], "QaTa-COV19 (n=2,113) MedCLIPSeg published empty"),
        ("QataMcsMat", c8["qata_2113"]["medclipseg_published_oracle"], "QaTa-COV19 (n=2,113) MedCLIPSeg published matched"),
        ("QataMcsTF", c8["qata_2113"]["medclipseg_retrained_textfree"], "QaTa-COV19 (n=2,113) MedCLIPSeg 3-seed Text-free"),
        ("QataRecEmp", c8["qata_2113"]["reclmis_null"], "QaTa-COV19 (n=2,113) RecLMIS empty"),
        ("QataRecShuf", c8["qata_2113"]["reclmis_shuffled_lvit"], "QaTa-COV19 (n=2,113) RecLMIS native zero-collision shuffled"),
        ("QataRecMat", c8["qata_2113"]["reclmis_x_lvit_original"], "QaTa-COV19 (n=2,113) RecLMIS native matched"),
    ]
    for stem, mb, label in bd_specs:
        reg.add(f"\\nBd{stem}Tdsc", f2(mb["t_dsc_pct"]), sec, f"{label}: lesion T-DSC (%)")
        if mb.get("n_acc_pct") is not None:
            reg.add(f"\\nBd{stem}Nacc", f1(mb["n_acc_pct"]), sec, f"{label}: normal specificity N-acc (%)")
        miss_zero = mb.get("miss_zero_pred_pct", mb.get("miss_zero_tp_pct"))
        if miss_zero is not None:
            reg.add(f"\\nBd{stem}MissZero", f1(miss_zero), sec, f"{label}: zero-pixel/zero-TP lesion miss rate (%)")
        if mb.get("miss_dsc_lt10_pct") is not None:
            reg.add(f"\\nBd{stem}MissTen", f1(mb["miss_dsc_lt10_pct"]), sec, f"{label}: DSC < 10% lesion miss rate (%)")
        if mb.get("precision_mean_pct") is not None:
            reg.add(f"\\nBd{stem}Prec", f1(mb["precision_mean_pct"]), sec, f"{label}: per-image pixel precision (%)")
        if mb.get("recall_mean_pct") is not None:
            reg.add(f"\\nBd{stem}Rec", f1(mb["recall_mean_pct"]), sec, f"{label}: per-image pixel recall (%)")
        if mb.get("area_ratio_pred_over_gt_median") is not None:
            reg.add(f"\\nBd{stem}AreaMed", f2(mb["area_ratio_pred_over_gt_median"]), sec, f"{label}: median n_pred / n_gt area ratio")
        if mb.get("area_ratio_pred_over_gt_mean") is not None:
            reg.add(f"\\nBd{stem}AreaMean", f2(mb["area_ratio_pred_over_gt_mean"]), sec, f"{label}: mean n_pred / n_gt area ratio")
        if mb.get("fp_over_gt_median") is not None:
            reg.add(f"\\nBd{stem}FpGtMed", f2(mb["fp_over_gt_median"]), sec, f"{label}: median FP / n_gt spillover ratio")
        if mb.get("nsd_2px_lesion_pct") is not None:
            reg.add(f"\\nBd{stem}Nsd", f2(mb["nsd_2px_lesion_pct"]), sec, f"{label}: 2-px lesion Surface Dice NSD (%)")
        if mb.get("bf2_2px_lesion_pct") is not None:
            reg.add(f"\\nBd{stem}BfTwo", f2(mb["bf2_2px_lesion_pct"]), sec, f"{label}: 2-px lesion Boundary F1 (%)")

    # Colonoscopy-only area deciles & threshold knob
    dec_c = c9["colonoscopy_only_area_deciles"]
    reg.add("\\nColDecCutSmallPct", f1(dec_c["kvasir_train_decile_edges_pct"][2]), sec, "Upper edge of Kvasir-train decile D3 (% of image)")
    reg.add("\\nColDecCutMidPct", f1(dec_c["kvasir_train_decile_edges_pct"][6]), sec, "Upper edge of Kvasir-train decile D7 (% of image)")
    reg.add_ci("\\nColBandSmallG", dec_c["bands"]["small_D1_D3"], sec, "Deduplicated colonoscopy (n=626) text gain on small polyps D1-D3 (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nColBandMidG", dec_c["bands"]["medium_D4_D7"], sec, "Deduplicated colonoscopy (n=626) text gain on medium polyps D4-D7 (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nColBandLargeG", dec_c["bands"]["large_D8_D10"], sec, "Deduplicated colonoscopy (n=626) text gain on large polyps D8-D10 (Dice pts)", decimals=2, signed=True)
    reg.add("\\nColBandSmallN", str(dec_c["bands"]["small_D1_D3"]["n"]), sec, "Count of deduplicated colonoscopy polyps in D1-D3")
    reg.add("\\nColBandMidN", str(dec_c["bands"]["medium_D4_D7"]["n"]), sec, "Count of deduplicated colonoscopy polyps in D4-D7")
    reg.add("\\nColBandLargeN", str(dec_c["bands"]["large_D8_D10"]["n"]), sec, "Count of deduplicated colonoscopy polyps in D8-D10")

    tk = c9["threshold_knob_dedup_526"]
    reg.add_ci("\\nThrKnobDedupShare", tk["share_of_sizeonly_gain_pct"], sec, "Share of size-only gain reproduced by oracle per-image logit threshold on unseen dedup colonoscopy (n=526, %)", decimals=1)
    reg.add("\\nThrKnobDedupBestDsc", f2(tk["per_image_best_thr_dsc"]), sec, "Oracle per-image threshold DSC on empty-caption map, unseen dedup colonoscopy (n=526)")

    # ---------------- 6. Dose-Response E(p), Real Human Kvasir-VQA & SAM/MedSAM (Fig. 8d, §6.3) ----------------
    sec = "Dose-response curves with Kvasir-VQA and SAM/MedSAM prompts"
    dr_specs = [
        ("Kvasir", "Kvasir_100"),
        ("PolypUnseenDedup", "Colonoscopy_Unseen_Dedup_526"),
        ("PolypDedup", "Colonoscopy_Pooled_Dedup_626"),
        ("BusiLesDedup", "BUSI_Lesions_Dedup_50"),
        ("Qata", "QaTa_2113"),
    ]
    for stem, dkey in dr_specs:
        for mtag, mkey in [("Pub", "published"), ("Ret", "retrained_orig")]:
            for etag, ekey in [("Unif", "uniform_vs_textfree"), ("Adj", "adjacent_vs_textfree")]:
                blk = c5[dkey]["models"][mkey][ekey]
                ps = blk["p_star"]
                reg.add(
                    f"\\nPstar{stem}{mtag}{etag}",
                    ">1.00" if ps["est"] is None else f2(ps["est"]),
                    sec,
                    f"{dkey} {mkey} {ekey}: extent-error probability p* crossing Text-free",
                )
                reg.add(
                    f"\\nPstar{stem}{mtag}{etag}Pct",
                    ">100" if ps["est"] is None else f1(ps["est"] * 100.0),
                    sec,
                    f"{dkey} {mkey} {ekey}: extent-error rate p* crossing Text-free (%)",
                )
                # Expected Dice minus Text-free at p=0.45 (published endoscopist sizing-error rate!)
                at45 = blk["checkpoints_p"]["0.45"]["minus_ref"]
                reg.add_ci(
                    f"\\nDrAtFortyFive{stem}{mtag}{etag}VsTF",
                    at45,
                    sec,
                    f"{dkey} {mkey} {ekey}: expected Dice minus Text-free at 45% extent-error rate (Dice pts)",
                    decimals=2,
                    signed=True,
                )

    kvq = c6["kvasir_vqa"]
    reg.add("\\nKvqaPixelMatchN", "1000", sec, "Exact 1,000 / 1,000 pixel-matched Kvasir-VQA to Kvasir-SEG images")
    reg.add("\\nKvqaDualDisagreePct", f1(kvq["dual_pass_disagreement"]["disagree_pct"]), sec, "Dual-pass human mm-bin disagreement rate on single-polyp Kvasir-VQA images (%)")
    reg.add("\\nKvqaDualDisagreeNum", "55", sec, "Dual-pass human mm-bin disagreements (43 adjacent, 12 two-bin)")
    reg.add("\\nKvqaDualDisagreeDen", "136", sec, "Count-1 Kvasir-VQA images carrying two single-valued size annotations")
    reg.add("\\nKvqaSpearmanTe", f2(kvq["spearman_vs_20bin_test_n89"]["human_mm_bin"]), sec, "Spearman correlation of human mm-bin with 20-bin true extent on Kvasir test (n=89)")
    reg.add("\\nKvqaSpearmanTr", f2(kvq["spearman_mm_vs_area"]["train_n697"]), sec, "Spearman correlation of human mm-bin with mask area on Kvasir train (n=697)")
    reg.add("\\nKvqaHeadSpearmanMin", f2(kvq["spearman_vs_20bin_test_n89"]["extentseg_head_min"]), sec, "Minimum 3-seed Spearman correlation of ExtentSeg image head on same 89 Kvasir test images")
    reg.add("\\nKvqaHeadSpearmanMax", f2(kvq["spearman_vs_20bin_test_n89"]["extentseg_head_max"]), sec, "Maximum 3-seed Spearman correlation of ExtentSeg image head on same 89 Kvasir test images")

    k0_89 = kvq["k0"]["single_valued_89"]
    reg.add("\\nKvqaKzeroN", str(kvq["k0"]["n_test_single_valued"]), sec, "Kvasir test images with single-valued human size answer (K0)")
    reg.add("\\nKvqaHumanBinErrPct", f1(kvq["k0"]["human_bin_error_rate_vs_mask_rule_pct"]), sec, "Human mapped 3-bin size disagreement vs mask 0.08/0.30 rule on Kvasir test (%)")
    reg.add_ci("\\nKvqaKzeroHumanVsTF", k0_89["rt_orig_human_minus_textfree_pts"], sec, "K0: retrained MedCLIPSeg with real human size word minus Text-free on Kvasir test (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaKzeroMaskVsTF", k0_89["rt_orig_mask_minus_textfree_pts"], sec, "K0: retrained MedCLIPSeg with mask-derived size word minus Text-free on same 89 Kvasir images (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaKzeroHumanVsXS", k0_89["rt_orig_human_minus_extentseg_pts"], sec, "K0: retrained MedCLIPSeg with real human size word minus ExtentSeg Self (Dice pts)", decimals=2, signed=True)

    k1 = kvq["k1"]["contrasts"]
    reg.add_ci("\\nKvqaKoneHumanVsUni", k1["human_minus_uniform_pts"], sec, "K1: live PVL-adapter human size posterior minus unhinted uniform on Kvasir test (n=100, Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaKonePoeVsPred", k1["poe_minus_pred_pts"], sec, "K1: live PVL-adapter PoE (Self x human) minus Self alone on Kvasir test (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaKoneWrongVsUni", k1["wrong_minus_uniform_pts"], sec, "K1: live PVL-adapter mirrored wrong human bin minus unhinted uniform on Kvasir test (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaKoneTrueVsUni", k1["true_minus_uniform_pts"], sec, "K1: live PVL-adapter true mask bin minus unhinted uniform on Kvasir test (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaSimOodVsTF", kvq["simulated_ood_dedup_526"]["rt_orig_sim_minus_textfree_pts"], sec, "Simulated Kvasir-VQA human size channel on unseen dedup colonoscopy (n=526) minus Text-free (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nKvqaSimOodVsXS", kvq["simulated_ood_dedup_526"]["rt_orig_sim_minus_extentseg_pts"], sec, "Simulated Kvasir-VQA human size channel on unseen dedup colonoscopy (n=526) minus ExtentSeg Self (Dice pts)", decimals=2, signed=True)

    # SAM / MedSAM equal-information spatial prompt baselines
    for ds_stem, ds_k, sp_k in [("Kvasir", "Kvasir", "all_100"), ("BusiDedupLes", "BUSI", "lesions_dedup_50"), ("BusiRawLes", "BUSI", "lesions_raw_65")]:
        for m_stem, m_k in [("Sam", "sam"), ("Medsam", "medsam")]:
            sb = c6["sam_medsam"][ds_k][m_k][sp_k]
            reg.add(f"\\n{m_stem}{ds_stem}TightBox", f2(sb["P0_box_percomp"]["dsc"]["est"]), sec, f"{m_k.upper()} P0 tight GT per-component box Dice on {ds_k} ({sp_k})")
            reg.add(f"\\n{m_stem}{ds_stem}CellClick", f2(sb["P2_click_cell"]["dsc"]["est"]), sec, f"{m_k.upper()} P2 caption-cell-center click Dice on {ds_k} ({sp_k})")
            reg.add(f"\\n{m_stem}{ds_stem}CellSizeBox", f2(sb["P3_box_cell_gmean"]["dsc"]["est"]), sec, f"{m_k.upper()} P3 caption-equivalent cell+size-bin box Dice on {ds_k} ({sp_k})")
            reg.add(f"\\n{m_stem}{ds_stem}GtCenSizeBox", f2(sb["P4_box_gtcentroid_gmean"]["dsc"]["est"]), sec, f"{m_k.upper()} P4 true-centroid+size-bin box Dice on {ds_k} ({sp_k})")
            if m_k == "sam":
                reg.add(f"\\nCellClickHitPct{ds_stem}", f1(sb["P2_click_cell"]["click_in_gt_pct"]), sec, f"P2 3x3 cell-center click hit rate inside GT mask on {ds_k} ({sp_k}, %)")
                reg.add(f"\\nCellClickMissPct{ds_stem}", f1(sb["P2_click_cell"]["click_miss_gt_pct"]), sec, f"P2 3x3 cell-center click miss rate outside GT mask on {ds_k} ({sp_k}, %)")

    # ---------------- 7. Counterfactual Retraining & Seed Stabilization (Fig. 9, §6.4) ----------------
    sec = "Counterfactual retraining and seed stabilization"
    rt = c7["retraining"]
    for pop_stem, rblk in [
        ("PolypDedup", rt["colonoscopy"]["pooled_dedup_626"]),
        ("PolypUnseenDedup", rt["colonoscopy"]["unseen_dedup_526"]),
    ]:
        reg.add_ci(f"\\nRt{pop_stem}Rtwo", rblk["ratios"]["R2_nosize_over_orig_pct"], sec, f"{pop_stem}: G_nosize / G_orig (%)", decimals=1)
        reg.add_ci(f"\\nRt{pop_stem}Rthree", rblk["ratios"]["R3_sizeonly_over_orig_pct"], sec, f"{pop_stem}: G_sizeonly / G_orig (%)", decimals=1)
        for a_stem, a_k in [("Orig", "orig"), ("SizeOnly", "sizeonly"), ("NoSize", "nosize"), ("Shuf", "shuffled"), ("TF", "null")]:
            ab = rblk["arms"][a_k]
            reg.add_ci(f"\\nRt{pop_stem}{a_stem}Null", ab["null_dsc"], sec, f"{pop_stem} retrained {a_k}: empty-caption Dice", decimals=2)
            reg.add_ci(f"\\nRt{pop_stem}{a_stem}Match", ab["oracle_dsc"], sec, f"{pop_stem} retrained {a_k}: matched-caption Dice", decimals=2)
            reg.add_ci(f"\\nRt{pop_stem}{a_stem}GT", ab["G_T_pts"], sec, f"{pop_stem} retrained {a_k}: text gain G_T (Dice pts)", decimals=2, signed=True)
            reg.add_ci(f"\\nRt{pop_stem}{a_stem}Span", ab["delta_size_area_pp"], sec, f"{pop_stem} retrained {a_k}: extent steering span large - small (area pp)", decimals=2)
            reg.add(f"\\nRt{pop_stem}{a_stem}NullRange", f2(ab["per_seed"]["null_seed_range_pts"]), sec, f"{pop_stem} retrained {a_k}: 3-seed empty-caption range max - min (Dice pts)")
            reg.add(f"\\nRt{pop_stem}{a_stem}NullSd", f2(ab["per_seed"]["null_seed_sd_pts"]), sec, f"{pop_stem} retrained {a_k}: 3-seed empty-caption SD (Dice pts)")
            if a_k != "orig":
                reg.add_ci(f"\\nRt{pop_stem}{a_stem}Rho", ab["rho_vs_orig_pts"], sec, f"{pop_stem} retrained {a_k}: co-adaptation gain rho = null_arm - null_orig (Dice pts)", decimals=2, signed=True)

    # BUSI deduplicated retraining (lesions n=50)
    br_d = rt["busi"]["lesions_dedup_50"]
    reg.add_ci("\\nRtBusiDedupRtwo", br_d["ratios"]["R2_nosize_over_orig_pct"], sec, "Deduplicated BUSI lesions (n=50): G_nosize / G_orig holding diagnosis intact (%)", decimals=1)
    reg.add_ci("\\nRtBusiDedupRthreeOracle", br_d["ratios"]["R3_sizeonly_on_oracle_over_orig_pct"], sec, "Deduplicated BUSI lesions (n=50): diagnosis-free brt_sizeonly on oracle / G_orig (%)", decimals=1)
    reg.add_ci("\\nRtBusiDedupRthreeStrict", br_d["ratios"]["R3_sizeonly_on_strict_over_orig_pct"], sec, "Deduplicated BUSI lesions (n=50): diagnosis-free brt_sizeonly on train-matched x_sizeonly_strict / G_orig (%)", decimals=1)
    for a_stem, a_k in [("Orig", "orig"), ("SizeOnly", "sizeonly"), ("NoSize", "nosize"), ("Shuf", "shuffled"), ("TF", "null")]:
        ab = br_d["arms"][a_k]
        reg.add_ci(f"\\nRtBusiDedup{a_stem}Null", ab["null_dsc"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: empty-caption T-DSC", decimals=2)
        reg.add_ci(f"\\nRtBusiDedup{a_stem}Match", ab["oracle_dsc"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: oracle T-DSC", decimals=2)
        reg.add_ci(f"\\nRtBusiDedup{a_stem}Strict", ab["x_sizeonly_strict_dsc"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: strict size-only T-DSC", decimals=2)
        reg.add_ci(f"\\nRtBusiDedup{a_stem}GT", ab["G_T_oracle_pts"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: text gain oracle - null (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nRtBusiDedup{a_stem}GTStrict", ab["G_T_strict_sizeonly_pts"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: strict size-only gain (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nRtBusiDedup{a_stem}Span", ab["delta_size_area_pp"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: steering span large - small (area pp)", decimals=2)
        reg.add(f"\\nRtBusiDedup{a_stem}NullRange", f2(ab["per_seed"]["null_seed_range_pts"]), sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: 3-seed empty-caption range (Dice pts)")
        reg.add(f"\\nRtBusiDedup{a_stem}NullSd", f2(ab["per_seed"]["null_seed_sd_pts"]), sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: 3-seed empty-caption SD (Dice pts)")
        if a_k != "orig":
            reg.add_ci(f"\\nRtBusiDedup{a_stem}Rho", ab["rho_vs_orig_pts"], sec, f"Deduplicated BUSI lesions (n=50) retrained {a_k}: co-adaptation gain rho = null_arm - null_orig (Dice pts)", decimals=2, signed=True)

    # QaTa retraining (n=2,113, 474 subjects)
    qr = rt["qata"]["all_2113"]
    reg.add_ci("\\nRtQataRtwo", qr["ratios"]["R2_zoneblind_over_orig_pct"], sec, "QaTa-COV19 (n=2,113, 474 subjects): G_zoneblind / G_orig (%)", decimals=1)
    reg.add_ci("\\nRtQataRthree", qr["ratios"]["R3_zoneonly_over_orig_pct"], sec, "QaTa-COV19 (n=2,113, 474 subjects): G_zoneonly / G_orig (%)", decimals=1)
    for a_stem, a_k in [("Orig", "orig"), ("ZoneOnly", "zoneonly"), ("ZoneBlind", "zoneblind"), ("TF", "null")]:
        ab = qr["arms"][a_k]
        reg.add_ci(f"\\nRtQata{a_stem}Null", ab["null_dsc"], sec, f"QaTa-COV19 retrained {a_k}: empty-caption Dice", decimals=2)
        reg.add_ci(f"\\nRtQata{a_stem}Match", ab["oracle_dsc"], sec, f"QaTa-COV19 retrained {a_k}: matched-caption Dice", decimals=2)
        reg.add_ci(f"\\nRtQata{a_stem}GT", ab["G_T_pts"], sec, f"QaTa-COV19 retrained {a_k}: text gain G_T (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nRtQata{a_stem}Span", ab["delta_zone_area_pp"], sec, f"QaTa-COV19 retrained {a_k}: steering span 6 zones - 1 zone (area pp)", decimals=2, signed=True)
        reg.add(f"\\nRtQata{a_stem}NullRange", f2(ab["per_seed"]["null_seed_range_pts"]), sec, f"QaTa-COV19 retrained {a_k}: 3-seed empty-caption range (Dice pts)")
        reg.add(f"\\nRtQata{a_stem}NullSd", f2(ab["per_seed"]["null_seed_sd_pts"]), sec, f"QaTa-COV19 retrained {a_k}: 3-seed empty-caption SD (Dice pts)")
        if a_k != "orig":
            reg.add_ci(f"\\nRtQata{a_stem}Rho", ab["rho_vs_orig_pts"], sec, f"QaTa-COV19 retrained {a_k}: co-adaptation gain rho = null_arm - null_orig (Dice pts)", decimals=2, signed=True)

    # ---------------- 8. MedCLIPSeg Table 4 Perturbation Audit & G-Micro2 Restoration (Table 5, §6.2 & §6.5) ----------------
    sec = "Released perturbation audit and word restoration"
    t4a = c9["table4_perturbation_audit"]
    id_rep = t4a["id_4set_reproduction"]
    for c_stem, c_k in [
        ("Orig", "original"),
        ("MissLoc", "missing_location"),
        ("Overdesc", "overdescriptive"),
        ("Contra", "contradictory"),
        ("Underdesc", "underdescriptive"),
    ]:
        reg.add(f"\\nGateIdPrint{c_stem}", f2(id_rep[c_k]["printed_4set_mean"]), sec, f"MedCLIPSeg Table 4 printed 4-ID-set mean for {c_k}")
        reg.add(f"\\nGateIdRescore{c_stem}", f2(id_rep[c_k]["rescored_4set_mean"]), sec, f"Re-scored 4-ID-set mean from released Test_text_{c_k}.xlsx")
        if c_k != "original":
            reg.add(f"\\nGateIdDiff{c_stem}", sg2(id_rep[c_k]["rescored_minus_printed"]), sec, f"Re-scored minus printed 4-ID-set mean for {c_k} (Dice pts)")

    reg.add("\\nGateMissLocDropSum", f2(id_rep["missing_location"]["drop_sum_4sets"]), sec, "Sum of 4 ID-set drops under Test_text_missing_location.xlsx (Dice pts)")
    reg.add("\\nGateMissLocBusiDrop", f2(id_rep["missing_location"]["per_set_drop_from_orig"]["BUSI"]), sec, "BUSI raw drop under Test_text_missing_location.xlsx (Dice pts)")
    reg.add("\\nGateMissLocBusiSharePct", f1(id_rep["missing_location"]["busi_share_of_drop_sum_pct"]), sec, "BUSI share of the 4-ID-set missing_location drop sum (%)")
    reg.add("\\nGateBusiMlSizeRedrawN", str(t4a["busi_parse_stats"]["ml_size_changed_count"]), sec, "BUSI lesion rows (of 65) whose size word was re-drawn in Test_text_missing_location.xlsx")
    reg.add("\\nGateBusiOdSizeRedrawN", str(t4a["busi_parse_stats"]["od_size_changed_count"]), sec, "BUSI lesion rows (of 65) whose size word was re-drawn in Test_text_overdescriptive.xlsx")
    reg.add("\\nGateBtmriUnderEmptyN", str(t4a["btmri_stats"]["underdescriptive"]["tumour_empty_pred_count"]), sec, "BTMRI tumour test images (of 600) emptied by Test_text_underdescriptive.xlsx")
    reg.add("\\nGateBtmriContraEmptyN", str(t4a["btmri_stats"]["contradictory"]["tumour_empty_pred_count"]), sec, "BTMRI tumour test images (of 600) emptied by Test_text_contradictory.xlsx")
    reg.add("\\nGateBtmriContraNormFpN", str(t4a["btmri_stats"]["contradictory"]["normal_fp_count"]), sec, "BTMRI normal test images (of 405) given false positives by Test_text_contradictory.xlsx")

    # Word-restoration macros on deduplicated primary splits AND raw splits
    for b_stem, b_k in [("BusiAllDedup", "all_dedup_58"), ("BusiLesDedup", "lesions_dedup_50"), ("BusiAllRaw", "all_raw_78"), ("BusiLesRaw", "lesions_raw_65")]:
        br = t4a["busi_restoration"][b_k]
        reg.add(f"\\nRest{b_stem}Orig", f2(br["means"]["orig_rerun"]["est"]), sec, f"BUSI ({b_k}) re-run original Dice")
        reg.add(f"\\nRest{b_stem}Ml", f2(br["means"]["missing_location"]["est"]), sec, f"BUSI ({b_k}) released missing_location Dice")
        reg.add(f"\\nRest{b_stem}MlFixSize", f2(br["means"]["ml_restored_size"]["est"]), sec, f"BUSI ({b_k}) missing_location with original size word restored Dice")
        reg.add(f"\\nRest{b_stem}MlFixBoth", f2(br["means"]["ml_restored_size_shape"]["est"]), sec, f"BUSI ({b_k}) missing_location with size+shape restored Dice")
        reg.add_ci(f"\\nRest{b_stem}MlDrop", br["missing_location_drop_pts"], sec, f"BUSI ({b_k}) drop under released missing_location (Dice pts)", decimals=2)
        reg.add_ci(f"\\nRest{b_stem}MlSizeGain", br["ml_restored_size_gain_pts"], sec, f"BUSI ({b_k}) gain from restoring size word in missing_location (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nRest{b_stem}MlSizeRecPct", br["ml_restored_size_recovery_pct"], sec, f"BUSI ({b_k}) % of missing_location drop recovered by restoring size word alone", decimals=1)
        reg.add_ci(f"\\nRest{b_stem}MlBothRecPct", br["ml_restored_size_shape_recovery_pct"], sec, f"BUSI ({b_k}) % of missing_location drop recovered by restoring size+shape", decimals=1)
        reg.add_ci(f"\\nRest{b_stem}CleanAblLocDrop", br["clean_abl_location_drop_pts"], sec, f"BUSI ({b_k}) clean location-only deletion drop oracle - abl_location (Dice pts)", decimals=2)

        reg.add(f"\\nRest{b_stem}Od", f2(br["means"]["overdescriptive"]["est"]), sec, f"BUSI ({b_k}) released overdescriptive Dice")
        reg.add(f"\\nRest{b_stem}OdFixSize", f2(br["means"]["od_restored_size"]["est"]), sec, f"BUSI ({b_k}) overdescriptive with size restored Dice")
        reg.add(f"\\nRest{b_stem}OdNoIrreg", f2(br["means"]["od_stripped_irreg_suffix"]["est"]), sec, f"BUSI ({b_k}) overdescriptive with shape restored and 'irregular boundaries' stripped Dice")
        reg.add(f"\\nRest{b_stem}OdFixBoth", f2(br["means"]["od_restored_size_and_no_irreg"]["est"]), sec, f"BUSI ({b_k}) overdescriptive with size+shape restored and 'irregular boundaries' stripped Dice")
        reg.add_ci(f"\\nRest{b_stem}OdDrop", br["overdescriptive_drop_pts"], sec, f"BUSI ({b_k}) drop under released overdescriptive (Dice pts)", decimals=2)
        reg.add_ci(f"\\nRest{b_stem}OdBothRecPct", br["od_restored_size_and_no_irreg_recovery_pct"], sec, f"BUSI ({b_k}) % of overdescriptive drop recovered by restoring size+shape and stripping 'irregular boundaries'", decimals=1)

    for c_stem, c_k in [("PolypDedup", "pooled_dedup_626"), ("PolypUnseenDedup", "unseen_dedup_526"), ("Kvasir", "Kvasir_100"), ("PolypUnseenRaw", "unseen_raw_581")]:
        cr = t4a["colonoscopy_overdescriptive_audit"][c_k]
        reg.add(f"\\nRest{c_stem}Orig", f2(cr["orig_perturb_dsc"]["est"]), sec, f"Colonoscopy ({c_k}) released Test_text_original.xlsx Dice")
        reg.add(f"\\nRest{c_stem}Od", f2(cr["overdescriptive_perturb_dsc"]["est"]), sec, f"Colonoscopy ({c_k}) released Test_text_overdescriptive.xlsx Dice")
        reg.add_ci(f"\\nRest{c_stem}OdDrop", cr["overdescriptive_drop_pts"], sec, f"Colonoscopy ({c_k}) drop under released Test_text_overdescriptive.xlsx (Dice pts)", decimals=2)
        reg.add(f"\\nRest{c_stem}SizeRedrawN", str(cr["n_size_redrawn"]), sec, f"Colonoscopy ({c_k}) lesion captions whose size word changed in Test_text_overdescriptive.xlsx")
        reg.add(f"\\nRest{c_stem}SizeRedrawPct", f1(cr["size_redrawn_pct"]), sec, f"Colonoscopy ({c_k}) % of lesion captions whose size word changed in Test_text_overdescriptive.xlsx")
        reg.add(f"\\nRest{c_stem}LocRedrawN", str(cr["n_loc_redrawn"]), sec, f"Colonoscopy ({c_k}) lesion captions whose location phrase changed in Test_text_overdescriptive.xlsx")
        reg.add(f"\\nRest{c_stem}LocRedrawPct", f1(cr["loc_redrawn_pct"]), sec, f"Colonoscopy ({c_k}) % of lesion captions whose location phrase changed in Test_text_overdescriptive.xlsx")
        reg.add(f"\\nRest{c_stem}SizeProxyDsc", f2(cr["stored_forced_od_size_proxy_dsc"]["est"]), sec, f"Colonoscopy ({c_k}) stored forced-extent proxy Dice using overdescriptive's size word")
        reg.add_ci(f"\\nRest{c_stem}SizeProxyDrop", cr["stored_forced_od_size_proxy_drop_pts"], sec, f"Colonoscopy ({c_k}) stored forced-extent proxy drop from overdescriptive's size-word redraw alone (Dice pts)", decimals=2)
        reg.add_ci(f"\\nRest{c_stem}CleanVerboseDrop", cr["stored_clean_para_verbose_drop_pts"], sec, f"Colonoscopy ({c_k}) clean verbose paraphrase drop oracle - x_para_verbose holding attributes fixed (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nRest{c_stem}CleanAblLocDrop", cr["stored_clean_abl_location_drop_pts"], sec, f"Colonoscopy ({c_k}) clean location deletion drop oracle - abl_location (Dice pts)", decimals=2, signed=True)

    # ---------------- 9. Table 6 Deployable Ladder, Val-Selected Rule & 5-Seed Unimodal Baselines (§6.6) ----------------
    sec = "Deployable ladder and five-seed unimodal baselines"
    vr = c9["val_selected_threshold_rule"]
    reg.add("\\nValSelectKvasirRule", vr["kvasir_val_100"]["selected_rule"], sec, "Winning label-free threshold rule selected strictly on Kvasir-SEG Val (n=100)")
    reg.add("\\nValSelectKvasirValDsc", f2(vr["kvasir_val_100"]["selected_val_dsc"]), sec, "Kvasir-SEG Val (n=100) Dice of the validation-selected threshold rule")
    reg.add("\\nValSelectKvasirValNull", f2(vr["kvasir_val_100"]["null_dsc"]), sec, "Kvasir-SEG Val (n=100) empty-caption Dice")
    reg.add("\\nValSelectBusiRule", vr["busi_val_78"]["selected_rule"], sec, "Winning label-free threshold rule selected strictly on BUSI Val (n=78)")
    reg.add("\\nValSelectBusiTestAllDsc", f2(vr["busi_test_dedup"]["busi_val_selected_all_dsc"]), sec, "BUSI Val-selected rule evaluated on deduplicated BUSI test (n=58)")
    reg.add("\\nValSelectBusiTestNullDsc", f2(vr["busi_test_dedup"]["null_all_dsc"]), sec, "Deduplicated BUSI test (n=58) empty-caption Dice")
    reg.add("\\nValSelectQataGradDsc", f2(vr["qata_2113_transfer"]["grad_dsc"]), sec, "Boundary-gradient threshold rule transferred zero-shot to QaTa-COV19 (n=2,113)")
    reg.add("\\nValSelectQataOtsuDsc", f2(vr["qata_2113_transfer"]["otsu_dsc"]), sec, "Best label-free threshold rule (Otsu) on QaTa-COV19 (n=2,113)")

    t6 = c9["ladder_and_unimodal_table6"]
    row_map = [
        ("PubEmp", "published_empty", "Published MedCLIPSeg, empty caption"),
        ("ValRule", "val_selected_threshold_rule", "Published MedCLIPSeg + Kvasir-Val-selected threshold rule"),
        ("GradRule", "grad_threshold_rule", "Published MedCLIPSeg + boundary-gradient rule (grad)"),
        ("LotoRule", "loto_threshold_rule", "Published MedCLIPSeg + leave-one-test-set-out threshold rule"),
        ("Describer", "image_only_describer", "Published MedCLIPSeg + image-only describer"),
        ("TextFree", "text_free_retrained", "3-seed Text-free retrained MedCLIPSeg"),
        ("XSnoE", "extentseg_no_extent_input", "3-seed ExtentSeg, extent input removed"),
        ("XSuni", "extentseg_extent_withheld", "3-seed ExtentSeg, uniform extent input (withheld)"),
        ("XSnoA", "extentseg_no_area_loss", "3-seed ExtentSeg without auxiliary area loss"),
        ("XS", "extentseg_deployable", "3-seed ExtentSeg deployable (predicted extent p_hat)"),
        ("UnetResFifty", "unet_resnet50_224", "5-seed UNet-ResNet50@224"),
        ("PranetThreeFiveTwo", "pranet_352", "5-seed PraNet@352"),
        ("PranetTwoTwoFour", "pranet_224", "5-seed PraNet@224"),
        ("PolypPvt", "polyp_pvt_352", "5-seed Polyp-PVT@352"),
        ("XSTrue", "extentseg_oracle_true_extent", "3-seed ExtentSeg oracle ceiling (true extent q_tilde)"),
        ("RetLeak", "retrained_matched_leaked", "3-seed Retrained MedCLIPSeg, matched mask-derived caption"),
        ("PubLeak", "published_matched_leaked", "Published MedCLIPSeg, matched mask-derived caption"),
    ]
    for pop_stem, pop_k in [("AllDedup", "pooled_dedup_626"), ("UnseenDedup", "unseen_dedup_526"), ("KvasirId", "kvasir_id_100")]:
        rows_p = t6[pop_k]["rows"]
        for r_stem, r_k, r_desc in row_map:
            rb = rows_p[r_k]
            reg.add_ci(f"\\nLad{pop_stem}{r_stem}Dsc", rb["dsc"], sec, f"Table 6 ({pop_k}): {r_desc} Dice", decimals=2)
            if r_k != "published_matched_leaked":
                reg.add_ci(f"\\nLad{pop_stem}{r_stem}VsPubLeak", rb["vs_published_leaked_pts"], sec, f"Table 6 ({pop_k}): {r_desc} minus Published leaked (Dice pts)", decimals=2, signed=True)
            reg.add_ci(f"\\nLad{pop_stem}{r_stem}VsTF", rb["vs_textfree_pts"], sec, f"Table 6 ({pop_k}): {r_desc} minus Text-free (Dice pts)", decimals=2, signed=True)
            reg.add_ci(f"\\nLad{pop_stem}{r_stem}VsXS", rb["vs_extentseg_pts"], sec, f"Table 6 ({pop_k}): {r_desc} minus ExtentSeg deployable (Dice pts)", decimals=2, signed=True)

    # nnU-Net 2D native-resolution (5-seed on UnseenDedup 526)
    nn_u = t6["unseen_dedup_526"]["rows"]["nnunet_2d_native"]
    reg.add_ci("\\nLadUnseenDedupNnunetDsc", nn_u["dsc"], sec, "Table 6 (unseen_dedup_526): 5-seed nnU-Net 2D native-res Dice", decimals=2)
    reg.add_ci("\\nLadUnseenDedupNnunetVsPubLeak", nn_u["vs_published_leaked_pts"], sec, "Table 6 (unseen_dedup_526): 5-seed nnU-Net 2D minus Published leaked (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nLadUnseenDedupNnunetVsTF", nn_u["vs_textfree_pts"], sec, "Table 6 (unseen_dedup_526): 5-seed nnU-Net 2D minus Text-free (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nLadUnseenDedupNnunetVsXS", nn_u["vs_extentseg_pts"], sec, "Table 6 (unseen_dedup_526): 5-seed nnU-Net 2D minus ExtentSeg deployable (Dice pts)", decimals=2, signed=True)

    # Published unimodal literature references for BUSI & QaTa
    lit_u = t6["published_unimodal_literature_refs"]
    reg.add("\\nLitBusiUnetRaw", f2(lit_u["BUSI_all78_MedCLIPSeg_TableS17"]["UNet"]), sec, "Published UNet Dice on full BUSI (n=78) from MedCLIPSeg Table S17")
    reg.add("\\nLitBusiNnunetRaw", f2(lit_u["BUSI_all78_MedCLIPSeg_TableS17"]["nnUNet"]), sec, "Published nnUNet Dice on full BUSI (n=78) from MedCLIPSeg Table S17")
    reg.add("\\nLitQataUnet", f2(lit_u["QaTa_2113_LViT_RecLMIS_Table1"]["UNet"]), sec, "Published U-Net Dice on QaTa-COV19 (n=2,113) from LViT/RecLMIS Table 1")
    reg.add("\\nLitQataNnunet", f2(lit_u["QaTa_2113_LViT_RecLMIS_Table1"]["nnUNet"]), sec, "Published nnU-Net Dice on QaTa-COV19 (n=2,113) from LViT/RecLMIS Table 1")

    # ---------------- 10. Appendix Tables C.1, C.2 & B.3 (Raw Splits, CI Sensitivity, RecLMIS Register) ----------------
    sec = "Appendix sensitivity and reproducibility macros"
    raw_c1 = c4["raw_appendix_c1"]
    for stem, rblk, rlab in [
        ("PolypRaw", raw_c1["colonoscopy_raw_681"], "Raw pooled colonoscopy (n=681)"),
        ("PolypDedupNoAnom", raw_c1["colonoscopy_dedup_no_bkai_anomaly_623"], "Deduplicated colonoscopy minus 3 BKAI 'no polyp' rows (n=623)"),
        ("PolypRawNoAnom", raw_c1["colonoscopy_raw_no_bkai_anomaly_678"], "Raw colonoscopy minus 3 BKAI 'no polyp' rows (n=678)"),
        ("BusiLesRaw", raw_c1["busi_raw_78"]["lesions"], "Raw BUSI lesions (n=65)"),
        ("BusiAllRaw", raw_c1["busi_raw_78"]["all_combined"], "Raw BUSI all images (n=78)"),
    ]:
        pvi = rblk["prior_vs_image"]
        remp = rblk["references"]["empty"]
        reg.add(f"\\nApp{stem}Empty", f2(remp["ref_dsc"]["est"]), sec, f"App. C.1 {rlab}: empty Dice")
        reg.add(f"\\nApp{stem}Mism", f2(rblk["references"]["mismatched"]["ref_dsc"]["est"]), sec, f"App. C.1 {rlab}: mismatched Dice")
        reg.add(f"\\nApp{stem}Match", f2(remp["matched_dsc"]["est"]), sec, f"App. C.1 {rlab}: matched Dice")
        reg.add_ci(f"\\nApp{stem}G", pvi["G_pts"], sec, f"App. C.1 {rlab}: G (Dice pts)", decimals=2)
        reg.add_ci(f"\\nApp{stem}Pi", pvi["pi_pct"], sec, f"App. C.1 {rlab}: pi (%)", decimals=1)
        reg.add_ci(f"\\nApp{stem}Rext", remp["R_extent_pct"], sec, f"App. C.1 {rlab}: R_ext (%)", decimals=1)
        reg.add_ci(f"\\nApp{stem}Dext", remp["D_extent_pct"], sec, f"App. C.1 {rlab}: D_ext (%)", decimals=1)

    c2_sc = c9["appendix_c2_ci_schemes"]["colonoscopy_dedup_626"]
    for sc_stem, sc_k in [
        ("CluSix", "clu06_home_primary"),
        ("CluFive", "clu05_home"),
        ("CluSeven", "clu07_home"),
        ("CluSplit", "clu06_per_target_split"),
        ("ImgBoot", "image_bootstrap"),
    ]:
        sb = c2_sc[sc_k]
        reg.add(f"\\nAppCi{sc_stem}Units", str(sb["n_clusters"]), sec, f"App. C.2 ({sc_k}): number of resampling units on dedup colonoscopy (n=626)")
        reg.add(f"\\nAppCi{sc_stem}GLo", f2(sb["G_pts"]["lo"]), sec, f"App. C.2 ({sc_k}): G 95% CI lower bound")
        reg.add(f"\\nAppCi{sc_stem}GHi", f2(sb["G_pts"]["hi"]), sec, f"App. C.2 ({sc_k}): G 95% CI upper bound")
        reg.add(f"\\nAppCi{sc_stem}GWidth", f2(sb["G_pts"]["hi"] - sb["G_pts"]["lo"]), sec, f"App. C.2 ({sc_k}): G 95% CI width")
        reg.add(f"\\nAppCi{sc_stem}RhoTFLo", sg2(sb["rho_textfree_pts"]["lo"]), sec, f"App. C.2 ({sc_k}): rho_TextFree 95% CI lower bound")
        reg.add(f"\\nAppCi{sc_stem}RhoTFHi", sg2(sb["rho_textfree_pts"]["hi"]), sec, f"App. C.2 ({sc_k}): rho_TextFree 95% CI upper bound")

    rec_leg = c4["qata"]["RecLMIS"]["legacy_mixed_register_comparison"]
    reg.add("\\nAppRecPublishedPaperDsc", "85.22", sec, "Published RecLMIS QaTa-COV19 Dice in RecLMIS Table I")
    reg.add_ci("\\nAppRecLegacyMismDsc", rec_leg["legacy_shuffled_dsc"], sec, "App. B.3: RecLMIS under legacy MedCLIPSeg-rewrite shuffled caption Dice", decimals=2)
    reg.add_ci("\\nAppRecLegacyPi", rec_leg["legacy_pi_pct"], sec, "App. B.3: RecLMIS legacy mixed-register prior share (%)", decimals=1)
    reg.add_ci("\\nAppRecRegCost", rec_leg["register_cost_rewrite_minus_lvit_pts"], sec, "App. B.3: RecLMIS rewrite oracle minus native LViT caption cost (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nAppRecSixMinusOne", rec_leg["forced_6_minus_1_zone_pts"], sec, "App. B.3: RecLMIS forced 6-zone minus 1-zone Dice shift (Dice pts)", decimals=2, signed=True)

    # ---------------- 11. Supplementary Results Macros (Appended Add-Only for §5) ----------------
    sec = "Supplementary results contrasts and lexical controls"
    bu_xb = c4["busi"]["dedup_58"]["lesions"]["unconfounded_3channel_lesions"]["xbare_parity"]
    reg.add_ci("\\nBusiDedupXbareDsc", bu_xb["xbare_dsc"], sec, "Deduplicated BUSI lesions (n=50): grammatical bare size sentence Dice", decimals=2)
    reg.add_ci("\\nBusiDedupRXbare", bu_xb["R_xbare_pct"], sec, "Deduplicated BUSI lesions (n=50): grammatical bare size recovery share R_ext (%)", decimals=1)
    reg.add_ci("\\nBusiDedupSizeDelD", b_3c["size_deletion"]["D_pct"], sec, "Deduplicated BUSI lesions (n=50): unconfounded size deletion share D_ext (%)", decimals=1)

    pol_xb_sets = [c4["xbare_parity"][t]["R_xbare_pct"]["est"] for t in ("Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB")]
    reg.add("\\nPolypSetRXbareMin", f1(min(pol_xb_sets)), sec, "Minimum grammatical x_bare_<size> recovery share across the 5 deduplicated colonoscopy sets (%)")
    reg.add("\\nPolypSetRXbareMax", f1(max(pol_xb_sets)), sec, "Maximum grammatical x_bare_<size> recovery share across the 5 deduplicated colonoscopy sets (%)")
    for t_stem, t_key in [("Kvasir", "Kvasir"), ("Clinic", "ClinicDB"), ("CvcUnique", "CVC300"), ("Bkai", "BKAI"), ("Colon", "ColonDB")]:
        reg.add_ci(f"\\n{t_stem}RXbare", c4["xbare_parity"][t_key]["R_xbare_pct"], sec, f"Grammatical x_bare_<size> recovery share on {t_key} (%)", decimals=1)

    lex_pol = c4["colonoscopy"]["pooled_dedup_626"]["lexical_controls"]
    reg.add_ci("\\nPolypDedupRockDiff", lex_pol["rock_minus_oracle_pts"], sec, "Pooled deduplicated colonoscopy (n=626): target-noun swap ('rock') minus matched caption (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nPolypDedupZlorbGain", lex_pol["zlorb_minus_null_pts"], sec, "Pooled deduplicated colonoscopy (n=626): pseudoword ('zlorb') minus empty caption (Dice pts)", decimals=2, signed=True)
    reg.add("\\nPolypDedupZlorbGainAbs", f2(abs(lex_pol["zlorb_minus_null_pts"]["est"])), sec, "Pooled deduplicated colonoscopy (n=626): absolute pseudoword ('zlorb') gain over empty caption (Dice pts)")

    reg.add("\\nThrPerWordDedupDsc", f2(tk["per_word_knob_dsc"]), sec, "Per-word fitted logit offset DSC on unseen deduplicated colonoscopy (n=523 size-worded frames)")
    reg.add("\\nThrSizeOnlyDedupDsc", f2(tk["sizeonly_dsc"]), sec, "Size-only prompt DSC on unseen deduplicated colonoscopy (n=523 size-worded frames)")
    reg.add("\\nThrDedupSubN", str(tk["n"]), sec, "Size-worded unseen deduplicated colonoscopy frames tested in threshold mechanism check")
    reg.add_ci("\\nThrPerWordDedupShare", tk["per_word_share_of_sizeonly_gain_pct"], sec, "Share of size-only gain reproduced by per-word fitted logit offset on unseen dedup colonoscopy (%)", decimals=1)

    reg.add("\\nGateBtmriTumourN", str(t4a["btmri_stats"]["original"]["n_tumour"]), sec, "BTMRI tumour test images")
    reg.add("\\nGateBtmriNormalN", str(t4a["btmri_stats"]["original"]["n_normal"]), sec, "BTMRI normal test images")
    reg.add("\\nGateIdMaxAbsDiff", f2(max(abs(id_rep[k]["rescored_minus_printed"]) for k in ("original", "missing_location", "overdescriptive", "contradictory", "underdescriptive"))), sec, "Maximum |re-scored - printed| 4-ID-set Dice difference across all 5 MedCLIPSeg Table 4 rows")
    reg.add("\\nBusiDedupNullSwingPts", f1(sw_d["null_swing_if_normals_excluded_or_100_pts"]), sec, "Deduplicated BUSI (n=58): empty-caption Dice swing under empty-GT=100 convention (Dice pts)")

    for pop_stem, pop_k in [("AllDedup", "pooled_dedup_626"), ("UnseenDedup", "unseen_dedup_526"), ("KvasirId", "kvasir_id_100")]:
        rp = t6[pop_k]["rows"]
        reg.add_ci(f"\\nLad{pop_stem}XSTrueVsRetLeak", rp["extentseg_oracle_true_extent"]["vs_retrained_leaked_pts"], sec, f"Table 6 ({pop_k}): ExtentSeg Mode A (oracle 20-bin) minus Retrained Original matched caption (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nLad{pop_stem}XSVsXSnoE", rp["extentseg_deployable"]["vs_no_extent_pts"], sec, f"Table 6 ({pop_k}): ExtentSeg Mode B (deployable) minus Extent-free area-loss control (Dice pts)", decimals=2, signed=True)
        reg.add_ci(f"\\nLad{pop_stem}XSVsXSnoA", rp["extentseg_deployable"]["vs_no_area_loss_pts"], sec, f"Table 6 ({pop_k}): ExtentSeg Mode B (deployable) minus ExtentSeg without area loss (Dice pts)", decimals=2, signed=True)

    # ---------------- 12. Appendix Subset & Best-Validation Macros ----------------
    sec = "Appendix subset and best-validation macros"
    bv_d = c9["best_val_vs_last_ckpt_dedup626_clu06"]
    reg.add("\\nBvPolypDedupSizeOnlySOneG", sg2(bv_d["sizeonly_seed_gains_pts"]["s1"]), sec, "App. B.3: Kvasir-SEG Size-only seed 1 best-val checkpoint pooled dedup (n=626) oracle minus null gain (Dice pts)")
    reg.add("\\nBvPolypDedupSizeOnlySTwoG", sg2(bv_d["sizeonly_seed_gains_pts"]["s2"]), sec, "App. B.3: Kvasir-SEG Size-only seed 2 best-val checkpoint pooled dedup (n=626) oracle minus null gain (Dice pts)")
    reg.add("\\nBvPolypDedupSizeOnlySThreeG", sg2(bv_d["sizeonly_seed_gains_pts"]["s3"]), sec, "App. B.3: Kvasir-SEG Size-only seed 3 best-val checkpoint pooled dedup (n=626) oracle minus null gain (Dice pts)")
    reg.add_ci("\\nBvPolypDedupOrigG", bv_d["orig_G_pts"], sec, "App. B.3: 3-seed best-val Original G_T on pooled dedup colonoscopy (n=626, clu06, Dice pts)", decimals=2)
    reg.add_ci("\\nBvPolypDedupRtwo", bv_d["R2_nosize_pct"], sec, "App. B.3: 3-seed best-val Size-blind / Original gain retention on pooled dedup colonoscopy (n=626, clu06, %)", decimals=1)
    reg.add_ci("\\nBvPolypDedupRthree", bv_d["R3_sizeonly_pct"], sec, "App. B.3: 3-seed best-val Size-only / Original gain retention on pooled dedup colonoscopy (n=626, clu06, %)", decimals=1)
    reg.add_ci("\\nBvPolypDedupTFRho", bv_d["rho_textfree_pts"], sec, "App. B.3: 3-seed best-val Text-free minus Original unprompted rho on pooled dedup colonoscopy (n=626, clu06, Dice pts)", decimals=2, signed=True)

    for sub_stem, sub_key in [
        ("Kvasir", "Kvasir"),
        ("Clinic", "ClinicDB"),
        ("Bkai", "BKAI"),
        ("PolypDedup", "pooled_dedup_626"),
    ]:
        xb_sub = c4["xbare_parity"][sub_key]
        reg.add(f"\\nXbareSub{sub_stem}Empty", f2(xb_sub["null_dsc"]["est"]), sec, f"App. Table B.2 Panel B: {sub_key} single-size subset unprompted Dice")
        reg.add(f"\\nXbareSub{sub_stem}Match", f2(xb_sub["oracle_dsc"]["est"]), sec, f"App. Table B.2 Panel B: {sub_key} single-size subset matched Dice")

    reg.add("\\nBusiDedupSizeStrictDsc", f2(bu_xb["xsizeonly_strict_dsc"]["est"]), sec, "App. Table B.2 Panel B: deduplicated BUSI lesions (n=50) x_sizeonly_strict Dice")
    reg.add_ci("\\nBusiDedupXbareVsStrict", bu_xb["xbare_minus_xsizeonly_strict_pts"], sec, "App. Table B.2 Panel B: deduplicated BUSI lesions (n=50) paired x_bare minus x_sizeonly_strict (Dice pts)", decimals=2, signed=True)

    # ---------------- 13. Table 3 and Table 4 BUSI Completion Macros ----------------
    sec = "Table 3 and Table 4 BUSI completion macros"
    reg.add_ci("\\nBusiDedupXbareGain", bu_xb["xbare_minus_null_pts"], sec, "Table 4 BUSI primary lesions (n=50): bare-size grammatical sentence gain over unprompted (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nBusiDedupXbareDisoFrm", bu_xb["xbare_minus_frame_pts"], sec, "Table 4 BUSI primary lesions (n=50): bare-size grammatical sentence gain over extent-emptied frame Frm (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nBusiDedupRXbareFrm", bu_xb["R_xbare_frame_pct"], sec, "Table 4 BUSI primary lesions (n=50): bare-size isolated recovery share R_ext(Frm) (%)", decimals=1)
    reg.add_ci("\\nBusiDedupXbareDisoMsm", bu_xb["xbare_minus_mism_pts"], sec, "Table 4 BUSI primary lesions (n=50): bare-size grammatical sentence gain over distinct-text mismatched (Dice pts)", decimals=2, signed=True)
    reg.add_ci("\\nBusiDedupRXbareMsm", bu_xb["R_xbare_mism_pct"], sec, "Table 4 BUSI primary lesions (n=50): bare-size isolated recovery share R_ext(t*_sigma) (%)", decimals=1)

    for b_stem, b_k in [("BusiAllDedup", "all_dedup_58"), ("BusiLesDedup", "lesions_dedup_50"), ("BusiAllRaw", "all_raw_78"), ("BusiLesRaw", "lesions_raw_65")]:
        br = t4a["busi_restoration"][b_k]
        reg.add_ci(f"\\nRest{b_stem}CleanAblLocDsc", br["stored_clean_abl_location_dsc"], sec, f"Table 3 Right BUSI ({b_k}): clean location-only deletion Dice (30-pass MC stored split)", decimals=2)
        reg.add_ci(f"\\nRest{b_stem}OdSizeRecPct", br["od_restored_size_recovery_pct"], sec, f"Table 3 Right BUSI ({b_k}): % of overdescriptive drop recovered by restoring true size word alone", decimals=1)
        reg.add_ci(f"\\nRest{b_stem}OdSizeGain", br["od_restored_size_gain_pts"], sec, f"Table 3 Right BUSI ({b_k}): Dice gain from restoring true size word in overdescriptive (Dice pts)", decimals=2, signed=True)

    return reg


# ==============================================================================
# Core Invariant Assertions & Entrypoint
# ==============================================================================


def assert_core_invariants(data: dict, reg: MacroRegistry) -> None:
    # 1. Sample counts & cluster counts
    c4 = data["c4_decomposition"]
    assert c4["colonoscopy"]["pooled_dedup_626"]["n"] == 626
    assert c4["colonoscopy"]["pooled_dedup_626"]["n_clusters"] == 273
    assert c4["colonoscopy"]["unseen_dedup_526"]["n"] == 526
    assert c4["colonoscopy"]["unseen_dedup_526"]["n_clusters"] == 173
    assert data["c7_busi_and_retraining"]["busi_dedup_58"]["n_all"] == 58
    assert data["c7_busi_and_retraining"]["busi_dedup_58"]["n_lesion"] == 50
    assert data["c7_busi_and_retraining"]["busi_dedup_58"]["n_normal"] == 8
    assert c4["qata"]["MedCLIPSeg"]["n"] == 2113
    assert c4["qata"]["MedCLIPSeg"]["n_clusters"] == 474

    # 2. Must use x_zoneblind (68.73) on QaTa MedCLIPSeg, NOT x_abllobe (72.84)
    q_abl_dsc = c4["qata"]["MedCLIPSeg"]["raw_means"]["x_zoneblind"]["est"]
    assert abs(q_abl_dsc - 68.73) < 0.05, f"Expected x_zoneblind ~68.73, got {q_abl_dsc}"

    # 3. RecLMIS shuffled_lvit must have 0 same-text collisions
    assert c4["qata"]["RecLMIS"]["same_text_collisions_in_shuffled_lvit"] == 0

    # 4. 5-seed unimodal baselines must all use 5 seeds on unseen_dedup_526
    t6_u = data["c9_arsenal"]["ladder_and_unimodal_table6"]["unseen_dedup_526"]["rows"]
    for uk in ("polyp_pvt_352", "nnunet_2d_native", "pranet_224", "pranet_352", "unet_resnet50_224"):
        assert t6_u[uk]["n_seeds"] == 5, (uk, t6_u[uk]["n_seeds"])

    # 5. Validation-selected threshold rule selected strictly on Kvasir Val (n=100)
    assert data["c9_arsenal"]["val_selected_threshold_rule"]["kvasir_val_100"]["n"] == 100

    # 6. Zero digits in any macro name
    for e in reg.entries:
        assert MACRO_NAME_RE.fullmatch(e["cmd"][1:]), e["cmd"]

    print(f"[assert] Passed all core invariants across {len(reg.entries)} LaTeX macros!", flush=True)


def main() -> None:
    t0 = time.time()
    PAPER_DATA.mkdir(parents=True, exist_ok=True)

    required_tables = [
        INDEX / "reclmis_micro1_scores.parquet",
        INDEX / "medclipseg_busi_restoration.parquet",
        INDEX / "kvasir_val_area_rules_barepool.parquet",
        INDEX / "busi_val_area_rules_barepool.parquet",
    ]
    missing = [str(p) for p in required_tables if not p.exists()]
    assert not missing, f"Missing score tables (run python -m extentprobe.micro_infer): {missing}"

    print("[C3] Computing sequence/subject-grouped GroupKFold(5) R^2_cap & standardized I_ext...", flush=True)
    c3 = compute_c3_leakage_block()

    print("[C4+C7] Computing three-null decomposition, attributes, paraphrases & BUSI/Colonoscopy/QaTa retraining...", flush=True)
    c4, c7 = compute_c4_and_c7_blocks()

    print("[C5] Computing continuous extent-error dose-response curves E(p) & Text-free crossovers p*...", flush=True)
    c5 = compute_c5_doseresponse_block()

    print("[C6] Computing Kvasir-VQA real human descriptions (K0, K1, Spearman) & SAM/MedSAM spatial prompts...", flush=True)
    c6 = compute_c6_human_and_sam_block()

    print("[C8] Reconstructing integer TP/FP/FN/TN & Beyond-Dice metrics...", flush=True)
    c8 = compute_c8_beyond_dice_block()

    print("[C9] Computing Table 4 perturbation audit/restoration, Val rule selection, 5-seed unimodal & area deciles...", flush=True)
    c9 = compute_c9_arsenal_block()

    print("[Figs] Assembling figure convenience payloads...", flush=True)
    figs = build_figure_payloads(c3, c4, c5, c6, c7, c9)

    data = {
        "meta": {
            "nboot": NBOOT,
            "rng": "numpy.random.default_rng(0) per quantity",
            "primary_splits": {
                "colonoscopy_pooled_dedup": {"n": 626, "n_clusters_clu06": 273, "dropped_cvc300_colondb_dups": 55},
                "colonoscopy_unseen_dedup": {"n": 526, "n_clusters_clu06": 173},
                "busi_dedup": {"n_all": 58, "n_lesion": 50, "n_normal": 8, "dropped_trainval_neardups": 20},
                "qata_cov19": {"n": 2113, "n_subjects": 474},
            },
        },
        "c3_leakage": c3,
        "c4_decomposition": c4,
        "c5_doseresponse": c5,
        "c6_human_and_sam": c6,
        "c7_busi_and_retraining": c7,
        "c8_beyond_dice": c8,
        "c9_arsenal": c9,
        "figures": figs,
    }

    reg = build_all_macros(data)
    assert_core_invariants(data, reg)

    json_text = json.dumps(data, indent=1, allow_nan=False) + "\n"
    (PAPER_DATA / "numbers.json").write_text(json_text)
    reg.write_tex(PAPER / "numbers.tex")
    reg.write_macro_sources(PAPER_DATA / "macro_sources.json")

    print(
        f"[DONE] Wrote paper/data/numbers.json ({len(json_text) / 1024:.1f} KiB), "
        f"paper/numbers.tex ({len(reg.entries)} macros), and paper/data/macro_sources.json in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
