"""Shared loaders and estimators for the paper's numbers and figures.

Every quantity is read from the per-image score files written by the audit code
(`data/scores/scores_*.parquet`) or from the audit summaries next to them.
Estimators match `extentprobe/retrain_audit_kvasir.py` and `extentprobe/leakage_protocol.py`:
paired bootstrap over images, 10 000 resamples, numpy default_rng(0); a ratio of
two per-image deltas resamples numerator and denominator jointly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from extentprobe.paths import CAPTIONS, CHECKPOINTS, MAPS, MEDCLIPSEG_DATA, ROOT, SCORES as INDEX  # noqa: F401

PAPER = ROOT / "paper"
POLYP = ["Kvasir", "ClinicDB", "CVC300", "BKAI", "ColonDB"]
DG = ["ClinicDB", "CVC300", "BKAI", "ColonDB"]
NBOOT = 10000

_DIMS = json.loads((INDEX / "image_dims.json").read_text())


def rng():
    return np.random.default_rng(0)


def boot_mean(d, r=None):
    r = r or rng()
    d = np.asarray(d, float)
    idx = r.integers(0, len(d), (NBOOT, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_ratio(num, den, r=None):
    r = r or rng()
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = r.integers(0, len(num), (NBOOT, len(num)))
    s = num[idx].mean(1) / den[idx].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def scores(source: str, target: str, tag: str | None = None) -> pd.DataFrame | None:
    f = INDEX / (f"scores_{source}__{target}__{tag}.parquet" if tag
                 else f"scores_{source}__{target}.parquet")
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    d["target"] = target
    d["key"] = target + "/" + d["image"].astype(str)
    d["px"] = d["key"].map(_DIMS)
    d["frac_pred"] = d["n_pred"] / d["px"]
    d["frac_gt"] = d["n_gt"] / d["px"]
    return d


def polyp(tag: str | None = None, targets=POLYP) -> pd.DataFrame | None:
    fr = [scores("Kvasir", t, tag) for t in targets]
    if any(f is None for f in fr):
        return None
    return pd.concat(fr, ignore_index=True)


def wide(d: pd.DataFrame, value: str = "dsc") -> pd.DataFrame:
    w = d.pivot_table(index="key", columns="condition", values=value, aggfunc="first")
    return w * 100 if value == "dsc" else w


def seeds_of(arm: str) -> list[str]:
    """Retrained tags with all five polyp targets scored."""
    out = []
    for s in (1, 2, 3):
        tag = f"rt_{arm}_s{s}"
        if all((INDEX / f"scores_Kvasir__{t}__{tag}.parquet").exists() for t in POLYP):
            out.append(tag)
    return out


def seed_mean(tags: list[str], cond: str, targets=POLYP) -> pd.Series:
    """Per-image mean over seeds of one condition's DSC (points)."""
    cols = [wide(polyp(t, targets))[cond] for t in tags]
    return pd.concat(cols, axis=1).mean(1)


def rel(p) -> str:
    """A path as recorded in the provenance fields: relative to the repository, or
    to $MEDCLIPSEG_DATA for dataset files."""
    import os
    for cand in (Path(os.path.abspath(p)), Path(p).resolve()):
        for base, name in ((MEDCLIPSEG_DATA, "$MEDCLIPSEG_DATA"), (ROOT, None)):
            for b in (Path(os.path.abspath(base)), Path(base).resolve()):
                try:
                    r = cand.relative_to(b)
                except ValueError:
                    continue
                return f"{name}/{r}" if name else str(r)
    return str(p)
