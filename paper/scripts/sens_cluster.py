"""Cluster-level and seed-resampled bootstrap sensitivity analyses (B2, B2b, B5).

    python paper/scripts/sens_cluster.py

B2  sequence-cluster bootstrap on the colonoscopy pool (clu06 primary; clu05, clu07 sensitivity; clu06 with the
    literal per-target split as a diagnostic). Quantities: published G, P, pi, S_ext, N_ext; retrained R2, R3,
    rho x4; Table 5 Delta for every row. Each with the image bootstrap on the paper's own code path beside it.
B2b subject-cluster bootstrap on QaTa-COV19 (474 subjects): retrained R2, R3, rho x3; published MedCLIPSeg and
    RecLMIS G, P, pi, S_ext, N_ext.
B5  BUSI seed-resampled (hierarchical) intervals: a copy of extentprobe.robustness_checks._hier with a population
    filter and the Mismatched arm, on lesion65 and all78. The copy is first run unfiltered on the Kvasir retraining
    and must reproduce data/scores/p1fix_hier_bootstrap.json exactly.

Units: ratios (pi, S_ext, N_ext, R2, R3) in percent; differences (G, P, rho, Table 5 Delta) in Dice points. In
busi_hier the ratios are fractions, as in p1fix_hier_bootstrap.json. Writes only paper/data/sens_cluster.json.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---- record every file read (pandas readers are looked up at call time by common.py too)
READ: set[str] = set()
_rp, _rc = pd.read_parquet, pd.read_csv


def _read_parquet(p, *a, **k):
    READ.add(str(p))
    return _rp(p, *a, **k)


def _read_csv(p, *a, **k):
    READ.add(str(p))
    return _rc(p, *a, **k)


pd.read_parquet, pd.read_csv = _read_parquet, _read_csv

sys.path.insert(0, str(Path(__file__).parent))
from common import (DG, INDEX, NBOOT, PAPER, POLYP, boot_mean, boot_ratio, polyp, rel, rng,  # noqa: E402
                    scores, seed_mean, seeds_of, wide)

READ.add(str(INDEX / "image_dims.json"))          # read by common at import


def rjson(p: Path) -> dict:
    READ.add(str(p))
    return json.loads(p.read_text())


OUT_PATH = PAPER / "data" / "sens_cluster.json"
CLU = ["clu05", "clu06", "clu07"]
RULES = {
    "bootstrap_image": "Paired percentile bootstrap over test images, 10 000 resamples, numpy.random.default_rng(0) "
                       "(fresh per quantity), 2.5 and 97.5 percentiles; a ratio resamples numerator and denominator "
                       "jointly; retrained arms are averaged over seeds per image first (common.py, Section 4.9).",
    "bootstrap_cluster_plan": "Within each target, draw as many clusters as the target has, with replacement, "
                              "default_rng(0), 10 000 draws; every image of a drawn cluster enters with that "
                              "multiplicity; the statistic is the same function of the resampled images as in the "
                              "image bootstrap (seed-mean per image first; seeds not resampled).",
    "clusters_v2_amendment": "Merge clusters that contain byte-identical decoded images (md5 of RGB) within "
                             "and across targets\n(union-find over the clu05/clu06/clu07 labels of seq_clusters.parquet). "
                             "Exact copies are one observation.",
    "cross_target_choice": "'Home' strata: "
                           "a v2 cluster that spans targets (clu06: ColonDB|ColonDB:c010 = 51 CVC300 + 78 ColonDB "
                           "images, ColonDB|ColonDB:c014 = 4 + 57) is drawn in the stratum of its majority target "
                           "within the population (ties: the target in the label's root, then alphabetical) and "
                           "carries all its images in every target when drawn, so exact copies stay one observation. "
                           "The literal per-target split (each copy resampled independently in its own target) is "
                           "reported for clu06 as the diagnostic 'clu06_split'.",
    "cluster_draw_order": "One numpy.random.default_rng(0) per (population, clustering); strata sorted by target name; "
                          "units within a stratum sorted by label; all strata are drawn with "
                          "rng.integers(0, K_T, (10000, K_T)) in that order. The draw depends only on the population's "
                          "cluster structure, so sharing it across the population's quantities equals a fresh "
                          "default_rng(0) per quantity. Single-stage: images within a drawn cluster are not redrawn.",
    "qata_subject": "subject = re.search(r'sub-(S\\d+)', image).group(1); one stratum; 474 subjects drawn with "
                    "replacement, default_rng(0), 10 000 draws; every image of a drawn subject enters with that "
                    "multiplicity.",
    "busi_hier": "Copy of extentprobe/robustness_checks._hier (images default_rng(0) integers(0, n, (10000, n)) shared "
                 "by all arms; seeds default_rng(1) integers(0, 3, (10000, 3)) drawn independently per arm in arm "
                 "order orig, nosize, sizeonly, null, shuffled), restricted to a population of sorted keys; lesion65 = "
                 "n_gt > 0 (asserted equal to 'normal' not in the image name), all78 = every BUSI test image.",
}
TABLE5 = [  # (short name for macros, paper_numbers.honest() row label)
    ("RelEmpty", "released, empty caption"), ("EdgeCut", "edge-aligned cut"),
    ("Describer", "released + image-only describer"), ("TextFree", "text-free training"),
    ("XSnoA", "ExtentSeg, no area loss"), ("XS", "ExtentSeg"), ("XSwithheld", "ExtentSeg, extent withheld"),
    ("XSnoE", "ExtentSeg architecture, no extent input"), ("XStrue", "ExtentSeg, true extent"),
    ("RetLeak", "retrained, leaked caption")]
# "released, leaked caption" is the reference of every Delta (Delta = 0 identically) and is not resampled.


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pct(lo_hi):
    return float(np.percentile(lo_hi, 2.5)), float(np.percentile(lo_hi, 97.5))


# =============================================================== quantities (per-image arrays, paper's order)
class Q:
    """One quantity: a mean of d, or a ratio mean(num)/mean(den), over `keys` (the paper's own order)."""

    def __init__(self, keys, d=None, num=None, den=None, scale=1.0, label="", extra=None):
        self.keys = pd.Index(keys)
        self.d = None if d is None else np.asarray(d, float)
        self.num = None if num is None else np.asarray(num, float)
        self.den = None if den is None else np.asarray(den, float)
        self.scale, self.label, self.extra = scale, label, extra or {}
        assert self.keys.is_unique
        n = len(self.keys)
        assert all(a is None or len(a) == n for a in (self.d, self.num, self.den))

    @property
    def ratio(self):
        return self.d is None

    def image(self):
        """The paper's estimator: common.boot_mean / boot_ratio with a fresh default_rng(0)."""
        e, lo, hi = boot_ratio(self.num, self.den) if self.ratio else boot_mean(self.d)
        return e * self.scale, lo * self.scale, hi * self.scale

    def cluster(self, unit_of: dict, M: np.ndarray):
        u = np.array([unit_of[k] for k in self.keys])
        U = M.shape[1]
        if self.ratio:
            a = M @ np.bincount(u, weights=self.num, minlength=U)
            b = M @ np.bincount(u, weights=self.den, minlength=U)
        else:
            a = M @ np.bincount(u, weights=self.d, minlength=U)
            b = M @ np.bincount(u, minlength=U).astype(float)
        lo, hi = pct(a / b)
        return lo * self.scale, hi * self.scale


def ratio_q(keys, num, den, **k):
    return Q(keys, num=num, den=den, scale=100.0, **k)


# =============================================================== cluster units and draws
def build_units(T, labels, mode="home"):
    """Units of the registered cluster bootstrap: (unit index per image, strata [(target, [unit ids])], unit names)."""
    T = np.asarray(T, dtype=object)
    labels = np.asarray(labels, dtype=object)
    names = labels if mode == "home" else np.array([f"{t}||{l}" for t, l in zip(T, labels)], dtype=object)
    uniq = sorted(set(names))
    index = {u: k for k, u in enumerate(uniq)}
    unit_of = np.array([index[u] for u in names], dtype=np.int64)
    home: dict[str, list[int]] = {}
    for k, u in enumerate(uniq):
        members = np.flatnonzero(unit_of == k)
        ts, cnt = np.unique(T[members], return_counts=True)
        top = ts[cnt == cnt.max()]
        if len(top) > 1:
            root = str(u).split("|")[0]
            top = [root] if root in top else sorted(top)[:1]
        home.setdefault(str(top[0]), []).append(k)
    strata = [(t, ks) for t, ks in sorted(home.items())]
    return unit_of, strata, uniq


def draw_units(strata, U, r):
    """(NBOOT, U) multiplicity of every unit; all strata drawn first, in stratum order."""
    draws = [r.integers(0, len(ks), (NBOOT, len(ks))) for _, ks in strata]
    M = np.zeros((NBOOT, U))
    rows = np.arange(NBOOT)[:, None]
    for (_, ks), cd in zip(strata, draws):
        K = len(ks)
        m = np.bincount((cd + K * rows).ravel(), minlength=NBOOT * K).reshape(NBOOT, K)
        M[:, ks] = m
    return M


def cluster_design(keys: pd.Index, table: pd.DataFrame, col: str, mode: str):
    sub = table.loc[keys]
    unit_of_arr, strata, uniq = build_units(sub["T"].to_numpy(), sub[col].to_numpy(), mode)
    M = draw_units(strata, len(uniq), np.random.default_rng(0))
    unit_of = dict(zip(keys, unit_of_arr))
    per_stratum = {t: len(ks) for t, ks in strata}
    return unit_of, M, len(uniq), per_stratum


# =============================================================== B2 colonoscopy quantities
def polyp_quantities(scope: str, tg: list[str]) -> tuple[dict, dict]:
    """{name: Q} and {row: Q} for one population, built on the paper's code paths."""
    q = {}
    # published: paper_numbers.released() (G, P, pi) and sufficiency_table.py (S_ext, N_ext)
    w = wide(polyp(targets=tg))
    k = w.index
    nul, sh, orc = w["null"].to_numpy(), w["shuffled"].to_numpy(), w["oracle"].to_numpy()
    q["G"] = Q(k, d=orc - nul, label="published text gain (oracle - null)")
    q["P"] = Q(k, d=sh - nul, label="published prior gain (shuffled - null)")
    q["pi"] = ratio_q(k, sh - nul, orc - nul, label="published prior share P/G")
    q["S_ext"] = ratio_q(k, w["x_sizeonly"].to_numpy() - nul, orc - nul, label="extent sufficiency (x_sizeonly)")
    q["N_ext"] = ratio_q(k, orc - w["abl_size"].to_numpy(), orc - nul, label="extent necessity (abl_size)")
    # retrained: retrain_audit_kvasir K-RT2/K-RT3 (R2/R3 in the paper; seed-mean gain ratio) and
    # paper_numbers.retraining() rho
    orig = seeds_of("orig")
    go = seed_mean(orig, "oracle", tg) - seed_mean(orig, "null", tg)
    for key, arm in (("R2", "nosize"), ("R3", "sizeonly")):
        ga = seed_mean(seeds_of(arm), "oracle", tg) - seed_mean(seeds_of(arm), "null", tg)
        kk = ga.index.intersection(go.index)
        q[key] = ratio_q(kk, ga.loc[kk].to_numpy(), go.loc[kk].to_numpy(),
                         label=f"G_{arm} / G_orig (seed means)", extra={"seeds": len(seeds_of(arm))})
    o_null = seed_mean(orig, "null", tg)
    for key, arm in (("rho_SizeBlind", "nosize"), ("rho_SizeOnly", "sizeonly"),
                     ("rho_Mismatched", "shuffled"), ("rho_TextFree", "null")):
        a_null = seed_mean(seeds_of(arm), "null", tg)
        kk = a_null.index.intersection(o_null.index)
        q[key] = Q(kk, d=(a_null.loc[kk] - o_null.loc[kk]).to_numpy(), label=f"null_{arm} - null_orig (seed means)")
    # Table 5: paper_numbers.honest() add(), literally
    rel = wide(polyp(targets=tg))
    leak = rel["oracle"]
    rows = {}

    def add(name, s):
        s = s.dropna()
        kk = s.index.intersection(leak.index)
        rows[name] = Q(kk, d=(s.loc[kk] - leak.loc[kk]).values, label=dict(TABLE5)[name],
                       extra={"dsc": float(s.loc[kk].mean())})

    add("RelEmpty", rel["null"])
    g = pd.read_parquet(INDEX / "area_rules_barepool.parquet")
    g = g[g["dataset"].isin(tg)]
    add("EdgeCut", pd.Series(g["ens__grad"].values * 100, index=g["dataset"] + "/" + g["image"].astype(str)))
    add("Describer", rel["honest_B"])
    add("TextFree", seed_mean(seeds_of("null"), "null", tg))

    def xs_seeds(arm):
        return [f"{arm}_s{s}" for s in (1, 2, 3)
                if all((INDEX / f"scores_Kvasir__{t}__{arm}_s{s}.parquet").exists() for t in POLYP)]

    for arm, cond, name in (("xs2", "xs2_pred", "XSnoA"), ("xs2f", "xs2_pred", "XS"),
                            ("xs2f", "xs2_uniform", "XSwithheld"), ("xs0f", "xs2_pred", "XSnoE"),
                            ("xs2f", "xs2_true", "XStrue")):
        add(name, seed_mean(xs_seeds(arm), cond, tg))
        rows[name].extra["seeds"] = len(xs_seeds(arm))
    add("RetLeak", seed_mean(seeds_of("orig"), "oracle", tg))
    return q, rows


def run_b2(clusters: pd.DataFrame) -> tuple[dict, dict]:
    res, img = {}, {}
    for scope, tg in (("all", POLYP), ("dg", DG)):
        q, rows = polyp_quantities(scope, tg)
        pop = q["G"].keys
        for x in list(q.values()) + list(rows.values()):
            assert set(x.keys) == set(pop), "every quantity must cover the population"
        imgv = {name: x.image() for name, x in q.items()}
        imgr = {name: x.image() for name, x in rows.items()}
        img[scope] = (q, rows, imgv, imgr)
        for clu, col, mode in [(c, c, "home") for c in CLU] + [("clu06_split", "clu06", "split")]:
            unit_of, M, U, per_stratum = cluster_design(pop, clusters, col, mode)
            out = {"n": int(len(pop)), "n_clusters": U, "n_clusters_per_stratum": per_stratum, "table5": {}}

            def entry(x, iv):
                lo, hi = x.cluster(unit_of, M)
                e = {"est": iv[0], "lo": lo, "hi": hi, "image_lo": iv[1], "image_hi": iv[2],
                     "n": int(len(x.keys)), "n_clusters": U, "label": x.label}
                e.update(x.extra)
                return e

            for name, x in q.items():
                out[name] = entry(x, imgv[name])
            for name, x in rows.items():
                out["table5"][name] = entry(x, imgr[name])
            res.setdefault(clu, {})[scope] = out
            print(f"B2 {clu:12s} {scope:3s} n={len(pop)} U={U}  G {out['G']['est']:.2f} "
                  f"image [{out['G']['image_lo']:.2f}, {out['G']['image_hi']:.2f}] "
                  f"cluster [{out['G']['lo']:.2f}, {out['G']['hi']:.2f}]  pi {out['pi']['est']:.1f} "
                  f"[{out['pi']['lo']:.1f}, {out['pi']['hi']:.1f}]")
    return res, img


# =============================================================== B2b QaTa subject clusters
SUBJ = re.compile(r"sub-(S\d+)")


def subj(name: str) -> str:
    m = SUBJ.search(name)
    assert m, name
    return m.group(1)


def qata_quantities():
    q = {}
    # retrained: as retrain_audit_busi_qata --dataset Covid19 (seed mean = sum of pivots / 3,
    # keys "Covid19/<image>" sorted)
    W = {}
    for arm in ("orig", "zoneblind", "zoneonly", "null"):
        fr = []
        for s in (1, 2, 3):
            d = pd.read_parquet(INDEX / f"scores_Covid19__Covid19__qrt_{arm}_s{s}.parquet")
            d["key"] = "Covid19/" + d["image"].astype(str)
            fr.append(d.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first"))
        W[arm] = sum(fr) / len(fr) * 100
    keys = list(W["orig"].index)
    for a in W:
        assert list(W[a].index) == keys
    gain = {a: (W[a].loc[keys, "oracle"] - W[a].loc[keys, "null"]).to_numpy() for a in W}
    nulls = {a: W[a].loc[keys, "null"].to_numpy() for a in W}
    q["R2"] = ratio_q(keys, gain["zoneblind"], gain["orig"], label="G_zoneblind / G_orig (seed means)")
    q["R3"] = ratio_q(keys, gain["zoneonly"], gain["orig"], label="G_zoneonly / G_orig (seed means)")
    q["rho_ZoneBlind"] = Q(keys, d=nulls["zoneblind"] - nulls["orig"], label="null_zoneblind - null_orig")
    # paper_numbers.robust() qrt_rho_zoneonly: Series indexed by the parquet's image column (its own order)
    w = {}
    for arm in ("orig", "zoneonly"):
        fr = [pd.read_parquet(INDEX / f"scores_Covid19__Covid19__qrt_{arm}_s{k}.parquet") for k in (1, 2, 3)]
        w[arm] = sum(f[f.condition == "null"].set_index("image")["dsc"] for f in fr) / 3 * 100
    d = w["zoneonly"] - w["orig"].loc[w["zoneonly"].index]
    q["rho_ZoneOnly"] = Q(["Covid19/" + i for i in d.index], d=d.to_numpy(), label="null_zoneonly - null_orig")
    q["rho_TextFree"] = Q(keys, d=nulls["null"] - nulls["orig"], label="null_textfree - null_orig")
    # published MedCLIPSeg: stored scores (G, P, pi; S_ext with x_lobeonly as sufficiency_table.py),
    # N_ext from the p1fix_qata re-score with its own null/oracle (robustness_checks.amend: QaTa_rescored_zoneblind)
    sw = wide(scores("Covid19", "Covid19"))
    k = sw.index
    nul, sh, orc = sw["null"].to_numpy(), sw["shuffled"].to_numpy(), sw["oracle"].to_numpy()
    m = {"G": Q(k, d=orc - nul, label="published text gain"),
         "P": Q(k, d=sh - nul, label="published prior gain"),
         "pi": ratio_q(k, sh - nul, orc - nul, label="published prior share"),
         "S_ext": ratio_q(k, sw["x_lobeonly"].to_numpy() - nul, orc - nul, label="extent sufficiency (x_lobeonly)")}
    pq = wide(scores("Covid19", "Covid19", "p1fix_qata"))
    assert set(pq.index) == set(sw.index)
    m["N_ext"] = ratio_q(pq.index, pq["oracle"].to_numpy() - pq["x_zoneblind"].to_numpy(),
                         pq["oracle"].to_numpy() - pq["null"].to_numpy(),
                         label="extent necessity (x_zoneblind, p1fix_qata run's own null/oracle)")
    q["medclipseg"] = m
    # RecLMIS: G, P, pi as paper_numbers.released() decomp_ci (keys = null.csv order); S_ext, N_ext as
    # robustness_checks.a6 (keys = null.csv order intersected with the five other CSVs in a6's order)
    rc = {c: pd.read_csv(INDEX / "reclmis_scores" / f"{c}.csv").set_index("image")["dice"] * 100
          for c in ("null", "shuffled", "oracle", "x_lvit_original", "x_lobeonly_lvit", "x_abllobe_lvit",
                    "x_abllobe")}
    k1 = rc["null"].index
    r = {"G": Q(["Rec/" + i for i in k1], d=(rc["x_lvit_original"].loc[k1] - rc["null"]).values,
                label="RecLMIS text gain (x_lvit_original - null)"),
         "P": Q(["Rec/" + i for i in k1], d=(rc["shuffled"].loc[k1] - rc["null"]).values,
                label="RecLMIS prior gain (shuffled - null)"),
         "pi": ratio_q(["Rec/" + i for i in k1], (rc["shuffled"].loc[k1] - rc["null"]).values,
                       (rc["x_lvit_original"].loc[k1] - rc["null"]).values, label="RecLMIS prior share")}
    k6 = rc["null"].index
    for c in ("null", "x_lvit_original", "x_lobeonly_lvit", "x_abllobe_lvit", "oracle", "x_abllobe"):
        k6 = k6.intersection(rc[c].index)
    nl, mt = rc["null"].loc[k6].to_numpy(), rc["x_lvit_original"].loc[k6].to_numpy()
    kk = ["Rec/" + i for i in k6]
    r["S_ext"] = ratio_q(kk, rc["x_lobeonly_lvit"].loc[k6].to_numpy() - nl, mt - nl,
                         label="RecLMIS extent sufficiency (x_lobeonly_lvit)")
    r["N_ext"] = ratio_q(kk, mt - rc["x_abllobe_lvit"].loc[k6].to_numpy(), mt - nl,
                         label="RecLMIS extent necessity (x_abllobe_lvit)")
    q["reclmis"] = r
    return q


def run_b2b() -> tuple[dict, dict]:
    q = qata_quantities()
    flat = {}
    for name, x in q.items():
        if isinstance(x, dict):
            for n2, y in x.items():
                flat[(name, n2)] = y
        else:
            flat[(None, name)] = x
    images = set()
    for x in flat.values():
        images |= {k.split("/", 1)[1].removeprefix("mask_") for k in x.keys}
    subjects = sorted({subj(i) for i in images})
    assert len(images) == 2113, len(images)
    assert len(subjects) == 474, len(subjects)
    U = len(subjects)
    sidx = {s: j for j, s in enumerate(subjects)}
    M = draw_units([("Covid19", list(range(U)))], U, np.random.default_rng(0))
    out = {"n_images": len(images), "n_subjects": U, "medclipseg": {}, "reclmis": {}}
    imgref = {}
    for (grp, name), x in flat.items():
        assert len(x.keys) == 2113
        unit_of = {k: sidx[subj(k)] for k in x.keys}
        iv = x.image()
        lo, hi = x.cluster(unit_of, M)
        e = {"est": iv[0], "lo": lo, "hi": hi, "image_lo": iv[1], "image_hi": iv[2], "n": int(len(x.keys)),
             "n_clusters": U, "label": x.label}
        (out[grp] if grp else out)[name] = e
        imgref[(grp, name)] = iv
        print(f"B2b {grp or 'retrained':10s} {name:14s} {iv[0]:8.2f} image [{iv[1]:.2f}, {iv[2]:.2f}] "
              f"subject [{lo:.2f}, {hi:.2f}]")
    return out, imgref


# =============================================================== B5 BUSI hierarchical (copy of _hier)
def _wide_tag(source, tag, targets):
    fr = []
    for t in targets:
        f = INDEX / (f"scores_{source}__{t}__{tag}.parquet" if tag else f"scores_{source}__{t}.parquet")
        d = pd.read_parquet(f)
        d["key"] = t + "/" + d["image"].astype(str)
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    return d.pivot_table(index="key", columns="condition", values="dsc", aggfunc="first") * 100


def hier(source, prefix, targets, arms, blind, only, names, population=None):
    """robustness_checks._hier, plus an optional key filter and an optional 'shuffled' arm (rho_Mismatched).
    With population=None and arms orig/nosize/sizeonly/null it is _hier line for line."""
    keys = None
    X = {}
    for arm in arms:
        ws = [_wide_tag(source, f"{prefix}_{arm}_s{s}", targets) for s in (1, 2, 3)]
        k = ws[0].index
        for w in ws[1:]:
            k = k.intersection(w.index)
        keys = k if keys is None else keys.intersection(k)
        X[arm] = ws
    keys = keys.sort_values()
    if population is not None:
        keys = keys[keys.isin(population)]
    A = {arm: {c: np.stack([w.loc[keys, c].to_numpy() for w in ws]) for c in ("null", "oracle")}
         for arm, ws in X.items()}
    n = len(keys)
    G = {arm: A[arm]["oracle"] - A[arm]["null"] for arm in arms}
    N = {arm: A[arm]["null"] for arm in arms}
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
    if "shuffled" in arms:
        stats["rho_Mismatched"] = lambda g, nl: nl["shuffled"] - nl["orig"]
    point = {k: float(f({a: G[a].mean() for a in arms}, {a: N[a].mean() for a in arms})) for k, f in stats.items()}
    idx = np.random.default_rng(0).integers(0, n, (NBOOT, n))
    Gs = {a: np.stack([G[a][s][idx].mean(1) for s in range(3)]) for a in arms}
    Ns = {a: np.stack([N[a][s][idx].mean(1) for s in range(3)]) for a in arms}
    r_seed = np.random.default_rng(1)
    sidx = {a: r_seed.integers(0, 3, (NBOOT, 3)) for a in arms}
    cols = np.arange(NBOOT)[:, None]
    gh = {a: Gs[a].T[cols, sidx[a]].mean(1) for a in arms}
    nh = {a: Ns[a].T[cols, sidx[a]].mean(1) for a in arms}
    gi = {a: Gs[a].mean(0) for a in arms}
    ni = {a: Ns[a].mean(0) for a in arms}
    gfull = {a: G[a].mean(1) for a in arms}
    nfull = {a: N[a].mean(1) for a in arms}
    gso = {a: gfull[a][sidx[a]].mean(1) for a in arms}
    nso = {a: nfull[a][sidx[a]].mean(1) for a in arms}

    def ci(est, s):
        return {"est": float(est), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5))}

    res = {"n": n, "stats": {}}
    for k, f in stats.items():
        res["stats"][k] = {"point": point[k], "image_only": ci(point[k], f(gi, ni)),
                           "hierarchical": ci(point[k], f(gh, nh)), "seed_only": ci(point[k], f(gso, nso))}
    pair = lambda fa: [float(fa(i, j)) for i in range(3) for j in range(3)]
    res["pairings"] = {
        "R2": pair(lambda i, j: gfull[blind][i] / gfull["orig"][j]),
        "R3": pair(lambda i, j: gfull[only][i] / gfull["orig"][j]),
        f"rho_{names[0]}": pair(lambda i, j: nfull[blind][i] - nfull["orig"][j]),
        f"rho_{names[1]}": pair(lambda i, j: nfull[only][i] - nfull["orig"][j]),
        "rho_TextFree": pair(lambda i, j: nfull["null"][i] - nfull["orig"][j]),
        "order": "arm seed i (1..3) outer, Original seed j (1..3) inner"}
    if "shuffled" in arms:
        res["pairings"]["rho_Mismatched"] = pair(lambda i, j: nfull["shuffled"][i] - nfull["orig"][j])
    return res


def run_b5() -> tuple[dict, dict]:
    # 1) the copy, unfiltered on the Kvasir retraining, must reproduce p1fix_hier_bootstrap.json exactly
    ref = rjson(INDEX / "p1fix_hier_bootstrap.json")
    kv = hier("Kvasir", "rt", POLYP, ["orig", "nosize", "sizeonly", "null"], "nosize", "sizeonly",
              ("SizeBlind", "SizeOnly"))
    worst = 0.0
    for k, v in ref["stats"].items():
        for sch in ("image_only", "hierarchical", "seed_only"):
            for b in ("est", "lo", "hi"):
                worst = max(worst, abs(kv["stats"][k][sch][b] - v[sch][b]))
    for k in ("R2", "R3", "rho_SizeBlind", "rho_SizeOnly", "rho_TextFree"):
        worst = max(worst, max(abs(a - b) for a, b in zip(kv["pairings"][k], ref["pairings"][k])))
    assert kv["n"] == ref["n"] == 681 and worst < 1e-9, worst
    check = {"source": "data/scores/p1fix_hier_bootstrap.json", "n": kv["n"],
             "max_abs_diff_all_stats_bounds_pairings": worst, "reproduced": bool(worst < 1e-9)}
    print(f"B5 replication check on Kvasir: max |diff| = {worst:.3g}")
    # 2) BUSI, two populations
    les = pd.read_parquet(INDEX / "scores_BUSI__BUSI__brt_orig_s1.parquet")
    les = les[les.condition == "oracle"]
    lesion = sorted("BUSI/" + les.loc[les.n_gt > 0, "image"].astype(str))
    assert lesion == sorted("BUSI/" + les.loc[~les.image.str.contains("normal"), "image"].astype(str))
    out = {}
    arms = ["orig", "nosize", "sizeonly", "null", "shuffled"]
    for pop, P in (("lesion65", lesion), ("all78", None)):
        r = hier("BUSI", "brt", ["BUSI"], arms, "nosize", "sizeonly", ("SizeBlind", "SizeOnly"), P)
        assert r["n"] == (65 if pop == "lesion65" else 78)
        o = {"n": r["n"]}
        for k, v in r["stats"].items():
            o[k] = dict(v)
            if k in r["pairings"]:
                o[k]["pairings"] = r["pairings"][k]
        o["R2"]["pairs_met"] = int(sum(x < 0.5 for x in r["pairings"]["R2"]))
        o["R3"]["pairs_met"] = int(sum(x >= 0.75 for x in r["pairings"]["R3"]))
        o["pairings_order"] = r["pairings"]["order"]
        out[pop] = o
        print(f"B5 {pop}: R2 {o['R2']['point']*100:.1f} image [{o['R2']['image_only']['lo']*100:.1f}, "
              f"{o['R2']['image_only']['hi']*100:.1f}] hier [{o['R2']['hierarchical']['lo']*100:.1f}, "
              f"{o['R2']['hierarchical']['hi']*100:.1f}] pairs<0.5 {o['R2']['pairs_met']}/9 | R3 "
              f"{o['R3']['point']*100:.1f} hier [{o['R3']['hierarchical']['lo']*100:.1f}, "
              f"{o['R3']['hierarchical']['hi']*100:.1f}] pairs>=0.75 {o['R3']['pairs_met']}/9")
    return out, check


# =============================================================== reference block
def cmp(ours, paper, tol_bound, source, exact_expected, note=""):
    """ours/paper: (est, lo, hi) in the same units (None where the paper has no bound)."""
    de = abs(ours[0] - paper[0])
    db = [abs(a - b) for a, b in zip(ours[1:], paper[1:]) if b is not None]
    ok = de < 1e-6 and all(x <= tol_bound for x in db)
    return {"ours": {"est": ours[0], "lo": ours[1], "hi": ours[2]},
            "paper": {"est": paper[0], "lo": paper[1] if len(paper) > 1 else None,
                      "hi": paper[2] if len(paper) > 2 else None},
            "abs_diff_est": de, "max_abs_diff_bounds": max(db) if db else None,
            "within_tolerance": bool(ok), "exact_expected": exact_expected, "source": source, "note": note}


def reference(img2, imgq, b5) -> dict:
    nb = rjson(PAPER / "data" / "numbers.json")
    st = rjson(INDEX / "sufficiency_table.json")
    am = rjson(INDEX / "p1fix_amend1.json")
    sn = rjson(INDEX / "p1fix_suff_nec.json")["rows"]
    lp = nb["protocol"]
    q, rows, iv, ir = img2["all"]
    R = {}
    pp = nb["polyp_pooled"]
    R["polyp.G"] = cmp(iv["G"], (pp["gain"],), 0.05, "numbers.json polyp_pooled.gain (no CI)", True)
    R["polyp.pi"] = cmp(iv["pi"], tuple(pp["prior_share"][x] * 100 for x in ("est", "lo", "hi")), 0.5,
                        "numbers.json polyp_pooled.prior_share (fresh rng)", True)
    ex = st["polyp pooled (5 targets)"]["attrs"]["extent (size / lobe)"]
    R["polyp.S_ext"] = cmp(iv["S_ext"], (ex["sufficiency"]["value"], *ex["sufficiency"]["ci"]), 0.5,
                           "index/sufficiency_table.json", True,
                           "first draw of sufficiency_table.py's shared generator")
    R["polyp.N_ext"] = cmp(iv["N_ext"], (ex["necessity"]["value"], *ex["necessity"]["ci"]), 0.5,
                           "index/sufficiency_table.json", False,
                           "second draw of sufficiency_table.py's shared generator; bounds differ by construction")
    kr = nb["krt"]
    R["polyp.R2"] = cmp(iv["R2"], (kr["K-RT2"]["ratio"] * 100, *(x * 100 for x in kr["K-RT2"]["ci"])), 0.5,
                        "numbers.json krt.K-RT2 (retrain_audit_kvasir.py)", True, "first draw of retrain_audit_kvasir's shared generator")
    R["polyp.R3"] = cmp(iv["R3"], (kr["K-RT3"]["ratio"] * 100, *(x * 100 for x in kr["K-RT3"]["ci"])), 0.5,
                        "numbers.json krt.K-RT3 (retrain_audit_kvasir.py)", False,
                        "second draw of retrain_audit_kvasir's shared generator; bounds differ by construction")
    for key, arm in (("rho_SizeBlind", "nosize"), ("rho_SizeOnly", "sizeonly"), ("rho_Mismatched", "shuffled"),
                     ("rho_TextFree", "null")):
        d = nb["reliance"][arm]["delta"]
        R[f"polyp.{key}"] = cmp(iv[key], (d["est"], d["lo"], d["hi"]), 0.05, f"numbers.json reliance.{arm}.delta",
                                True)
    for scope in ("all", "dg"):
        _, _, _, irs = img2[scope]
        for short, label in TABLE5:
            v = nb["honest"][scope][label]["vs_leaked"]
            R[f"table5.{scope}.{short}"] = cmp(irs[short], (v["est"], v["lo"], v["hi"]), 0.05,
                                               f"numbers.json honest.{scope}['{label}'].vs_leaked", True)
    # QaTa
    qc = nb["qrt"]["criteria"]["all"]
    for key, nm in (("R2", "Q-R2"), ("R3", "Q-R3")):
        r = qc[nm]["ratio"]
        R[f"qata.{key}"] = cmp(imgq[(None, key)], tuple(r[x] * 100 for x in ("est", "lo", "hi")), 0.5,
                               f"numbers.json qrt.criteria.all.{nm}", True)
    d = qc["Q-rho"]["delta"]
    R["qata.rho_ZoneBlind"] = cmp(imgq[(None, "rho_ZoneBlind")], (d["est"], d["lo"], d["hi"]), 0.05,
                                  "numbers.json qrt.criteria.all.Q-rho", True)
    d = qc["text_crutch_descriptive"]
    R["qata.rho_TextFree"] = cmp(imgq[(None, "rho_TextFree")], (d["est"], d["lo"], d["hi"]), 0.05,
                                 "numbers.json qrt.criteria.all.text_crutch_descriptive", True)
    d = nb["qrt_rho_zoneonly"]
    R["qata.rho_ZoneOnly"] = cmp(imgq[(None, "rho_ZoneOnly")], (d["est"], d["lo"], d["hi"]), 0.05,
                                 "numbers.json qrt_rho_zoneonly", True)
    dc = nb["decomp_ci"]["MedCLIPSeg Covid19->Covid19"]
    R["qata.medclipseg.G"] = cmp(imgq[("medclipseg", "G")], (dc["G"]["est"], dc["G"]["lo"], dc["G"]["hi"]), 0.05,
                                 "numbers.json decomp_ci['MedCLIPSeg Covid19->Covid19'].G", True)
    R["qata.medclipseg.P"] = cmp(imgq[("medclipseg", "P")], (dc["P"]["est"], dc["P"]["lo"], dc["P"]["hi"]), 0.05,
                                 "numbers.json decomp_ci['MedCLIPSeg Covid19->Covid19'].P", True)
    L = lp["MedCLIPSeg Covid19->Covid19"]["L"]
    R["qata.medclipseg.pi"] = cmp(imgq[("medclipseg", "pi")], (L["value"] * 100, *(x * 100 for x in L["ci"])), 0.5,
                                  "numbers.json protocol['MedCLIPSeg Covid19->Covid19'].L (leakage_protocol.py)",
                                  False, "leakage_protocol.py draws from one shared generator")
    ex = st["QaTa-COV19"]["attrs"]["extent (size / lobe)"]["sufficiency"]
    R["qata.medclipseg.S_ext"] = cmp(imgq[("medclipseg", "S_ext")], (ex["value"], *ex["ci"]), 0.5,
                                     "index/sufficiency_table.json QaTa-COV19", False,
                                     "a later draw of sufficiency_table.py's shared generator")
    a = am["QaTa_rescored_zoneblind"]["N_ext"]
    R["qata.medclipseg.N_ext"] = cmp(imgq[("medclipseg", "N_ext")], (a["est"], *a["ci"]), 0.5,
                                     "data/scores/p1fix_amend1.json QaTa_rescored_zoneblind.N_ext (\\nQataNec)", True)
    dc = nb["decomp_ci"]["RecLMIS Covid19->Covid19"]
    R["qata.reclmis.G"] = cmp(imgq[("reclmis", "G")], (dc["G"]["est"], dc["G"]["lo"], dc["G"]["hi"]), 0.05,
                              "numbers.json decomp_ci['RecLMIS Covid19->Covid19'].G", True)
    R["qata.reclmis.P"] = cmp(imgq[("reclmis", "P")], (dc["P"]["est"], dc["P"]["lo"], dc["P"]["hi"]), 0.05,
                              "numbers.json decomp_ci['RecLMIS Covid19->Covid19'].P", True)
    rr = sn["RecLMIS QaTa-COV19"]
    for key in ("S_ext", "N_ext"):
        R[f"qata.reclmis.{key}"] = cmp(imgq[("reclmis", key)], (rr[key]["est"], *rr[key]["ci"]), 0.5,
                                       f"data/scores/p1fix_suff_nec.json rows['RecLMIS QaTa-COV19'].{key}", True)
    # BUSI image-only twins of the Table 3 entries (retrain_audit_busi_qata, fresh rng, sorted 65 keys)
    bc = nb["brt"]["criteria"]["test_lesion"]
    h = b5["lesion65"]
    for key, nm in (("R2", "B-R2"), ("R3", "B-R3")):
        r = bc[nm]["ratio"]
        io = h[key]["image_only"]
        R[f"busi.lesion65.{key}"] = cmp((io["est"] * 100, io["lo"] * 100, io["hi"] * 100),
                                        tuple(r[x] * 100 for x in ("est", "lo", "hi")), 0.5,
                                        f"numbers.json brt.criteria.test_lesion.{nm}", True)
    for key, src in (("rho_SizeBlind", bc["B-rho"]["delta"]), ("rho_TextFree", bc["text_crutch_descriptive"]),
                     ("rho_SizeOnly", nb["brt_rho_sizeonly"])):
        io = h[key]["image_only"]
        R[f"busi.lesion65.{key}"] = cmp((io["est"], io["lo"], io["hi"]), (src["est"], src["lo"], src["hi"]), 0.05,
                                        "numbers.json brt (B-rho / text_crutch_descriptive / brt_rho_sizeonly)", True)
    return R


# =============================================================== output
def rround(o):
    if isinstance(o, float):
        return round(o, 6) + 0.0
    if isinstance(o, dict):
        return {str(k): rround(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rround(v) for v in o]
    if isinstance(o, (np.floating,)):
        return round(float(o), 6) + 0.0
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main() -> None:
    clusters = pd.read_parquet(INDEX / "seq_clusters_v2.parquet").astype(str)
    clusters["key"] = clusters["T"] + "/" + clusters["image"]
    clusters = clusters.set_index("key")
    assert len(clusters) == 681 and clusters.index.is_unique
    summ = rjson(INDEX / "seq_clusters_v2_summary.json")
    RULES["clusters_v2_amendment"] = summ["rule"]          # verbatim from seq_clusters_v2_summary.json

    b2, img2 = run_b2(clusters)
    b2b, imgq = run_b2b()
    b5, b5check = run_b5()
    ref = reference(img2, imgq, b5)
    bad = [k for k, v in ref.items() if not v["within_tolerance"]]
    for k, v in ref.items():
        print(f"ref {k:28s} {'ok ' if v['within_tolerance'] else 'BAD'} d_est {v['abs_diff_est']:.2e} "
              f"d_bound {v['max_abs_diff_bounds'] if v['max_abs_diff_bounds'] is None else round(v['max_abs_diff_bounds'], 4)}")
    assert not bad, f"reference mismatch: {bad}"

    me = Path(__file__).resolve()
    body = {
        "script": {"path": rel(me), "sha256": sha256(me)},
        "inputs": {rel(p): sha256(Path(p)) for p in sorted(READ)},
        "nboot": NBOOT,
        "rng": "numpy.random.default_rng(0) for images, clusters and subjects (fresh per quantity / per population "
               "draw, see rules.cluster_draw_order); default_rng(1) for the B5 seed draws",
        "rules": RULES,
        "units": "ratios (pi, S_ext, N_ext, R2, R3) in percent; G, P, rho, Table 5 Delta in Dice points; "
                 "busi_hier ratios as fractions and differences in points (as p1fix_hier_bootstrap.json)",
        "cluster": b2,
        "qata_subject": b2b,
        "busi_hier": b5,
        "busi_hier_replication_check": b5check,
        "reference": ref,
    }
    body = rround(body)
    old_written = None
    if OUT_PATH.exists():
        try:
            old = json.loads(OUT_PATH.read_text())
            old_written = old.pop("written", None)
            if json.dumps(old, sort_keys=True) != json.dumps(body, sort_keys=True):
                old_written = None
        except Exception:
            old_written = None
    body["written"] = old_written or _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    OUT_PATH.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT_PATH, "(unchanged content)" if old_written else "")


if __name__ == "__main__":
    main()
