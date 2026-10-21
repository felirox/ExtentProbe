"""Training-caption arms and matching test conditions for the retraining test on
BUSI and QaTa-COV19.

Kvasir's training arms come from `counterfactual_train_captions.py`. This module adds
two datasets and keeps the same rule: a training arm and the test condition that
mirrors it are produced by one function, so the train- and test-time strings are
identical.

BUSI (schema `busi`, Train 624 / Val 78 / Test 78; normal images, 107 / 13 / 13,
carry "No tumor in the breast ultrasound image.")

  orig       released captions
  nosize     `ablate(c, "size", "busi")`: the size word blanked, frame kept
  sizeonly   strict size-only: a lesion caption becomes "<size> tumor in the breast
             ultrasound image.", with number, shape (including regular/irregular and
             the off-list "star-/diamond-/a fingerprint-shaped"), location and the
             class word (benign/malignant) removed, and plural folded to singular.
             The size word is extracted (first of small/medium/large; 3/517 training
             captions name two) rather than every other slot subtracted, because the
             released vocabulary has shape words outside `SHAPE_WORDS`. Every lesion
             caption has a size word. The inference-time condition `x_sizeonly` keeps
             the class word and, because `NUMBER_WORDS` contains "no", turns a normal
             caption into "tumor in ...".
  null       "a medical image"
  shuffled   one fixed derangement (seed 0) of the captions across images, Train and
             Val separately; the same construction as Kvasir's `Prompts_cf_shuffled`
             (`counterfactual_train_captions.transform(..., "shuffled", schema, 0)`)

  Normal (lesion-free) images keep the released caption verbatim in orig / nosize /
  sizeonly: there is no size, class, shape or location word to remove, and the
  `only()` path would otherwise assert a tumour that is not there. In `shuffled` a
  normal image receives another image's caption by design; in `null` the constant.

  Test condition written: data/captions/BUSI/x_sizeonly_strict.jsonl (sizeonly applied
  to the released test captions).

QaTa-COV19 (Covid19; Train 5716 / Val 1429 / Test 2113; no lesion-free images)

  orig       released captions
  zoneblind  the lung-zone phrase deleted; laterality and count kept, in the caption's
             own register ("Bilateral pulmonary infection involving two regions",
             "Unilateral pulmonary infection, one infected area"). The mirror of Kvasir
             `nosize` (one slot blanked, frame kept). This differs from
             `Prompts_cf_nolobe` in `counterfactual_train_captions.py`, which also strips
             laterality and count and so collapses every caption to "pulmonary
             infection"; that set is not used here.
  zoneonly   `conditions_lobeonly.render`: "Pulmonary infection with involvement of
             <lobes>", with laterality and count removed. On the test captions this
             equals the `x_lobeonly` condition (checked: 0 mismatches of 2113). Seven
             training captions with misspelt zones ("right ung", "lift lung",
             "leflung") do not parse and render as "Pulmonary infection".
  null       "a medical image"

  Test condition written: data/captions/Covid19/x_zoneblind.jsonl. The `x_abllobe`
  condition only strips "with involvement of ..." and leaves the zone phrase in every
  terse-register (unilateral) caption, so it is not the mirror of `zoneblind`.

    python -m extentprobe.retrain_captions --check     # print + verify, write nothing
    python -m extentprobe.retrain_captions             # write prompt folders + test files
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from extentprobe.conditions import ablate
from extentprobe.conditions_lobeonly import render as zoneonly_render
from extentprobe.counterfactual_train_captions import transform as krt_transform
from extentprobe.paths import CAPTIONS, MEDCLIPSEG_DATA

ROOT = MEDCLIPSEG_DATA
CAPTION_ROOT = CAPTIONS

# ------------------------------------------------------------------ BUSI

_NORMAL = re.compile(r"^\s*no\s+tumou?rs?\b", re.I)
_SIZE = re.compile(r"\b(small|medium|large)\b", re.I)


def busi_is_normal(c: str) -> bool:
    return bool(_NORMAL.match(str(c)))


def busi_sizeonly(c: str) -> str:
    c = str(c).strip()
    if busi_is_normal(c):
        return c
    m = _SIZE.search(c)
    return (f"{m.group(1).lower()} " if m else "") + "tumor in the breast ultrasound image."


def busi_nosize(c: str) -> str:
    return ablate(str(c).strip(), "size", "busi")


# ------------------------------------------------------------------ QaTa

# What may remain after the zone phrase is cut: laterality, count, the disease frame.
_ZB_KEEP = {"bilateral", "unilateral", "pulmonary", "infection", "involving", "regions",
            "region", "infected", "area", "areas", "one", "two", "three", "four", "five",
            "six", "thrr"}
_CUT = [re.compile(r"\s+with\s+involvement\s+of\b.*$", re.I),
        re.compile(r"\s+affecting\b.*$", re.I)]


def qata_zoneblind(c: str) -> str:
    s = re.sub(r"\s+", " ", str(c).strip())
    for pat in _CUT:
        if pat.search(s):
            s = pat.sub("", s)
            break
    else:
        # terse register "Lat pulmonary infection, <n> infected area(s), <zone phrase>":
        # drop every comma-separated segment after the one naming the infected area(s).
        keep = []
        for p in re.split(r"\s*,\s*", s):
            keep.append(p)
            if re.search(r"infected\s+areas?\b", p, re.I):
                break
        s = ", ".join(keep)
    return s.strip(" ,")


def qata_zoneblind_leak(s: str) -> list[str]:
    toks = re.findall(r"[a-z]+", s.lower())
    return [t for t in toks if t not in _ZB_KEEP
            and not re.fullmatch(r"(one|two|three|four|five|six)infected", t)]


def qata_zoneonly(c: str) -> str:
    return zoneonly_render(str(c).strip())


# ------------------------------------------------------------------ arms

ARMS = {"BUSI": ("orig", "nosize", "sizeonly", "null", "shuffled"),
        "Covid19": ("orig", "zoneblind", "zoneonly", "null")}
TEST_COND = {"BUSI": ("x_sizeonly_strict", "sizeonly", busi_sizeonly),
             "Covid19": ("x_zoneblind", "zoneblind", qata_zoneblind)}


def apply(df: pd.DataFrame, ds: str, arm: str) -> pd.DataFrame:
    if arm in ("orig", "null", "shuffled"):
        return krt_transform(df, arm, "busi" if ds == "BUSI" else "qata", seed=0)
    f = {("BUSI", "nosize"): busi_nosize, ("BUSI", "sizeonly"): busi_sizeonly,
         ("Covid19", "zoneblind"): qata_zoneblind,
         ("Covid19", "zoneonly"): qata_zoneonly}[(ds, arm)]
    out = df.copy()
    out["Description"] = [f(c) for c in out["Description"]]
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def report(ds: str, arm: str, split: str, src: pd.Series, new: pd.Series) -> None:
    vc = collections.Counter(new)
    changed = int((new.astype(str).str.strip() != src.astype(str).str.strip()).sum())
    print(f"{ds:8s} {arm:17s} {split:5s} n={len(new):5d} changed={changed:5d} distinct={len(vc):5d}")
    for s, k in vc.most_common(4):
        print(f"      {k:5d}  {s!r}")


def verify(ds: str, arm: str, src: pd.Series, new: pd.Series) -> list[str]:
    errs = []
    for o, n in zip(src.astype(str), new.astype(str)):
        if ds == "BUSI" and arm == "sizeonly":
            if busi_is_normal(o):
                if n != o.strip():
                    errs.append(f"normal changed: {o!r} -> {n!r}")
            elif not re.fullmatch(r"(small|medium|large) tumor in the breast ultrasound image\.", n):
                errs.append(f"not size-only: {n!r} (from {o!r})")
        if ds == "BUSI" and arm == "nosize" and _SIZE.search(n):
            errs.append(f"size word left: {n!r}")
        if ds == "Covid19" and arm == "zoneblind" and qata_zoneblind_leak(n):
            errs.append(f"zone leak {qata_zoneblind_leak(n)} in {n!r} (from {o!r})")
    return errs


def busival() -> None:
    """Condition files for the BUSI validation split, scored as its own target `BUSIVal`.

    BUSI Val (78 images) is never trained on and does not select the scored `latest`
    checkpoint; its released Val captions serve as `oracle`. This writes the conditions
    `infer` does not build itself, with the same functions that built the BUSI test
    files: `conditions_size.build` (x_sizeonly, x_size_<w>) and `busi_sizeonly`
    (x_sizeonly_strict). The BUSI test-split files are re-derived and compared by
    content first, so any drift in those functions is caught.

    Requires a `BUSIVal` dataset in the MedCLIPSeg data folder: its
    Prompts_Folder/Test_text_original.xlsx is BUSI's Val_text.xlsx and its Test_Folder
    points to BUSI's Val_Folder. `captions.BUSI_DATASETS` lists it.
    """
    from extentprobe import conditions_size as CS
    names = ["x_sizeonly", "x_size_small", "x_size_medium", "x_size_large"]
    test, _ = CS.build("BUSI")
    for n in names:
        old = [json.loads(l)["Description"] for l in (CAPTION_ROOT / "BUSI" / f"{n}.jsonl").open()]
        new = [str(r["Description"]).strip() for r in test[n]]
        if old != new:
            raise SystemExit(f"conditions_size.build('BUSI') no longer reproduces {n}.jsonl")
    conds, _ = CS.build("BUSIVal")
    out = CAPTION_ROOT / "BUSIVal"
    out.mkdir(exist_ok=True)
    for n in names:
        with (out / f"{n}.jsonl").open("w") as fh:
            for r in conds[n]:
                fh.write(json.dumps({"Image": str(r["Image"]).strip(),
                                     "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
                                     "Description": str(r["Description"]).strip()}) + "\n")
    rows = conds["x_sizeonly"]
    with (out / "x_sizeonly_strict.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps({"Image": str(r["Image"]).strip(),
                                 "Ground Truth": str(r.get("Ground Truth", r["Image"])).strip(),
                                 "Description": busi_sizeonly(
                                     [x for x in CS.read_prompts("BUSIVal").to_dict("records")
                                      if x["Image"] == str(r["Image"]).strip()][0]["Description"])})
                     + "\n")
    for n in names + ["x_sizeonly_strict"]:
        p = out / f"{n}.jsonl"
        d = [json.loads(l)["Description"] for l in p.open()]
        print(f"BUSIVal {n:18s} n={len(d)} distinct={len(set(d))} e.g. {d[0]!r}  sha256={sha(p)[:16]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print and verify; write nothing")
    ap.add_argument("--datasets", nargs="+", default=["BUSI", "Covid19"])
    ap.add_argument("--busival", action="store_true",
                    help="only write the BUSIVal test-condition files")
    a = ap.parse_args()
    if a.busival:
        busival()
        return
    bad, hashes = 0, {}
    for ds in a.datasets:
        src_dir = ROOT / ds / "Prompts_Folder"
        for arm in ARMS[ds]:
            dst = ROOT / ds / f"Prompts_cf_{arm}"
            for split in ("Train", "Val"):
                src = pd.read_excel(src_dir / f"{split}_text.xlsx")
                t = apply(src, ds, arm)
                report(ds, arm, split, src["Description"], t["Description"])
                errs = verify(ds, arm, src["Description"], t["Description"])
                for e in errs[:10]:
                    print("   !", e)
                bad += len(errs)
                if a.check:
                    continue
                p = dst / f"{split}_text.xlsx"
                if p.exists():
                    old = pd.read_excel(p)
                    same = (list(old["Description"].astype(str)) == list(t["Description"].astype(str))
                            and list(old["Image"].astype(str)) == list(t["Image"].astype(str)))
                    if not same:
                        raise SystemExit(f"{p} exists with different content; refusing to overwrite")
                    print(f"      exists, content identical: {p}")
                else:
                    dst.mkdir(exist_ok=True)
                    t.to_excel(p, index=False)
                    print(f"      wrote {p}")
                hashes[str(p)] = sha(p)
            if not a.check and not (dst / "Test_text_original.xlsx").exists():
                (dst / "Test_text_original.xlsx").write_bytes(
                    (src_dir / "Test_text_original.xlsx").read_bytes())

        # The test-time mirror condition, built from the released test captions.
        name, arm, fn = TEST_COND[ds]
        oracle = [json.loads(l) for l in (CAPTION_ROOT / ds / "oracle.jsonl").open()]
        rows = [{**r, "Description": fn(r["Description"])} for r in oracle]
        src = pd.Series([r["Description"] for r in oracle])
        new = pd.Series([r["Description"] for r in rows])
        report(ds, name, "Test", src, new)
        errs = verify(ds, arm, src, new)
        for e in errs[:10]:
            print("   !", e)
        bad += len(errs)
        if ds == "Covid19":
            lo = [json.loads(l)["Description"] for l in (CAPTION_ROOT / ds / "x_lobeonly.jsonl").open()]
            mism = sum(x != qata_zoneonly(r["Description"]) for x, r in zip(lo, oracle))
            print(f"      x_lobeonly vs zoneonly(test captions): {mism} mismatches of {len(lo)}")
            bad += mism
        if not a.check:
            out = CAPTION_ROOT / ds / f"{name}.jsonl"
            with out.open("w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"      wrote {out}")
            hashes[str(out)] = sha(out)
    print(f"\nverification errors: {bad}")
    if hashes:
        print(json.dumps(hashes, indent=1))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
