"""List the CVC-300 test images that duplicate CVC-ColonDB test images (exact: md5 of the decoded RGB; near:
Pearson correlation > 0.98 of standardised 64x64 greyscale thumbnails). Writes
data/scores/dedup_cvc300_in_colondb.json and refuses to overwrite a different existing list. Reads only the
CVC300 and ColonDB Test_Folder/img folders of the MedCLIPSeg data folder.

    python paper/scripts/dedup_list.py
"""
import hashlib, json, sys, datetime
from pathlib import Path
import numpy as np
from PIL import Image

from extentprobe.paths import MEDCLIPSEG_DATA as ROOT, SCORES
OUT = SCORES / "dedup_cvc300_in_colondb.json"
THR = 0.98


def scan(t):
    rows = {}
    for p in sorted((ROOT / t / "Test_Folder" / "img").iterdir()):
        im = Image.open(p).convert("RGB")
        g = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float64).ravel()
        g = (g - g.mean()) / (g.std() + 1e-12)
        rows[p.name] = {"md5": hashlib.md5(im.tobytes()).hexdigest(), "size": im.size, "g": g}
    return rows


def main():
    cvc, col = scan("CVC300"), scan("ColonDB")
    md5col = {}
    for k, v in col.items():
        md5col.setdefault(v["md5"], []).append(k)
    G = np.stack([v["g"] for v in col.values()]); names = list(col)
    exact, near, best = [], [], {}
    for k, v in cvc.items():
        corr = G @ v["g"] / len(v["g"])
        j = int(corr.argmax()); best[k] = (names[j], float(corr[j]))
        if v["md5"] in md5col:
            exact.append({"cvc300": k, "colondb": md5col[v["md5"]], "corr64": round(float(corr[j]), 5)})
        elif corr[j] > THR:
            near.append({"cvc300": k, "colondb": [names[j]], "corr64": round(float(corr[j]), 5),
                         "cvc300_size": list(v["size"]), "colondb_size": list(col[names[j]]["size"])})
    drop = sorted([e["cvc300"] for e in exact] + [e["cvc300"] for e in near], key=lambda s: int(Path(s).stem) if Path(s).stem.isdigit() else s)
    kept_best = sorted(((k, *best[k]) for k in cvc if k not in drop), key=lambda r: -r[2])[:5]
    out = {"written": datetime.datetime.now().isoformat(timespec="seconds"),
           "script": "paper/scripts/dedup_list.py",
           "rule": "drop CVC300 test images whose decoded-RGB md5 equals a ColonDB test image, or whose 64x64 grey "
                   f"Pearson correlation with some ColonDB test image exceeds {THR}; ColonDB copies are kept",
           "n_cvc300": len(cvc), "n_colondb": len(col), "n_exact": len(exact), "n_near": len(near), "n_drop": len(drop),
           "drop_keys": [f"CVC300/{k}" for k in drop], "exact": exact, "near": near,
           "highest_corr_among_kept": [{"cvc300": a, "colondb": b, "corr64": round(c, 5)} for a, b, c in kept_best]}
    if OUT.exists():
        old = json.loads(OUT.read_text())
        if old.get("drop_keys") == out["drop_keys"]:
            print("unchanged:", OUT); print(json.dumps({k: out[k] for k in ("n_exact", "n_near", "n_drop")})); return
        sys.exit(f"{OUT} exists with a different list; refusing to overwrite")
    OUT.write_text(json.dumps(out, indent=1)); print("wrote", OUT)
    print(json.dumps({k: out[k] for k in ("n_exact", "n_near", "n_drop", "near", "highest_corr_among_kept")}, indent=1))


if __name__ == "__main__":
    main()
