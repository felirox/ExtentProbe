"""Compare the MedCLIPSeg caption files with the P6 prompts released by Poudel et al. (2024, MedVLSM).

    python paper/scripts/check_poudel_identity.py

Downloads data/<set>/anns/{train,val,test}.json of github.com/naamiinepal/medvlsm at a fixed commit into
paper/data/medvlsm/ (once), then counts, for every original MedCLIPSeg caption file (perturbed variants such as
_10/_25/contra/missing/over/under are skipped), the rows whose caption is exactly a P6 prompt of the same image.
BUSI stores two P6 variants for most images; a caption counts when it equals either. Writes
paper/data/poudel_identity.json and stops if any row does not match.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import openpyxl

COMMIT = "dc36a3af83035efa344c8ce26397528ad173569e"
RAW = f"https://raw.githubusercontent.com/naamiinepal/medvlsm/{COMMIT}/data"
from extentprobe.paths import MEDCLIPSEG_DATA as MEDCLIPSEG
PAPER = Path(__file__).resolve().parent.parent
CACHE = PAPER / "data" / "medvlsm"
SETS = [("kvasir_polyp", "Kvasir"), ("busi", "BUSI"), ("clinicdb_polyp", "ClinicDB"),
        ("bkai_polyp", "BKAI"), ("cvc300_polyp", "CVC300"), ("colondb_polyp", "ColonDB")]
SKIP = ("_10", "_25", "_50", "contra", "missing", "over", "under")


def p6_prompts(ds: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for split in ("train", "val", "test"):
        f = CACHE / f"{ds}_{split}.json"
        if not f.exists():
            CACHE.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(f"{RAW}/{ds}/anns/{split}.json", f)
        for e in json.loads(f.read_text()):
            p6 = e["prompts"].get("p6")
            out.setdefault(Path(e["img_name"]).stem, []).extend(p6 if isinstance(p6, list) else [p6])
    return out


def main() -> None:
    rows_out, total, matched = [], 0, 0
    for ds, name in SETS:
        prompts = p6_prompts(ds)
        folder = MEDCLIPSEG / name / "Prompts_Folder"
        for f in sorted(folder.glob("*.xlsx")):
            if any(k in f.name for k in SKIP):
                continue
            rows = list(openpyxl.load_workbook(f, read_only=True).active.iter_rows(values_only=True))[1:]
            n = m = 0
            for r in rows:
                stem = Path(str(r[0])).stem
                if stem in prompts:
                    n += 1
                    m += str(r[1]).strip() in prompts[stem]
            rows_out.append({"set": name, "file": f.name, "rows": len(rows), "in_medvlsm": n, "p6_exact": m})
            total += len(rows)
            matched += m
    res = {"medvlsm_commit": COMMIT, "files": rows_out, "rows": total, "p6_exact": matched}
    (PAPER / "data" / "poudel_identity.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"{matched} of {total} caption rows are P6 prompts")
    assert matched == total, "a MedCLIPSeg caption row is not a P6 prompt of its image"


if __name__ == "__main__":
    main()
