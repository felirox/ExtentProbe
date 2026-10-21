"""SHA-256 digests of every checkpoint whose outputs this paper reports.

Published: the three MedCLIPSeg checkpoints (Kvasir-SEG, BUSI, QaTa-COV19) and the RecLMIS QaTa-COV19 checkpoint.
Retrained: the last-epoch checkpoint (latest.pth) of every run in the paper: Kvasir-SEG rt_{orig,nosize,sizeonly,
shuffled,null}, BUSI brt_{same arms}, QaTa-COV19 qrt_{orig,zoneblind,zoneonly,null}, ExtentSeg xs2f (ExtentSeg),
xs2 (without area loss) and xs0f (extent input removed), seeds 1-3. Runs not in the paper (rt_*_rgb, xs0, xs2b,
xs_fine*, xs2_smoke) are not hashed. Writes paper/data/ckpt_digests.json; read by paper_numbers.py.
Needs the checkpoints under $EXTENTPROBE_CHECKPOINTS.

    python paper/scripts/ckpt_digests.py
"""
import hashlib
import json
from pathlib import Path

from extentprobe.paths import CHECKPOINTS as ROOT
OUT = Path(__file__).resolve().parents[1] / "data" / "ckpt_digests.json"
CK = "trained_models/seed{s}/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth"

FAMILIES = [  # (group, dataset folder, run prefix, arms with their paper names)
    ("Kvasir-SEG retraining", "Kvasir", "rt", [("orig", "Original"), ("nosize", "Size-blind"), ("sizeonly", "Size-only"),
                                                ("shuffled", "Mismatched"), ("null", "Text-free")]),
    ("BUSI retraining", "BUSI", "brt", [("orig", "Original"), ("nosize", "Size-blind"), ("sizeonly", "Size-only"),
                                        ("shuffled", "Mismatched"), ("null", "Text-free")]),
    ("QaTa-COV19 retraining", "Covid19", "qrt", [("orig", "Original"), ("zoneblind", "Zone-blind"),
                                                 ("zoneonly", "Zone-only"), ("null", "Text-free")]),
    ("ExtentSeg", "Kvasir", "", [("xs2f", "ExtentSeg"), ("xs2", "ExtentSeg without area loss"),
                                 ("xs0f", "ExtentSeg, extent input removed")]),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    rows = []
    pub = [("Published MedCLIPSeg", "Kvasir-SEG", ROOT / "medclipseg/Kvasir" / CK.format(s=666)),
           ("Published MedCLIPSeg", "BUSI", ROOT / "medclipseg/BUSI" / CK.format(s=666)),
           ("Published MedCLIPSeg", "QaTa-COV19", ROOT / "medclipseg/Covid19" / CK.format(s=666)),
           ("Published RecLMIS", "QaTa-COV19", ROOT / "reclmis/covid19.pth")]
    for g, name, p in pub:
        rows.append({"group": g, "model": name, "seed": None, "path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256(p)})
        print(rows[-1]["model"], rows[-1]["sha256"][:16], flush=True)
    for g, ds, pre, arms in FAMILIES:
        for arm, name in arms:
            for s in (1, 2, 3):
                run = f"{pre}_{arm}_s{s}" if pre else f"{arm}_s{s}"
                p = ROOT / "retrain" / run / ds / CK.format(s=s)
                rows.append({"group": g, "model": name, "seed": s, "run": run, "path": str(p.relative_to(ROOT)),
                             "bytes": p.stat().st_size, "sha256": sha256(p)})
                print(run, rows[-1]["sha256"][:16], flush=True)
    OUT.write_text(json.dumps({"note": __doc__.strip().splitlines()[0], "files": rows}, indent=1) + "\n")
    print("wrote", OUT, len(rows), "digests")


if __name__ == "__main__":
    main()
