"""Where the code looks for data, captions, maps, checkpoints and the two upstream repositories.

Everything that ships with the repository lives under ``data/``. The datasets, the
model checkpoints and the MedCLIPSeg and RecLMIS code are not redistributed; the
environment variables below point at your own copies (see README).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCORES = DATA / "scores"
CAPTIONS = DATA / "captions"
MAPS = DATA / "maps"
OUTPUTS = Path(os.environ.get("EXTENTPROBE_OUTPUTS", ROOT / "outputs"))

# patched MedCLIPSeg checkout (scripts/setup_medclipseg.sh) and its data folder:
# <dataset>/{Train,Val,Test}_Folder/{img,label}, Prompts_Folder/*.xlsx
MEDCLIPSEG_REPO = Path(os.environ.get("MEDCLIPSEG_REPO", ROOT / "third_party" / "MedCLIPSeg"))
MEDCLIPSEG_DATA = Path(os.environ.get("MEDCLIPSEG_DATA", MEDCLIPSEG_REPO / "data"))
# patched RecLMIS checkout (scripts/setup_reclmis.sh)
RECLMIS_REPO = Path(os.environ.get("RECLMIS_REPO", ROOT / "third_party" / "RecLMIS"))
# released and retrained checkpoints: medclipseg/<dataset>/..., reclmis/..., retrain/<run>/...
CHECKPOINTS = Path(os.environ.get("EXTENTPROBE_CHECKPOINTS", ROOT / "checkpoints"))
