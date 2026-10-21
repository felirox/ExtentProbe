#!/usr/bin/env bash
# Download the released checkpoints the paper audits:
#   MedCLIPSeg (Kvasir-SEG, BUSI, QaTa-COV19)  from huggingface.co/TahaKoleilat/MedCLIPSeg
#   RecLMIS (QaTa-COV19)                       from the link in the RecLMIS README
# into checkpoints/ (or $EXTENTPROBE_CHECKPOINTS). Needs huggingface_hub and gdown
# (requirements-gpu.txt). The UniMedCLIP backbone is fetched by MedCLIPSeg itself on
# first use.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CK="${EXTENTPROBE_CHECKPOINTS:-$ROOT/checkpoints}"
mkdir -p "$CK/medclipseg" "$CK/reclmis"
for ds in Kvasir BUSI Covid19; do
  python - "$ds" "$CK/medclipseg" <<'PY'
import sys
from huggingface_hub import hf_hub_download
ds, out = sys.argv[1], sys.argv[2]
p = hf_hub_download("TahaKoleilat/MedCLIPSeg",
                    f"{ds}/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth",
                    local_dir=out)
print(p)
PY
done
[ -f "$CK/reclmis/covid19.pth" ] || python -m gdown 1SEj361mYZqAZ2fYJfFquMVxjv3d6RqKm -O "$CK/reclmis/covid19.pth"
echo "checkpoints in $CK"
