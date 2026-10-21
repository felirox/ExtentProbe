#!/usr/bin/env bash
# Clone MedCLIPSeg at the commit used in the paper, apply the ExtentSeg patch and link
# the training caption sets of the retraining arms into its data folder.
#
#   bash scripts/setup_medclipseg.sh            # -> third_party/MedCLIPSeg
#   MEDCLIPSEG_REPO=/elsewhere bash scripts/setup_medclipseg.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${MEDCLIPSEG_REPO:-$ROOT/third_party/MedCLIPSeg}"
COMMIT=31d222078d799e5de190def61819d3466118d554

if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/HealthX-Lab/MedCLIPSeg.git "$DEST"
fi
cd "$DEST"
git checkout -q "$COMMIT"
if git apply --reverse --check "$ROOT/medclipseg/extentseg.patch" 2>/dev/null; then
  echo "ExtentSeg patch already applied"
else
  git apply "$ROOT/medclipseg/extentseg.patch"
  echo "applied medclipseg/extentseg.patch"
fi

# training caption sets: data/<dataset>/Prompts_cf_<arm>
for d in "$ROOT"/data/train_captions/*/Prompts_cf_*; do
  ds="$(basename "$(dirname "$d")")"
  mkdir -p "data/$ds"
  ln -sfn "$d" "data/$ds/$(basename "$d")"
done

# the BUSI validation split, scored as a second BUSI test set (target BUSIVal)
if [ -d data/BUSI/Val_Folder ]; then
  mkdir -p data/BUSIVal/Prompts_Folder
  ln -sfn ../BUSI/Val_Folder data/BUSIVal/Test_Folder
  cp data/BUSI/Prompts_Folder/Val_text.xlsx data/BUSIVal/Prompts_Folder/Test_text_original.xlsx
else
  echo "note: data/BUSI not found yet; run scripts/get_data.sh and then this script again"
fi
echo "MedCLIPSeg ready at $DEST"
