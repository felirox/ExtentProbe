#!/usr/bin/env bash
# Clone RecLMIS at the commit used in the paper, apply its patch, and give it the
# QaTa-COV19 test split and the released checkpoint in the layout its test script reads.
#
# RecLMIS derives an image name from its mask name by dropping the `mask_` prefix, while
# MedCLIPSeg's copy of QaTa-COV19 keeps the prefix on the images too. The images are
# therefore linked under the shorter name; no data file is modified.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${RECLMIS_REPO:-$ROOT/third_party/RecLMIS}"
DATA="${MEDCLIPSEG_DATA:-${MEDCLIPSEG_REPO:-$ROOT/third_party/MedCLIPSeg}/data}"
CK="${EXTENTPROBE_CHECKPOINTS:-$ROOT/checkpoints}"
COMMIT=d3265c8b4d4582a94595fe1c8b1892c618bc9715
SESSION=released

if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/ShawnHuang497/RecLMIS.git "$DEST"
fi
cd "$DEST"
git checkout -q "$COMMIT"
if git apply --reverse --check "$ROOT/reclmis/reclmis.patch" 2>/dev/null; then
  echo "RecLMIS patch already applied"
else
  git apply "$ROOT/reclmis/reclmis.patch"
  echo "applied reclmis/reclmis.patch"
fi

src="$DATA/Covid19/Test_Folder"
[ -d "$src/img" ] || { echo "no QaTa-COV19 test split at $src; run scripts/get_data.sh Covid19"; exit 1; }
dst=datasets/Covid19/Test_Folder
mkdir -p "$dst/img"
for f in "$src"/img/*.png; do
  n="$(basename "$f")"
  ln -sfn "$f" "$dst/img/${n#mask_}"
done
ln -sfn "$src/label" "$dst/labelcol"

mkdir -p "Covid19/RecLMIS/$SESSION/models"
ln -sfn "$CK/reclmis/covid19.pth" "Covid19/RecLMIS/$SESSION/models/best_model-RecLMIS.pth.tar"
# RecLMIS loads OpenAI's CLIP ViT-B/32 from nets/
[ -f nets/ViT-B-32.pt ] || curl -fL -o nets/ViT-B-32.pt \
  https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt
echo "RecLMIS ready at $DEST (test session '$SESSION')"
