#!/usr/bin/env bash
# Download the seven datasets of the paper from MedCLIPSeg's Hugging Face release into
# the MedCLIPSeg data folder (about 2.4 GB, BKAI alone 1.4 GB). Images and masks are not
# redistributed here; please read and follow the licence of each dataset.
#
#   bash scripts/get_data.sh                       # all seven
#   bash scripts/get_data.sh Kvasir CVC300         # a subset
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${MEDCLIPSEG_REPO:-$ROOT/third_party/MedCLIPSeg}"
DATA="${MEDCLIPSEG_DATA:-$REPO/data}"
URL=https://huggingface.co/datasets/TahaKoleilat/MedCLIPSeg/resolve/main
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(Kvasir ClinicDB CVC300 ColonDB BKAI BUSI Covid19)

mkdir -p "$DATA"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
for ds in "${SETS[@]}"; do
  if [ -d "$DATA/$ds/Test_Folder" ]; then echo "$ds: already there"; continue; fi
  echo "$ds: downloading"
  curl -fL --retry 3 -o "$tmp/$ds.zip" "$URL/$ds.zip"
  unzip -q -n "$tmp/$ds.zip" -d "$DATA"
  rm -f "$tmp/$ds.zip"
done
echo "datasets in $DATA"
