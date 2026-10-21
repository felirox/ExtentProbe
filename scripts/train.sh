#!/usr/bin/env bash
# Retrain MedCLIPSeg with the paper's training-caption sets, and train ExtentSeg.
# Each run is MedCLIPSeg's own train.py with the released recipe (100 epochs, batch 24);
# a caption set is chosen with DATASET.TEXT_PROMPT_PATH, nothing else changes.
#
#   bash scripts/train.sh retrain Kvasir nosize 1     # one run: dataset, arm, seed
#   bash scripts/train.sh retrain all                 # every retraining run of the paper (42)
#   bash scripts/train.sh extentseg ExtentSeg 1       # ExtentSeg, seed 1
#   bash scripts/train.sh extentseg all               # the three ExtentSeg variants x 3 seeds
#
# Checkpoints go to checkpoints/retrain/<tag>/<dataset>/trained_models/seed<k>/. The tags
# are those of the shipped score tables: rt_<arm>_s<k> (Kvasir-SEG), brt_<arm>_s<k> (BUSI),
# qrt_<arm>_s<k> (QaTa-COV19), and xs2f_s<k>, xs2_s<k>, xs0f_s<k> for ExtentSeg, without
# the area loss, and with the extent input removed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${MEDCLIPSEG_REPO:-$ROOT/third_party/MedCLIPSeg}"
CK="$(cd "$ROOT" && python -c 'from extentprobe.paths import CHECKPOINTS; print(CHECKPOINTS)')"
PY="${PYTHON:-python}"

prefix() { case $1 in Kvasir) echo rt;; BUSI) echo brt;; Covid19) echo qrt;; esac; }
arms() { case $1 in Kvasir|BUSI) echo "orig nosize sizeonly shuffled null";; Covid19) echo "orig zoneblind zoneonly null";; esac; }
xs_tag() { case $1 in ExtentSeg) echo xs2f;; ExtentSeg_noarea) echo xs2;; ExtentSeg_noextent) echo xs0f;; esac; }

retrain() {  # dataset arm seed
  local ds=$1 arm=$2 seed=$3 tag; tag="$(prefix "$ds")_${arm}_s${seed}"
  echo "== $tag"
  (cd "$REPO" && "$PY" train.py --config-file "configs/$ds.yaml" --seed "$seed" \
     --output-dir "$CK/retrain/$tag" DATASET.TEXT_PROMPT_PATH "./data/$ds/Prompts_cf_$arm/")
}

extentseg() {  # variant seed
  local v=$1 seed=$2 tag; tag="$(xs_tag "$v")_s${seed}"
  echo "== $tag"
  (cd "$REPO" && "$PY" train.py --config-file "configs/Kvasir_$v.yaml" --seed "$seed" \
     --output-dir "$CK/retrain/$tag")
}

case "${1:-}" in
  retrain)
    if [ "${2:-}" = all ]; then
      for ds in Kvasir BUSI Covid19; do for arm in $(arms $ds); do for s in 1 2 3; do retrain $ds $arm $s; done; done; done
    else
      retrain "$2" "$3" "$4"
    fi ;;
  extentseg)
    if [ "${2:-}" = all ]; then
      for v in ExtentSeg ExtentSeg_noarea ExtentSeg_noextent; do for s in 1 2 3; do extentseg $v $s; done; done
    else
      extentseg "$2" "$3"
    fi ;;
  *) sed -n '2,15p' "$0"; exit 1 ;;
esac
