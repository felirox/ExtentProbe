#!/usr/bin/env bash
# Score checkpoints under the caption conditions and write the per-image tables in
# data/scores/. A score table that already exists is merged: conditions scored again
# replace their old rows, the others are kept.
#
#   bash scripts/score.sh released                    # the released MedCLIPSeg checkpoints
#   bash scripts/score.sh retrain rt_nosize_s1        # one retrained model, all its targets
#   bash scripts/score.sh retrain all                 # every retrained model of the paper
#   bash scripts/score.sh extentseg xs2f_s1           # one ExtentSeg model
#   bash scripts/score.sh extentseg all
#   bash scripts/score.sh reclmis                     # RecLMIS (scripts/setup_reclmis.sh first)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
CK="$("$PY" -c 'from extentprobe.paths import CHECKPOINTS; print(CHECKPOINTS)')"
LATEST=MedCLIPSeg_unimedclip_ViT-B-16_latest.pth

targets() { case $1 in Kvasir) echo "Kvasir ClinicDB CVC300 ColonDB BKAI";; BUSI) echo "BUSI BUSIVal";; *) echo "$1";; esac; }
conds() {
  case $1 in
    Kvasir)  echo "null shuffled oracle x_sizeonly abl_size x_size_small x_size_medium x_size_large";;
    BUSI)    echo "null shuffled oracle x_sizeonly abl_size x_size_small x_size_medium x_size_large x_sizeonly_strict";;
    Covid19) echo "null shuffled oracle x_zoneblind x_lobeonly x_abllobe x_lobe_1 x_lobe_2 x_lobe_4 x_lobe_6";;
  esac
}
dataset_of() { case $1 in rt_*) echo Kvasir;; brt_*) echo BUSI;; qrt_*) echo Covid19;; esac; }
seed_of() { echo "${1##*_s}"; }
shipped_conds() {  # source target -> conditions in data/scores/scores_<source>__<target>.parquet
  "$PY" -c "import sys, pandas as pd; print(' '.join(sorted(pd.read_parquet(f'data/scores/scores_{sys.argv[1]}__{sys.argv[2]}.parquet').condition.unique())))" "$1" "$2"
}

score_retrained() {  # tag
  local tag=$1 ds; ds="$(dataset_of "$tag")"
  local ck="$CK/retrain/$tag/$ds/trained_models/seed$(seed_of "$tag")/$LATEST"
  for tgt in $(targets "$ds"); do
    local extra=""; [ "$tgt" = BUSIVal ] && extra="--config-file BUSI"
    "$PY" -m extentprobe.infer --source "$ds" --target "$tgt" $extra --ckpt "$ck" --tag "$tag" \
      --no-save-maps --conditions $(conds "$ds")
  done
}

score_extentseg() {  # tag
  local tag=$1 cfg
  case $tag in xs2f_*) cfg=Kvasir_ExtentSeg;; xs2_*) cfg=Kvasir_ExtentSeg_noarea;; xs0f_*) cfg=Kvasir_ExtentSeg_noextent;; esac
  local ck="$CK/retrain/$tag/Kvasir/trained_models/seed$(seed_of "$tag")/$LATEST"
  for tgt in $(targets Kvasir); do
    "$PY" -m extentprobe.infer --source Kvasir --target "$tgt" --config-file "$cfg" --ckpt "$ck" \
      --tag "$tag" --no-save-maps --extent pred true uniform
  done
}

case "${1:-}" in
  released)
    # every condition in the shipped table of each source/target pair
    for pair in Kvasir:Kvasir Kvasir:ClinicDB Kvasir:CVC300 Kvasir:ColonDB Kvasir:BKAI BUSI:BUSI Covid19:Covid19; do
      src=${pair%%:*}; tgt=${pair##*:}
      "$PY" -m extentprobe.infer --source "$src" --target "$tgt" --conditions $(shipped_conds "$src" "$tgt")
    done ;;
  retrain)
    if [ "${2:-}" = all ]; then
      for p in rt brt; do for a in orig nosize sizeonly shuffled null; do for s in 1 2 3; do score_retrained "${p}_${a}_s$s"; done; done; done
      for a in orig zoneblind zoneonly null; do for s in 1 2 3; do score_retrained "qrt_${a}_s$s"; done; done
    else score_retrained "$2"; fi ;;
  extentseg)
    if [ "${2:-}" = all ]; then
      for t in xs2f xs2 xs0f; do for s in 1 2 3; do score_extentseg "${t}_s$s"; done; done
    else score_extentseg "$2"; fi ;;
  reclmis)
    "$PY" -m extentprobe.reclmis_run --conditions x_lvit_original null shuffled oracle x_abllobe \
      x_abllobe_lvit x_lobeonly_lvit x_lobe_1 x_lobe_6 x_para_clinical ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
