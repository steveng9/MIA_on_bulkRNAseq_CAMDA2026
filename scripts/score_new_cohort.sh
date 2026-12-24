#!/bin/bash
# Score one of the two new cohorts (MSCCR, ALS) for the generators named, in the
# stages that are not already covered by scripts/queue_mscr.sh / queue_als.sh:
# the two MeLoMIA attacks, fidelity, and the MahalaMIA ablation.
#
#   bash scripts/score_new_cohort.sh MSCCR mvn cvae nd
#   ATTACKS=melomia_nd bash scripts/score_new_cohort.sh ALS mvn cvae nd
#   bash scripts/score_new_cohort.sh ALS "tabsyn@class_freq=..." tabpfn
#
# ATTACKS picks which MeLoMIA attacks to score (default both), so a cohort whose
# queue has already scored MeLoMIA-CVAE is not scored for it twice.
#
# Run one at a time: eval_fidelity.py and mahalamia_ablation.py each
# read-modify-write a shared CSV, so two of these at once would lose rows.
# The MeLoMIA stacks must already be prepared (queue_*.sh for CVAE,
# scripts/queue_melomia_nd_new.sh for ND); scoring a built stack is cheap.
# The ablation is only meaningful for the non-DP generators, which is also what
# BRCA / COMBINED / GTEx have, so DP-PGM names are dropped from that stage.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
DS=$1; shift
case $DS in
  MSCCR) CFG=mscr ;;
  ALS)   CFG=als ;;
  *) echo "usage: $0 {MSCCR|ALS} generator..."; exit 2 ;;
esac
L=logs/${CFG}_score
mkdir -p $L
export CUDA_VISIBLE_DEVICES=${GPU:-0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $DS $*" | tee -a $L/progress.log; }
run() { nice -n 5 taskset -c ${CORES:-14-16,38-40} "$@"; }

ABL=()                       # the ablation's generators: everything but the DP ones
for g in "$@"; do case $g in pgg*|pgm*) ;; *) ABL+=("$g") ;; esac; done
tag=$(echo "$*" | tr -cd 'a-z0-9 ' | tr ' ' '-' | cut -c1-40)

for a in ${ATTACKS:-melomia_cvae melomia_nd}; do
  MIA_N_JOBS=6 run $PY -W ignore scripts/run_experiment.py \
    configs/experiments/melomia_prc_$CFG.yaml --only $a --generators "$@" \
    > $L/${a}_$tag.log 2>&1
  stamp "$a scored: $*"
done

OMP_NUM_THREADS=12 run $PY -W ignore scripts/eval_fidelity.py --dataset $DS --generators "$@" \
  > $L/fidelity_$tag.log 2>&1
stamp "fidelity scored: $*"

if [ ${#ABL[@]} -gt 0 ]; then
  run $PY -W ignore scripts/mahalamia_ablation.py --datasets $DS --generators "${ABL[@]}" \
    --workers 2 > $L/ablation_$tag.log 2>&1
  stamp "MahalaMIA ablation scored: ${ABL[*]}"
fi
stamp "SCORE_DONE $*"
