#!/bin/bash
# The last pass for MSCCR and ALS: the stages that write one shared CSV for every
# cohort at once, so they run once, after every target and attack has landed.
#   nohup bash scripts/finish_new_cohorts.sh &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/new_cohorts_finish
mkdir -p $L
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
run() { nice -n 5 taskset -c ${CORES:-12-17,36-41} "$@"; }

# Hakime's several-samples-per-donor question, now including TabSyn and TabPFN.
# Both scripts cache per (generator, split) parts, so this only fills the gaps.
OMP_NUM_THREADS=1 run $PY -W ignore scripts/perturb/mscr_donor_linked.py --jobs 6 \
  > $L/mscr_donor_linked.log 2>&1
stamp "MSCCR donor-linked done"
OMP_NUM_THREADS=1 run $PY -W ignore scripts/perturb/als_donor_linked.py --jobs 6 \
  > $L/als_donor_linked.log 2>&1
stamp "ALS donor-linked done"

# DE and co-expression at Hakime's thresholds, every cohort in one write.
run $PY -W ignore scripts/eval_bio.py --datasets BRCA COMBINED GTEX MSCCR ALS --workers 5 \
  > $L/bio.log 2>&1
stamp "DE and co-expression rescored for every cohort"

run $PY scripts/paper_tables.py > $L/tables.log 2>&1
run $PY scripts/paper_figures.py > $L/figures.log 2>&1
stamp "NEW_COHORTS_FINISH_DONE"
