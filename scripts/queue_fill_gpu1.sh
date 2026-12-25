#!/bin/bash
# Repair the MeLoMIA-ND gap on MSCCR and ALS, on the idle card.
#
# Every melomia_nd run for these two cohorts died of CUDA OOM on 12-25: the
# stacks were prepared on GPU 1 while queue_sota_new_cohorts.sh was fitting
# TabSyn and TabPFN on the same card, and a TabPFN fit sizes its batches to the
# free memory, so the small ND fits were squeezed out at synth-shadow 11/20
# (logs/melomia_nd_new/*_prepare.log, logs/{mscr,als}_score/melomia_nd_*.log).
# results/index.csv therefore has no melomia_nd row at all for MSCCR or ALS,
# which matters because MELOMIA_DEFAULT in scripts/paper_figures.py is
# MeLoMIA-ND: without it the MVN, DP-PGM and challenge-PGG columns of both new
# cohorts lose their whole MeLoMIA row.
#
# Both SOTA workers have since finished, so GPU 1 is free and is used alone
# here.  GPU 0 holds the GTEx MeLoMIA-TabPFN prepare, which grows to fill it.
#
# This script deliberately does NOT call scripts/score_new_cohort.sh: that also
# runs eval_fidelity.py and mahalamia_ablation.py, whose CSVs are being written
# by scripts/drive_new_cohorts.sh right now, and those are one-writer files.
#
#   nohup bash scripts/queue_fill_gpu1.sh > logs/fill_gpu1/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_gpu1
mkdir -p $L
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }

# $1 log name, $2 core pin, rest: run_experiment arguments
run() {
  local name=$1 pin=$2; shift 2
  stamp "start $name"
  MIA_N_JOBS=4 nice -n 5 taskset -c "$pin" $PY -W ignore scripts/run_experiment.py "$@" \
    > $L/$name.log 2>&1
  local rc=$?                         # capture before anything else runs
  stamp "end $name (exit $rc)"
}

# ---- branch 1: ALS.  Its stack stopped at synth-shadow 18/20 with no features
# and no meta-classifier, so this call finishes the prepare inline and then
# scores; the 18 cached shadows are reused.
als() {
  run als_nd 18-20,42-44 configs/experiments/melomia_prc_als.yaml --only melomia_nd
  # MeLoMIA-CVAE never reached ALS/TabSyn or ALS/TabPFN either: the queue scored
  # it before those targets existed.  The CVAE stack is already built, so this
  # is only feature extraction and scoring.
  run als_cvae_sota 18-20,42-44 configs/experiments/melomia_prc_als.yaml \
    --only melomia_cvae \
    --generators "tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard" tabpfn
  stamp "ALS DONE"
}

# ---- branch 2: MSCCR.  drive_new_cohorts.sh is scoring melomia_nd on TabPFN as
# this starts, and that run rebuilt the stack (features 20/20, meta 1), so wait
# for it rather than race it for the same cache, then score the other six.
mscr() {
  local waited=0
  while pgrep -f "melomia_prc_mscr.yaml --only melomia_nd" > /dev/null 2>&1; do
    [ $((waited % 20)) -eq 0 ] && stamp "mscr: waiting for the driver's own melomia_nd run"
    sleep 180; waited=$((waited + 1))
    [ $waited -gt 240 ] && { stamp "mscr: driver run still going after 12 h, giving up"; return; }
  done
  run mscr_nd 21-23,45-47 configs/experiments/melomia_prc_mscr.yaml --only melomia_nd
  stamp "MSCCR DONE"
}

als &
mscr &
wait
stamp "FILL_GPU1_DONE"
