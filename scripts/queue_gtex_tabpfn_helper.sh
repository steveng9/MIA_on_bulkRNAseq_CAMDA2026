#!/bin/bash
# A second worker on GPU 1 for the GTEx MeLoMIA-TabPFN prepare.
#
# scripts/queue_melomia_tabpfn_new.sh started that prepare on GPU 0 at 16:00 and
# it is the last thing standing between the paper and a filled TabPFN column for
# GTEx; on the two smaller cohorts it ran for hours, and GTEx is much larger.
# MeLoMIA-TabPFN was built to be shared: `_run` in mia/attacks/melomia_tabpfn.py
# claims each density unit with an O_EXCL lock file, skips units whose output
# already exists, and explicitly waits on units "claimed by other processes".
# So a second process on the other card simply takes the units the first has not
# claimed, and the two halve the work between them.
#
# WHY THIS WAITS.  TabPFN's memory_saving_mode defaults to "auto", which sizes
# its batches to the card's free memory, and our code exposes no knob for it
# (mia/pfn_density.py), so a density worker on an idle card grows to ~44 GB of
# 49 GB.  That is exactly what destroyed every melomia_nd run for MSCCR and ALS:
# the small ND fits were squeezed off the card mid-prepare.  GPU 1 is holding
# the repair for those two cohorts, so this waits for it to stamp
# FILL_GPU1_DONE rather than repeat the failure it is there to fix.
#
#   nohup bash scripts/queue_gtex_tabpfn_helper.sh > logs/gtex_tabpfn_helper/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/gtex_tabpfn_helper
mkdir -p $L
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }

stamp "waiting for FILL_GPU1_DONE before putting TabPFN on GPU 1"
waited=0
until grep -q FILL_GPU1_DONE logs/fill_gpu1/progress.log 2>/dev/null; do
  sleep 180; waited=$((waited + 1))
  [ $((waited % 20)) -eq 0 ] && stamp "still waiting ($((waited * 3)) min)"
  if [ $waited -gt 480 ]; then stamp "24 h without FILL_GPU1_DONE, giving up"; exit 1; fi
done
stamp "GPU 1 is clear of the ND repair"

# Nothing to help with if the prepare already finished on its own.
if ! pgrep -f "melomia_tabpfn_gtex.yaml --only melomia_tabpfn" > /dev/null 2>&1; then
  stamp "the GTEx prepare is no longer running; nothing to help with"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp "start gtex_prepare_helper on GPU 1"
nice -n 5 taskset -c 18-23,42-47 $PY -W ignore scripts/run_experiment.py \
  configs/experiments/melomia_tabpfn_gtex.yaml --only melomia_tabpfn \
  --generators tabpfn --prepare-only > $L/gtex_prepare_helper.log 2>&1
stamp "end gtex_prepare_helper (exit $?)"
stamp "GTEX_TABPFN_HELPER_DONE"
