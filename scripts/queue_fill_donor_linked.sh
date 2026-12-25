#!/bin/bash
# Donor-linked attacks on the SOTA releases of MSCCR and ALS.
#
# The two cohorts' donor-linked tables cover the five challenge generators but
# not TabSyn or TabPFN, whose targets only finished building today: MSCCR has
# TabSyn for two splits and no TabPFN, ALS has neither.
# scripts/finish_new_cohorts.sh runs both scripts, but it is stage 4 of
# scripts/drive_new_cohorts.sh and that is still in stage 3.
#
# The two cohorts write separate files under results/perturb/, and each script
# caches a part file per (generator, split) and re-concatenates at the end, so
# running the two together is safe and the driver's later pass will find every
# part cached and only rebuild the CSV.  Restricting --generators to the two
# SOTA names keeps this from re-reading the parts it does not need.
#
#   nohup bash scripts/queue_fill_donor_linked.sh > logs/fill_donor/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_donor
mkdir -p $L
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"

one() {
  local name=$1 pin=$2 script=$3
  stamp "start $name"
  nice -n 5 taskset -c "$pin" $PY -W ignore "$script" --jobs 3 \
    --generators "$TS" tabpfn > $L/$name.log 2>&1
  stamp "end $name (exit $?)"
}

one mscr 0-2,24-26 scripts/perturb/mscr_donor_linked.py &
one als  3-5,27-29 scripts/perturb/als_donor_linked.py &
wait
stamp "FILL_DONOR_DONE"
