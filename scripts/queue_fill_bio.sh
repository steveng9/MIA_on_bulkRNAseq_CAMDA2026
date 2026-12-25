#!/bin/bash
# Fill the DE / co-expression grid that is still empty, on the idle cores.
#
# results/bio.csv has every cell for BRCA, COMBINED and GTEx, but MSCCR is
# missing TabSyn splits 4 and 5 and all five TabPFN splits, and ALS has no row
# at all -- its targets only finished today.  scripts/finish_new_cohorts.sh
# would do this, but it is stage 4 of scripts/drive_new_cohorts.sh and that is
# still in stage 3, hours away, with 40 cores sitting idle meanwhile.
#
# results/bio.csv is read-modify-written whole, so only one of these may run at
# a time: the two passes below are sequential for that reason, and the driver
# must not reach its own bio stage while this is running.  Check with
#   grep -c "MeLoMIA, fidelity and ablation scored" logs/new_cohorts_drive/progress.log
# which reaches 4 just before stage 4 starts.
#
# `real_heldout` is not a --generators name: eval_bio.py scores the real
# held-out donors for every (dataset, split) regardless, so ALS gets its
# reference row from this even though the generator list does not mention it.
#
#   nohup bash scripts/queue_fill_bio.sh > logs/fill_bio/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_bio
mkdir -p $L
# CPU only: pydeseq2 and the correlation matrices want no card, and leaving
# CUDA_VISIBLE_DEVICES set would have torch grab memory on GPU 1 for nothing.
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
PGM="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
run() { nice -n 5 taskset -c 0-11,24-35 "$@"; }

# MSCCR first: two generators over five splits is the short pass, so the grid's
# visible hole closes early and ALS's long pass cannot delay it.
stamp "start mscr (TabSyn, TabPFN)"
run $PY -W ignore scripts/eval_bio.py --datasets MSCCR --generators "$TS" tabpfn \
  --workers 5 > $L/mscr.log 2>&1
stamp "end mscr (exit $?)"

# ALS has nothing, so this is seven generators over five splits.  ALS forks the
# challenge generator (mia/generators/pgg.py), so `pgg` must be spelled
# pgg@bin_mean=corrected here or the column silently comes out empty.
stamp "start als (every generator)"
run $PY -W ignore scripts/eval_bio.py --datasets ALS \
  --generators mvn cvae nd "$TS" tabpfn pgg@bin_mean=corrected "$PGM" \
  --workers 5 > $L/als.log 2>&1
stamp "end als (exit $?)"
stamp "FILL_BIO_DONE"
