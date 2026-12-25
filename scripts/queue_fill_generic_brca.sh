#!/bin/bash
# The three generic attacks BRCA never ran.
#
# COMBINED, GTEx, MSCCR and ALS each have seven generic baselines in
# results/index.csv; BRCA has four.  The cause is not a failure but an omission:
# logan_d1, gan_leaks_cal and domias_kde were added to the other cohorts' grids
# and never to configs/experiments/paper_grid_brca.yaml, which this fills in.
# All three are shadow-free -- they read the released synthetic table and the
# auxiliary set -- so this is CPU only and needs no card.
#
#   nohup bash scripts/queue_fill_generic_brca.sh > logs/fill_generic/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_generic
mkdir -p $L
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }

# One process per attack, each on its own cores.  They write separate run
# directories and append to results/index.csv under mia/csvlock's lock, so
# running them together is safe.
one() {
  local a=$1 pin=$2
  stamp "start $a"
  MIA_N_JOBS=4 nice -n 5 taskset -c "$pin" $PY -W ignore scripts/run_experiment.py \
    configs/experiments/paper_grid_brca.yaml --only "$a" > $L/$a.log 2>&1
  stamp "end $a (exit $?)"
}

one generic_logan_d1     6-7,30-31 &
one generic_gan_leaks_cal 8-9,32-33 &
one generic_domias_kde    10-11,34-35 &
wait
stamp "FILL_GENERIC_DONE"
