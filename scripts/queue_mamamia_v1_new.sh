#!/bin/bash
# MAMA-MIA as submitted to the challenge (v1, four marginal bins, tag k4_1w_2w)
# on MSCCR and ALS.  The two cohort queues run only the shadow-free list that
# scripts/queue_mscr.sh calls SHADOW_FREE, which has v2 but not v1, and GTEx
# carries v1 for every generator, so this fills that row.  Cheap and CPU-only.
#   nohup bash scripts/queue_mamamia_v1_new.sh &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/mamamia_v1_new
mkdir -p $L
PGM="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MIA_N_JOBS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] mamamia-v1: $*" | tee -a $L/progress.log; }
built() { local d=artifacts/targets/$1/${2/@//} s; shift 2
          for s in "$@"; do [ -f "$d/split_$s/synthetic_data.csv" ] || return 1; done; }

run_one() {   # dataset, config stem, generator
  local ds=$1 cfg=$2 g=$3 tries=0
  until built "$ds" "$g" 1 2 3 4 5; do
    tries=$((tries + 1))
    [ $tries -gt 480 ] && { stamp "$ds $g: targets never appeared, skipped"; return; }
    sleep 120
  done
  nice -n 10 taskset -c 18-19,42-43 $PY -W ignore scripts/run_experiment.py \
    "configs/experiments/paper_grid_$cfg.yaml" --only mamamia --generators "$g" \
    > "$L/${ds}_$(echo "$g" | cut -c1-6).log" 2>&1
  stamp "$ds $(echo "$g" | cut -c1-6): scored"
}

for g in mvn cvae nd pgg "$PGM"; do run_one MSCCR mscr "$g"; done
for g in mvn cvae nd pgg@bin_mean=corrected "$PGM"; do run_one ALS als "$g"; done
stamp "MAMAMIA_V1_NEW_DONE"
