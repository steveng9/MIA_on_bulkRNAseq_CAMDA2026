#!/bin/bash
# TabSyn and TabPFN on the two new cohorts (MSCCR, ALS), so their columns match
# BRCA / COMBINED / GTEx.  Steven released GPU 1 on 2026-12-24, so this runs as
# one worker per card:
#
#   GPU=1 CORES=22-23,46-47 nohup bash scripts/queue_sota_new_cohorts.sh &
#   GPU=0 CORES=20-21,44-45 nohup bash scripts/queue_sota_new_cohorts.sh &   # once GPU 0 frees
#
# Workers share one ordered list of units and claim each by mkdir, so a second
# worker can join or leave at any time and nothing is built twice.  A unit is a
# target build plus the grid's shadow-free attacks for it; MeLoMIA, fidelity,
# DE / co-expression, the MahalaMIA ablation and the donor-linked attack write
# shared CSVs, so they are NOT here -- run them once both cohorts are complete
# (scripts/queue_sota_new_cohorts_score.sh).
#
# TabSyn is ~11 GB and builds five splits in one process; TabPFN grows to ~30 GB
# and holds the training table in context, so it is one split per card at a time
# (~4 h for MSCCR's 1017 training rows, ~2 h for ALS's 498).  MSCCR and ALS units
# alternate so the two columns fill together.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/sota_new
C=${CORES:-22-23,46-47}
GPU=${GPU:-1}
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
SHADOW_FREE="mahalamia mamamia mamamia_v2 redsigma generic_mc generic_gan_leaks generic_conf_lr \
generic_conf_rf generic_logan_d1 generic_gan_leaks_cal generic_domias_kde"
mkdir -p $L/claims
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] gpu$GPU $*" | tee -a $L/progress.log; }
run() { nice -n 5 taskset -c $C "$@"; }

cfg() { [ "$1" = MSCCR ] && echo configs/experiments/paper_grid_mscr.yaml \
                         || echo configs/experiments/paper_grid_als.yaml; }

built() {   # dataset, generator, splits...
  local d=artifacts/targets/$1/${2/@//} s
  shift 2
  for s in "$@"; do [ -f "$d/split_$s/synthetic_data.csv" ] || return 1; done
}

unit() {    # dataset, generator, label, splits...
  local ds=$1 g=$2 tag=$3; shift 3
  mkdir "$L/claims/$tag" 2>/dev/null || return 0        # another worker has it
  if built "$ds" "$g" "$@"; then
    stamp "$tag: target already built"
  else
    stamp "$tag: building"
    run $PY -W ignore scripts/build_targets.py --dataset "$ds" --generators "$g" \
      --splits "$@" > "$L/build_$tag.log" 2>&1
    built "$ds" "$g" "$@" || { stamp "$tag: BUILD FAILED"; return 0; }
    stamp "$tag: built"
  fi
  run $PY -W ignore scripts/run_experiment.py "$(cfg "$ds")" --only $SHADOW_FREE \
    --generators "$g" --splits "$@" > "$L/score_$tag.log" 2>&1
  stamp "$tag: shadow-free attacks done"
}

stamp "worker start (cores $C)"
unit MSCCR "$TS" tabsyn_MSCCR 1 2 3 4 5
unit ALS   "$TS" tabsyn_ALS   1 2 3 4 5
for s in 1 2 3 4 5; do
  unit MSCCR tabpfn tabpfn_MSCCR_s$s $s
  unit ALS   tabpfn tabpfn_ALS_s$s   $s
done
stamp "worker done"
