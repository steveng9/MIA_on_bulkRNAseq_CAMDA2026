#!/bin/bash
# MSCCR cohort (configs/datasets/MSCCR.yaml, GSE193677; the paper's fourth
# cohort, added 2026-12-24).  Runs the queue in the paper's own order of
# importance: the headline attack x generator grid first, then MeLoMIA, then the
# donor-linked other-biopsy attack Hakime asked for, then fidelity and the
# DE / co-expression scores at Hakime's thresholds.
#
#   WAIT_TARGETS="pid ..." scripts/queue_mscr.sh
#
# waits for target builders already running (by PID) instead of starting them.
# Each generator's shadow-free attacks start as soon as its five targets exist,
# so the two DP-PGM families (hours) do not hold up MVN / CVAE / ND (minutes).
#
# Resources: GPU 0 only and cores 12-23,36-47 (12 physical of 24), so Daniil's
# jobs keep GPU 1 and cores 0-11.  If daniilf starts work, drop to cores
# 12-19,36-43 by editing PIN below -- but not while this script is running:
# bash reads a script by byte offset and editing a live one resumes mid-token.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/mscr
PIN="12-23,36-47"
NEW="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
SHADOW_FREE="mahalamia mamamia_v2 redsigma generic_mc generic_gan_leaks generic_conf_lr \
generic_conf_rf generic_logan_d1 generic_gan_leaks_cal generic_domias_kde"
mkdir -p $L
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
run() { nice -n 5 taskset -c $PIN "$@"; }
build() { run $PY -W ignore scripts/build_targets.py --dataset MSCCR "$@"; }
grid() { run $PY -W ignore scripts/run_experiment.py "$@"; }
have() {   # all five targets of generator $1 exist
  local d=artifacts/targets/MSCCR/${1/@//}
  for s in 1 2 3 4 5; do [ -f "$d/split_$s/synthetic_data.csv" ] || return 1; done
}
await() {  # generator, then PIDs of builders running elsewhere; builds what is still missing
  local g=$1; shift
  for p in "$@"; do while kill -0 "$p" 2>/dev/null; do sleep 30; done; done
  have "$g" || build --generators "$g" > "$L/targets_${g:0:3}_rest.log" 2>&1
  have "$g" && stamp "targets $g ready" || stamp "targets $g MISSING after build"
}
attacks() {  # the paper grid's shadow-free attacks for the generators given
  local pids=()
  for g in "$@"; do
    grid configs/experiments/paper_grid_mscr.yaml --only $SHADOW_FREE --generators "$g" \
      > "$L/grid_${g:0:3}.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  stamp "shadow-free attacks done: $*"
}

stamp "queue start"

# The MeLoMIA-CVAE shadow stack needs no target, so it builds alongside everything else.
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_mscr.yaml --only melomia_cvae --prepare-only \
  > $L/melomia_cvae_prepare.log 2>&1 &
PREP=$!

await mvn $WAIT_TARGETS
await cvae
await nd
attacks mvn cvae nd

wait $PREP
stamp "MeLoMIA-CVAE stack ready"
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_mscr.yaml --only melomia_cvae \
  --generators mvn cvae nd > $L/melomia_cvae.log 2>&1
stamp "MeLoMIA-CVAE scored: mvn cvae nd"

await pgg
await "$NEW"
attacks pgg "$NEW"
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_mscr.yaml --only melomia_cvae \
  --generators pgg "$NEW" >> $L/melomia_cvae.log 2>&1
stamp "MeLoMIA-CVAE scored: DP-PGMs"

# Hakime's several-samples-per-donor question.
OMP_NUM_THREADS=1 run $PY -W ignore scripts/perturb/mscr_donor_linked.py --jobs 6 \
  > $L/donor_linked.log 2>&1
stamp "donor-linked other-biopsy attack done"

# Fidelity, utility, and DE / co-expression at the thresholds Hakime asked for.
OMP_NUM_THREADS=24 run $PY -W ignore scripts/eval_fidelity.py --dataset MSCCR \
  --generators mvn cvae nd pgg "$NEW" > $L/fidelity.log 2>&1
stamp "fidelity scored"
run $PY -W ignore scripts/eval_bio.py --workers 5 > $L/bio.log 2>&1
stamp "DE and co-expression rescored for every cohort"

run $PY scripts/paper_tables.py > $L/tables.log 2>&1
run $PY scripts/paper_figures.py > $L/figures.log 2>&1
stamp "MSCCR_QUEUE_DONE"
