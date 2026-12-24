#!/bin/bash
# ALS cohort (configs/datasets/ALS.yaml, GSE153960, NovaSeq only; the paper's fifth
# cohort, added 2026-12-24).  Runs the queue in the paper's own order of
# importance: the headline attack x generator grid first, then MeLoMIA, then the
# donor-linked other-region attack, then fidelity and the
# DE / co-expression scores at Hakime's thresholds.
#
#   WAIT_TARGETS="pid ..." scripts/queue_als.sh
#
# waits for target builders already running (by PID) instead of starting them.
# Each generator's shadow-free attacks start as soon as its five targets exist,
# so the two DP-PGM families (hours) do not hold up MVN / CVAE / ND (minutes).
#
# Resources: GPU 0 only and cores 17-23,41-47 -- the half of the allotment that
# queue_mscr.sh is not using, since the two queues run side by side.  Daniil's
# jobs keep GPU 1 and cores 0-11.  Do not edit PIN while this script is running:
# bash reads a script by byte offset and editing a live one resumes mid-token.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/als
PIN="17-23,41-47"
NEW="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
# ALS has genes whose quartiles tie so hard that the third bin is empty, which the
# winning submission's fallback bin mean cannot express; see mia/generators/pgg.py.
PGG="pgg@bin_mean=corrected"
SHADOW_FREE="mahalamia mamamia_v2 redsigma generic_mc generic_gan_leaks generic_conf_lr \
generic_conf_rf generic_logan_d1 generic_gan_leaks_cal generic_domias_kde"
mkdir -p $L
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
run() { nice -n 5 taskset -c $PIN "$@"; }
build() { run $PY -W ignore scripts/build_targets.py --dataset ALS "$@"; }
grid() { run $PY -W ignore scripts/run_experiment.py "$@"; }
have() {   # all five targets of generator $1 exist
  local d=artifacts/targets/ALS/${1/@//}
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
    grid configs/experiments/paper_grid_als.yaml --only $SHADOW_FREE --generators "$g" \
      > "$L/grid_${g:0:3}.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  stamp "shadow-free attacks done: $*"
}

stamp "queue start"

# The MeLoMIA-CVAE shadow stack needs no target, so it builds alongside everything else.
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_als.yaml --only melomia_cvae --prepare-only \
  > $L/melomia_cvae_prepare.log 2>&1 &
PREP=$!

await mvn $WAIT_TARGETS
await cvae
await nd
attacks mvn cvae nd

wait $PREP
stamp "MeLoMIA-CVAE stack ready"
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_als.yaml --only melomia_cvae \
  --generators mvn cvae nd > $L/melomia_cvae.log 2>&1
stamp "MeLoMIA-CVAE scored: mvn cvae nd"

await "$PGG"
await "$NEW"
attacks "$PGG" "$NEW"
MIA_N_JOBS=8 grid configs/experiments/melomia_prc_als.yaml --only melomia_cvae \
  --generators "$PGG" "$NEW" >> $L/melomia_cvae.log 2>&1
stamp "MeLoMIA-CVAE scored: DP-PGMs"

# The several-samples-per-donor question, on the cohort with the largest
# anatomical distance between a donor's two samples.
OMP_NUM_THREADS=1 run $PY -W ignore scripts/perturb/als_donor_linked.py --jobs 6 \
  > $L/donor_linked.log 2>&1
stamp "donor-linked other-biopsy attack done"

# Fidelity, utility, and DE / co-expression at the thresholds Hakime asked for.
OMP_NUM_THREADS=24 run $PY -W ignore scripts/eval_fidelity.py --dataset ALS \
  --generators mvn cvae nd "$PGG" "$NEW" > $L/fidelity.log 2>&1
stamp "fidelity scored"
# eval_bio and the paper tables/figures are NOT run here: queue_mscr.sh runs them
# for every cohort and both would write results/bio.csv, losing one queue's rows.
# Run them once, after both queues have stamped done:
#   python scripts/eval_bio.py --datasets ALS --workers 5
#   python scripts/paper_tables.py && python scripts/paper_figures.py
stamp "ALS_QUEUE_DONE"
