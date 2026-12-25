#!/usr/bin/env bash
# MeLoMIA-TabPFN (mia/attacks/melomia_tabpfn.py, Daniil Filienko's design) for
# the cohorts that never had it: MSCCR, ALS and -- last, because it is the
# costliest -- GTEX.  Without this the three cohorts would only have MeLoMIA
# with NoisyDiffusion / CVAE shadows against their TabPFN release, which
# understates TabPFN's leakage badly (BRCA: 0.74 -> 0.95 AUC).
#
#   GPU=0 CORES=12-13,36-37 nohup bash scripts/queue_melomia_tabpfn_new.sh &
#
# Stages per cohort, each resumable (finished units are cached under
# artifacts/attacks/melomia_tabpfn/<cohort>/e2/, re-running skips them):
#   1. prepare: candidate table, cross-fitted pool terms, 30 TabPFN shadows.
#      Target-independent, so it runs before the TabPFN targets are built.
#   2. the off-diagonal generators that already have five targets.
#   3. the diagonal (tabpfn) and TabSyn, once their targets land -- waited for.
# Cohorts are ordered cheapest first (ALS 498 training records, MSCCR 1017,
# GTEX 2794), so the paper gets numbers early.
#
# Progress: logs/melomia_tabpfn_new/queue.log, one log per stage.  The queue log
# records exit codes, but DO NOT trust them -- grep the stage logs for
# Traceback; a CUDA OOM inside a worker can still leave a zero exit.
# A killed worker leaves artifacts/attacks/melomia_tabpfn/*/e2/**/*.lock files
# that block that unit forever; delete them when no worker is running.
# Never edit this file while it runs (bash reads it by byte offset).
set -u
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=${CAMDA_MAIN_PYTHON:-$HOME/miniconda3/envs/recon_/bin/python}
GPU=${GPU:-0}
C=${CORES:-12-13,36-37}
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
L=logs/melomia_tabpfn_new
mkdir -p "$L"
Q=$L/queue.log
MAIN="melomia_tabpfn melomia_tabpfn_noshadow melomia_tabpfn_g200_raw"
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
PGM="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"

stamp() { echo "### [$(date -u +'%m-%d %H:%M')] $*" | tee -a "$Q"; }

run() {   # stage-name, then run_experiment.py arguments
  local name=$1; shift
  stamp "start $name"
  nice -n 5 taskset -c "$C" "$PY" -W ignore scripts/run_experiment.py "$@" \
      >> "$L/$name.log" 2>&1
  local rc=$?
  stamp "end $name (exit $rc)"
}

have() {  # all five targets of generator $2 exist in cohort $1
  local d=artifacts/targets/$1/${2/@//}
  for s in 1 2 3 4 5; do [ -f "$d/split_$s/synthetic_data.csv" ] || return 1; done
}

await() { # block until cohort $1 generator $2 has five targets (cap: 36 h)
  local n=0
  until have "$1" "$2"; do
    n=$((n + 1)); [ $n -gt 720 ] && { stamp "GAVE UP waiting for $1 $2"; return 1; }
    sleep 180
  done
  return 0
}

# Stage 1: the cohort stack (pool + 30 shadows).  Target-independent.
prepare() {       # cohort name, config basename
  run "${2}_prepare" "configs/experiments/melomia_tabpfn_$2.yaml" \
      --only melomia_tabpfn --generators tabpfn --prepare-only
}

# Stage 2: the generators whose five targets already exist.  Minutes each, on
# top of the stack.
offdiag() {       # cohort name, config basename
  local DS=$1 CFG=configs/experiments/melomia_tabpfn_$2.yaml P=$2
  # ALS forks the challenge generator, so it has no plain `pgg` target and
  # naming one here logged `skip als_offdiag_pgg: no targets` and silently left
  # the column out (2026-12-25; the stage was then run by hand).
  local chal=pgg
  [ "$DS" = ALS ] && chal=pgg@bin_mean=corrected
  for g in mvn cvae nd "$chal" "$PGM"; do
    if have "$DS" "$g"; then
      run "${P}_offdiag_${g%%@*}" "$CFG" --only $MAIN --generators "$g"
    else
      stamp "skip ${P}_offdiag_${g%%@*}: no targets"
    fi
  done
}

# Stage 3: the diagonal and TabSyn, once scripts/queue_sota_new_cohorts.sh has
# built them.  The waits sleep rather than hold the GPU, so the target builds
# they are waiting on get the whole card.
sota() {          # cohort name, config basename
  local DS=$1 CFG=configs/experiments/melomia_tabpfn_$2.yaml P=$2
  await "$DS" tabpfn && run "${P}_diag"          "$CFG" --only $MAIN --generators tabpfn
  await "$DS" "$TS"  && run "${P}_offdiag_tabsyn" "$CFG" --only $MAIN --generators "$TS"
  stamp "COHORT $DS DONE"
}

# Both cheap stacks first, so neither cohort's numbers wait on the other's
# targets; GTEX last, because its stack is ~3x COMBINED's and COMBINED's took
# days -- nothing above it may block on it.
prepare ALS   als
offdiag ALS   als
prepare MSCCR mscr
offdiag MSCCR mscr
sota    ALS   als
sota    MSCCR mscr
stamp "MELOMIA_TABPFN_NEW_COHORTS_DONE"

prepare GTEX  gtex
offdiag GTEX  gtex
sota    GTEX  gtex
stamp "MELOMIA_TABPFN_NEW_DONE"
