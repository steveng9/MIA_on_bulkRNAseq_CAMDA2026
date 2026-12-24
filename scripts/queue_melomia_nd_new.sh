#!/bin/bash
# MeLoMIA-ND shadow stacks for MSCCR and ALS (2026-12-24).  GTEx has MeLoMIA-ND
# for all seven generators, so the two new cohorts need it for parity; Steven
# widened the run scope to the full suite on 2026-12-24.
#
#   WAIT="pid pid" nohup bash scripts/queue_melomia_nd_new.sh &
#
# waits for those PIDs (the MeLoMIA-CVAE prepares) before touching GPU 0, then
# builds each cohort's 20-shadow ND stack one cohort at a time.  Scoring is NOT
# here: a prepared stack scores any target cheaply, so every MeLoMIA cell is
# scored in one pass once TabSyn and TabPFN have landed
# (scripts/queue_sota_new_cohorts_score.sh).
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/melomia_nd_new
mkdir -p $L
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }

for p in $WAIT; do while kill -0 "$p" 2>/dev/null; do sleep 60; done; done
stamp "MeLoMIA-CVAE prepares finished; starting ND stacks"

for c in mscr als; do
  stamp "$c: ND stack building"
  MIA_N_JOBS=6 nice -n 5 taskset -c 14-16,38-40 $PY -W ignore scripts/run_experiment.py \
    configs/experiments/melomia_prc_$c.yaml --only melomia_nd --prepare-only \
    > $L/${c}_prepare.log 2>&1
  stamp "$c: ND stack ready (exit $?)"
done
stamp "MELOMIA_ND_STACKS_DONE"
