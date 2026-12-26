#!/usr/bin/env bash
# The two `sota` stages of the GTEx MeLoMIA-TabPFN queue, on the second card.
#
# scripts/queue_melomia_tabpfn_new.sh runs GTEx as five off-diagonal stages
# (mvn, cvae, nd, pgg, the corrected DP-PGM) and only then the two that matter
# most: the diagonal (tabpfn against its own release) and TabSyn.  The cohort
# stack finished at 23:25 on 2026-12-25 and the scoring that follows is about
# four minutes a split, so the diagonal would not land for another 1h45 -- and
# it is the one cell still held out of the paper (`NOT_IN_PAPER` in
# scripts/paper_figures.py).  GPU 1 went idle when the second density worker
# exited with the stack, so this runs those two stages there while the queue
# works the off-diagonal ones on GPU 0.
#
# The two halves do not overlap: this script takes exactly the generators the
# `sota` function would take and none that `offdiag` takes.  Where they do share
# density units, mia/attacks/melomia_tabpfn.py claims each with an O_EXCL lock
# and waits on units another process holds, so sharing is safe by construction.
# When the queue reaches its own gtex_diag it will find these runs recorded;
# results/index.csv keeps the last of a duplicate (dataset, attack, tag,
# generator, split), so the worst case is repeated work, not a wrong number.
#
# Not started before the stack was built: TabPFN sizes its batches to the free
# memory of its card, so a second fit beside the prepare is the out-of-memory
# fault that cost us MeLoMIA-ND on MSCCR and ALS (docs/ALS.md).
set -u
cd /home/golobs/MIA_on_bulkRNAseq_CAMDA2026
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/home/golobs/miniconda3/envs/recon_/bin/python
CFG=configs/experiments/melomia_tabpfn_gtex.yaml
MAIN="melomia_tabpfn melomia_tabpfn_noshadow melomia_tabpfn_g200_raw"
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
L=logs/gtex_tabpfn_sota; mkdir -p "$L"; P=$L/progress.log
stamp() { echo "### [$(date -u +'%m-%d %H:%M')] $*" | tee -a "$P"; }

run() {  # name, generator
  stamp "start $1"
  taskset -c 12-17,36-41 $PY -W ignore scripts/run_experiment.py "$CFG" \
      --only $MAIN --generators "$2" >> "$L/$1.log" 2>&1
  stamp "end $1 (exit $?)"
}

# The diagonal first: it is the cell the paper is waiting on.
run gtex_diag   tabpfn
run gtex_tabsyn "$TS"
stamp "GTEX_SOTA_DONE"
