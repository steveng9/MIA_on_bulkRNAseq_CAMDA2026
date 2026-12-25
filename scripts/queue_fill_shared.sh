#!/bin/bash
# Fill the fidelity and MahalaMIA-ablation gaps for the two new cohorts, in
# parallel across cohorts.
#
# Until today scripts/eval_fidelity.py and scripts/mahalamia_ablation.py each
# read-modify-wrote their whole CSV with no lock, so two of them at once left
# only the later one's new rows and every cohort had to be scored in sequence.
# Both now hold mia/csvlock.atomic_update across the read and the write, so the
# passes below can run together and with scripts/drive_new_cohorts.sh, which is
# scoring the same files right now.  De-duplication is on
# (dataset, generator, split[, variant]) with keep="last", so a cell scored
# twice is simply overwritten with the same numbers.
#
# Missing as of 12-25 16:30: fidelity for MSCCR/TabPFN, ALS/TabSyn, ALS/TabPFN;
# the ablation for the same three.  The ablation is only run on the non-DP
# generators, which is what the other cohorts have.
#
#   nohup bash scripts/queue_fill_shared.sh > logs/fill_shared/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_shared
mkdir -p $L
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"

fid() {   # $1 log name, $2 pin, $3 dataset, rest: generators
  local name=$1 pin=$2 ds=$3; shift 3
  stamp "start $name"
  CAMDA_FIDELITY_THREADS=4 nice -n 5 taskset -c "$pin" \
    $PY -W ignore scripts/eval_fidelity.py --dataset "$ds" --generators "$@" \
    > $L/$name.log 2>&1
  stamp "end $name (exit $?)"
}
abl() {   # $1 log name, $2 pin, $3 dataset, rest: generators
  local name=$1 pin=$2 ds=$3; shift 3
  stamp "start $name"
  nice -n 5 taskset -c "$pin" \
    $PY -W ignore scripts/mahalamia_ablation.py --datasets "$ds" --generators "$@" \
    --workers 3 > $L/$name.log 2>&1
  stamp "end $name (exit $?)"
}

( fid fid_mscr 0-2,24-26 MSCCR tabpfn
  abl abl_mscr 0-2,24-26 MSCCR tabpfn ) &
( fid fid_als  3-5,27-29 ALS "$TS" tabpfn
  abl abl_als  3-5,27-29 ALS "$TS" tabpfn ) &
wait
stamp "FILL_SHARED_DONE"
