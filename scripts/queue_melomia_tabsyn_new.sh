#!/bin/bash
# MeLoMIA-TabSyn on the three cohorts that never had it (Steven, 2026-12-27).
#
#   scripts/queue_melomia_tabsyn_new.sh [gpu] [workers] [cohorts...]
#   scripts/queue_melomia_tabsyn_new.sh 0 3 ALS MSCCR        # the default
#
# This is the last hole in the attack x generator grid.  Every other attack
# family -- MahalaMIA, MAMA-MIA v2, RedSigma, the seven generic baselines,
# MeLoMIA-CVAE / ND / TabPFN -- covers all five cohorts at five splits against
# all seven generators.  melomia_tabsyn had only ever run on TCGA-BRCA and
# TCGA-COMBINED, so the TabSyn column of GTEx, MSCCR and ALS was filled by the
# diffusion backend and disclosed by melomia_fallbacks() in paper_figures.py.
#
# Per cohort, DIAGONAL ONLY (the TabSyn release; see the config for why):
#   1  shadow stack to K=10      base shadow (target recipe) -> internal
#                                synthetic data -> synth-shadow (probe recipe)
#                                -> loss features
#   2  score K=10                probe proxies for the target, five splits,
#                                then the meta-classifier
#   3  shadow stack to K=20      the same cache, keyed by cohort and n_noise
#                                rather than by K, so nothing is rebuilt
#   4  score K=20
# Stage 2 exists so there is a usable number partway through: on the two cohorts
# that have both, K=10 is within 0.012 AUC of the full stack (BRCA 0.696 ->
# 0.706, COMBINED 0.805 -> 0.817).  Every stage is resumable -- a worker claims
# a shadow with a lock file -- so stopping and re-running costs only the shadow
# in flight.
#
# One TabSyn fit holds 11.3 GB and drives the card to 99%, so workers past the
# third buy almost nothing; three is the measured sweet spot on one card.
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${1:-0}; W=${2:-3}; shift 2 || true
COHORTS=${*:-"ALS MSCCR"}
PY=/home/golobs/miniconda3/envs/recon_/bin/python
T="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
L=logs/melomia_tabsyn; mkdir -p $L
export OMP_NUM_THREADS=2 MIA_N_JOBS=8 CUDA_VISIBLE_DEVICES=$GPU
say() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a "$L/new_queue.log"; }

for DS in $COHORTS; do
    CFG=configs/experiments/melomia_tabsyn_$(echo "$DS" | tr A-Z a-z).yaml
    [ -f "$CFG" ] || { say "$DS: no config at $CFG, skipped"; continue; }
    K=$(grep -m1 "n_shadows:" "$CFG" | awk '{print $2}')
    LOG=$L/$DS; mkdir -p "$LOG"

    stack() {   # stack <label> <K>: W workers on the one card, alternating ends
        local pids=() i
        for i in $(seq 1 "$W"); do
            ./scripts/shadow_loop.sh "$GPU" "$CFG" "$1" "$2" \
                $([ $((i % 2)) = 0 ] && echo down || echo up) \
                >> "$LOG/stack_w$i.log" 2>&1 & pids+=($!)
        done
        wait "${pids[@]}"
    }
    score() {   # score <label>: the five splits' probe proxies, then the meta
        local pids=() s
        for s in 1 2 3 4 5; do
            while [ "$(jobs -rp | wc -l)" -ge "$W" ]; do sleep 60; done
            $PY -W ignore scripts/melomia_proxies.py "$CFG" "$1" \
                --generators "$T" --splits $s >> "$LOG/proxies_s$s.log" 2>&1 & pids+=($!)
        done
        wait "${pids[@]}"
        $PY -W ignore scripts/run_experiment.py "$CFG" --only "$1" \
            --generators "$T" >> "$LOG/score_$1.log" 2>&1
        grep -h "MEAN" "$LOG/score_$1.log" | tail -n 1 | tee -a "$L/new_queue.log"
    }

    say "$DS stage 1: shadow stack to K=10 ($W workers, GPU $GPU)"
    stack melomia_tabsyn_k10 10
    say "$DS stage 2: score K=10"
    score melomia_tabsyn_k10
    say "$DS stage 3: shadow stack to K=$K"
    stack melomia_tabsyn "$K"
    say "$DS stage 4: score K=$K"
    score melomia_tabsyn
    say "MELOMIA_TABSYN_DONE $DS  ($(du -sh artifacts/attacks/melomia_tabsyn/$DS 2>/dev/null | cut -f1) of cache, $(df --output=avail -h . | tail -1 | tr -d ' ') free)"
done
say "NEW_COHORT_QUEUE_DONE"
