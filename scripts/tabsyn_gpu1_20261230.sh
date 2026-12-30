#!/bin/bash
# Second card for the MeLoMIA-TabSyn stack, 2026-12-30: daniilf's CIFAR audit has
# left GPU 1 (15 MiB, no compute apps) and Steven asked for both cards.
#
# Three workers on the GTEX K=20 label:
#   - one "up" picks up shadow 7, the only uncached, unclaimed shadow in 1..10,
#     so it also finishes the K=10 stack the GPU-0 queue is on right now;
#   - two "down" build 20, 19, ... which belong to stage E only, so the two cards
#     never contend for the same shadow.
# Splits are seeded per shadow index and existing keys are preserved
# (_ensure_splits in mia/attacks/melomia/attack.py), and the file is written
# atomically, so extending to 20 cannot change shadows 1..10 or invalidate the
# K=10 cache the GPU-0 queue is about to score.
set -uo pipefail
cd /home/golobs/MIA_on_bulkRNAseq_CAMDA2026
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MIA_N_JOBS=8
CFG=configs/experiments/melomia_tabsyn_gtex.yaml
L=logs/melomia_tabsyn/GTEX; mkdir -p "$L"
Q=logs/melomia_tabsyn/queue_20261228.log
say() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a "$Q"; }

say "GPU 1 back in use: 3 workers on GTEX melomia_tabsyn K=20 (one up, two down)"
pids=()
setsid ./scripts/shadow_loop.sh 1 "$CFG" melomia_tabsyn 20 up   >> "$L/stack_g1_w1.log" 2>&1 & pids+=($!)
setsid ./scripts/shadow_loop.sh 1 "$CFG" melomia_tabsyn 20 down >> "$L/stack_g1_w2.log" 2>&1 & pids+=($!)
setsid ./scripts/shadow_loop.sh 1 "$CFG" melomia_tabsyn 20 down >> "$L/stack_g1_w3.log" 2>&1 & pids+=($!)
say "GPU 1 worker groups: ${pids[*]}"

# Courtesy guard: if daniilf comes back to GPU 1, hand the card straight back.
# Everything these workers do is cached per shadow, so a stop costs only the fit
# in flight.
gpu1=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==1 {print $2}')
alive() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do
  while IFS=, read -r p dev; do
    p=${p// /}; dev=${dev// /}
    [ -z "$p" ] && continue
    owner=$(ps -o user= -p "$p" 2>/dev/null | tr -d ' ')
    if [ "$owner" = "daniilf" ] && [ "$dev" = "$gpu1" ]; then
      say "daniilf is on GPU 1 again -- stopping my GPU 1 workers; the stack is resumable"
      for g in "${pids[@]}"; do kill -TERM -"$g" 2>/dev/null; done
      sleep 20
      for g in "${pids[@]}"; do kill -KILL -"$g" 2>/dev/null; done
      exit 0
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader)
  sleep 120
done
say "GPU 1 stack workers finished"
