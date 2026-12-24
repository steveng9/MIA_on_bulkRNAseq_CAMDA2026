#!/bin/bash
# The one unattended driver for MSCCR and ALS (2026-12-24).  It waits on the
# three things that are already running -- the two cohort queues, the MeLoMIA-ND
# stacks, and the per-GPU TabSyn / TabPFN workers -- and runs every stage that
# none of them covers, in an order that never has two writers on one shared CSV.
#
#   nohup bash scripts/drive_new_cohorts.sh > logs/new_cohorts_drive.log 2>&1 &
#
# Stages, each waited for rather than timed:
#   1  both queues stamp DONE and the ND stacks are built
#   2  MeLoMIA-ND on the five challenge generators of each cohort, then the
#      MahalaMIA ablation for the non-DP ones (parity with GTEx)
#   3  TabSyn and TabPFN, as each cohort's five splits land: both MeLoMIA
#      attacks, fidelity, ablation
#   4  scripts/finish_new_cohorts.sh: donor-linked, fidelity for both cohorts,
#      DE / co-expression for every cohort, tables and figures
# Restart-safe: every stage re-runs cleanly, and a stage that has already been
# scored is only recomputed, never corrupted.
cd ~/MIA_on_bulkRNAseq_CAMDA2026
L=logs/new_cohorts_drive
mkdir -p $L
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
PGM="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] drive: $*" | tee -a $L/progress.log; }

wait_for() {   # $1 = file, $2 = marker; waits until the marker appears
  until grep -q "$2" "$1" 2>/dev/null; do sleep 120; done
}
built() {      # dataset, generator, splits...
  local d=artifacts/targets/$1/${2/@//} s; shift 2
  for s in "$@"; do [ -f "$d/split_$s/synthetic_data.csv" ] || return 1; done
}

stamp "waiting for the two cohort queues and the ND stacks"
wait_for logs/mscr/progress.log MSCCR_QUEUE_DONE
stamp "MSCCR queue done"
wait_for logs/als/progress.log ALS_QUEUE_DONE
stamp "ALS queue done"
wait_for logs/melomia_nd_new/progress.log MELOMIA_ND_STACKS_DONE
stamp "MeLoMIA-ND stacks ready"

# ---- stage 2: MeLoMIA-ND and the ablation on the challenge generators
ATTACKS=melomia_nd bash scripts/score_new_cohort.sh MSCCR mvn cvae nd pgg "$PGM"
ATTACKS=melomia_nd bash scripts/score_new_cohort.sh ALS mvn cvae nd pgg@bin_mean=corrected "$PGM"
stamp "MeLoMIA-ND and fidelity scored for the challenge generators"

# ---- stage 3: the SOTA generators, each cohort as its five splits land
for ds in MSCCR ALS; do
  for g in "$TS" tabpfn; do
    # Give up only when NO sota worker is left running.  Do not test the
    # "worker done" stamp: the workers claim units with mkdir, so whichever one
    # runs out of claimable units stamps it first while the other is still
    # building, and a stamp test would skip a generator that was on its way.
    until built "$ds" "$g" 1 2 3 4 5; do
      pgrep -f "bash scripts/queue_sota_new_cohorts.sh" > /dev/null 2>&1 || \
        { stamp "$ds ${g%%@*}: no sota worker running and five splits never landed, skipping"; break; }
      sleep 300
    done
    built "$ds" "$g" 1 2 3 4 5 || continue
    bash scripts/score_new_cohort.sh "$ds" "$g"
    stamp "$ds $(echo $g | cut -c1-6): MeLoMIA, fidelity and ablation scored"
  done
done

# ---- stage 4: the shared-CSV pass
bash scripts/finish_new_cohorts.sh
stamp "DRIVE_DONE"

# ---- stage 5: regenerate the tables once MeLoMIA-TabPFN has the two new
# cohorts.  That queue is independent and slower than this one, so stage 4
# necessarily renders without its rows; this second render picks them up.  It
# waits for the MSCCR + ALS stamp, not the final one, because GTEx's stack runs
# for days behind them and nothing here should block on it.
wait_for logs/melomia_tabpfn_new/queue.log MELOMIA_TABPFN_NEW_COHORTS_DONE
stamp "MeLoMIA-TabPFN has MSCCR and ALS; re-rendering the tables and figures"
PY=/home/golobs/miniconda3/envs/recon_/bin/python
$PY -W ignore scripts/paper_tables.py       > $L/tables_with_tabpfn.log  2>&1
$PY -W ignore scripts/paper_figures.py      > $L/figures_with_tabpfn.log 2>&1
$PY -W ignore scripts/paper_figures.py --latex > $L/grid_with_tabpfn.tex 2>&1
stamp "DRIVE_DONE_WITH_TABPFN"
