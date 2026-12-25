#!/bin/bash
# Stop drive_new_cohorts.sh from building the ALS MeLoMIA-ND meta-classifier a
# second time while queue_fill_gpu1.sh is still building the first.
#
# MeLoMIA caches its meta-classifier per COHORT, not per split
# (`meta_cache` in mia/attacks/melomia/attack.py), and `_ensure_meta` guards it
# with nothing but `meta_path.exists()`, which is written only at the very end
# of the five-classifier Optuna search.  Two processes that start the search
# together therefore both run it and both write the per-classifier directories
# under it -- duplicated hours, and an interleaved write to the same classifier
# file.  Unlike the density units of MeLoMIA-TabPFN there is no O_EXCL claim
# here to make the second one wait.
#
# queue_fill_gpu1.sh is building that meta now, for every generator and split.
# drive_new_cohorts.sh reaches `score_new_cohort.sh ALS tabsyn` within the hour
# and will call melomia_nd for the same cohort, so the two overlap.  The
# driver's call is redundant either way: the repair covers all seven generators,
# and once meta.json exists the driver's run short-circuits to scoring.
#
# So: if the driver's ALS melomia_nd appears while the repair's is still
# running, stop the driver's -- matched on its own argv, never on a bare
# pattern, and only ever a process this project started.  The driver treats the
# non-zero exit as a finished stage and moves on; the rows it would have written
# are written by the repair.
#
#   nohup bash scripts/guard_als_nd_duplicate.sh > logs/fill_gpu1/guard.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
L=logs/fill_gpu1
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] guard: $*" | tee -a $L/progress.log; }
META=artifacts/attacks/melomia_nd/ALS/n600/meta

stamp "watching for a duplicate ALS melomia_nd while the repair builds its meta"
while :; do
  # The repair's own run: configs/experiments/melomia_prc_als.yaml --only melomia_nd
  mine=$(pgrep -f "melomia_prc_als.yaml --only melomia_nd" | head -1)
  [ -z "$mine" ] && { stamp "the repair's ALS run has exited; nothing left to guard"; exit 0; }
  if [ -n "$(find $META -name meta.json 2>/dev/null | head -1)" ]; then
    stamp "ALS meta.json exists; a second run can only short-circuit now, standing down"
    exit 0
  fi
  # Any OTHER ALS melomia_nd process is the driver's, via score_new_cohort.sh.
  for p in $(pgrep -f "melomia_prc_als.yaml --only melomia_nd"); do
    [ "$p" = "$mine" ] && continue
    stamp "stopping duplicate ALS melomia_nd pid $p (the repair's $mine is mid-search)"
    kill "$p" 2>/dev/null && stamp "stopped $p"
  done
  sleep 60
done
