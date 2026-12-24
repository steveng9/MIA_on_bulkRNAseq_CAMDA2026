#!/usr/bin/env python
"""Audit the read-modify-write CSVs for rows lost to concurrent writers.

eval_fidelity.py, eval_bio.py and mahalamia_ablation.py each rewrite a single
CSV covering every cohort, so two of them running at once silently drop the
loser's new rows (the rows that were already on disk survive, because both
writers read them first).  scripts/finish_new_cohorts.sh re-runs the affected
stages for exactly that reason; this script says whether it worked.

  python scripts/audit_shared_csvs.py            # cohorts of the paper
  python scripts/audit_shared_csvs.py MSCCR ALS  # only these
"""
import sys
import pandas as pd

TABSYN = ("tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,"
          "preprocess=clip:0.001:0.999+standard")
PGM = "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
COHORTS = sys.argv[1:] or ["BRCA", "COMBINED", "GTEX", "MSCCR", "ALS"]
# pgg is the challenge release; ALS forks it (mia/generators/pgg.py).
GENS = ["mvn", "cvae", "nd", TABSYN, "tabpfn", "pgg", "pgg@bin_mean=corrected", PGM]


def report(path, group, expect_splits, extra=""):
    try:
        d = pd.read_csv(path)
    except FileNotFoundError:
        print(f"{path}: MISSING")
        return
    d = d[d.dataset.isin(COHORTS)] if "dataset" in d else d
    # Only the paper's generators.  These CSVs also hold one-split exploratory
    # variants (untuned TabSyn, PCA TabPFN, DP-CVAE), which are not losses.
    if "generator" in d:
        d = d[d.generator.isin(GENS + ["real_heldout"])]
    if d.empty:
        print(f"\n=== {path} {extra}\n  no rows for {COHORTS} yet")
        return
    g = d.groupby(group).size() if expect_splits is None else \
        d.groupby(group).split.nunique()
    print(f"\n=== {path} {extra}")
    bad = g[g != expect_splits] if expect_splits is not None else g
    if expect_splits is None:
        print(g.to_string())
        return
    print(f"  cells at {expect_splits} splits: {(g == expect_splits).sum()} of {len(g)}")
    if len(bad):
        print("  INCOMPLETE:")
        print(bad.to_string())


# bio.csv: 12 threshold cells per cohort/generator, five splits each
try:
    b = pd.read_csv("results/bio.csv")
    b = b[b.dataset.isin(COHORTS)]
    if b.empty:
        raise ValueError(f"no rows for {COHORTS} yet")
    cells = b.groupby(["dataset", "generator"]).apply(
        lambda f: f.groupby(["delta_vst", "cutoff"]).split.nunique().min(),
        include_groups=False)
    ncell = b.groupby(["dataset", "generator"]).apply(
        lambda f: f.groupby(["delta_vst", "cutoff"]).ngroups, include_groups=False)
    print("=== results/bio.csv: min splits per threshold cell, and cells per pair")
    print(pd.DataFrame({"min_splits": cells, "n_cells": ncell}).to_string())
    print("\n  pairs short of 12 cells x 5 splits:")
    short = pd.DataFrame({"min_splits": cells, "n_cells": ncell})
    short = short[(short.min_splits != 5) | (short.n_cells != 12)]
    print("   none" if short.empty else short.to_string())
except Exception as e:                                    # noqa: BLE001
    print("results/bio.csv: could not audit:", e)

report("results/fidelity.csv", ["dataset", "generator"], 5)
report("results/mahalamia_ablation.csv", ["dataset", "generator"], 5)
