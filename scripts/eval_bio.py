#!/usr/bin/env python
"""Biological plausibility of the released synthetic datasets.

    python scripts/eval_bio.py --workers 8
    python scripts/eval_bio.py --datasets BRCA --generators mvn cvae --splits 1

Thresholds follow Hakime Öztürk's guidance of 2026-12 (see "Reported values"
at the end of this docstring).

The two measures of the CAMDA 2025 Health Privacy Challenge benchmark
(Health-Privacy-Challenge/src/evaluation/bio/{diffexpression,coexpression}.R),
re-implemented in Python because scran and hCoCena are not installed here.

Differential expression.  For every ordered pair of classes (a, b), a gene is
"up" in a if a one-sided Wilcoxon rank-sum test of a against b gives p < 0.05
(unadjusted, as in the benchmark).  With `delta_vst` > 0 the test asks for a
shift larger than `delta_vst` (class a's values are lowered by it first), which
is what scran::pairwiseWilcox(lfc=) does.  The benchmark calls that argument a
log fold change, but everything here is in VST space, not in counts, so the
threshold is a shift in VST units and the column is named for what it is.  The
synthetic data's DE genes are compared
with the real training data's, pair by pair: TPR (share of the real DE genes
recovered), FPR (share of the non-DE genes called DE) and precision, averaged
over pairs.  "Down" in (a, b) is "up" in (b, a), so ordered pairs cover both
directions.

Co-expression.  An edge is a pair of genes whose Pearson correlation over all
samples exceeds `cutoff`.  The synthetic data's edges are compared with the
real training data's: recall (share of real edges recovered) and precision
(share of synthetic edges that are real), plus the number of edges on each
side.  The benchmark builds the same edge lists inside hCoCena.

Spurious edges.  Some generators invent edges about as readily as they recover
real ones, which recall alone hides, so each row also carries the number of
synthetic edges that are not real (`coex_edges_false`) and the share of the
real non-edges they cover (`coex_false_rate`) -- the co-expression counterpart
of `de_fpr`, and the metric Hakime asked for.

Reference row.  `real_heldout` scores the real held-out donors (the 20% of a
split) against the same training data.  It is a real dataset a quarter of the
size, so it shows what sampling alone costs, not a ceiling.

Reported values (Hakime, 2026-12).  delta_vst = 0.5 is the headline DE
threshold and Pearson 0.3 and 0.5 the headline co-expression cutoffs, all three
chosen to match the Genome Biology paper; the other thresholds are computed for
the supplement.  Pearson 0.0 is included because that is the benchmark's own
"any positive correlation" edge set.

Writes one row per (dataset, generator, split, delta_vst, cutoff) to
results/bio.csv.
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mia import csvlock  # noqa: E402
from mia import datasets as D  # noqa: E402
from mia import targets as T  # noqa: E402

OUT = ROOT / "results" / "bio.csv"
TABSYN = ("tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,"
          "preprocess=clip:0.001:0.999+standard")
PGM = "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
GENERATORS = ["mvn", "cvae", "nd", TABSYN, "tabpfn", "pgg", PGM]
P_VALUE = 0.05
MIN_CLASS = 5          # a class needs this many samples on both sides to be tested


def de_sets(X: np.ndarray, y: np.ndarray, classes, delta_vst: float) -> dict:
    """{(a, b): boolean mask over genes, True where the gene is up in a against b}."""
    out = {}
    for a, b in itertools.permutations(classes, 2):
        Xa, Xb = X[y == a], X[y == b]
        if len(Xa) < MIN_CLASS or len(Xb) < MIN_CLASS:
            continue
        p = mannwhitneyu(Xa - delta_vst, Xb, alternative="greater", axis=0).pvalue
        out[(a, b)] = p < P_VALUE
    return out


def de_scores(real: dict, syn: dict) -> dict:
    tpr, fpr, prec = [], [], []
    for pair, r in real.items():
        if pair not in syn:
            continue
        s = syn[pair]
        if r.sum():
            tpr.append((s & r).sum() / r.sum())
        if (~r).sum():
            fpr.append((s & ~r).sum() / (~r).sum())
        if s.sum():
            prec.append((s & r).sum() / s.sum())
    mean = lambda v: float(np.mean(v)) if v else float("nan")  # noqa: E731
    return {"de_tpr": mean(tpr), "de_fpr": mean(fpr), "de_precision": mean(prec),
            "de_pairs": len(tpr), "de_pairs_real": len(real),
            "de_real_share": float(np.mean([r.mean() for r in real.values()]))}


def edges(X: np.ndarray, cutoff: float) -> np.ndarray:
    C = np.corrcoef(X, rowvar=False)
    iu = np.triu_indices_from(C, k=1)
    return np.nan_to_num(C[iu]) > cutoff


def coex_scores(real: np.ndarray, syn: np.ndarray) -> dict:
    both = (real & syn).sum()
    false = (syn & ~real).sum()          # spurious: an edge the real data does not have
    return {"coex_recall": float(both / real.sum()) if real.sum() else float("nan"),
            "coex_precision": float(both / syn.sum()) if syn.sum() else float("nan"),
            "coex_edges_real": int(real.sum()), "coex_edges_syn": int(syn.sum()),
            "coex_edges_false": int(false),
            "coex_false_rate": float(false / (~real).sum()) if (~real).sum() else float("nan")}


def one(job) -> list:
    ds, split, gens, deltas, cutoffs = job
    X = D.load_expression(ds).values.astype(np.float64)
    y = np.asarray(D.encode_subtypes(ds, D.load_subtypes(ds).values))
    m = D.membership_labels(ds, split).astype(bool)
    classes = np.unique(y)
    sides = {"real_heldout": (X[~m], y[~m])}
    for g in gens:
        if T.exists(ds, g, split):
            t = T.load_target(ds, g, split)
            sides[g] = (t["X"].astype(np.float64), np.asarray(t["y_int"]))
    real_de = {d: de_sets(X[m], y[m], classes, d) for d in deltas}
    real_edges = {c: edges(X[m], c) for c in cutoffs}
    rows = []
    for name, (Xs, ys) in sides.items():
        de = {d: de_scores(real_de[d], de_sets(Xs, ys, classes, d)) for d in deltas}
        co = {c: coex_scores(real_edges[c], edges(Xs, c)) for c in cutoffs}
        for d, c in itertools.product(deltas, cutoffs):
            rows.append(dict(dataset=ds, generator=name, split=split, n=len(Xs),
                             delta_vst=d, cutoff=c, **de[d], **co[c]))
    print(f"  {ds} split {split}: {len(sides)} datasets scored", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+",
                   default=["BRCA", "COMBINED", "GTEX", "MSCCR", "ALS"])
    p.add_argument("--generators", nargs="+", default=GENERATORS)
    p.add_argument("--splits", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--delta-vst", nargs="+", type=float, default=[0.5, 0.0, 1.0],
                   help="DE shift thresholds in VST units; the first is the headline one")
    p.add_argument("--lfc", nargs="+", type=float, default=None,
                   help="deprecated spelling of --delta-vst (the benchmark's name for it)")
    p.add_argument("--cutoff", nargs="+", type=float, default=[0.3, 0.5, 0.0, 0.7],
                   help="Pearson cutoffs for a co-expression edge; 0.3 and 0.5 are reported")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    deltas = args.lfc if args.lfc is not None else args.delta_vst

    jobs = [(ds, s, args.generators, deltas, args.cutoff)
            for ds in args.datasets for s in args.splits]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(one, jobs):
            rows += r
    key = ["dataset", "generator", "split", "delta_vst", "cutoff"]
    # Hold the lock across both the read and the write.  This file covers every
    # cohort at once, so before the lock two of these running together left only
    # the later one's new rows -- the loser's vanished.  That is what forced the
    # whole scoring chain to be serial (mia/csvlock.py).
    with csvlock.atomic_update(OUT) as tmp:
        new = pd.DataFrame(rows)
        if OUT.exists():
            old = pd.read_csv(OUT).rename(columns={"lfc": "delta_vst"})  # pre-2026-12 name
            new = pd.concat([old, new]).drop_duplicates(key, keep="last")
        new.sort_values(key).to_csv(tmp, index=False)
    print(f"wrote {OUT} ({len(new)} rows)")


if __name__ == "__main__":
    main()
