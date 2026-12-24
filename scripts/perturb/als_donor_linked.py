"""Donor-linked membership inference on ALS: another CNS region of a training donor.

The adversary holds a sample of a person, not the sample the generator trained
on, and asks whether that person's data was in the training set.  The NYGC ALS
Consortium sampled each donor at up to nine anatomical sites of the central
nervous system, so for every multi-region candidate donor one region was
reserved by scripts/external/als_prepare.py, placed in the release's space with
the cohort's frozen VST, and never shown to a generator.

This is the paper's third donor-linked design and the one with the largest
anatomical distance between the two samples: TCGA offers another vial of the
same tumour, MSCCR another intestinal biopsy from the same endoscopy, and ALS
another part of the nervous system of the same donor.

Reserved regions are grouped by how far they sit from the donor's retained
ones:

  same region family, other region   another part of the cord, or another
                                     cortical area (148 reserved regions)
  other region family                cord against cortex, cerebellum or
                                     hippocampus (59)

Every reserved region carries its own true class label (the donor's diagnosis),
so nothing has to be guessed.  Reserved regions come only from candidate donors
by construction, since als_prepare.py draws the reference donors first.

A reserved region is a member when its donor is a member of the split; AUC is
over reserved regions per split, averaged over the five splits.  `trained_auc`
is the same attack on the cohort's own candidates.  Nothing is retrained.

    python scripts/perturb/als_donor_linked.py --jobs 6

As for the other perturbation scripts, PERTURB_ATTACKS (labels separated by |)
and PERTURB_TAG restrict the roster and tag the output.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mia import datasets as D  # noqa: E402
from mia import metrics as M  # noqa: E402
from mia import paths  # noqa: E402
from mia import targets as T  # noqa: E402
from mia import views as V  # noqa: E402

ALS = Path("~/data/GSE153960/processed").expanduser()
DATASET = "ALS"
GENERATORS = ["mvn", "cvae", "nd", "pgg@bin_mean=corrected",
              "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16",
              "tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard", "tabpfn"]
ATTACKS = ["MahalaMIA", "MahalaMIA (no reference)", "MAMA-MIA v1", "MAMA-MIA v2", "RedSigma",
           "GAN-leaks", "MC", "GAN-leaks cal."]
TIERS = ["same region family, other region", "other region family"]
MIN_B = 20          # a tier needs this many reserved regions to be scored

ONLY = [a for a in os.environ.get("PERTURB_ATTACKS", "").split("|") if a]
TAG = os.environ.get("PERTURB_TAG", "")
if ONLY:
    ATTACKS = ONLY


def extras() -> tuple:
    """Reserved biopsies of candidate donors, with their labels, in the release's space."""
    meta = pd.read_csv(ALS / "ALS_extras_meta.csv", index_col=0)
    meta = meta[(meta.donor_role == "candidate") & meta.tier.isin(TIERS)]
    X = pd.read_csv(ALS / "ALS_extras_vst.tsv", sep="\t", index_col=0).loc[meta.index]
    return X, meta


def one_target(args):
    generator, split, out_dir = args
    out = Path(out_dir) / f"{generator[:60]}__s{split}.csv"
    if out.exists():
        return f"{out.name} cached"
    if not T.exists(DATASET, generator, split):
        return f"{generator}/s{split} not built"
    t0 = time.time()
    X, meta = extras()
    cand = D.load_expression(DATASET).index
    y_c = D.membership_labels(DATASET, split)
    cohort = pd.read_csv(ALS / "ALS_meta.csv", index_col=0)
    member_donor = set(cohort.loc[cand[y_c == 1], "donor"])
    rows = []

    def run(**kw):
        res = {}
        with V.view(DATASET, **kw):
            for label in ATTACKS:
                try:
                    res[label] = np.asarray(V.build(label).score(DATASET, generator, split))
                except Exception:
                    print(f"  FAILED {generator}/s{split} {label}\n"
                          + traceback.format_exc(limit=2), flush=True)
        return res

    trained = {a: M.evaluate(y_c, s)["auc"] for a, s in run().items()}
    for tier in TIERS + ["all"]:
        m = meta if tier == "all" else meta[meta.tier == tier]
        if len(m) < MIN_B:
            continue
        B = X.loc[m.index]
        lab = m["diagnosis"].values.astype(str)          # the reserved region's own class
        y_b = m.donor.isin(member_donor).values.astype(int)
        for a, s in run(extra=B, extra_labels=lab).items():
            met = M.evaluate(y_b, s[len(cand):])
            rows.append(dict(generator=generator, split=split, tier=tier, attack=a,
                             n_b=len(m), n_member_b=int(y_b.sum()), auc=met["auc"],
                             tpr_at_fpr_0_01=met["tpr_at_fpr_0.01"], trained_auc=trained.get(a)))
    pd.DataFrame(rows).to_csv(out, index=False)
    return f"{out.name}: {len(rows)} rows in {time.time() - t0:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--generators", nargs="+", default=GENERATORS)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    out_dir = paths.RESULTS / "perturb" / ("als_donor_linked_parts" + TAG)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(g, s, str(out_dir)) for g in args.generators for s in args.splits]
    pool = ProcessPoolExecutor(args.jobs)
    for msg in pool.map(one_target, jobs):
        print(msg, flush=True)
    parts = [pd.read_csv(f) for f in sorted(out_dir.glob("*.csv"))]
    if parts:
        pd.concat(parts).to_csv(paths.RESULTS / "perturb" / f"als_donor_linked{TAG}.csv",
                                index=False)
    # as in the other perturb scripts: terminate the workers, do not wait on shutdown
    for proc in list(pool._processes.values()):
        proc.terminate()
    os._exit(0)


if __name__ == "__main__":
    main()
