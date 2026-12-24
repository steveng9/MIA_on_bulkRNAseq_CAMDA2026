"""Donor-linked membership inference on MSCCR: another biopsy of a training donor.

The adversary holds a sample of a person, not the sample the generator trained
on, and asks whether that person's data was in the training set.  TCGA answers
it with 72 second tumour samples and GTEx with another tissue of the same
donor.  MSCCR (GSE193677) answers it in the setting the cohort was designed
for: 962 participants gave two or more endoscopic biopsies on the same visit,
so for each of them one biopsy was reserved by scripts/external/mscr_prepare.py,
placed in the release's space with the cohort's frozen VST, and never shown to
any generator.  That is a second sample of the same organ system, taken the same
day -- the closest to the donor's training profile of the three cohorts, and
with thirteen times TCGA's number of probes.

Reserved biopsies are grouped by how they differ from the donor's retained
ones, since that is what the adversary's advantage should scale with:

  other region, same state    a different intestinal region, same endoscopic
                              inflammation status (671 biopsies)
  other region, other state   a different region and the other status (267)
  same region, other state    the same region, the other status (24; reported
                              but too few to carry a conclusion)

Unlike GTEx, the reserved biopsy carries its own true class label, so nothing
has to be guessed: the attacks see the label the release would have given it.

A reserved biopsy is a member when its donor is a member of the split; AUC is
over reserved biopsies per split, averaged over the five splits.  `trained_auc`
is the same attack on the cohort's own candidates.  Nothing is retrained.
Donors of the reference set are excluded: they are non-members in every split,
so including them would mix "held out of this split" with "never in the cohort".

    python scripts/perturb/mscr_donor_linked.py --jobs 6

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

MSCCR = Path("~/data/GSE193677/processed").expanduser()
DATASET = "MSCCR"
GENERATORS = ["mvn", "cvae", "nd", "pgg",
              "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16",
              "tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard", "tabpfn"]
ATTACKS = ["MahalaMIA", "MahalaMIA (no reference)", "MAMA-MIA v1", "MAMA-MIA v2", "RedSigma",
           "GAN-leaks", "MC", "GAN-leaks cal."]
TIERS = ["other region, same state", "other region, other state", "same region, other state"]
MIN_B = 20          # a tier needs this many reserved biopsies to be scored

ONLY = [a for a in os.environ.get("PERTURB_ATTACKS", "").split("|") if a]
TAG = os.environ.get("PERTURB_TAG", "")
if ONLY:
    ATTACKS = ONLY


def extras() -> tuple:
    """Reserved biopsies of candidate donors, with their labels, in the release's space."""
    meta = pd.read_csv(MSCCR / "MSCCR_extras_meta.csv", index_col=0)
    meta = meta[(meta.donor_role == "candidate") & meta.tier.isin(TIERS)]
    X = pd.read_csv(MSCCR / "MSCCR_extras_vst.tsv", sep="\t", index_col=0).loc[meta.index]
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
    cohort = pd.read_csv(MSCCR / "MSCCR_meta.csv", index_col=0)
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
        lab = m["disease_state"].values.astype(str)      # the reserved biopsy's own class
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
    out_dir = paths.RESULTS / "perturb" / ("mscr_donor_linked_parts" + TAG)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(g, s, str(out_dir)) for g in args.generators for s in args.splits]
    pool = ProcessPoolExecutor(args.jobs)
    for msg in pool.map(one_target, jobs):
        print(msg, flush=True)
    parts = [pd.read_csv(f) for f in sorted(out_dir.glob("*.csv"))]
    if parts:
        pd.concat(parts).to_csv(paths.RESULTS / "perturb" / f"mscr_donor_linked{TAG}.csv",
                                index=False)
    # as in the other perturb scripts: terminate the workers, do not wait on shutdown
    for proc in list(pool._processes.values()):
        proc.terminate()
    os._exit(0)


if __name__ == "__main__":
    main()
