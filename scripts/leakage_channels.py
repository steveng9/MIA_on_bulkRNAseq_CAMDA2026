#!/usr/bin/env python
"""Which statistic does each generator over-preserve?  The attack grid, transposed.

    python scripts/leakage_channels.py            # CSV + report
    python scripts/leakage_channels.py --latex    # also a LaTeX table

Writes results/leakage_channels.csv and results/LEAKAGE_CHANNELS.md.

Steven's framing (2026-12-28): the full attack x generator grid is not only a
benchmark, it is a measurement of mechanism.  Every attack we run is a probe
for one specific statistic of the training set, so reading the grid down its
columns rather than across its rows answers questions of the form "does a
neural generator preserve the covariance as well as MVN does?", "does MVN
preserve a loss surface?", "does TabPFN preserve the marginals that DP-PGM
does?".  The paper's thesis -- that each family keeps what it learned in a
specific place -- stops being a claim and becomes a table.

The channels, and what each probe actually reads:

  covariance        MahalaMIA: the class-conditional covariance of the release,
                    through a Mahalanobis distance from the class mean.
  per-gene scale    RedSigma: each gene's spread, one gene at a time, with no
                    cross-gene structure at all.
  marginals         MAMA-MIA v2: the low-order tables (per-gene bins and
                    gene x label), which is all a marginal-based generator
                    measures.
  loss surface      MeLoMIA: the loss of a model of the generator's own family,
                    trained on the release and read at the candidate.
  nearest neighbour Monte Carlo and GAN-leaks: distance to the closest
                    synthetic record -- the copying channel.
  density ratio     DOMIAS and calibrated GAN-leaks: the release's density at
                    the candidate RELATIVE to a population density, so what is
                    unusual about the candidate is divided out.
  discriminator     LOGAN and the confidence baselines: whatever a supervised
                    classifier can find that separates the release from a
                    reference population.

Two readings are reported for each generator.  `auc` is the best any attack in
that channel reaches, which is the leak an adversary gets.  `lift` is that AUC
minus 0.5, as a share of the generator's strongest channel -- a profile that
sums comparisons across generators of very different overall exposure, so that
"where does this generator leak" can be asked separately from "how much".

MeLoMIA needs care: its backend is a choice of shadow family, and a backend off
its own family is a weaker probe rather than a different channel (on TCGA-BRCA
the TabSyn backend reads the MVN release at 0.553 and its own at 0.706).  The
channel therefore takes the maximum over backends, and `melomia_backend` in the
CSV records which one won, so a family-matched win can be told from a generic
one.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_figures as PF  # noqa: E402

# channel -> [(attack, tag), ...]; the channel takes the best of its probes.
CHANNELS = {
    "covariance": [("mahalamia", "aux_ridge0.0001_shrink0.5")],
    "per-gene scale": [("redsigma", "auto")],
    "marginals": [("mamamia_v2", "cl-public_ed-auto_cc")],
    "loss surface": [t for sp in PF.OURS.values() for t in sp
                     if t[0].startswith("melomia")],
    "nearest neighbour": [("generic", "mc"), ("generic", "gan_leaks")],
    "density ratio": [("generic", "domias_kde"), ("generic", "gan_leaks_cal")],
    "discriminator": [("generic", "logan_d1"), ("generic", "conf_lr"),
                      ("generic", "conf_rf")],
}

# Which family each generator belongs to, for "did its own channel win?".
OWN_CHANNEL = {
    "mvn": "covariance",
    "cvae": "loss surface",
    "nd": "loss surface",
    "tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,"
    "preprocess=clip:0.001:0.999+standard": "loss surface",
    "tabpfn": "loss surface",
    "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16": "marginals",
    "pgg": "marginals",
}


def collect(idx: pd.DataFrame) -> pd.DataFrame:
    """One row per cohort x generator x channel, best probe in the channel."""
    rows = []
    for ds in PF.COHORTS:
        for gen in PF.MAIN_GENERATORS:
            for ch, probes in CHANNELS.items():
                best = None
                for atk, tag in probes:
                    sub = idx[(idx.dataset == ds) & (idx.generator == gen)
                              & (idx.attack == atk) & (idx.tag == tag)]
                    if sub.empty:
                        continue
                    sub = sub.sort_values("timestamp").groupby("split").tail(1)
                    cand = dict(auc=float(sub.auc.mean()),
                                auc_sd=float(sub.auc.std(ddof=0)),
                                tpr=float(sub["tpr_at_fpr_0.01"].mean()),
                                probe=atk, probe_tag=tag, n_splits=len(sub))
                    if best is None or cand["auc"] > best["auc"]:
                        best = cand
                if best is None:
                    continue
                rows.append(dict(dataset=ds, generator=gen, channel=ch, **best))
    d = pd.DataFrame(rows)
    # lift: the channel's signal as a share of this generator's strongest.
    d["lift"] = d.auc - 0.5
    peak = d.groupby(["dataset", "generator"]).lift.transform("max")
    d["lift_share"] = np.where(peak > 0, d.lift / peak, np.nan)
    d["is_own_channel"] = [OWN_CHANNEL.get(g) == c
                           for g, c in zip(d.generator, d.channel)]
    d["melomia_backend"] = np.where(d.channel == "loss surface", d.probe, "")
    return d


def report(d: pd.DataFrame) -> str:
    """The readings in prose, cohort by cohort, with the cross-cohort summary."""
    short = {k: v.replace("\n", " ") for k, v in PF.SHORT.items()}
    out = ["# Leakage channels: the attack grid read as mechanism", "",
           "Generated by `scripts/leakage_channels.py`.  Every attack is a probe for",
           "one statistic of the training set; this reads the grid down its columns.",
           "`auc` is the best any probe in the channel reaches (mean over 5 splits).",
           "A bold channel is the generator's own -- the statistic its mechanism is",
           "built on.  See the script's docstring for what each probe reads.", ""]

    for ds in PF.COHORTS:
        s = d[d.dataset == ds]
        if s.empty:
            continue
        out += [f"## {PF.COHORTS[ds]}", ""]
        piv = s.pivot_table(index="channel", columns="generator", values="auc")
        piv = piv.reindex(index=[c for c in CHANNELS if c in piv.index],
                          columns=[g for g in PF.MAIN_GENERATORS if g in piv.columns])
        piv.columns = [short.get(c, c) for c in piv.columns]
        out += [piv.round(3).to_markdown(), ""]
        for gen in PF.MAIN_GENERATORS:
            g = s[s.generator == gen].sort_values("auc", ascending=False)
            if g.empty:
                continue
            top = g.iloc[0]
            own = OWN_CHANNEL.get(gen)
            owr = g[g.channel == own]
            tail = ""
            if own and not owr.empty and top.channel != own:
                tail = (f"; its own channel ({own}) reads "
                        f"{owr.iloc[0].auc:.3f}")
            out.append(f"- **{short.get(gen, gen)}** leaks most through "
                       f"*{top.channel}* ({top.auc:.3f}, TPR at 1% FPR "
                       f"{top.tpr:.2f}){tail}.")
        out.append("")

    out += ["## Across cohorts", "",
            "Mean AUC per channel x generator over all five cohorts.", ""]
    piv = d.pivot_table(index="channel", columns="generator", values="auc")
    piv = piv.reindex(index=[c for c in CHANNELS if c in piv.index],
                      columns=[g for g in PF.MAIN_GENERATORS if g in piv.columns])
    piv.columns = [short.get(c, c) for c in piv.columns]
    out += [piv.round(3).to_markdown(), "",
            "Share of each generator's strongest channel (1.00 = its own peak):", ""]
    piv2 = d.pivot_table(index="channel", columns="generator", values="lift_share")
    piv2 = piv2.reindex(index=[c for c in CHANNELS if c in piv2.index],
                        columns=[g for g in PF.MAIN_GENERATORS if g in piv2.columns])
    piv2.columns = [short.get(c, c) for c in piv2.columns]
    out += [piv2.round(2).to_markdown(), ""]

    hit = d[d.is_own_channel]
    peak = d.loc[d.groupby(["dataset", "generator"]).auc.idxmax()]
    agree = peak.is_own_channel.mean()
    out += [f"The generator's own channel is its strongest in "
            f"**{agree:.0%}** of the {len(peak)} cohort x generator cells "
            f"({hit.auc.mean():.3f} mean AUC through the own channel).", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()

    d = collect(PF.load_runs())
    out_csv = ROOT / "results" / "leakage_channels.csv"
    d.to_csv(out_csv, index=False)
    txt = report(d)
    (ROOT / "results" / "LEAKAGE_CHANNELS.md").write_text(txt + "\n")
    print(txt)
    print(f"\nwrote {out_csv} ({len(d)} rows) and results/LEAKAGE_CHANNELS.md")
    if a.latex:
        piv = d.pivot_table(index="channel", columns="generator", values="auc")
        print(piv.round(3).to_latex())


if __name__ == "__main__":
    main()
