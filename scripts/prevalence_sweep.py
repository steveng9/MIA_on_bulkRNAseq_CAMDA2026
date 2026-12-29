#!/usr/bin/env python
"""Member prevalence: how the attack reads when few candidates are really members.

    python scripts/prevalence_sweep.py

Writes paper/Fig/prevalence.{pdf,png} and paper/Fig/data/prevalence.csv.

Every axis we have varied so far changes what the adversary is given.  This one
changes the population they are given it about: of the candidates they test,
what fraction are in fact members?  The released splits are 80% members, which
is the easiest case an adversary will ever see; a registry adversary testing a
whole population against one study's synthetic release faces 1% or less.

The sweep keeps every non-member of the candidate pool and subsamples the
members down to each target prevalence.  It is exact rather than simulated,
because two things do not move when the members are subsampled:

  * the 1% FPR threshold is set by the non-members alone, which are all kept;
  * with every non-member kept, AUC is the mean over the kept members of
    u_i = P(a random non-member scores below member i), which is computed once.

Both metrics are therefore means of a fixed per-member vector over a random
subset of the members.  Their expectation is the full-pool value at EVERY
prevalence and only the sampling spread changes, which is the finite-population
standard error reported as auc_se / tpr_se.  Checked against brute force on
GTEx/CVAE/MahalaMIA at 10% prevalence: 2000 draws gave AUC 0.8659 +- 0.0249
where the closed form gives 0.8655 +- 0.0252.

This is not an artifact of the estimator -- it is what the attacks are.  None of
them scores a candidate by looking at the candidate pool: they read the released
synthetic data, and where one exists the auxiliary set, which sits outside the
pool.  Diluting the pool changes which records are evaluated, not what any of
them scores.  So the top row of the figure is flat by construction, and it is
drawn anyway because a reader assumes otherwise.

What does move is PPV at the operating point -- given a candidate the attack
flags, the chance they are really a member -- which follows from the measured
TPR and the prior.  It separates the generators far more sharply than AUC: on
GTEx at 80% prevalence every generator sits above 85%, and at 1% they span
1.5% (DP-PGM) to 50% (MVN).  DP-PGM's protection is nearly invisible on the AUC
axis and plain on this one.

At 1% prevalence the small cohorts keep very few members (ALS 1, BRCA 2), so the
AUC band there is close to the full range.  The PPV curve does not suffer from
this: it uses TPR measured on all the members and treats prevalence as a prior,
not as a resampled dataset.

Columns of paper/Fig/data/prevalence.csv, so the choice of y-axis is a plotting
decision and not a recompute.  Invariant to prevalence, by the argument above:

    auc, tpr                 AUC and TPR at 1% FPR (auc_se / tpr_se do move:
                             they are the finite-population sampling spread)

Prevalence-dependent, because each has the non-members in a denominator:

    ppv_at_1pct_fpr          precision at the 1% FPR operating point
    aupr                     average precision over the whole ROC
    tpr_at_ppv_50/90         the most members catchable while keeping at least
                             50% / 90% of accusations correct -- a TPR on the
                             y-axis that does fall with prevalence
    fpr_at_ppv_50/90         the false-positive rate that operating point needs
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_figures as PF

PREV = [0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01]
FPR = 0.01

def per_member(y, s):
    """u_i (AUC contribution) and h_i (hit at the 1% FPR threshold)."""
    sm, sn = s[y == 1], s[y == 0]
    N = len(sn)
    o = np.sort(sn)
    lo = np.searchsorted(o, sm, "left")
    hi = np.searchsorted(o, sm, "right")
    u = (lo + 0.5 * (hi - lo)) / N                 # ties count half
    thr = np.quantile(sn, 1 - FPR, method="higher")
    h = (sm > thr).astype(float)
    return u, h, N


def roc(y, s):
    """Empirical TPR and FPR at every threshold, recall ascending.

    Both are class-conditional, so both are invariant to how the pool is
    diluted -- which is the whole point of this sweep.  Everything that DOES
    move with prevalence is derived from them plus the prior.
    """
    sm = np.sort(s[y == 1])
    sn = np.sort(s[y == 0])
    cuts = np.unique(s)[::-1]                      # high score first
    tpr = 1.0 - np.searchsorted(sm, cuts, "right") / len(sm)
    fpr = 1.0 - np.searchsorted(sn, cuts, "right") / len(sn)
    return tpr, fpr


def prevalence_metrics(tpr, fpr, p, floors=(0.5, 0.9)):
    """Everything on the ROC that depends on the prior p.

    ppv(t) = p.TPR / (p.TPR + (1-p).FPR).  Average precision is the standard
    step sum over recall.  `tpr_at_ppv_X` answers the question the policy
    section actually asks: how many members can the adversary catch while
    keeping at least X of their accusations correct?  Unlike TPR at a fixed
    FPR it is NOT prevalence-invariant, because its constraint has the
    non-members in the denominator.
    """
    den = p * tpr + (1 - p) * fpr
    ppv = np.divide(p * tpr, den, out=np.zeros_like(den), where=den > 0)
    out = {}
    r = np.concatenate([[0.0], tpr])
    out["aupr"] = float(np.sum(np.diff(r) * ppv))
    for f in floors:
        ok = (ppv >= f) & (tpr > 0)
        key = f"tpr_at_ppv_{int(f * 100)}"
        out[key] = float(tpr[ok].max()) if ok.any() else 0.0
        out[f"fpr_at_ppv_{int(f * 100)}"] = (
            float(fpr[ok][np.argmax(tpr[ok])]) if ok.any() else np.nan)
    return out

rows = []
idx = PF.load_runs()
cells = [(lab, a, t) for lab, sp in PF.OURS.items() for a, t in sp]
cells += [("RedSigma", "redsigma", "auto")]
cells += [(f"generic:{t}", "generic", t) for _, t in PF.GENERIC]

for ds in PF.COHORTS:
    for gen in PF.MAIN_GENERATORS:
        for lab, a, t in cells:
            sub = idx[(idx.dataset == ds) & (idx.generator == gen)
                      & (idx.attack == a) & (idx.tag == t)]
            if sub.empty:
                continue
            sub = sub.sort_values("timestamp").groupby("split").tail(1)
            for _, r in sub.iterrows():
                f = ROOT / "results" / "runs" / r.run_id / "scores.csv"
                if not f.exists():
                    continue
                d = pd.read_csv(f)
                y = d.y_member.values.astype(int)
                s = d.score.values.astype(float)
                if y.sum() == 0 or (1 - y).sum() == 0:
                    continue
                u, h, N = per_member(y, s)
                tpr_c, fpr_c = roc(y, s)
                M = len(u)
                for p in PREV:
                    k = min(int(round(p * N / (1 - p))), M)
                    if k < 1:
                        continue
                    fpc = 0.0 if k >= M else (1 - k / M) / k
                    auc, tpr = float(u.mean()), float(h.mean())
                    ppv = p * tpr / (p * tpr + (1 - p) * FPR) if (p*tpr + (1-p)*FPR) > 0 else np.nan
                    rows.append(dict(
                        dataset=ds, generator=gen, attack=lab, split=int(r.split),
                        prevalence=p, n_members=k, n_nonmembers=N,
                        auc=auc, auc_se=float(np.sqrt(fpc * u.var(ddof=0))),
                        tpr=tpr, tpr_se=float(np.sqrt(fpc * h.var(ddof=0))),
                        ppv_at_1pct_fpr=ppv,
                        expected_tp=p * tpr * (k + N), flagged=(p*tpr + (1-p)*FPR) * (k + N),
                        **prevalence_metrics(tpr_c, fpr_c, p)))


d = pd.DataFrame(rows)
PF.style()
import matplotlib.pyplot as plt

ours = ["MahalaMIA","MeLoMIA-CVAE","MeLoMIA-ND","MeLoMIA-TabSyn","MeLoMIA-TabPFN","MAMA-MIA"]
o = d[d.attack.isin(ours)]
g = o.groupby(["dataset","generator","attack","prevalence"], as_index=False).agg(
    auc=("auc","mean"), auc_se=("auc_se","mean"), tpr=("tpr","mean"),
    tpr_se=("tpr_se","mean"), ppv=("ppv_at_1pct_fpr","mean"),
    aupr=("aupr","mean"), tpr_at_ppv_50=("tpr_at_ppv_50","mean"),
    tpr_at_ppv_90=("tpr_at_ppv_90","mean"), k=("n_members","mean"))
# strongest of our attacks per cohort x generator, chosen at the native 80%
best = g[g.prevalence==0.8].sort_values("tpr").groupby(["dataset","generator"]).tail(1)[
    ["dataset","generator","attack"]]
b = g.merge(best, on=["dataset","generator","attack"]).sort_values("prevalence")

gens = PF.MAIN_GENERATORS
cmap = plt.get_cmap("viridis")
COL = {gn: cmap(i/(len(gens)-1)*0.88) for i, gn in enumerate(gens)}
cohorts = list(PF.COHORTS)
fig, axes = plt.subplots(2, len(cohorts), figsize=(7.1, 3.35), sharex=True, sharey="row")
for j, ds in enumerate(cohorts):
    for gn in gens:
        s = b[(b.dataset==ds) & (b.generator==gn)]
        if s.empty: continue
        x = s.prevalence.values
        for row, (y, se) in enumerate([(s.tpr.values, s.tpr_se.values),
                                       (s.tpr_at_ppv_90.values, None)]):
            ax = axes[row, j]
            ax.plot(x, y, "-o", color=COL[gn], lw=0.9, ms=2.2,
                    label=PF.GENERATORS[gn] if (row==0 and j==0) else None)
            if se is not None:
                ax.fill_between(x, y-1.96*se, y+1.96*se, color=COL[gn], alpha=0.09, lw=0)
for j, ds in enumerate(cohorts):
    axes[0, j].set_title(PF.COHORTS[ds], color=PF.INK)
    for row in (0, 1):
        ax = axes[row, j]
        ax.set_xscale("log"); ax.set_xlim(0.009, 0.95)
        ax.grid(axis="y", color=PF.GRID, lw=0.5); ax.set_axisbelow(True)
        for sp in ("top","right"): ax.spines[sp].set_visible(False)
    axes[0, j].axhline(0.01, color=PF.MUTED, lw=0.6, ls=(0,(3,2)))
    axes[1, j].set_xticks([0.01,0.05,0.2,0.8]); axes[1, j].set_xticklabels(["1%","5%","20%","80%"])

axes[0,0].set_ylabel("TPR at 1% FPR"); axes[0,0].set_ylim(-0.02, 1.02)
axes[1,0].set_ylabel("TPR at 90% precision"); axes[1,0].set_ylim(-0.02, 1.02)
h, l = axes[0,0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=6, handlelength=1.1,
           columnspacing=1.2, bbox_to_anchor=(0.5, -0.055))
fig.supxlabel("members among candidates", fontsize=7, color=PF.INK2, y=0.028)
fig.subplots_adjust(hspace=0.16, wspace=0.12)
PF.save(fig, "prevalence", b)
