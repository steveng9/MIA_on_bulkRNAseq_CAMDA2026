#!/usr/bin/env python
"""Draft figures for the paper, from the recorded runs.

    python scripts/paper_figures.py              # every figure
    python scripts/paper_figures.py --cells      # print the numbers behind them

Writes paper/Fig/<name>.pdf (for LaTeX) and .png (for review), and the numbers
each figure shows to paper/Fig/data/<name>.csv.  Figure 1 (the overview
diagram) is TikZ: paper/Fig/overview.tex.

  attack_grid        AUC of our three attacks, RedSigma and the best generic
                     attack against every generator, one panel per cohort.
                     MeLoMIA is one row: the backend built for the generator's
                     family (the diffusion backend where there is none).
  attack_grid_backends
                     the same with MeLoMIA's four backends as separate rows
                     (appendix): how each backend does off its own family.
  exposure           per generator and cohort, the strongest of our attacks
                     against the strongest generic attack and RedSigma, as AUC
                     and as TPR at 1% FPR.
  cohort_size        MahalaMIA against MVN and CVAE on TCGA-COMBINED with the
                     training set subsampled, as AUC and TPR at 1% FPR: the
                     exposure falls once there are more donors than genes.

Cells are fixed attack settings, not the best of every variant ever run, and
each cell is the mean over the splits recorded for it (the latest run of each
split, so superseded runs drop out).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mia import runs as R  # noqa: E402

OUT = ROOT / "paper" / "Fig"

COHORTS = {"BRCA": "TCGA-BRCA", "COMBINED": "TCGA-COMBINED", "GTEX": "GTEx",
           "MSCCR": "MSCCR", "ALS": "ALS"}

TABSYN = ("tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,"
          "preprocess=clip:0.001:0.999+standard")
PGM = "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
PGG_ALS = "pgg@bin_mean=corrected"
GENERATORS = {  # target name -> label, in the order of the figures
    "mvn": "MVN",
    "cvae": "CVAE",
    "nd": "NoisyDiffusion",
    TABSYN: "TabSyn",
    "tabpfn": "TabPFN",
    PGM: "DP-PGM",
    "pgg": "DP-PGM (challenge)",
}
# ALS is built with the submission's empty-bin mean corrected, because an empty
# top bin makes the original read past the end of its quantile array and the
# challenge never released an ALS target (mia/generators/pgg.py).  It is the same
# generator, so it is an ALIAS of "pgg" rather than a column of its own: the two
# names never occur for the same cohort, and giving each a column put two
# identically headed "DP-PGM (challenge)" columns in the appendix table, each
# blank wherever the other was filled (2026-12-25).  The fork is documented in
# the cohort appendix, not by a duplicate column.
ALIASES = {PGG_ALS: "pgg"}
DP = {"pgg", PGG_ALS, PGM}
# The main text shows one DP graphical model, the one that is private end to end;
# the challenge's implementation is in the supplement's figures and tables.  Both
# ALS's fork folds onto "pgg" in load_runs, so excluding that one name now drops
# the challenge generator for every cohort.  Before the fold, dropping only "pgg"
# left the main figure showing the challenge generator for ALS alone -- one lone
# column, against the stated intent, and a KeyError in SHORT (2026-12-25).
MAIN_GENERATORS = [g for g in GENERATORS if g != "pgg"]

# Our attacks, as (attack, tag) per cohort.  MeLoMIA uses K=30 shadows on BRCA
# and K=20 elsewhere, all with per-record calibration and black box.  MahalaMIA
# scores a candidate against its own class, with the class covariance averaged
# with the pooled one (ridge 1e-4), and uses the reference set where one exists.
OURS = {
    "MahalaMIA": [("mahalamia", "aux_ridge0.0001_shrink0.5")],
    "MeLoMIA-CVAE": [("melomia_cvae", "k30_n50_prc"), ("melomia_cvae", "k20_n50_prc")],
    "MeLoMIA-ND": [("melomia_nd", "k30_n600_prc"), ("melomia_nd", "k20_n600_prc")],
    # ALS has only K=10 so far (2026-12-28); GTEx and MSCCR are building.
    "MeLoMIA-TabSyn": [("melomia_tabsyn", "k30_n200_prc"), ("melomia_tabsyn", "k20_n200_prc"),
                       ("melomia_tabsyn", "k10_n200_prc")],
    # TabPFN shadows (Daniil Filienko's design): TabPFN's conditional densities on
    # the first 200 genes, typicality residual, LiRA on 30 TabPFN shadow releases.
    "MeLoMIA-TabPFN": [("melomia_tabpfn", "g200_typ_k30_e2")],
    "MAMA-MIA": [("mamamia_v2", "cl-public_ed-auto_cc")],
}
FAMILY = {"MahalaMIA": "MahalaMIA", "MeLoMIA": "MeLoMIA", "MeLoMIA-CVAE": "MeLoMIA",
          "MeLoMIA-ND": "MeLoMIA", "MeLoMIA-TabSyn": "MeLoMIA", "MeLoMIA-TabPFN": "MeLoMIA",
          "MAMA-MIA": "MAMA-MIA"}
# In the main text MeLoMIA is one attack: the backend built for the generator's
# family, and the diffusion backend for generators that have none.
MELOMIA_BACKEND = {"cvae": "MeLoMIA-CVAE", "nd": "MeLoMIA-ND", TABSYN: "MeLoMIA-TabSyn",
                   "tabpfn": "MeLoMIA-TabPFN"}
MELOMIA_DEFAULT = "MeLoMIA-ND"
MAIN_OURS = ["MahalaMIA", "MeLoMIA", "MAMA-MIA"]
REDSIGMA = [("redsigma", "auto")]  # rule chosen by generator, as submitted
GENERIC = [("generic", t) for t in
           ("mc", "gan_leaks", "conf_lr", "conf_rf", "logan_d1", "gan_leaks_cal", "domias_kde")]
GENERIC_LABELS = {"mc": "MC", "gan_leaks": "GAN-leaks", "conf_lr": "Conf-LR",
                  "conf_rf": "Conf-RF", "logan_d1": "LOGAN", "gan_leaks_cal": "GAN-leaks cal.",
                  "domias_kde": "DOMIAS"}
METRICS = ["auc", "tpr_at_fpr_0.01"]


# Generators run on a cohort that the paper does not report there.
#
# Empty since 2026-12-26: every cohort-generator pair the repository has built
# is now in the figures and tables.  The set existed because a TabSyn or TabPFN
# column needs its FAMILY-MATCHED MeLoMIA backend -- MELOMIA_BACKEND accepts
# only that one, and `cell` drops a row it cannot fill, so the column would lose
# its whole MeLoMIA row rather than fall back.  GTEx/TabPFN was the last pair
# held out: melomia_tabpfn landed for it on 2026-12-26 and reads the release at
# 0.953 AUC, where the MeLoMIA-ND stand-in read 0.721, so publishing the
# stand-in would have understated TabPFN there by 0.23.
#
# melomia_tabsyn is still built on TCGA-BRCA and COMBINED only (Steven,
# 2026-12-24: ~60 GPU-hours a cohort), so the TabSyn columns of GTEx, MSCCR and
# ALS are filled by MELOMIA_DEFAULT.  That is a disclosed fallback, not an
# omission: `melomia_fallbacks` lists each substituted cell for the caption.
# If a pair ever has to come out again, put it back here rather than filtering
# it somewhere downstream, so one place says what the paper does not report.
NOT_IN_PAPER: set[tuple[str, str]] = set()


def load_runs() -> pd.DataFrame:
    df = R.load_index()
    known = set(GENERATORS) | set(ALIASES)
    df = df[(df.status == "ok") & df.generator.isin(known) & df.dataset.isin(COHORTS)]
    df = df[[(d, g) not in NOT_IN_PAPER for d, g in zip(df.dataset, df.generator)]]
    df = df.assign(generator=df.generator.replace(ALIASES))
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    df["tag"] = df["tag"].fillna("")
    return (df.sort_values("timestamp")
              .drop_duplicates(["dataset", "attack", "tag", "generator", "split"], keep="last"))


def cell(df, dataset, generator, choices):
    """Mean over splits of the first (attack, tag) in `choices` that was run."""
    for attack, tag in choices:
        d = df[(df.dataset == dataset) & (df.generator == generator)
               & (df.attack == attack) & (df.tag == tag)]
        if len(d):
            out = {m: d[m].mean() for m in METRICS}
            out.update(auc_sd=d["auc"].std(ddof=1) if len(d) > 1 else np.nan,
                       n_splits=d.split.nunique(), attack=attack, tag=tag,
                       run_ids=";".join(d.sort_values("split").run_id))
            return out
    return None


def cells(df) -> pd.DataFrame:
    rows = []
    for ds in COHORTS:
        for g in GENERATORS:
            for name, choices in OURS.items():
                c = cell(df, ds, g, choices)
                if c:
                    rows.append(dict(dataset=ds, generator=g, row=name, group="ours", **c))
            mine = {r["row"]: r for r in rows if r["dataset"] == ds and r["generator"] == g
                    and r["group"] == "ours"}
            for name in MAIN_OURS:
                if name == "MeLoMIA":
                    # The generator's own family where that version exists for this
                    # cohort, and the diffusion backend otherwise (Steven, 2026-12-24),
                    # as the paper already does for MVN and DP-PGM.  Falling back
                    # rather than dropping the row matters: without it a cohort with
                    # no melomia_tabsyn / melomia_tabpfn loses the whole MeLoMIA row
                    # of that column.  `backend` records which one filled the cell,
                    # so a caption can name the fallbacks.
                    src = MELOMIA_BACKEND.get(g, MELOMIA_DEFAULT)
                    if src not in mine:
                        src = MELOMIA_DEFAULT
                else:
                    src = name
                if src in mine:
                    rows.append(dict(mine[src], row=name, group="main", backend=src))
            c = cell(df, ds, g, REDSIGMA)
            if c:
                rows.append(dict(dataset=ds, generator=g, row="RedSigma", group="redsigma", **c))
            for choice in GENERIC:
                c = cell(df, ds, g, [choice])
                if c:
                    rows.append(dict(dataset=ds, generator=g, row=GENERIC_LABELS[choice[1]],
                                     group="generic", **c))
    return pd.DataFrame(rows)


def best(c: pd.DataFrame, group: str, metric: str) -> pd.DataFrame:
    """Per cohort and generator, the strongest row of a group under one metric."""
    d = c[c.group == group]
    i = d.groupby(["dataset", "generator"])[metric].idxmax()
    return d.loc[i, ["dataset", "generator", "row", metric, "n_splits"]]


# ---- Style --------------------------------------------------------------------
# One sans face (Arial metrics, as journals ask for; a TrueType face embeds cleanly), 6.5-7.5 pt at final
# size, recessive axes, and colour kept for identity: the three attack families.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NA_FILL = "#e1e0d9", "#c3c2b7", "#f0efec"
FAMILY_COLOR = {"MahalaMIA": "#2a78d6", "MeLoMIA": "#eb6834", "MAMA-MIA": "#1baf7a"}
FAMILY_MARKER = {"MahalaMIA": "o", "MeLoMIA": "s", "MAMA-MIA": "^"}
# Sequential blue, chance (AUC 0.5) near white, AUC 1.0 darkest.
SEQ = ["#f7f9fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SHORT = {"mvn": "MVN", "cvae": "CVAE", "nd": "Noisy-\nDiffusion", TABSYN: "TabSyn",
         "tabpfn": "TabPFN", "pgg": "DP-PGM\n(challenge)", PGM: "DP-PGM"}


def style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
        "ytick.major.size": 0, "xtick.major.size": 2.5,
        "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    })


def save(fig, name: str, data: pd.DataFrame) -> None:
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    data.to_csv(OUT / "data" / f"{name}.csv", index=False)
    print(f"wrote paper/Fig/{name}.pdf, .png, data/{name}.csv")


# ---- Figure: attack x generator heatmap -----------------------------------------
HEAT_ROWS = ["MahalaMIA", "MeLoMIA-CVAE", "MeLoMIA-ND", "MeLoMIA-TabSyn", "MeLoMIA-TabPFN", "MAMA-MIA",
             None, "RedSigma", "Best generic attack"]          # appendix: one row per backend
MAIN_ROWS = MAIN_OURS + [None, "RedSigma", "Best generic attack"]  # main text


def heat_table(c: pd.DataFrame, dataset: str, rows=None) -> pd.DataFrame:
    rows = rows or HEAT_ROWS
    d = c[c.dataset == dataset]
    gen = d[d.group == "generic"].groupby("generator")["auc"].max().rename("Best generic attack")
    ours = "main" if "MeLoMIA" in rows else "ours"
    t = d[d.group.isin([ours, "redsigma"])].pivot_table(index="row", columns="generator", values="auc")
    t = pd.concat([t, gen.to_frame().T])
    return t.reindex(index=[r for r in rows if r], columns=list(GENERATORS))


def fig_attack_grid(c: pd.DataFrame, cohorts=("BRCA", "COMBINED", "GTEX", "MSCCR", "ALS"),
                    rows=None,
                    name="attack_grid", width=3.5, gens=None) -> None:
    """One panel per cohort, stacked; a generator that was not built for a cohort
    (TabSyn and TabPFN on GTEx) and a backend that was not run leave an empty cell."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    rows = rows or MAIN_ROWS
    ours = [r for r in rows if r in FAMILY]
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    norm = Normalize(0.5, 1.0, clip=True)
    tabs = {ds: heat_table(c, ds, rows) for ds in cohorts}
    gens = list(gens or GENERATORS)
    nsp = {(r.dataset, r.generator, r.row): r.n_splits for r in c.itertuples()} if "n_splits" in c else {}
    split_at = sum(g not in DP for g in gens)
    small = width < 5
    row_h = 0.185
    GAP = 0.3                                   # height of the blank between our attacks and the rest
    height = sum(GAP if r is None else 1.0 for r in rows)
    ypos, y = {}, height
    for i, r in enumerate(rows):
        y -= GAP if r is None else 1.0
        ypos[i] = y
    fig, axes = plt.subplots(len(cohorts), 1,
                             figsize=(width, row_h * height * len(cohorts) + 0.22 * len(cohorts) + 0.42),
                             gridspec_kw=dict(hspace=0.2))
    axes = np.atleast_1d(axes)
    out = []
    for ax, ds in zip(axes, cohorts):
        t = tabs[ds]
        best_ours = t.loc[ours].fillna(0).idxmax()
        for i, r in enumerate(rows):
            if r is None:
                continue
            for j, g in enumerate(gens):
                v = t.loc[r, g]
                y = ypos[i]
                if np.isnan(v):
                    ax.add_patch(Rectangle((j, y), 1, 1, facecolor=NA_FILL, edgecolor="white",
                                           linewidth=1.2))
                    continue
                rgba = cmap(norm(v))
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor=rgba, edgecolor="white",
                                       linewidth=1.2))
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                bold = r == best_ours[g] and v >= 0.55
                n = nsp.get((ds, g, r), nsp.get((ds, GENERATORS[g], r), 5))
                ax.text(j + 0.5, y + 0.47, f"{v:.2f}" + ("*" if n < 5 else ""), ha="center", va="center",
                        fontsize=6.3 if small else 6.8, color="white" if lum < 0.5 else INK,
                        fontweight="bold" if bold else "normal")
                out.append(dict(dataset=ds, attack=r, generator=GENERATORS[g], auc=round(v, 4)))
        ax.set_xlim(0, len(gens))
        ax.set_ylim(0, height)
        ax.set_yticks([ypos[i] + 0.5 for i, r in enumerate(rows) if r])
        ax.set_yticklabels([r for r in rows if r], fontsize=6.5 if small else 7)
        ax.set_xticks(np.arange(len(gens)) + 0.5)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=1.5)
        ax.tick_params(axis="y", pad=1.5)
        if ax is axes[0]:
            ax.set_xticklabels([SHORT[g] for g in gens], fontsize=5.6 if small else 6.8, color=INK,
                               linespacing=0.95)
        else:
            ax.set_xticklabels([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-0.02, 1.03, COHORTS[ds], transform=ax.transAxes,
                ha="right", va="bottom", fontweight="bold", color=INK, fontsize=7)
        ax.axvline(split_at, color=INK2, lw=0.6, ymin=0, ymax=1)   # DP generators to the right
    cax = fig.add_axes([0.2, 0.045, 0.6, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    cb.set_ticklabels(["0.5 (chance)", "0.6", "0.7", "0.8", "0.9", "1.0"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.8, length=2, color=AXIS, pad=1.5)
    cb.set_label("AUC", fontsize=6.2, color=INK2, labelpad=1)
    fig.subplots_adjust(left=0.2 if small else 0.14, right=0.995, top=0.94, bottom=0.105)
    save(fig, name, pd.DataFrame(out))
    plt.close(fig)


# ---- Figure: exposure of each generator in each cohort --------------------------
# Steven's 2026-12-28 layout (folded in from ~/claude_scratch/fig/exposure2.py, as
# already applied to the paper at Overleaf a7062ae): one row of cohort panels
# instead of two rows of metric panels.  Each generator gets two sub-rows, AUC on
# the top axis and TPR at 1% FPR on the bottom one, both linear and aligned so
# that TPR 0..1 shares gridlines with AUC 0.5..1.0 and the two chance lines
# coincide.  Every marker carries +-1 s.d. over the splits, which is why the
# table now needs the per-run frame and not just the aggregated cells.
ABBR = {"MC": "MC", "GAN-leaks": "GL", "Conf-LR": "LR", "Conf-RF": "RF",
        "LOGAN": "LO", "GAN-leaks cal.": "GLc", "DOMIAS": "DO"}
# The attack built for each generator's family; neural generators and TabPFN: MeLoMIA.
DESIGNED = {"mvn": "MahalaMIA", PGM: "MAMA-MIA", "pgg": "MAMA-MIA"}


def exposure_table(c: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METRICS:
        for group in ("main", "generic", "redsigma"):
            d = c[c.group == group]
            i = d.groupby(["dataset", "generator"])[m].idxmax()
            for _, r in d.loc[i].iterrows():
                v = runs[runs.run_id.isin(r.run_ids.split(";"))][m]
                rows.append(dict(dataset=r.dataset, generator=r.generator, row=r.row,
                                 group="ours" if group == "main" else group, metric=m,
                                 value=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                                 n_splits=r.n_splits))
        # the attack designed for this generator, kept wherever it is not already
        # the strongest, so the reader can see the designed-for probe losing
        d = c[c.group == "main"]
        for _, r in d.iterrows():
            if r.row != DESIGNED.get(r.generator, "MeLoMIA"):
                continue
            v = runs[runs.run_id.isin(r.run_ids.split(";"))][m]
            rows.append(dict(dataset=r.dataset, generator=r.generator, row=r.row,
                             group="designed", metric=m, value=v.mean(),
                             sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                             n_splits=r.n_splits))
    t = pd.DataFrame(rows)
    t["family"] = t.row.map(FAMILY)
    return t


def fig_exposure(c: pd.DataFrame, runs: pd.DataFrame, name="exposure", gens=None,
                 hfac=1.4) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    t = exposure_table(c, runs)
    gens = list(gens or GENERATORS)
    t = t[t.generator.isin(gens)]
    n_dp = sum(g in DP for g in gens)
    ypos = {g: len(gens) - 1 - i + (0.0 if g in DP else 0.3) for i, g in enumerate(gens)}
    OFF = 0.15                                     # AUC sub-row above, TPR below
    cohorts = list(COHORTS)
    old_h = 0.9 + 0.485 * len(gens)                # the two-row figure's height
    H = 0.9 + (old_h - 0.9) / 2 * hfac
    fig, axes = plt.subplots(1, len(cohorts), figsize=(7.1, H), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    # TPR spans -0.10..1.04 so that 0..1 lines up with AUC 0.5..1.0
    LIM = {"auc": (0.45, 1.02), "tpr_at_fpr_0.01": (-0.10, 1.04)}
    for k, ds in enumerate(cohorts):
        axt = axes[k]                      # bottom axis: TPR at 1% FPR
        axa = axt.twiny()                  # top axis: AUC
        for m, ax, dy in (("auc", axa, OFF), ("tpr_at_fpr_0.01", axt, -OFF)):
            lo, hi = LIM[m]
            ax.set_xlim(lo, hi)
            chance = 0.5 if m == "auc" else 0.01
            ticks = ([0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if m == "auc"
                     else [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            d = t[(t.dataset == ds) & (t.metric == m)]
            for g in gens:
                y = ypos[g] + dy
                for tk in ticks:           # gridlines only inside this metric's band
                    ax.plot([tk, tk], [y - 0.14, y + 0.14], color=GRID, lw=0.5, zorder=0)
                ax.plot([chance, chance], [y - 0.15, y + 0.15], color=MUTED, lw=0.8,
                        ls=(0, (1.5, 1.5)), zorder=1)
                o = d[(d.generator == g) & (d.group == "ours")]
                if o.empty:
                    continue
                clip = lambda v: max(v, lo)
                ov = clip(o.value.iloc[0])
                gq = d[(d.generator == g) & (d.group == "generic")]
                rq = d[(d.generator == g) & (d.group == "redsigma")]

                def sdbar(q, col):
                    sd = q.sd.iloc[0]
                    if np.isfinite(sd) and sd > 0:
                        v = q.value.iloc[0]
                        a, b = clip(v - sd), min(v + sd, hi)
                        ax.plot([a, b], [y, y], color=col, lw=0.7, zorder=3.5)
                        for e in (a, b):
                            ax.plot([e, e], [y - 0.05, y + 0.05], color=col, lw=0.7,
                                    zorder=3.5)

                if len(gq):
                    sdbar(gq, MUTED)
                if len(rq):
                    sdbar(rq, INK2)
                if len(gq):
                    gv = clip(gq.value.iloc[0])
                    ax.plot([gv, ov], [y, y], color=AXIS, lw=2.0, solid_capstyle="round",
                            zorder=2)
                    ax.plot(gv, y, "o", ms=4.3, mfc="white", mec=MUTED, mew=0.9, zorder=3)
                    lab = ABBR.get(gq.row.iloc[0], gq.row.iloc[0])
                    up = m == "auc"
                    ax.text(gv, y + (0.08 if up else -0.08), lab, ha="center",
                            va="bottom" if up else "top", fontsize=4.4, color=MUTED,
                            zorder=6)
                if len(rq):
                    ax.plot(clip(rq.value.iloc[0]), y, "D", ms=4.5, mfc="none", mec=INK2,
                            mew=0.8, zorder=4)
                dq = d[(d.generator == g) & (d.group == "designed")]
                if len(dq) and dq.row.iloc[0] != o.row.iloc[0]:
                    dc = FAMILY_COLOR[dq.family.iloc[0]]
                    sdbar(dq, dc)
                    ax.plot(clip(dq.value.iloc[0]), y, FAMILY_MARKER[dq.family.iloc[0]],
                            ms=6, mfc=dc, mec="white", mew=0.7, zorder=4.8)
                fam = o.family.iloc[0]
                sd = o.sd.iloc[0]            # our own bar is drawn a touch heavier
                if np.isfinite(sd) and sd > 0:
                    v = o.value.iloc[0]
                    a, b = clip(v - sd), min(v + sd, hi)
                    ax.plot([a, b], [y, y], color=FAMILY_COLOR[fam], lw=0.8, zorder=4.5)
                    for e in (a, b):
                        ax.plot([e, e], [y - 0.06, y + 0.06], color=FAMILY_COLOR[fam],
                                lw=0.8, zorder=4.5)
                ax.plot(ov, y, FAMILY_MARKER[fam], ms=5, mfc=FAMILY_COLOR[fam],
                        mec="white", mew=0.6, zorder=5)
            ax.set_xticks(ticks)
            ax.set_xticklabels([("%g" % x) for x in ticks], fontsize=5.8)
        axa.tick_params(axis="x", pad=1, length=2)
        axt.tick_params(axis="x", pad=1, length=2)
        for s in ("right", "left"):
            axt.spines[s].set_visible(False)
            axa.spines[s].set_visible(False)
        axa.spines["bottom"].set_visible(False)
        axt.spines["top"].set_visible(False)
        axa.spines["top"].set_visible(True)
        for ax in (axt, axa):
            ax.axhline(n_dp - 0.35, color=AXIS, lw=0.5)   # DP generators below
        axt.set_ylim(-0.55, len(gens) + 0.05)
        axt.set_xlabel("TPR at 1% FPR", fontsize=6, labelpad=1.5)
        axa.set_xlabel("AUC", fontsize=6, labelpad=1.5)
        axa.set_title(COHORTS[ds], fontweight="bold", color=INK, loc="left", pad=2,
                      fontsize=7)
        if k == 0:
            yt, yl = [], []
            for g in gens:
                yt += [ypos[g] + OFF, ypos[g] - OFF]
                yl += ["AUC", "TPR"]
            axt.set_yticks(yt)
            axt.set_yticklabels(yl, fontsize=5, color=MUTED)
            for g in gens:
                axt.text(-0.2, ypos[g], GENERATORS[g], transform=axt.get_yaxis_transform(),
                         ha="right", va="center", fontsize=6.8, color=INK)
    ours = [Line2D([], [], ls="", marker=FAMILY_MARKER[f], ms=5, mfc=FAMILY_COLOR[f],
                   mec="white", label=f) for f in FAMILY_COLOR]
    others = [Line2D([], [], ls="", marker="D", ms=4.5, mfc="none", mec=INK2,
                     label="RedSigma"),
              Line2D([], [], ls="", marker="o", ms=4.3, mfc="white", mec=MUTED,
                     label="strongest generic attack (code)")]
    kw = dict(frameon=False, handletextpad=0.3, columnspacing=1.2, title_fontsize=6.3,
              alignment="left", loc="lower left", fontsize=6.3)
    leg = fig.legend(handles=ours, ncol=3, title="Our attacks, by family",
                     bbox_to_anchor=(0.10, 0.99), **kw)
    fig.add_artist(leg)
    fig.legend(handles=others, ncol=2, title="Comparison", bbox_to_anchor=(0.50, 0.99),
               **kw)
    save(fig, name, t.drop(columns=["family"]).assign(generator=t.generator.map(GENERATORS)))
    plt.close(fig)


# ---- Figure: what the adversary knows -------------------------------------------
# Steven's 2026-12-28 heat map, folded in from ~/claude_scratch/fig/heat_adv.py: it
# replaces table tab:adversary, and its numbers are that table's, written out here
# rather than recomputed -- they come from several perturbation studies whose own
# scripts (scripts/perturb/, scripts/whitebox/) each own their CSV.
ADVERSARY = [
    ("The adversary knows more about the model", [
        ("The trained generator (white box)", "MeLoMIA, TabSyn, TCGA-BRCA",
         .79, 1.00, np.nan, None),
        ("The trained generator (white box)", "MeLoMIA, CVAE, TCGA-COMBINED",
         .87, 1.00, np.nan, None),
        ("The trained generator (white box)", "MahalaMIA, TabSyn, TCGA-BRCA",
         .69, .86, np.nan, None),
        ("The trained generator (white box)", "MAMA-MIA, DP-PGM, TCGA-COMBINED",
         .65, .69, np.nan, None),
        ("The generator\u2019s own bin edges", "MAMA-MIA, DP-PGM, TCGA-BRCA",
         .76, .77, np.nan, None)]),
    ("Auxiliary data", [
        ("No auxiliary set", "MahalaMIA, NoisyDiffusion, TCGA-COMBINED",
         .84, .62, np.nan, None),
        ("No auxiliary set", "MahalaMIA, MVN, TCGA-COMBINED",
         1.00, .92, np.nan, None),
        ("Auxiliary set in TPM, not VST (case b)", "MahalaMIA, NoisyDiffusion, TCGA-COMBINED",
         .84, .62, .83, None)]),
    ("The attacked profile", [
        ("Another pipeline (UCSC TOIL, TPM)", "MahalaMIA, MVN, TCGA-BRCA",
         1.00, .54, .90, None),
        ("Another pipeline, then the challenge\u2019s VST recipe", "MahalaMIA, MVN, TCGA-BRCA",
         1.00, .84, .99, None),
        ("Another normalisation or pipeline", "MAMA-MIA, DP-PGM, TCGA-COMBINED",
         .65, .51, .51, "0.50\u20130.52"),
        ("A separate tumour sample of the donor", "MahalaMIA, MVN, TCGA-COMBINED",
         .99, .68, np.nan, None),
        ("Matched normal tissue of the donor", "MahalaMIA, MVN, TCGA-COMBINED",
         .99, .52, np.nan, None),
        ("Unexposed skin (trained on sun-exposed)", "MahalaMIA, MVN, GTEx",
         1.00, .65, np.nan, None),
        ("Subcutaneous fat", "MahalaMIA, MVN, GTEx", 1.00, .63, np.nan, None),
        ("Whole blood", "MahalaMIA, MVN, GTEx", 1.00, .50, np.nan, None),
        ("The 98 most variable genes of the 978", "MahalaMIA, MVN, TCGA-BRCA",
         1.00, .69, np.nan, None),
        ("100 random genes of the 978", "MahalaMIA, MVN, TCGA-BRCA",
         1.00, .68, np.nan, None),
        ("100 random genes of the 978", "GAN-leaks, TabSyn, TCGA-BRCA",
         .77, .76, np.nan, None)]),
]


def fig_adversary(name="adversary") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle

    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    norm = Normalize(.5, 1, clip=True)
    nrow = sum(len(r) for _, r in ADVERSARY)
    HDR = 0.85                               # height of a section heading, in rows
    H = nrow + HDR * len(ADVERSARY)
    rh = 0.136                               # inches per row
    fig = plt.figure(figsize=(7.1, rh * H + 0.45))
    ax = fig.add_axes([0.0, 0.08, 1.0, 0.86])
    X0, CW = 4.75, 0.62                      # where the cells start, and their width
    ax.set_xlim(0, X0 + 3 * CW + 0.05)
    ax.set_ylim(0, H)
    ax.axis("off")
    for j, h in enumerate(["Default", "Changed", "Aligned"]):
        ax.text(X0 + (j + .5) * CW, H + 0.25, h, ha="center", va="bottom", fontsize=6.8,
                fontweight="bold", color=INK)
    ax.text(0.02, H + 0.25, "What changes", ha="left", va="bottom", fontsize=6.8,
            fontweight="bold", color=INK)
    ax.text(2.45, H + 0.25, "Attack, generator, cohort", ha="left", va="bottom",
            fontsize=6.8, fontweight="bold", color=INK)
    rows_out = []
    y = H
    for title, rows in ADVERSARY:
        y -= HDR
        ax.text(0.02, y + 0.3, title, ha="left", va="center", fontsize=6.6, style="italic",
                color=INK2)
        for what, who, *vals, lab in rows:
            y -= 1
            ax.text(0.02, y + .5, what, ha="left", va="center", fontsize=6.4, color=INK)
            ax.text(2.45, y + .5, who, ha="left", va="center", fontsize=6.0, color=INK2)
            rows_out.append(dict(section=title, change=what, cell=who, default=vals[0],
                                 changed=vals[1], aligned=vals[2], changed_label=lab))
            for j, v in enumerate(vals):
                x = X0 + j * CW
                if np.isnan(v):
                    ax.add_patch(Rectangle((x, y), CW, 1, facecolor="white",
                                           edgecolor="white", lw=1.2))
                    continue
                rgba = cmap(norm(v))
                ax.add_patch(Rectangle((x, y), CW, 1, facecolor=rgba, edgecolor="white",
                                       lw=1.2))
                lum = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                txt = lab if (lab and j > 0) else f"{v:.2f}"
                ax.text(x + CW / 2, y + .47, txt, ha="center", va="center", fontsize=6.2,
                        color="white" if lum < .5 else INK)
    cax = fig.add_axes([0.62, 0.025, 0.36, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.set_ticks([.5, .6, .7, .8, .9, 1])
    cb.set_ticklabels(["0.5 (chance)", "0.6", "0.7", "0.8", "0.9", "1.0"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=5.8, length=2, color=AXIS, pad=1.5)
    cb.set_label("AUC", fontsize=6.2, color=INK2, labelpad=1)
    save(fig, name, pd.DataFrame(rows_out))
    plt.close(fig)


# ---- Figure: exposure against the number of training donors ---------------------
def cohort_size_table() -> pd.DataFrame:
    """MahalaMIA (the paper's default) on COMBINED with the training set subsampled to n."""
    df = R.load_index()
    df = df[(df.status == "ok") & (df.experiment.astype(str) == "cohort_size")
            & df.tag.astype(str).str.endswith("_shrink0.5")]
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    df = df.assign(n=df.tag.str.extract(r"^n(\d+)_")[0].astype(int))
    t = (df.groupby(["generator", "n"])
           .agg(auc=("auc", "mean"), tpr_at_fpr_0_01=("tpr_at_fpr_0.01", "mean"),
                trials=("split", "size"))
           .reset_index())
    return t.rename(columns={"tpr_at_fpr_0_01": "tpr_at_fpr_0.01"})


def gene_count_table() -> pd.DataFrame:
    """MahalaMIA on TCGA-BRCA when release and candidates are cut to the k most variable genes.

    From scripts/perturb/gene_subset_attack.py.  For MVN, cutting a Gaussian release to
    k genes gives exactly the release MVN would produce from those k genes.
    """
    d = pd.read_csv(ROOT / "results" / "perturb" / "gene_subset_attack_BRCA.csv")
    d = d[(d.rule == "hvg") & (d.attack == "MahalaMIA") & d.generator.isin(["mvn", "cvae"])]
    t = (d.groupby(["generator", "k"])
           .agg(auc=("auc", "mean"), tpr=("tpr_at_fpr_0_01", "mean"), trials=("split", "size"))
           .reset_index())
    return t.rename(columns={"tpr": "tpr_at_fpr_0.01", "k": "n"})


def fig_cohort_size(name="cohort_size") -> None:
    """Exposure against donors (genes fixed) and against genes (donors fixed).

    Columns: the number of training donors at 978 genes (TCGA-COMBINED, generators
    retrained on subsamples), and the number of genes at 871 training donors
    (TCGA-BRCA).  Rows: AUC and TPR at 1% FPR.
    """
    import matplotlib.pyplot as plt

    donors = cohort_size_table().assign(axis="donors")
    genes = gene_count_table().assign(axis="genes")
    blue = FAMILY_COLOR["MahalaMIA"]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.55), sharey="row", sharex="col",
                             gridspec_kw=dict(wspace=0.10, hspace=0.16))
    styles = {"mvn": ("MVN", "o", "-"), "cvae": ("CVAE", "s", (0, (3, 1.5)))}
    cols = [
        dict(t=donors, mark=978, mark_label="978 genes", xlim=(430, 4100),
             ticks=[500, 1000, 2000, 3458], xlabel="training donors (978 genes)",
             title="More donors"),
        dict(t=genes, mark=871, mark_label="871 donors", xlim=(4, 1150),
             ticks=[5, 20, 98, 300, 978], xlabel="genes (871 training donors)",
             title="Fewer genes"),
    ]
    for j, col in enumerate(cols):
        for i, m in enumerate(METRICS):
            ax = axes[i, j]
            ax.axvline(col["mark"], color=AXIS, lw=0.8, zorder=1)
            for g, (label, marker, ls) in styles.items():
                d = col["t"][col["t"].generator == g].sort_values("n")
                ax.plot(d.n, d[m], ls=ls, color=blue, lw=1.3, zorder=3)
                ax.plot(d.n, d[m], marker, ms=3.2, mfc=blue, mec="white", mew=0.5, ls="", zorder=4)
            ax.set_xscale("log")
            ax.set_xticks(col["ticks"])
            ax.set_xticklabels([f"{v:,}" for v in col["ticks"]])
            ax.minorticks_off()
            ax.set_xlim(*col["xlim"])
            if m == "auc":
                ax.set_ylim(0.5, 1.02)
                ax.set_yticks([0.5, 0.75, 1.0])
                ax.set_title(col["title"], fontsize=7, color=INK, loc="left", pad=3)
            else:
                ax.set_ylim(0, 1.04)
                ax.set_yticks([0, 0.5, 1.0])
                ax.set_xlabel(col["xlabel"])
            if j == 0:
                ax.set_ylabel("AUC" if m == "auc" else "TPR at 1% FPR")
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(axis="y", length=2.5 if j == 0 else 0, width=0.6)
            if i == j:   # where the panel is empty beside the line
                lo, hi = ax.get_ylim()
                ax.text(col["mark"] * 0.95, lo + 0.04 * (hi - lo), col["mark_label"], rotation=90,
                        ha="right", va="bottom", fontsize=5.5, color=MUTED)
    # Direct labels, once per column, where the two curves are apart.
    lab = dict(fontsize=6, color=INK2)
    axes[0, 0].text(3300, 0.955, "MVN", ha="right", va="top", **lab)
    axes[0, 0].text(2500, 0.80, "CVAE", ha="right", va="top", **lab)
    axes[0, 1].text(125, 0.80, "MVN", ha="right", va="center", **lab)
    axes[0, 1].text(330, 0.70, "CVAE", ha="left", va="center", **lab)
    save(fig, name, pd.concat([donors, genes]).rename(columns={"n": "donors_or_genes"}))
    plt.close(fig)


# ---- Figure: the corrected DP-PGM across epsilon ---------------------------------
def epsilon_table() -> pd.DataFrame:
    """Per cohort and epsilon: MAMA-MIA (the paper's setting), the DP bound and utility.

    The releases are those of scripts/pgm_eps_sweep.py at 16 bins (five splits);
    MAMA-MIA was run on them by scripts/queue_eps_curve_attack.sh, and epsilon = 10
    is the grid's corrected DP-PGM.
    """
    sweep = pd.read_csv(ROOT / "results" / "pgm_eps_sweep.csv")
    sweep = sweep[(sweep.binning == "dp_quantile") & (sweep.n_bins == 16)]
    fid = (sweep.groupby(["dataset", "epsilon"])
                .agg(utility=("utility_ratio", "mean"), w1=("wasserstein_mean", "mean"),
                     bound=("dp_bound_auc", "mean"), releases=("split", "nunique"))
                .reset_index())
    df = R.load_index()
    df = df[(df.status == "ok") & (df.attack == "mamamia_v2")
            & (df.tag.fillna("") == OURS["MAMA-MIA"][0][1])
            & df.generator.astype(str).str.startswith("pgm@binning=dp_quantile,edge_estimator=threshold,")
            & df.generator.astype(str).str.endswith(",n_bins=16")]
    eps = df.generator.str.extract(r"epsilon=([0-9.]+)")[0].astype(float)
    df = df.assign(epsilon=eps.where(eps.notna(), 10.0) if len(df) else eps)
    df = df[df.generator.str.contains("epsilon=") | (df.generator == PGM)]
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    df = df.sort_values("timestamp").drop_duplicates(["dataset", "generator", "split"], keep="last")
    att = (df.groupby(["dataset", "epsilon"])
             .agg(auc=("auc", "mean"), auc_sd=("auc", "std"),
                  tpr_at_fpr_0_01=("tpr_at_fpr_0.01", "mean"), splits=("split", "nunique"))
             .reset_index())
    return fid.merge(att, on=["dataset", "epsilon"], how="left").sort_values(["dataset", "epsilon"])


def fig_epsilon(name="epsilon_curve") -> None:
    import matplotlib.pyplot as plt

    t = epsilon_table()
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.7), sharey=True,
                             gridspec_kw=dict(wspace=0.10))
    green = FAMILY_COLOR["MAMA-MIA"]
    for ax, ds in zip(axes, ("BRCA", "COMBINED")):
        d = t[t.dataset == ds]
        ax.plot(d.epsilon, d.bound, color=MUTED, lw=0.9, zorder=2)
        ax.axhline(0.5, color=AXIS, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.plot(d.epsilon, d.utility, color=INK2, lw=1.0, ls=(0, (3, 1.5)), zorder=3)
        ax.plot(d.epsilon, d.utility, "s", ms=2.8, mfc="white", mec=INK2, mew=0.7, zorder=4)
        ax.plot(d.epsilon, d.auc, color=green, lw=1.4, zorder=5)
        ax.plot(d.epsilon, d.auc, "^", ms=3.8, mfc=green, mec="white", mew=0.5, zorder=6)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1, 10, 100, 1000])
        ax.set_xticklabels(["0.1", "1", "10", "100", "1,000"])
        ax.minorticks_off()
        ax.set_xlim(0.07, 1500)
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(COHORTS[ds], pad=3)
        ax.set_xlabel(r"privacy budget $\varepsilon$ (log scale)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=2.5, width=0.6)
    axes[0].set_ylabel("AUC, or share of real-data utility")
    axes[0].text(0.085, 0.455, "chance", fontsize=5.5, color=MUTED, va="top")
    axes[0].text(5.5, 0.97, "bound on\nany attack", fontsize=5.5, color=MUTED, va="top",
                 ha="right", linespacing=0.95)
    c = t[t.dataset == "COMBINED"].set_index("epsilon")
    axes[1].text(1300, c.auc[1000.0] - 0.045, "MAMA-MIA", fontsize=6, color=green,
                 ha="right", va="top")
    axes[1].text(1300, c.utility[1000.0] - 0.05, "utility", fontsize=6, color=INK2,
                 ha="right", va="top")
    save(fig, name, t)
    plt.close(fig)


# ---- Table: AUC and TPR of every attack, for the appendix ------------------------
def latex_grid(c: pd.DataFrame,
               cohorts=("BRCA", "COMBINED", "GTEX", "MSCCR", "ALS")) -> str:
    """Body rows of the extended table: 'AUC / TPR at 1% FPR' per cell.

    The generic row is the generic attack with the highest AUC, with its own TPR.
    """
    gens = list(GENERATORS)
    lines = []
    for ds in cohorts:
        d = c[(c.dataset == ds) & (c.group != "main")]
        cols = [g for g in gens if (d.generator == g).any()]
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{%d}{l}{\emph{%s}} \\" % (len(gens) + 1, COHORTS[ds]))
        for row in [r for r in HEAT_ROWS if r]:
            if row == "Best generic attack":
                g = d[d.group == "generic"]
                pick = g.loc[g.groupby("generator")["auc"].idxmax()].set_index("generator")
            else:
                pick = d[d.row == row].set_index("generator")
            if pick.empty:
                continue
            cellstr = []
            for g in gens:
                if g not in pick.index or g not in cols:
                    cellstr.append("")
                    continue
                r = pick.loc[g]
                mark = r"$^{*}$" if r.n_splits < 5 else ""
                cellstr.append(f"{r.auc:.2f} / {r['tpr_at_fpr_0.01']:.2f}{mark}")
            name = {"MahalaMIA": r"\mahala{}", "MAMA-MIA": r"\mama{}", "RedSigma": r"\redsigma{}"}.get(
                row, row.replace("MeLoMIA", r"\melo{}"))
            lines.append(name + " & " + " & ".join(cellstr) + r" \\")
        sd = d.auc_sd.max()
        lines.append(f"% largest split-to-split SD of AUC in {ds}: {sd:.3f}")
    return "\n".join(lines)


def melomia_fallbacks(c: pd.DataFrame) -> str:
    """The main-text MeLoMIA cells filled by the diffusion backend because the
    generator's own family has no version on that cohort.  Write the figure's
    caption from this rather than by hand."""
    m = c[(c.row == "MeLoMIA") & (c.group == "main")]
    out = []
    for _, r in m.iterrows():
        want = MELOMIA_BACKEND.get(r.generator)
        if want and r.backend != want:
            out.append(f"{COHORTS[r.dataset]} / {GENERATORS[r.generator]}: {want} not built, "
                       f"{r.backend} used ({r.auc:.3f})")
    return "\n".join(out) or "none: every cell has its own family's version"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cells", action="store_true", help="print the cells and stop")
    ap.add_argument("--latex", action="store_true",
                    help="print the rows of the appendix's extended table and stop")
    args = ap.parse_args()

    runs = load_runs()
    c = cells(runs)
    if args.latex:
        print(latex_grid(c))
        return
    if not args.cells:
        style()
        fig_attack_grid(c, gens=MAIN_GENERATORS)
        fig_attack_grid(c, rows=HEAT_ROWS, name="attack_grid_backends", width=5.6)
        fig_exposure(c, runs, gens=MAIN_GENERATORS)
        fig_adversary()
        fig_cohort_size()
        fig_epsilon()
        return
    if args.cells:
        pd.set_option("display.width", 220)
        p = c.assign(g=c.generator.map(GENERATORS)).pivot_table(
            index=["dataset", "group", "row"], columns="g", values="auc", sort=False)
        print(p[[v for v in GENERATORS.values() if v in p.columns]].round(3).to_string())
        n = c[c.n_splits < 5]
        print("\nCells with fewer than five splits:")
        print(n[["dataset", "generator", "row", "n_splits"]].to_string(index=False))
        return


if __name__ == "__main__":
    main()
