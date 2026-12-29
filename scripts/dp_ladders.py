#!/usr/bin/env python
"""Both DP mechanisms on one epsilon ladder, and the privacy-utility frontier.

    python scripts/dp_ladders.py            # table, markdown and both figures
    python scripts/dp_ladders.py --table    # table and markdown only

Steven's note (2026-12-28): the DP section should be about DP noise in bulk
RNA-seq, not about private-PGM.  So the paper compares two mechanism families
on the same epsilon ladder and the same five cohorts:

  DP-PGM    noisy marginals.  `scripts/pgm_eps_sweep.py` writes one row per
            (cohort, epsilon, split) to results/pgm_eps_sweep.csv, with the
            attacks and the fidelity metrics side by side.
  DP-CVAE   DP-SGD, end to end private (public scaling bounds, private label
            histogram).  `configs/experiments/dpcvae_eps_*.yaml` put its runs
            in results/index.csv and `scripts/eval_fidelity.py` its fidelity
            in results/fidelity.csv.

The two are read into one shape here: for each (mechanism, cohort, epsilon),
the strongest attack's AUC and which attack it was, the release's utility, and
the zCDP bound on any attack's AUC.

Writes results/dp_ladders.csv, results/DP_LADDERS.md, and the figures
paper/Fig/dp_epsilon_both.{pdf,png} (AUC and utility against epsilon) and
paper/Fig/dp_frontier.{pdf,png} (AUC against utility, epsilon along the curve).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paper_figures as PF  # noqa: E402

SWEEP = ROOT / "results" / "pgm_eps_sweep.csv"
INDEX = ROOT / "results" / "index.csv"
FIDELITY = ROOT / "results" / "fidelity.csv"
OUT_CSV = ROOT / "results" / "dp_ladders.csv"
OUT_MD = ROOT / "results" / "DP_LADDERS.md"

# The paper's DP-PGM column: a DP quantile binning at 16 bins with the
# thresholded edge estimator.  The sweep also holds the non-private binnings,
# which belong to the binning study and not here.
PGM_FILTER = dict(binning="dp_quantile", n_bins=16)
PGM_ATTACKS = {"auc_mahalamia": "MahalaMIA", "auc_mamamia": "MAMA-MIA v1",
               "auc_mamamia_v2": "MAMA-MIA"}
UTILITY = ["utility_ratio", "wasserstein_mean", "corr_mae", "discriminator_auc"]
MECH = {"pgm": "DP-PGM (noisy marginals)", "dpcvae": "DP-CVAE (DP-SGD)"}
# Experiment H: perturbing a finished release instead of the fit (no accounting).
# One series per (base generator, perturbation), keyed by its own level, not by
# epsilon -- so these belong on the frontier, where the x axis is utility, and
# not on the figure against epsilon.
ADHOC = {"gaussian": "post-hoc Gaussian noise", "shuffle": "per-gene row shuffle",
         "knn": "k-NN averaging"}


# MAMA-MIA v2 is the strongest attack on DP-PGM, and on TCGA-BRCA and
# TCGA-COMBINED it is missing from the sweep's own CSV: those two ladders were
# run before v2 existed, and their grids still define only v1.  Re-running the
# sweep there would refit most of the ladder, because the earlier driver named
# its targets `epsilon=1000.0` where the sweep names them `epsilon=1000`, so
# more than half the fits would be rebuilt from scratch for an attack that has
# already been run.  The runs exist in results/index.csv at five splits with
# the paper's settings, so they are read from there instead.
PAPER_PGM = "pgm@binning=dp_quantile,edge_estimator=threshold"
PAPER_TAG = "cl-public_ed-auto_cc"


def v2_from_index() -> pd.DataFrame:
    """MAMA-MIA v2 against the paper's DP-PGM at each epsilon, from the run index."""
    d = pd.read_csv(INDEX, low_memory=False)
    g = d.generator.astype(str)
    d = d[(d.attack.astype(str) == "mamamia_v2") & (d.tag.astype(str) == PAPER_TAG)
          & g.str.startswith(PAPER_PGM) & g.str.contains("n_bins=16")]
    eps = d.generator.str.extract(r"epsilon=([0-9.]+)")[0]
    # the canonical target carries no epsilon in its name: it is the default, 10
    d = d.assign(epsilon=pd.to_numeric(eps, errors="coerce").fillna(10.0),
                 auc=pd.to_numeric(d.auc, errors="coerce"))
    return (d.groupby(["dataset", "epsilon"]).auc.mean()
            .rename("v2_index").reset_index())


def pgm_ladder() -> pd.DataFrame:
    d = pd.read_csv(SWEEP, low_memory=False)
    for k, v in PGM_FILTER.items():
        d = d[d[k] == v]
    cols = list(PGM_ATTACKS) + UTILITY + ["dp_bound_auc", "ceiling_auc"]
    for c in cols:
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    g = d.groupby(["dataset", "epsilon"])
    out = g[cols].mean()
    out["n_splits"] = g.size()
    out = out.reset_index()
    idx = v2_from_index()
    out = out.merge(idx, on=["dataset", "epsilon"], how="left")
    out["auc_mamamia_v2"] = out.auc_mamamia_v2.fillna(out.v2_index)
    out = out.drop(columns=["v2_index"]).set_index(["dataset", "epsilon"])
    out["auc_best"] = out[list(PGM_ATTACKS)].max(axis=1)
    out["attack_best"] = out[list(PGM_ATTACKS)].idxmax(axis=1).map(PGM_ATTACKS)
    out = out.rename(columns={k: v for k, v in PGM_ATTACKS.items()})
    return out.reset_index().assign(mechanism="pgm")


def dpcvae_ladder() -> pd.DataFrame:
    d = pd.read_csv(INDEX, low_memory=False)
    # The 2026-10 BRCA probe used the plain dpcvae@epsilon=1000, whose scaler
    # and label counts are released in the clear.  The ladder is the end-to-end
    # private variant only, so the two are not mixed.
    # The clipping arms carry max_grad_norm in the name and share an epsilon
    # with the canonical rung, so they would collapse into one cell here; they
    # get their own table (`clip_table`).  The ladder is the shipped clip, 0.1.
    d = d[d.generator.astype(str).str.startswith("dpcvae@epsilon=")
          & d.generator.astype(str).str.contains("private_labels=True")
          & ~d.generator.astype(str).str.contains("max_grad_norm")]
    if d.empty:
        return pd.DataFrame()
    d = d.assign(epsilon=d.generator.str.extract(r"epsilon=([0-9.]+)")[0].astype(float),
                 auc=pd.to_numeric(d.auc, errors="coerce"))
    # one mean per attack label, then the strongest attack of the cohort/epsilon
    lab = d.attack.where(d.attack != "generic", "generic " + d.tag.astype(str))
    per = (d.assign(label=lab).groupby(["dataset", "epsilon", "label"])
           .agg(auc=("auc", "mean"), n_splits=("auc", "size")).reset_index())
    i = per.groupby(["dataset", "epsilon"]).auc.idxmax()
    best = (per.loc[i].rename(columns={"auc": "auc_best", "label": "attack_best"})
            .set_index(["dataset", "epsilon"]))
    named = (per[per.label.isin(["mahalamia", "mamamia_v2"])]
             .pivot_table(index=["dataset", "epsilon"], columns="label", values="auc")
             .rename(columns={"mahalamia": "MahalaMIA", "mamamia_v2": "MAMA-MIA"}))
    f = pd.read_csv(FIDELITY, low_memory=False)
    f = f[f.generator.astype(str).str.startswith("dpcvae@epsilon=")
          & f.generator.astype(str).str.contains("private_labels=True")
          & ~f.generator.astype(str).str.contains("max_grad_norm")]
    if len(f):
        f = f.assign(epsilon=f.generator.str.extract(r"epsilon=([0-9.]+)")[0].astype(float))
        f = f.groupby(["dataset", "epsilon"])[UTILITY].mean()
    else:
        f = pd.DataFrame(columns=UTILITY)
    out = best.join(named, how="left").join(f, how="left").reset_index()
    # the same zCDP bound the PGM ladder reports, read off that table by epsilon
    pgm = pd.read_csv(SWEEP, low_memory=False).groupby("epsilon").dp_bound_auc.first()
    out["dp_bound_auc"] = out.epsilon.map(pgm)
    return out.assign(mechanism="dpcvae")


def adhoc_ladder() -> pd.DataFrame:
    """Post-hoc perturbations of a finished release (scripts/adhoc_noise.py)."""
    d = pd.read_csv(INDEX, low_memory=False)
    g = d.generator.astype(str)
    d = d[g.str.contains("@release_noise=")]
    if d.empty:
        return pd.DataFrame()
    parts = g.str.extract(r"^([a-z]+)@release_noise=([a-z]+):([0-9.]+)")
    d = d.assign(base=parts[0], mode=parts[1], level=parts[2].astype(float),
                 auc=pd.to_numeric(d.auc, errors="coerce"))
    lab = d.attack.where(d.attack != "generic", "generic " + d.tag.astype(str))
    key = ["dataset", "base", "mode", "level"]
    per = (d.assign(label=lab).groupby(key + ["label"])
           .agg(auc=("auc", "mean"), n_splits=("auc", "size")).reset_index())
    i = per.groupby(key).auc.idxmax()
    best = per.loc[i].rename(columns={"auc": "auc_best", "label": "attack_best"})
    f = pd.read_csv(FIDELITY, low_memory=False)
    fg = f.generator.astype(str)
    f = f[fg.str.contains("@release_noise=")]
    if len(f):
        fp = fg[f.index].str.extract(r"^([a-z]+)@release_noise=([a-z]+):([0-9.]+)")
        f = f.assign(base=fp[0], mode=fp[1], level=fp[2].astype(float))
        f = f.groupby(key)[UTILITY].mean().reset_index()
        best = best.merge(f, on=key, how="left")
    return best.assign(mechanism="adhoc:" + best.base + ":" + best["mode"])


def ladders() -> pd.DataFrame:
    parts = [p for p in (pgm_ladder(), dpcvae_ladder(), adhoc_ladder()) if len(p)]
    d = pd.concat(parts, ignore_index=True)
    cols = ["mechanism", "dataset", "epsilon", "base", "mode", "level",
            "n_splits", "auc_best", "attack_best",
            "MahalaMIA", "MAMA-MIA", "MAMA-MIA v1"] + UTILITY + ["dp_bound_auc",
                                                                 "ceiling_auc"]
    for c in cols:
        if c not in d:
            d[c] = np.nan
    order = {k: i for i, k in enumerate(PF.COHORTS)}
    d = d[cols].sort_values(["mechanism", "dataset", "epsilon"],
                            key=lambda s: s.map(order) if s.name == "dataset" else s)
    return d.reset_index(drop=True)


def markdown(d: pd.DataFrame) -> str:
    L = ["# Two DP mechanisms on one epsilon ladder", "",
         "Written by `scripts/dp_ladders.py`; see its docstring for where each",
         "number comes from.  AUC is the strongest attack of the suite that was",
         "run on that mechanism, averaged over splits; utility is the TSTR macro",
         "F1 of the release divided by the same classifier's score on real data.",
         ""]
    for mech, sub in d.groupby("mechanism", sort=False):
        if mech not in MECH:
            continue
        L += [f"## {MECH[mech]}", ""]
        for ds, s in sub.groupby("dataset", sort=False):
            L += [f"### {PF.COHORTS.get(ds, ds)}", "",
                  "| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |",
                  "|---|---|---|---|---|---|---|"]
            for _, r in s.iterrows():
                f = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
                L.append(f"| {r.epsilon:g} | {r.attack_best} | {f(r.auc_best)} "
                         f"| {f(r.utility_ratio)} | {f(r.wasserstein_mean)} "
                         f"| {f(r.corr_mae)} | {f(r.dp_bound_auc)} |")
            L.append("")
    a = d[d.mechanism.str.startswith("adhoc:")]
    if len(a):
        L += ["## Post-hoc perturbation of a finished release (no accounting)", "",
              "The same attacks and the same fidelity metrics, on a release that was",
              "perturbed after the fact rather than fitted privately.", ""]
        for (ds, base, mode), s_ in a.groupby(["dataset", "base", "mode"], sort=False):
            L += [f"### {PF.COHORTS.get(ds, ds)}, {base}, {ADHOC.get(mode, mode)}", "",
                  "| level | strongest attack | AUC | utility | W1 | corr MAE |",
                  "|---|---|---|---|---|---|"]
            for _, r in s_.sort_values("level").iterrows():
                f = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
                L.append(f"| {r.level:g} | {r.attack_best} | {f(r.auc_best)} "
                         f"| {f(r.utility_ratio)} | {f(r.wasserstein_mean)} "
                         f"| {f(r.corr_mae)} |")
            L.append("")
    return "\n".join(L)


CLIP_CSV = ROOT / "results" / "dpcvae_clip.csv"


def clip_table() -> pd.DataFrame:
    """The DP-CVAE arms that vary the per-sample gradient clip at a fixed epsilon.

    The clip does not enter the accounting: in DP-SGD the L2 sensitivity of the
    gradient sum IS the clip C, because one sample can move that sum by at most
    C, and the mechanism adds noise of scale sigma*C.  What the accountant sees
    is the ratio, sigma, so Opacus calibrates sigma from (epsilon, delta,
    sample rate, epochs) and takes no clip argument at all.  Every arm here
    spends exactly the epsilon in its name; `report()` records what was spent.

    So this is not a privacy axis.  It is the bias-versus-noise trade inside one
    fixed budget: a small C biases every per-sample gradient toward the clipping
    direction, a large C leaves the gradients alone but multiplies the absolute
    noise by the same factor.
    """
    pat = r"^dpcvae@epsilon=(\d+),max_grad_norm=([0-9.]+)"
    d = pd.read_csv(INDEX, low_memory=False)
    d = d[d.generator.astype(str).str.match(pat)
          & d.generator.astype(str).str.contains("private_labels=True")]
    if d.empty:
        return pd.DataFrame()
    ex = d.generator.astype(str).str.extract(pat)
    d = d.assign(epsilon=ex[0].astype(float), clip=ex[1].astype(float),
                 auc=pd.to_numeric(d.auc, errors="coerce"))
    lab = d.attack.where(d.attack != "generic", "generic " + d.tag.astype(str))
    per = (d.assign(label=lab).groupby(["dataset", "epsilon", "clip", "label"])
           .agg(auc=("auc", "mean"), n_splits=("auc", "size")).reset_index())
    i = per.groupby(["dataset", "epsilon", "clip"]).auc.idxmax()
    best = (per.loc[i].rename(columns={"auc": "auc_best", "label": "attack_best"})
            .set_index(["dataset", "epsilon", "clip"]))
    f = pd.read_csv(FIDELITY, low_memory=False)
    f = f[f.generator.astype(str).str.match(pat)
          & f.generator.astype(str).str.contains("private_labels=True")]
    if len(f):
        exf = f.generator.astype(str).str.extract(pat)
        f = f.assign(epsilon=exf[0].astype(float), clip=exf[1].astype(float))
        fu = f.groupby(["dataset", "epsilon", "clip"])[UTILITY].mean()
        best = best.join(fu)
    # the shipped clip, 0.1, is the ladder's own row -- carried in for contrast
    base = dpcvae_ladder()
    if len(base):
        b = base.set_index(["dataset", "epsilon"])
        rows = []
        for (ds, eps), r in b.iterrows():
            if (ds, eps) in {(a, e) for a, e, _ in best.index}:
                rows.append(dict(dataset=ds, epsilon=eps, clip=0.1,
                                 attack_best=r.attack_best, auc_best=r.auc_best,
                                 n_splits=r.get("n_splits"),
                                 **{k: r.get(k) for k in UTILITY}))
        if rows:
            best = pd.concat([best.reset_index(), pd.DataFrame(rows)],
                             ignore_index=True).set_index(["dataset", "epsilon", "clip"])
    return best.reset_index().sort_values(["dataset", "epsilon", "clip"])


def clip_markdown(c: pd.DataFrame) -> str:
    L = ["", "## The per-sample gradient clip, at a fixed and fully accounted epsilon", "",
         "The clip is free in epsilon -- sensitivity and noise scale together, so",
         "Opacus calibrates sigma from (epsilon, delta, sample rate, epochs) and",
         "never sees the clip.  Each arm below spends the epsilon in its name.",
         "This is the bias-versus-noise trade inside one budget, not a privacy axis.",
         ""]
    for ds, s in c.groupby("dataset", sort=False):
        for eps, t in s.groupby("epsilon", sort=False):
            L += [f"### {PF.COHORTS.get(ds, ds)}, epsilon = {eps:g}", "",
                  "| clip | strongest attack | AUC | utility | W1 | corr MAE |",
                  "|---|---|---|---|---|---|"]
            for _, r in t.sort_values("clip").iterrows():
                f = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
                L.append(f"| {r['clip']:g} | {r.attack_best} | {f(r.auc_best)} "
                         f"| {f(r.utility_ratio)} | {f(r.wasserstein_mean)} "
                         f"| {f(r.corr_mae)} |")
            L.append("")
    return "\n".join(L)


COLOR = {"pgm": "#2a78d6", "dpcvae": "#eb6834"}
MARKER = {"pgm": "o", "dpcvae": "s"}
# the ad-hoc series, one colour per perturbation and one dash pattern per base
ADHOC_COLOR = {"gaussian": "#1baf7a", "shuffle": "#8a5bd6", "knn": "#b58a00"}
ADHOC_DASH = {"mvn": (0, (4, 1.5)), "cvae": (0, (1.5, 1.5)), "tabsyn": (0, (5, 1, 1, 1))}


def adhoc_style(mech: str) -> dict:
    _, base, mode = mech.split(":")
    return dict(color=ADHOC_COLOR.get(mode, PF.MUTED), ls=ADHOC_DASH.get(base, "-"),
                lw=0.9, marker="^" if base == "mvn" else "v", ms=2.4,
                mfc="none", mew=0.7)


def fig_epsilon_both(d: pd.DataFrame, name="dp_epsilon_both") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cohorts = [c for c in PF.COHORTS if c in set(d.dataset)]
    fig, axes = plt.subplots(2, len(cohorts), figsize=(7.1, 3.3), sharex=True,
                             gridspec_kw=dict(hspace=0.25, wspace=0.12))
    axes = np.atleast_2d(axes)
    for k, ds in enumerate(cohorts):
        for r, (col, lo, hi) in enumerate([("auc_best", 0.45, 1.02),
                                           ("utility_ratio", -0.02, 1.05)]):
            ax = axes[r, k]
            for mech, s in d[(d.dataset == ds) & d.mechanism.isin(MECH)].groupby(
                    "mechanism", sort=False):
                s = s.sort_values("epsilon").dropna(subset=[col])
                if s.empty:
                    continue
                ax.plot(s.epsilon, s[col], MARKER[mech] + "-", ms=3, lw=1.1,
                        color=COLOR[mech], mfc=COLOR[mech], mec="white", mew=0.5)
            if r == 0:
                b = d[(d.dataset == ds) & (d.mechanism == "pgm")].sort_values("epsilon")
                ax.plot(b.epsilon, b.dp_bound_auc, ls=(0, (3, 2)), lw=0.8, color=PF.MUTED)
                ax.axhline(0.5, color=PF.MUTED, lw=0.7, ls=(0, (1.5, 1.5)))
                ax.set_title(PF.COHORTS[ds], fontweight="bold", color=PF.INK, loc="left",
                             fontsize=7, pad=2)
            ax.set_xscale("log")
            ax.set_ylim(lo, hi)
            ax.grid(color=PF.GRID, lw=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if k:
                ax.set_yticklabels([])
            if r == 1:
                ax.set_xlabel("privacy budget $\\varepsilon$", fontsize=6)
    axes[0, 0].set_ylabel("AUC, strongest attack", fontsize=6)
    axes[1, 0].set_ylabel("utility (TSTR ratio)", fontsize=6)
    h = [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=3, lw=1.1, label=MECH[m])
         for m in MECH] + [Line2D([], [], ls=(0, (3, 2)), lw=0.8, color=PF.MUTED,
                                  label="zCDP bound on any attack")]
    fig.legend(handles=h, ncol=3, frameon=False, loc="lower left",
               bbox_to_anchor=(0.08, 0.97), fontsize=6.3, handletextpad=0.4)
    PF.save(fig, name, d)
    plt.close(fig)


def fig_frontier(d: pd.DataFrame, name="dp_frontier") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cohorts = [c for c in PF.COHORTS if c in set(d.dataset)]
    fig, axes = plt.subplots(1, len(cohorts), figsize=(7.1, 1.85), sharey=True,
                             gridspec_kw=dict(wspace=0.1))
    axes = np.atleast_1d(axes)
    for k, ds in enumerate(cohorts):
        ax = axes[k]
        for mech, s in d[d.dataset == ds].groupby("mechanism", sort=False):
            key = "epsilon" if mech in MECH else "level"
            s = s.sort_values(key).dropna(subset=["auc_best", "utility_ratio"])
            if s.empty:
                continue
            if mech in MECH:
                ax.plot(s.utility_ratio, s.auc_best, MARKER[mech] + "-", ms=3, lw=1.1,
                        color=COLOR[mech], mfc=COLOR[mech], mec="white", mew=0.5,
                        zorder=4)
                for _, r in s.iterrows():
                    if r.epsilon in (0.1, 1, 10, 100, 1000):
                        ax.annotate(f"{r.epsilon:g}", (r.utility_ratio, r.auc_best),
                                    textcoords="offset points", xytext=(0, 4),
                                    ha="center", fontsize=4.6, color=COLOR[mech])
            else:
                st = adhoc_style(mech)
                ax.plot(s.utility_ratio, s.auc_best, zorder=3, mec=st["color"], **st)
        ax.axhline(0.5, color=PF.MUTED, lw=0.7, ls=(0, (1.5, 1.5)))
        ax.set_xlim(-0.02, 1.05)
        ax.set_ylim(0.45, 1.02)
        ax.grid(color=PF.GRID, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(PF.COHORTS[ds], fontweight="bold", color=PF.INK, loc="left",
                     fontsize=7, pad=2)
        ax.set_xlabel("utility (TSTR ratio)", fontsize=6)
    axes[0].set_ylabel("AUC, strongest attack", fontsize=6)
    h = [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=3, lw=1.1, label=MECH[m])
         for m in MECH]
    seen = sorted({m.split(":")[2] for m in d.mechanism if m.startswith("adhoc:")})
    h += [Line2D([], [], color=ADHOC_COLOR[mo], lw=0.9, label=ADHOC.get(mo, mo))
          for mo in seen]
    bases = sorted({m.split(":")[1] for m in d.mechanism if m.startswith("adhoc:")})
    h += [Line2D([], [], color=PF.MUTED, lw=0.9, ls=ADHOC_DASH.get(b, "-"),
                 marker="^" if b == "mvn" else "v", ms=2.4, mfc="none",
                 label=f"on the {PF.GENERATORS.get(b, b)} release") for b in bases]
    fig.legend(handles=h, ncol=3, frameon=False, loc="lower left",
               bbox_to_anchor=(0.06, 0.99), fontsize=6.0, handletextpad=0.4,
               columnspacing=1.0)
    PF.save(fig, name, d)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", action="store_true", help="skip the figures")
    a = p.parse_args()
    d = ladders()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT_CSV, index=False)
    c = clip_table()
    md = markdown(d)
    if len(c):
        c.to_csv(CLIP_CSV, index=False)
        md += clip_markdown(c)
        print(f"{len(c)} clip rows -> {CLIP_CSV.relative_to(ROOT)}")
    OUT_MD.write_text(md + "\n")
    print(f"{len(d)} rows -> {OUT_CSV.relative_to(ROOT)}, {OUT_MD.relative_to(ROOT)}")
    print(d[["mechanism", "dataset", "epsilon", "auc_best", "attack_best",
             "utility_ratio"]].to_string(index=False))
    if not a.table:
        PF.style()
        fig_epsilon_both(d)
        fig_frontier(d)


if __name__ == "__main__":
    main()
