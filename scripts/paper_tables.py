#!/usr/bin/env python
"""LaTeX rows for the paper's tables, from the result files.

    python scripts/paper_tables.py            # every table
    python scripts/paper_tables.py quality bio

Each function prints the body rows of one table of current_draft/main.tex or
supplement.tex.  MahalaMIA numbers are the paper's default attack
(configs/experiments/paper_grid_*.yaml; the `_default` outputs of
scripts/perturb/).  The extended attack grid is `paper_figures.py --latex`
and the MahalaMIA ablation is `mahalamia_ablation.py --latex`.

  quality     fidelity, utility, biological plausibility and exposure (main text)
  quality_all the same for the three cohorts (supplement)
  bio         differential expression and co-expression at both thresholds (supplement)
  aux         auxiliary data that does not match the release
  candidates  the attacked profiles in another representation
  genes       fewer genes
  donor       a second sample of a training donor (TCGA)
  tissue      another tissue of a training donor (GTEx)
  epsilon     the corrected DP-PGM across epsilon
  preprocess  the generator's normalisation: fidelity beside attack success
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "results"
TABSYN = ("tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,"
          "preprocess=clip:0.001:0.999+standard")
PGM = "pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"
PGG_ALS = "pgg@bin_mean=corrected"      # ALS only: see mia/generators/pgg.py
GEN = {"mvn": "MVN", "cvae": "CVAE", "nd": "NoisyDiffusion", TABSYN: "TabSyn", "tabpfn": "TabPFN",
       "pgg": "DP-PGM (challenge)", PGG_ALS: "DP-PGM (challenge)", PGM: "DP-PGM"}
DP = {"pgg", PGG_ALS, PGM}
# The attack figures fold ALS's release of the challenge generator into the `pgg`
# column, because it is the same generator with one bug fixed, so a lookup of the
# attacks has to ask for the name that column carries (scripts/paper_figures.py).
EX_ALIAS = {PGG_ALS: "pgg"}
COHORT = {"BRCA": "TCGA-BRCA", "COMBINED": "TCGA-COMBINED", "GTEX": "GTEx",
          "MSCCR": "MSCCR", "ALS": "ALS"}


def f2(v, d=2):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def fidelity() -> pd.DataFrame:
    f = pd.read_csv(RES / "fidelity.csv")
    f = f[f.generator.isin(GEN)].drop_duplicates(["dataset", "generator", "split"], keep="last")
    return f.groupby(["dataset", "generator"]).agg(
        utility=("utility_ratio", "mean"), w1=("wasserstein_mean", "mean"),
        corr=("corr_mae", "mean"), disc=("discriminator_auc", "mean"),
        fid_splits=("split", "nunique"))


def bio(delta_vst=0.5, cutoff=0.5) -> pd.DataFrame:
    """DE recovery and co-expression at the thresholds Hakime asked us to report
    (2026-12): a shift of 0.5 in VST units, Pearson 0.5, both as in the Genome
    Biology paper.  bio(0.0) and bio(cutoff=0.3) give the supplement's rows."""
    b = pd.read_csv(RES / "bio.csv").rename(columns={"lfc": "delta_vst"})
    b = b[(b.delta_vst == delta_vst) & (b.cutoff == cutoff)]
    cols = ["de_tpr", "de_precision", "de_fpr", "coex_recall", "coex_precision",
            "coex_edges_real", "coex_edges_syn", "n"]
    cols += [c for c in ("coex_edges_false", "coex_false_rate") if c in b.columns]
    return b.groupby(["dataset", "generator"])[cols].mean()


def exposure() -> pd.DataFrame:
    """Strongest of our attacks per cohort and generator (AUC and TPR chosen separately).

    Computed from the runs, as the exposure figure is, but for every generator:
    the figure's data file holds only the main-text generators."""
    import paper_figures as PF
    c = PF.cells(PF.load_runs())
    c = c[c.group == "ours"]
    return c.groupby(["dataset", "generator"])[PF.METRICS].max()


def quality(cohorts=("BRCA",), extra=("COMBINED",)) -> None:
    fid, b, ex = fidelity(), bio(), exposure()
    for ds in cohorts:
        print(f"% ---- {COHORT[ds]}: utility, W1, corr. error, discriminator, DE recall / precision, "
              "co-expression recall / precision, attack AUC, TPR at 1% FPR"
              + "".join(f"; {COHORT[x]} utility, attack AUC" for x in extra))
        rule = False
        for g, name in GEN.items():
            gx = EX_ALIAS.get(g, g)
            if (ds, g) not in fid.index or (ds, gx) not in ex.index:
                continue        # not built, or not yet in the paper (PF.NOT_IN_PAPER)
            if g in DP and not rule:      # the private generators go below a rule
                print("  \\midrule")
                rule = True
            r, q, x = fid.loc[(ds, g)], b.loc[(ds, g)], ex.loc[(ds, gx)]
            cells = [name + (STAR if r.fid_splits < 5 else ""), f2(r.utility), f2(r.w1), f2(r["corr"], 3), f2(r.disc),
                     f"{f2(q.de_tpr)} / {f2(q.de_precision)}",
                     f"{f2(q.coex_recall)} / {f2(q.coex_precision)}",
                     f2(x["auc"]), f2(x["tpr_at_fpr_0.01"])]
            for o in extra:
                mark = ""
                if (o, g) in fid.index:
                    if fid.loc[(o, g)].fid_splits < 5:
                        mark = STAR
                    cells += [f2(fid.loc[(o, g)].utility) + mark,
                              f2(ex.loc[(o, EX_ALIAS.get(g, g))]["auc"]) + mark]
                else:
                    cells += ["--", "--"]
            print("  " + " & ".join(cells) + " \\\\")
        if (ds, "real_heldout") not in b.index:
            continue          # cohort not scored yet (new cohort still building)
        q = b.loc[(ds, "real_heldout")]
        print("  \\midrule")
        print("  Real held-out donors & & & & & "
              f"{f2(q.de_tpr)} / {f2(q.de_precision)} & {f2(q.coex_recall)} / {f2(q.coex_precision)}"
              " & & " + "& & " * len(extra) + "\\\\")
        print(f"% splits: " + ", ".join(f"{GEN[g]} {int(fid.loc[(ds, g)].fid_splits)}"
                                        for g in GEN if (ds, g) in fid.index))


def quality_all() -> None:
    for i, ds in enumerate(COHORT):
        if i:                     # a rule between the cohorts' blocks
            print("  \\midrule")
        print(f"  \\multicolumn{{9}}{{l}}{{\\emph{{{COHORT[ds]}}}}} \\\\")
        quality(cohorts=(ds,), extra=())


def bio_table() -> None:
    """The main-text DE and co-expression table, at Hakime's thresholds (2026-12).

    Differential expression at a shift of 0.5 in VST units -- the benchmark calls
    this a log fold change, but the release is VST-transformed, so the threshold
    is a shift in VST units, not a ratio of counts.  Co-expression at Pearson 0.5
    as the headline, with 0.3 beside it, both as in the Genome Biology paper.
    Spurious edges (an edge the real data does not have) are reported next to the
    edge count, because the generator with the best recall is the one that draws
    the most of them.  bio_supplement() has the other thresholds.
    """
    a, s = bio(0.5, 0.5), bio(0.5, 0.3)
    for ds in COHORT:
        if (ds, "real_heldout") not in a.index:
            continue
        print(f"  \\multicolumn{{9}}{{l}}{{\\emph{{{COHORT[ds]}}} "
              f"({a.loc[(ds, 'real_heldout')].coex_edges_real:,.0f} real edges at 0.5, "
              f"{s.loc[(ds, 'real_heldout')].coex_edges_real:,.0f} at 0.3)}} \\\\")
        for g, name in list(GEN.items()) + [("real_heldout", "Real held-out donors")]:
            if (ds, g) not in a.index:
                continue
            x, y = a.loc[(ds, g)], s.loc[(ds, g)]
            nb = pd.read_csv(RES / "bio.csv").query("dataset == @ds and generator == @g").split.nunique()
            star = STAR if g != "real_heldout" and 0 < nb < 5 else ""
            print(f"  {name}{star} & {f2(x.de_tpr)} & {f2(x.de_precision)} & "
                  f"{f2(x.coex_recall)} & {f2(x.coex_precision)} & "
                  f"{x.coex_edges_syn:,.0f} & {x.coex_edges_false:,.0f} & "
                  f"{f2(y.coex_recall)} & {f2(y.coex_precision)} \\\\")
        print("  \\midrule")


def bio_supplement() -> None:
    """The two biological measures at every threshold we scored (supplement).

    Laid out as the tables in current_draft/supplement.tex are: one block per
    cohort, headed by a \\multicolumn row, with the generator in the first column,
    so the thresholds can be column groups.  Differential expression is given at
    every shift in VST units; co-expression at 0.3, 0.5 and 0.7, with the number
    of spurious edges beside each recall and precision, and the real edge count
    of each cutoff in the block's heading.  bio_table() is the main-text version.
    """
    rows = list(GEN.items()) + [("real_heldout", "Real held-out donors")]

    def block(ds, span, heading):
        print(f"  \\multicolumn{{{span}}}{{l}}{{\\emph{{{COHORT[ds]}}}{heading}}} \\\\")

    print("%% ---- DE recovery: recall / precision at each shift in VST units")
    tabs = {d: bio(d, 0.5) for d in (0.0, 0.5, 1.0)}
    for i, ds in enumerate(COHORT):
        if (ds, "real_heldout") not in tabs[0.5].index:
            continue
        if i:
            print("  \\midrule")
        block(ds, 7, "")
        for g, name in rows:
            if (ds, g) not in tabs[0.5].index:
                continue
            cells = [f"{f2(tabs[d].loc[(ds, g)].de_tpr)} & {f2(tabs[d].loc[(ds, g)].de_precision)}"
                     for d in (0.0, 0.5, 1.0)]
            print(f"  {name} & " + " & ".join(cells) + " \\\\")

    print("%% ---- co-expression: recall / precision / spurious edges at each cutoff")
    tabs = {c: bio(0.5, c) for c in (0.3, 0.5, 0.7)}
    for i, ds in enumerate(COHORT):
        if (ds, "real_heldout") not in tabs[0.3].index:
            continue
        if i:
            print("  \\midrule")
        real = ", ".join(f"{tabs[c].loc[(ds, 'real_heldout')].coex_edges_real:,.0f} real edges at {c}"
                         if c == 0.3 else
                         f"{tabs[c].loc[(ds, 'real_heldout')].coex_edges_real:,.0f} at {c}"
                         for c in (0.3, 0.5, 0.7))
        block(ds, 10, f" ({real})")
        for g, name in rows:
            if (ds, g) not in tabs[0.3].index:
                continue
            cells = []
            for c in (0.3, 0.5, 0.7):
                x = tabs[c].loc[(ds, g)]
                cells.append(f"{f2(x.coex_recall)} & {f2(x.coex_precision)} & {x.coex_edges_false:,.0f}")
            print(f"  {name} & " + " & ".join(cells) + " \\\\")


def _mean(csv, where: dict, value="auc"):
    d = pd.read_csv(RES / "perturb" / csv)
    for k, v in where.items():
        d = d[d[k] == v]
    return d.groupby("generator")[value].mean()


def aux() -> None:
    rows = {"COMBINED": [("None", "none"), ("VST (matched)", "ref_vst"), ("TPM", "ref_tpm"),
                         ("TPM, aligned to the release", "ref_tpm_aligned")],
            "BRCA": [("None", "none"), ("GSE58135, TPM", "gse_tpm"),
                     ("GSE58135, VST", "gse_vst_frozen"),
                     ("GSE58135, aligned to the release", "gse_vst_frozen_aligned"),
                     ("TCGA-BRCA non-members (matched)", "tcga_heldout84")]}
    for ds, items in rows.items():
        print(f"% ---- {COHORT[ds]}: MVN, CVAE, ND, TabSyn, TabPFN")
        for label, cond in items:
            m = _mean("aux_mismatch_default.csv", dict(dataset=ds, condition=cond))
            print(f"  {label} & " + " & ".join(f2(m.get(g, np.nan)) + _star("aux_mismatch_default.csv", ds, g, condition=cond)
                                               for g in list(GEN)[:5]) + " \\\\")


STAR = "$^{*}$"   # fewer than five splits so far (TabPFN on TCGA-COMBINED and GTEx is still building)


def _star(file: str, ds: str, g: str, **cond) -> str:
    """STAR when the robustness file holds fewer than five splits for this cohort and generator."""
    d = pd.read_csv(RES / "perturb" / file)
    d = d[(d.dataset == ds) & (d.generator == g)]
    for k, v in cond.items():
        d = d[d[k] == v]
    return STAR if "split" in d and 0 < d.split.nunique() < 5 else ""


def candidates() -> None:
    items = [("VST, as distributed", "vst"), ("GDC TPM", "gdc_log2tpm"),
             ("GDC TPM, aligned", "gdc_log2tpm_aligned"), ("TOIL TPM", "toil_log2tpm"),
             ("TOIL TPM, aligned", "toil_log2tpm_aligned"),
             ("TOIL, adversary's VST", "toil_vst_own"),
             ("TOIL, adversary's VST, aligned", "toil_vst_own_aligned")]
    for ds, ref in (("BRCA", "none"), ("COMBINED", "ref_vst")):
        print(f"  \\multicolumn{{6}}{{l}}{{\\emph{{{COHORT[ds]}}}}} \\\\")
        for label, cond in items:
            c = f"{cond}|{ref}"
            m = _mean("candidate_mismatch_default.csv", dict(dataset=ds, condition=c))
            print(f"  {label} & " + " & ".join(
                f2(m.get(g, np.nan)) + _star("candidate_mismatch_default.csv", ds, g, condition=c)
                for g in list(GEN)[:5]) + " \\\\")
        if ds == "BRCA":
            print("  \\midrule")
    t = _mean("candidate_mismatch_default.csv", dict(dataset="BRCA"), "tpr_at_fpr_0_01")
    d = pd.read_csv(RES / "perturb" / "candidate_mismatch_default.csv")
    d = d[(d.dataset == "BRCA") & (d.generator == "mvn")]
    print("% TPR at 1% FPR, MVN, TCGA-BRCA: "
          + ", ".join(f"{c.split('|')[0]} {v:.2f}" for c, v in
                      d.groupby("condition").tpr_at_fpr_0_01.mean().items()))


def genes() -> None:
    """AUC against the number of genes the adversary holds, for every cohort.

    MahalaMIA against the five non-private generators comes from the paper's
    default sweep; the two rows that come from the earlier sweep of every attack
    (GAN-leaks on TCGA-BRCA, MAMA-MIA v2 against the challenge DP-PGM on
    TCGA-COMBINED) are printed where that sweep has them.
    """
    ks = [10, 100, 400, 800, 978]
    new = pd.read_csv(RES / "perturb" / "gene_subsets_default.csv")
    old = pd.read_csv(RES / "perturb" / "gene_subsets.csv")
    short = {"mvn": "MVN", "cvae": "CVAE", "nd": "ND", TABSYN: "TabSyn", "tabpfn": "TabPFN"}

    def row(d, ds, g, attack):
        d = d[(d.dataset == ds) & (d.generator == g) & (d.attack == attack)
              & d.rule.isin(["random", "all"])]
        m = d.groupby("k").auc.mean()
        return " & ".join(f2(m.get(k, np.nan)) for k in ks)

    extra = {"BRCA": [("GAN-leaks / TabSyn", old, TABSYN, "GAN-leaks")],
             "COMBINED": [("\\mama{} / DP-PGM", old, "pgg", "MAMA-MIA v2")]}
    for i, ds in enumerate(COHORT):
        if i:
            print("  \\midrule")
        print(f"  \\multicolumn{{6}}{{l}}{{\\emph{{{COHORT[ds]}}}}} \\\\")
        for g, name in short.items():
            cells = row(new, ds, g, "MahalaMIA")
            if cells.count("--") == len(ks):
                continue
            star = _star("gene_subsets_default.csv", ds, g)
            print(f"  \\mahala{{}} / {name}{star} & {cells} \\\\")
        for name, src, g, attack in extra.get(ds, []):
            print(f"  {name} & {row(src, ds, g, attack)} \\\\")


def genes_needed() -> None:
    """Genes MahalaMIA needs for a given AUC: random panels, interpolated in log k."""
    for ds in COHORT:
        f = RES / "perturb" / f"gene_subset_attack_{ds}.csv"
        if not f.exists():         # the ten-panel-size sweep is per cohort
            continue
        d = pd.read_csv(f)
        d = d[(d.attack == "MahalaMIA") & (d.rule == "random")]
        print(f"  \\multicolumn{{5}}{{l}}{{\\emph{{{COHORT[ds]}}}}} \\\\")
        for g in ("mvn", "cvae", "nd", "tabsyn", "tabpfn"):
            x = d[d.generator.astype(str).str.startswith(g)]
            if x.empty:
                continue
            m = x.groupby("k").auc.mean()
            ks, a = np.array(m.index, float), m.values
            cells = []
            for thr in (0.6, 0.7, 0.8, 0.9):
                i = int(np.argmax(a >= thr))
                if a[i] < thr:
                    cells.append("--")
                else:
                    k = ks[0] if i == 0 else np.exp(np.interp(thr, [a[i - 1], a[i]], np.log(ks[i - 1:i + 1])))
                    cells.append(f"{k:,.0f}")
            star = STAR if x.split.nunique() < 5 else ""
            name = {"nd": "ND", "tabsyn": "TabSyn", "tabpfn": "TabPFN"}.get(g, g.upper())
            print(f"  {name}{star} & " + " & ".join(cells) + " \\\\")


def donor() -> None:
    new = pd.read_csv(RES / "perturb" / "donor_linked_default.csv")
    # donor_linked.py names the tuned TabSyn without its default preprocess spec; same target
    new["generator"] = new.generator.replace({TABSYN.rsplit(",preprocess=", 1)[0]: TABSYN})
    old = pd.read_csv(RES / "perturb" / "donor_linked.csv")
    mel = pd.read_csv(RES / "perturb" / "donor_linked_melomia.csv")
    sep, nor = "separate tumour sample (other vial or other lesion)", "matched normal"

    def row(d, ds, g, attack, label):
        d = d[(d.dataset == ds) & (d.generator == g) & (d.attack == attack)].set_index("tier")
        s, n = d.loc[sep], d.loc[nor]
        print(f"  {label} & {s.overlap_auc:.2f} & {s.linked_auc:.2f} ({s.linked_lo:.2f}--{s.linked_hi:.2f})"
              f" & {n.linked_auc:.2f} \\\\")

    for ds in ("COMBINED", "BRCA"):
        print(f"% ---- {COHORT[ds]}: sample A, separate tumour (95% interval), matched normal")
        for g, short in (("mvn", "MVN"), ("cvae", "CVAE"), ("nd", "ND"), (TABSYN, "TabSyn"), ("tabpfn", "TabPFN")):
            if ((new.dataset == ds) & (new.generator == g)).any():
                row(new, ds, g, "MahalaMIA", f"\\mahala{{}} / {short}")
        row(mel, ds, "cvae", "MeLoMIA-CVAE", "\\melo{} / CVAE")
        row(mel, ds, "nd", "MeLoMIA-ND", "\\melo{} / ND")
        row(old, ds, "pgg", "MAMA-MIA v2", "\\mama{} / DP-PGM (challenge)")
    for ds in ("COMBINED", "BRCA"):
        r = pd.read_csv(RES / "perturb" / f"donor_linked_resplit_{ds}_mvn_default.csv").set_index("group")
        for grp in (sep, nor, "same tumour sample, other aliquot"):
            x = r.loc[grp]
            print(f"% calibrated, {ds}, {grp}: {x.auc:.2f} -> {x.calibrated_auc:.2f} "
                  f"({x.calibrated_lo:.2f}--{x.calibrated_hi:.2f}), shuffled {x.calibrated_null:.2f}")
    d = new[(new.attack == "MahalaMIA") & (new.generator == "mvn") & (new.dataset == "COMBINED")]
    print("% MVN, COMBINED, by tier: " + "; ".join(f"{t}: {a:.2f} (A {o:.2f})" for t, a, o in
                                                   zip(d.tier, d.linked_auc, d.overlap_auc)))


def tissue() -> None:
    d = pd.read_csv(RES / "perturb" / "gtex_donor_linked_default.csv")
    d = d[d.attack == "MahalaMIA"]
    m = d.groupby(["tissue", "generator"]).auc.mean().unstack()
    cal = pd.read_csv(RES / "perturb" / "gtex_donor_linked_resplit_mvn_default.csv").set_index("group")
    tr = d.groupby("generator").trained_auc.mean()
    print(f"  The trained-on samples & {tr['mvn']:.2f} & {tr['cvae']:.2f} & {tr['nd']:.2f} & "
          f"{cal.loc['cohort samples (trained on)'].calibrated_auc:.2f} \\\\")
    for t in m.index:
        print(f"  {t} & {m.loc[t, 'mvn']:.2f} & {m.loc[t, 'cvae']:.2f} & {m.loc[t, 'nd']:.2f} & "
              f"{cal.loc[t].calibrated_auc:.2f} \\\\")
    tp = d[d.generator == "mvn"].groupby("tissue").tpr_at_fpr_0_01.mean()
    print("% TPR at 1% FPR, MVN: " + ", ".join(f"{t} {v:.3f}" for t, v in tp.items()))
    nr = pd.read_csv(RES / "perturb" / "gtex_donor_linked_default.csv")
    nr = nr[(nr.attack == "MahalaMIA (no reference)") & (nr.generator == "mvn")]
    print("% no reference set, MVN: " + ", ".join(f"{t} {v:.2f}" for t, v in
                                                   nr.groupby("tissue").auc.mean().items()))


def epsilon() -> None:
    import paper_figures as PF
    t = PF.epsilon_table()
    for ds in ("BRCA", "COMBINED"):
        print(f"% ---- {COHORT[ds]}: epsilon, bound, MAMA-MIA AUC, TPR at 1% FPR, utility, W1")
        for r in t[t.dataset == ds].itertuples():
            print(f"  {r.epsilon:g} & {r.bound:.2f} & {r.auc:.2f} & {r.tpr_at_fpr_0_01:.2f} & "
                  f"{r.utility:.2f} & {r.w1:.2f} \\\\")


PP_LABEL = {"standard": "standardise (default)", "quantile": "quantile to normal",
            "minmax": "min--max to $[0,1]$", "robust": "median and IQR",
            "clip:0.001:0.999+standard": "clip 0.1\\%, standardise",
            "classcenter+standard": "subtract class mean, standardise",
            "standard+pca:64": "standardise, 64 PCs",
            "standard+pca:64+standard": "standardise, 64 PCs"}


def preprocess() -> None:
    """Normalisation ablation: each preprocessing spec's fidelity beside attack success, 5 splits."""
    f = pd.read_csv(RES / "preprocess_ablation.csv")
    idx = pd.read_csv(RES / "index.csv")
    for ds in ("BRCA", "COMBINED"):
        a = idx[idx.experiment == f"paper_preprocess_{ds.lower()}"]
        a = a.sort_values("timestamp").drop_duplicates(["generator", "variant", "split"], keep="last")
        auc = a.groupby(["generator", "variant"]).auc.mean()
        tpr = a.groupby(["generator", "variant"])["tpr_at_fpr_0.01"].mean()
        for gen, name in (("cvae", "CVAE"), ("tabsyn", "TabSyn")):
            g = f[(f.dataset == ds) & (f.generator == gen) & f.preprocess.isin(PP_LABEL)]
            if gen == "tabsyn":
                g = g[g.target.str.contains("latent_scale=std")]
            if g.empty:
                continue
            print(f"% ---- {COHORT[ds]} {name}: spec, splits, utility, W1, corr err, disc AUC, "
                  "MahalaMIA AUC, TPR@1%, RedSigma AUC, GAN-leaks AUC")
            for spec in PP_LABEL:
                h = g[g.preprocess == spec]
                if h.empty:
                    continue
                # One recipe per arm: where a spec was rebuilt under another recipe
                # (TabSyn's 64-PC arm, stabilised after its denoiser died on split 3),
                # the recipe with the most splits stands for it.
                t = h.groupby("target").split.nunique().idxmax()
                h = h[h.target == t]
                def v(m, s=auc):
                    return s.get((t, m), np.nan)
                print(f"  {PP_LABEL[spec]} & {h.split.nunique()} & {f2(h.utility_ratio.mean())} & "
                      f"{f2(h.wasserstein_mean.mean())} & {f2(h.corr_mae.mean(), 3)} & "
                      f"{f2(h.discriminator_auc.mean())} & {f2(v('mahalamia'))} & "
                      f"{f2(v('mahalamia', tpr))} & {f2(v('redsigma'))} & {f2(v('generic_gan_leaks'))} \\\\")


TABLES = {"genes_needed": genes_needed, "quality": quality, "quality_all": quality_all, "bio": bio_table, "bio_supplement": bio_supplement, "aux": aux,
          "candidates": candidates, "genes": genes, "donor": donor, "tissue": tissue,
          "epsilon": epsilon, "preprocess": preprocess}

if __name__ == "__main__":
    for name in (sys.argv[1:] or TABLES):
        print(f"\n%% ===== {name} =====")
        TABLES[name]()
