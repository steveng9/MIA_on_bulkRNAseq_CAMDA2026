"""ALS (GSE153960) as a fifth cohort: a rare disease, with several CNS regions per donor.

Steven's advisor asked for a rare-disease cohort (2026-12-24).  Amyotrophic
lateral sclerosis qualifies -- about 5 cases per 100,000, an orphan designation
in both the US and the EU -- and the NYGC ALS Consortium's postmortem release is
large enough to attack: the October 2020 RNA-seq release covers 1,659 samples of
the central nervous system, each donor sampled at up to nine anatomical sites.

Cohort `ALS`: the 999 samples sequenced on the NovaSeq platform (GPL24676,
Steven's choice -- the HiSeq half would add a sequencer batch axis the other
cohorts do not have, and NovaSeq is the larger half with a single library-prep
protocol), 978 landmark genes, the challenge's VST recipe, and the diagnostic
group as the class label.

Donors are deceased.  That is worth one or two sentences where the cohort is
introduced and a footnote elsewhere, and no more than that: the exposure of a
donor's membership still bears on living relatives, since ALS has familial
forms, but postmortem tissue is outside the scope of HIPAA's and the GDPR's
protection of living persons, so this cohort should not be used to argue a
direct harm to the people in it.

Donors, not samples, are the unit, and the order differs from MSCCR's: the
reference donors are drawn first, and only then is one region reserved per
*candidate* donor with two or more.  With 999 samples, reserving before the
reference draw would have spent probes on donors who can never be members.
That leaves about 630 candidates against 978 genes, so ALS is also the paper's
one cohort with fewer training samples than genes -- the far side of the n/p
crossover from TCGA-COMBINED.

The transform is the challenge's recipe (genes with >= 1 count in >= 10% of
samples; DESeq2 VST, parametric trend, the class as design; then the 978
landmark genes), fitted on candidates and reference together, and kept frozen
so the reserved regions land in the release's space.

Counts are RSEM expected counts, not the challenge's STAR counts, so they are
non-integer and are rounded on load.  The paper should say so; the
candidate-representation experiment (scripts/perturb/candidate_mismatch.py)
already establishes that RSEM and STAR are not interchangeable.

Writes ~/data/GSE153960/processed/ALS_{candidates,reference,extras}_vst.tsv,
ALS_meta.csv, ALS_extras_meta.csv, ALS_splits.yaml, ALS_vst_fit.json.
Run with ~/.venvs/pydeseq2/bin/python.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vst as VST  # noqa: E402

RAW = Path("~/data/GSE153960/raw").expanduser()
OUT = Path("~/data/GSE153960/processed").expanduser()
CH = Path("~/data/CAMDA26").expanduser()
COUNTS = RAW / "GSE153960_Gene_counts_matrix_RSEM_Prudencio_et_al_2020.txt.gz"
MATRIX = RAW / "GSE153960-GPL24676_series_matrix.txt.gz"      # NovaSeq only

LABEL = "diagnosis"
# the release's `group` collapsed to three classes.  A donor on the ALS spectrum
# with a second neurological diagnosis is still ALS; pre-fALS carriers are not.
GROUP = {
    "ALS Spectrum MND": "ALS",
    "ALS Spectrum MND, Other Neurological Disorders": "ALS",
    "Non-Neurological Control": "Control",
    "Other Neurological Disorders": "OtherNeuro",
    "Other Neurological DIsorders": "OtherNeuro",
    "Pre-fALS": "OtherNeuro",
    "Pre-fALS, Other Neurological Disorders": "OtherNeuro",
    "Other MND": "OtherNeuro",
}
# anatomical families, for the donor-linked tiers (GTEx's "same organ, other site")
FAMILY = {"Spinal Cord": "spinal cord", "Cortex": "cortex",
          "Cerebellum": "cerebellum", "Hippocampus": "hippocampus"}
REF_SHARE = 824 / 5147                   # COMBINED's reference share, as for GTEx and MSCCR
SEED = 42
CHARS = {"tissue": "tissue", "subject id": "donor", "group": "group",
         "sample id alt": "alt", "project": "project"}


def landmark_genes() -> list:
    return pd.read_csv(CH / "RED_TCGA-BRCA" /
                       "TCGA-BRCA_primary_tumor_star_deseq_VST_lmgenes.tsv",
                       sep="\t", index_col=0, usecols=[0]).index.tolist()


def family(tissue: str) -> str:
    for k, v in FAMILY.items():
        if tissue.startswith(k):
            return v
    return "other"


def sample_table() -> pd.DataFrame:
    """NovaSeq sample metadata, indexed by the counts file's column name."""
    rows: dict = {}
    with gzip.open(MATRIX, "rt") as f:
        for line in f:
            if not line.startswith("!Sample_"):
                continue
            key, *vals = [v.strip('"') for v in line.rstrip("\n").split("\t")]
            if key == "!Sample_geo_accession":
                rows["gsm"] = vals
            elif key == "!Sample_characteristics_ch1":
                field = vals[0].split(":", 1)[0]
                if field in CHARS:
                    rows[CHARS[field]] = [v.split(": ", 1)[1] if ": " in v else "" for v in vals]
    meta = pd.DataFrame(rows).set_index("alt")
    meta.index.name = "sample"
    unknown = set(meta.group) - set(GROUP)
    if unknown:
        raise SystemExit(f"unmapped diagnostic groups: {sorted(unknown)}")
    meta[LABEL] = meta.group.map(GROUP)
    meta["family"] = [family(t) for t in meta.tissue]
    return meta


def split_roles(meta: pd.DataFrame) -> pd.DataFrame:
    """Reference donors first, then reserve one region per multi-region candidate donor."""
    rng = np.random.default_rng(SEED)
    meta = meta.copy()
    donors = np.array(sorted(meta.donor.unique()))
    ref = set(rng.choice(donors, int(round(REF_SHARE * len(donors))), replace=False))
    meta["donor_role"] = np.where(meta.donor.isin(ref), "reference", "candidate")
    meta["role"] = np.where(meta.donor.isin(ref), "reference", "candidate")
    for d, idx in meta[meta.donor_role == "candidate"].groupby("donor").groups.items():
        if len(idx) > 1:
            meta.loc[rng.choice(np.asarray(idx)), "role"] = "extra"
    return meta


def tiers(meta: pd.DataFrame) -> pd.Series:
    """For each reserved region, how it differs from its donor's retained ones."""
    kept = meta[meta.role != "extra"]
    by_donor = {d: g for d, g in kept.groupby("donor")}
    out = {}
    for s, r in meta[meta.role == "extra"].iterrows():
        g = by_donor.get(r.donor)
        if g is None or not len(g):
            out[s] = "no training sample"
        elif (g.tissue == r.tissue).any():
            out[s] = "same region"
        elif (g["family"] == r["family"]).any():
            out[s] = "same region family, other region"
        else:
            out[s] = "other region family"
    return pd.Series(out, name="tier")


def read_counts(use: list, genes: list) -> pd.DataFrame:
    """genes x samples counts, for the samples in `use`.

    The file's header omits the row-name column, so pandas reads the file's own
    row numbers as the index and `EnsemblID` as the first column."""
    raw = pd.read_csv(COUNTS, sep="\t", index_col=0, low_memory=False)
    raw = raw.set_index("EnsemblID")
    raw.index = raw.index.str.replace(r"\..*$", "", regex=True)
    raw = raw[~raw.index.duplicated()]
    missing = [g for g in genes if g not in raw.index]
    if missing:
        raise SystemExit(f"{len(missing)} landmark genes absent, e.g. {missing[:5]}")
    return raw[use].astype(np.float64)


def grouped_folds(meta: pd.DataFrame, k: int, seed: int) -> list:
    """Donor-grouped folds, greedily balanced on class counts (as for GTEx and MSCCR)."""
    rng = np.random.default_rng(seed)
    tab = pd.crosstab(meta.donor, meta[LABEL])
    order = sorted(rng.permutation(tab.index.values), key=lambda d: -tab.loc[d].sum())
    load = np.zeros((k, tab.shape[1]))
    target = tab.values.sum(0) / k
    folds = [[] for _ in range(k)]
    for d in order:
        v = tab.loc[d].values
        cost = [(((load[f] + v) / target - 1) ** 2 - (load[f] / target - 1) ** 2).sum()
                for f in range(k)]
        f = int(np.argmin(cost))
        folds[f].append(d)
        load[f] += v
    return folds


def write_splits(cand: pd.DataFrame) -> None:
    folds = grouped_folds(cand, 5, SEED)
    splits = {"splits": {f"split_{i + 1}": {"test_index": sorted(cand.index[cand.donor.isin(f)])}
                         for i, f in enumerate(folds)}}
    with open(OUT / "ALS_splits.yaml", "w") as f:
        yaml.safe_dump(splits, f)
    print(f"non-members per split: {[len(v['test_index']) for v in splits['splits'].values()]}",
          flush=True)
    fold_of = {d: i + 1 for i, f in enumerate(folds) for d in f}
    print(pd.crosstab(cand[LABEL], [fold_of[d] for d in cand.donor]).to_string(), flush=True)


def main() -> None:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    OUT.mkdir(parents=True, exist_ok=True)
    genes = landmark_genes()

    meta = sample_table()
    with gzip.open(COUNTS, "rt") as f:
        have = set(f.readline().rstrip("\n").split("\t")[1:])
    meta = meta[meta.index.isin(have)]
    meta = split_roles(meta)
    meta["tier"] = tiers(meta)
    cohort = meta[meta.role != "extra"]
    extras = meta[meta.role == "extra"]
    print(f"{len(meta)} NovaSeq samples, {meta.donor.nunique()} donors: "
          f"{(meta.role == 'candidate').sum()} candidates, "
          f"{(meta.role == 'reference').sum()} reference, {len(extras)} reserved", flush=True)

    raw = read_counts(list(cohort.index) + list(extras.index), genes)
    print(f"read {raw.shape[0]} genes x {raw.shape[1]} samples", flush=True)

    K = np.rint(raw[cohort.index].values).astype(np.int64)
    keep = VST.gene_filter(K)
    lost = [g for g in genes if not keep[raw.index.get_loc(g)]]
    if lost:
        print(f"{len(lost)} landmark genes fail the count filter; kept anyway", flush=True)
        keep[[raw.index.get_loc(g) for g in lost]] = True
    fit_genes = raw.index[keep]
    c = pd.DataFrame(K[keep].T, index=cohort.index, columns=fit_genes)
    dds = DeseqDataSet(counts=c, metadata=cohort[[LABEL]], design=f"~{LABEL}", quiet=True,
                       inference=DefaultInference(n_cpus=12))
    dds.vst_fit(use_design=True)
    Vc = pd.DataFrame(dds.vst_transform(), index=c.index, columns=fit_genes)[genes]
    a0, a1 = map(float, dds.uns["vst_trend_coeffs"])
    print(f"VST fitted on {len(c)} samples x {len(fit_genes)} genes; a0={a0:.4g} a1={a1:.4g}",
          flush=True)

    Ke = np.rint(raw.loc[fit_genes, extras.index].values.T).astype(np.int64)
    Ve = pd.DataFrame(dds.vst_transform(counts=Ke), index=extras.index, columns=fit_genes)[genes]
    chk = pd.DataFrame(dds.vst_transform(counts=c.values[:50]), index=c.index[:50],
                       columns=fit_genes)[genes]
    err = float(np.abs(chk.values - Vc.values[:50]).max())
    print(f"frozen-transform check on 50 cohort samples: max abs error {err:.2e}", flush=True)

    cand = cohort[cohort.role == "candidate"]
    Vc.loc[cand.index].to_csv(OUT / "ALS_candidates_vst.tsv", sep="\t")
    Vc.loc[cohort.index[cohort.role == "reference"]].to_csv(OUT / "ALS_reference_vst.tsv", sep="\t")
    Ve.to_csv(OUT / "ALS_extras_vst.tsv", sep="\t")
    cols = ["gsm", "donor", LABEL, "group", "tissue", "family", "project",
            "role", "donor_role", "tier"]
    cohort[cols].to_csv(OUT / "ALS_meta.csv")
    extras[cols].to_csv(OUT / "ALS_extras_meta.csv")

    write_splits(cand)
    (OUT / "ALS_vst_fit.json").write_text(json.dumps(dict(
        series="GSE153960", platform="GPL24676 (NovaSeq)", quantifier="RSEM expected counts",
        label=LABEL, n_samples=len(meta), n_donors=int(meta.donor.nunique()),
        n_candidates=len(cand), n_reference=int((cohort.role == "reference").sum()),
        n_extras=len(extras), genes_in_fit=int(keep.sum()),
        landmark_genes_below_filter=lost, trend_a0=a0, trend_a1=a1,
        frozen_check_max_abs_error=err, seed=SEED, reference_share=REF_SHARE,
        group_map=GROUP), indent=1))
    print(cand[LABEL].value_counts().to_string(), flush=True)
    print(extras.tier.value_counts().to_string(), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--splits-only"]:
        write_splits(pd.read_csv(OUT / "ALS_meta.csv", index_col=0).query("role == 'candidate'"))
    else:
        main()
