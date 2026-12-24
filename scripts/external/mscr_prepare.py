"""MSCCR (GSE193677) as a fourth cohort: intestinal biopsies of an IBD cohort.

The first three cohorts are tumour (TCGA-BRCA, TCGA-COMBINED) and normal tissue
(GTEx).  Hakime's review asks for a cohort with several samples per donor, and
the paper wants biology that is neither cancer nor healthy baseline.  The Mount
Sinai Crohn's and Colitis Registry is both: 2,490 endoscopic biopsies from 1,162
adults with Crohn's disease, ulcerative colitis or neither, taken from up to
four intestinal regions per participant and scored as endoscopically inflamed or
not.  Raw counts are distributed as GSE193677_MSCCR_Biopsy_counts.txt.gz.

Cohort `MSCCR`: 978 landmark genes, the challenge's VST recipe, and
disease x inflammation as the class label (CD.I, CD.NonI, UC.I, UC.NonI,
Control.NonI -- Steven's choice, 2026-12-23).

Donors, not samples, are the unit.  Of the 1,162 participants, 962 gave two or
more biopsies, so for each of those one biopsy is *reserved* as a donor-linked
probe and never shown to a generator; the other 1,528 biopsies are the cohort.
The reserved biopsy is the adversary's second sample of a training donor -- the
same question GTEx answers with another tissue and TCGA with another vial, but
here from a cohort designed around repeat sampling, and with ~960 probes rather
than TCGA's 72.  The reference set is whole donors (16%, COMBINED's share) and
the five member/non-member splits are a donor-grouped 5-fold partition of the
rest, so no donor has biopsies on both sides of a split.

Four landmark genes were retired between the Ensembl release GSE193677 was
quantified against and the one the challenge used; ALIAS maps them back, so all
978 genes are present rather than 974 (see `--check-genes`).

The transform is the challenge's recipe (genes with >= 1 count in >= 10% of
samples; DESeq2 VST, parametric trend, the class as design; then the 978
landmark genes), fitted on candidates and reference together as for COMBINED
and GTEx, and kept frozen so the reserved biopsies land in the release's space.

Writes ~/data/GSE193677/processed/MSCCR_{candidates,reference,extras}_vst.tsv,
MSCCR_meta.csv, MSCCR_extras_meta.csv, MSCCR_splits.yaml, MSCCR_vst_fit.json.
Run with ~/.venvs/pydeseq2/bin/python.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vst as VST  # noqa: E402

RAW = Path("~/data/GSE193677/raw").expanduser()
OUT = Path("~/data/GSE193677/processed").expanduser()
CH = Path("~/data/CAMDA26").expanduser()
COUNTS = RAW / "GSE193677_MSCCR_Biopsy_counts.txt.gz"
MATRIX = RAW / "GSE193677_series_matrix.txt.gz"

# Landmark genes whose Ensembl id changed after the release GSE193677 used.
# Verified against NCBI Homo_sapiens.gene_info (Entrez -> current id) and the
# Ensembl archive / GRCh37 REST endpoint (symbol -> the id this file carries).
ALIAS = {
    "ENSG00000276023": "ENSG00000161326",   # DUSP14,  Entrez 11072
    "ENSG00000263528": "ENSG00000143466",   # IKBKE,   Entrez 9641
    "ENSG00000276293": "ENSG00000141720",   # PIP4K2B, Entrez 8396
    "ENSG00000259956": "ENSG00000179837",   # RBM15B,  Entrez 29890
}
LABEL = "disease_state"                     # the class the generators condition on
REF_SHARE = 824 / 5147                      # COMBINED's reference share, as for GTEx
SEED = 42
# series-matrix characteristics to keep, as <key in file>: <column name>
CHARS = {"regionre": "region", "diseasetypere": LABEL, "ibd_disease": "disease",
         "typere": "inflammation", "demographics_gender": "sex",
         "study_eligibility_age_at_endo": "age"}


def landmark_genes() -> list:
    return pd.read_csv(CH / "RED_TCGA-BRCA" /
                       "TCGA-BRCA_primary_tumor_star_deseq_VST_lmgenes.tsv",
                       sep="\t", index_col=0, usecols=[0]).index.tolist()


def sample_table() -> pd.DataFrame:
    """Sample metadata from the series matrix, indexed by the counts file's column name."""
    rows: dict = {}
    with gzip.open(MATRIX, "rt") as f:
        for line in f:
            if not line.startswith("!Sample_"):
                continue
            key, *vals = [v.strip('"') for v in line.rstrip("\n").split("\t")]
            if key == "!Sample_title":
                rows["title"] = [v.split(",")[0] for v in vals]
            elif key == "!Sample_geo_accession":
                rows["gsm"] = vals
            elif key == "!Sample_characteristics_ch1":
                field = vals[0].split(":", 1)[0]
                if field in CHARS:
                    rows[CHARS[field]] = [v.split(": ", 1)[1] if ": " in v else "" for v in vals]
    meta = pd.DataFrame(rows).set_index("title")
    meta.index.name = "sample"
    meta["donor"] = ["MSCCR_" + re.match(r"MSCCR_reGRID_(\d+)_", s).group(1) for s in meta.index]
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
    return meta


def split_roles(meta: pd.DataFrame) -> pd.DataFrame:
    """Reserve one biopsy per multi-biopsy donor, then hold out reference donors."""
    rng = np.random.default_rng(SEED)
    meta = meta.copy()
    meta["role"] = "candidate"
    for d, idx in meta.groupby("donor").groups.items():
        if len(idx) > 1:
            meta.loc[rng.choice(np.asarray(idx)), "role"] = "extra"
    donors = np.array(sorted(meta.donor.unique()))
    ref = set(rng.choice(donors, int(round(REF_SHARE * len(donors))), replace=False))
    meta.loc[meta.donor.isin(ref) & (meta.role == "candidate"), "role"] = "reference"
    meta["donor_role"] = np.where(meta.donor.isin(ref), "reference", "candidate")
    return meta


def tiers(meta: pd.DataFrame) -> pd.Series:
    """For each reserved biopsy, how it differs from its donor's retained ones."""
    kept = meta[meta.role != "extra"]
    by_donor = {d: g for d, g in kept.groupby("donor")}
    out = {}
    for s, r in meta[meta.role == "extra"].iterrows():
        g = by_donor.get(r.donor)
        if g is None or not len(g):
            out[s] = "no training biopsy"
            continue
        same_region = (g.region == r.region).any()
        same_state = (g.inflammation == r.inflammation).any()
        both = ((g.region == r.region) & (g.inflammation == r.inflammation)).any()
        out[s] = ("same region, same state" if both else
                  "same region, other state" if same_region else
                  "other region, same state" if same_state else
                  "other region, other state")
    return pd.Series(out, name="tier")


def read_counts(use: list, genes: list) -> pd.DataFrame:
    """genes x samples integer counts. The file is space separated with quoted names."""
    raw = pd.read_csv(COUNTS, sep=" ", index_col=0, quotechar='"',
                      dtype={s: np.float64 for s in use})
    raw.index = raw.index.str.replace(r"\..*$", "", regex=True)
    raw = raw[~raw.index.duplicated()]
    missing = [g for g in genes if g not in raw.index]
    if missing:
        raise SystemExit(f"{len(missing)} landmark genes absent even after aliasing, "
                         f"e.g. {missing[:5]}")
    return raw[use]


def grouped_folds(meta: pd.DataFrame, k: int, seed: int) -> list:
    """Donor-grouped folds, greedily balanced on class counts (as for GTEx)."""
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
    with open(OUT / "MSCCR_splits.yaml", "w") as f:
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
    read_as = [ALIAS.get(g, g) for g in genes]          # ids as GSE193677 spells them

    meta = split_roles(sample_table())
    meta["tier"] = tiers(meta)
    cohort = meta[meta.role != "extra"]
    extras = meta[meta.role == "extra"]
    print(f"{len(meta)} biopsies, {meta.donor.nunique()} donors: "
          f"{(meta.role == 'candidate').sum()} candidates, "
          f"{(meta.role == 'reference').sum()} reference, {len(extras)} reserved", flush=True)

    raw = read_counts(list(cohort.index) + list(extras.index), read_as)
    print(f"read {raw.shape[0]} genes x {raw.shape[1]} samples", flush=True)

    K = np.rint(raw[cohort.index].values).astype(np.int64)
    keep = VST.gene_filter(K)
    lost = [g for g, a in zip(genes, read_as) if not keep[raw.index.get_loc(a)]]
    if lost:
        print(f"{len(lost)} landmark genes fail the count filter; kept anyway", flush=True)
        keep[[raw.index.get_loc(ALIAS.get(g, g)) for g in lost]] = True
    fit_genes = raw.index[keep]
    c = pd.DataFrame(K[keep].T, index=cohort.index, columns=fit_genes)
    dds = DeseqDataSet(counts=c, metadata=cohort[[LABEL]], design=f"~{LABEL}", quiet=True,
                       inference=DefaultInference(n_cpus=12))
    dds.vst_fit(use_design=True)
    Vc = pd.DataFrame(dds.vst_transform(), index=c.index, columns=fit_genes)[read_as]
    Vc.columns = genes                                   # back to the challenge's ids and order
    a0, a1 = map(float, dds.uns["vst_trend_coeffs"])
    print(f"VST fitted on {len(c)} samples x {len(fit_genes)} genes; a0={a0:.4g} a1={a1:.4g}",
          flush=True)

    Ke = np.rint(raw.loc[fit_genes, extras.index].values.T).astype(np.int64)
    Ve = pd.DataFrame(dds.vst_transform(counts=Ke), index=extras.index, columns=fit_genes)[read_as]
    Ve.columns = genes
    chk = pd.DataFrame(dds.vst_transform(counts=c.values[:50]), index=c.index[:50],
                       columns=fit_genes)[read_as]
    err = float(np.abs(chk.values - Vc.values[:50]).max())
    print(f"frozen-transform check on 50 cohort samples: max abs error {err:.2e}", flush=True)

    cand = cohort[cohort.role == "candidate"]
    Vc.loc[cand.index].to_csv(OUT / "MSCCR_candidates_vst.tsv", sep="\t")
    Vc.loc[cohort.index[cohort.role == "reference"]].to_csv(OUT / "MSCCR_reference_vst.tsv",
                                                            sep="\t")
    Ve.to_csv(OUT / "MSCCR_extras_vst.tsv", sep="\t")
    cols = ["gsm", "donor", LABEL, "disease", "inflammation", "region", "sex", "age",
            "role", "donor_role", "tier"]
    cohort[cols].to_csv(OUT / "MSCCR_meta.csv")
    extras[cols].to_csv(OUT / "MSCCR_extras_meta.csv")

    write_splits(cand)
    (OUT / "MSCCR_vst_fit.json").write_text(json.dumps(dict(
        series="GSE193677", label=LABEL, n_biopsies=len(meta), n_donors=int(meta.donor.nunique()),
        n_candidates=len(cand), n_reference=int((cohort.role == "reference").sum()),
        n_extras=len(extras), genes_in_fit=int(keep.sum()), landmark_aliases=ALIAS,
        landmark_genes_below_filter=lost, trend_a0=a0, trend_a1=a1,
        frozen_check_max_abs_error=err, seed=SEED, reference_share=REF_SHARE), indent=1))
    print(cand[LABEL].value_counts().to_string(), flush=True)
    print(extras.tier.value_counts().to_string(), flush=True)


def check_genes() -> None:
    """Report landmark-gene coverage of the counts file without reading the matrix."""
    genes = landmark_genes()
    with gzip.open(COUNTS, "rt") as f:
        f.readline()
        present = {line.split(" ", 1)[0].strip('"') for line in f}
    direct = [g for g in genes if g in present]
    aliased = [g for g in genes if g not in present and ALIAS.get(g) in present]
    absent = [g for g in genes if g not in present and ALIAS.get(g) not in present]
    print(f"{len(present)} genes in file; landmark: {len(direct)} direct, "
          f"{len(aliased)} via alias, {len(absent)} absent {absent}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-genes"]:
        check_genes()
    elif sys.argv[1:] == ["--splits-only"]:
        write_splits(pd.read_csv(OUT / "MSCCR_meta.csv", index_col=0).query("role == 'candidate'"))
    else:
        main()
