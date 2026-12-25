# NoisyDiffusion over-disperses on MSCCR and ALS

Found 2026-12-25 while checking an odd fidelity number: NoisyDiffusion's
Wasserstein distance on MSCCR is 1.135, against 0.199 on TCGA-BRCA and 0.082 on
GTEx, with a correlation MAE of 0.292 to match.

## What is true

Per-gene standard deviation of the release divided by that of the real training
data, split 1:

| cohort | ND target | sd ratio | mean abs. gene-mean error |
|---|---|---|---|
| TCGA-BRCA | blue team's published release | 1.079 | 0.130 |
| TCGA-COMBINED | blue team's published release | 0.950 | 0.076 |
| GTEx | retrained here | 0.957 | 0.021 |
| **MSCCR** | retrained here | **2.178** | 0.209 |
| **ALS** | retrained here | **2.243** | 0.209 |

The inflation is uniform, not outlier-driven: on MSCCR the per-gene ratio has
median 2.169 and 95% of genes are above 1.5, and the release's value range is
identical to the real one ([1.25, 18.43]), so the inverse transform is
range-anchored and the mass is pushed toward the tails.  Gene means are close.

## What it is not

- **Not under-training.**  All 200 epochs ran, early stopping never fired, and
  the final training loss is *lower* than GTEx's: MSCCR 0.065, ALS 0.048, GTEx
  0.069-0.072.
- **Not the SMOTE step.**  `NDGenerator._smote` upsamples every class to 3,000,
  which *narrows* the data in every cohort: BRCA 0.862, COMBINED 0.920, GTEx
  0.975, MSCCR 0.904, ALS 0.938.  No outlier there.
- **Not our pipeline as such.**  GTEx is retrained here by the same code path
  and is fine (0.957).  The code forces `retrain_nd=True` for any cohort that is
  not a `ManifestSpec`, because the blue team published synthetic data only for
  the two challenge cohorts (`mia/targets.py`).
- **Not one metric's artefact.**  Three measurements agree: Wasserstein 1.135,
  correlation MAE 0.292, and 121,511 co-expression edges against 29,678 real
  ones at Pearson 0.5, 96,235 of them spurious.

## The remaining explanation

Over-dispersion in the scaled space the diffusion model samples in, which a
range-anchored inverse transform then renders as a wider distribution over the
same support.  Confirming that needs the sampler instrumented, which has not
been done.  The two affected cohorts are the two smallest (about 1,020 and 500
training samples), and their SMOTE expansion factors are the largest (14.8x and
18.1x against GTEx's 10.7x), so a plausible route is that the model learns the
smoothed interpolated distribution well -- hence the low loss -- while its
reverse process does not contract to the real spread.

## Why it matters for the paper

Every generator runs at its published settings, so these are the data that the
released recipe produces on these cohorts.  But the TCGA rows use the blue
team's own releases while these use our retraining, so the ND column is not
strictly like for like across cohorts, and that has to be said whichever way
the numbers are reported.  Note also that three attacks of different families
read ALS's ND as the hardest in the paper (MahalaMIA 0.756, MeLoMIA-TabPFN
0.726, MeLoMIA-CVAE 0.529), which may or may not be a consequence.

Decision for Steven, 2026-12-25: report as the published recipe's behaviour
with the caveat, or tune ND for these cohorts as was already done for TabSyn
("TabSyn's published recipe fails on a cohort as small and wide as ours, and we
changed four of its settings"), which would cost comparability with the TCGA
rows.
