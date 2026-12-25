# MSCCR as a fourth cohort

Steven asked (2026-12-23) for a fourth bulk RNA-seq cohort that is neither
cancer nor GTEx, has several samples per donor — Hakime's review point — and
ships raw counts, so it can go through the same Entrez-to-Ensembl mapping and
978-landmark-gene subset as everything else.

The Mount Sinai Crohn's and Colitis Registry (MSCCR, GEO **GSE193677**,
"Biopsy expression profiling of an adult inflammatory bowel disease cohort")
satisfies all three, and the repeat sampling is the point of the study rather
than a by-product: every participant was biopsied at several intestinal sites
during one endoscopy.

## Why this cohort

| criterion | MSCCR |
|---|---|
| not cancer, not GTEx | inflammatory bowel disease and controls: a chronic inflammatory phenotype, neither tumour (TCGA) nor healthy baseline (GTEx) |
| several samples per donor | 962 of 1,162 participants gave 2–4 biopsies, from different intestinal regions and in both inflamed and non-inflamed states |
| raw counts | `GSE193677_MSCCR_Biopsy_counts.txt.gz`, 56,632 genes × 2,490 samples, Ensembl-identified |

It also sits at a useful scale: 1,273 candidates, between TCGA-BRCA's 1,089 and
GTEx's 2,800, so the cohort-size axis gets a fourth point without a new regime.

## Data

Open access, in `~/data/GSE193677/raw` (outside the repository):

- `GSE193677_MSCCR_Biopsy_counts.txt.gz` — the count matrix (space separated,
  quoted names; some counts are non-integer and are rounded on load).
- `GSE193677_series_matrix.txt.gz` — per-sample metadata. The donor is in the
  sample title (`MSCCR_reGRID_<donor>_Biopsy_<n>`), so no extra file is needed
  to group biopsies by participant.

2,490 biopsies, 1,162 donors. Regions: Rectum 904, Ileum 672, RightColon 252,
Cecum 229, LeftColon 180, Sigmoid 163, Transverse 90.

## Cohort `MSCCR`

`scripts/external/mscr_prepare.py`, registered by `configs/datasets/MSCCR.yaml`.
Runs in about a minute with `~/.venvs/pydeseq2/bin/python`.

- **Label.** Disease × endoscopic inflammation, Steven's choice of the three
  candidates (2026-12-23): CD.NonI 380, UC.NonI 321, Control.NonI 214, CD.I 208,
  UC.I 150 among the candidates. It is a disease phenotype, like BRCA's subtype,
  which leaves the biopsy region free to serve as the donor-linked axis.
- **Genes.** The 978 landmark genes in the challenge's order. Four were retired
  between the Ensembl release GSE193677 was quantified against and the one the
  challenge used, so `ALIAS` in the prepare script maps them back — DUSP14
  (Entrez 11072) `ENSG00000276023` ← `ENSG00000161326`, IKBKE (9641)
  `ENSG00000263528` ← `ENSG00000143466`, PIP4K2B (8396) `ENSG00000276293` ←
  `ENSG00000141720`, RBM15B (29890) `ENSG00000259956` ← `ENSG00000179837`.
  Each was confirmed from NCBI's `Homo_sapiens.gene_info` (Entrez → current id)
  and Ensembl's archive / GRCh37 endpoints (symbol → the id this file carries),
  and all four legacy ids are retired release-75 ids, consistent with the
  quantification. Without the aliases the cohort would carry 974 genes;
  `mscr_prepare.py --check-genes` reports the coverage.
- **Transform.** The challenge's recipe: genes with at least one count in 10% of
  samples (39,668), DESeq2's VST (parametric trend, the class as design;
  pydeseq2), fitted on candidates and reference together as for COMBINED and
  GTEx. Trend coefficients 0.2715 / 1.5807. Every landmark gene passes the count
  filter. Applied to cohort samples the frozen transform reproduces their fitted
  values exactly (max abs error 0.0).
- **Donors are the unit.** Of the 1,162 participants, 962 gave two or more
  biopsies, and for each of those **one biopsy is reserved** and never shown to
  a generator. The reference set is then whole donors (16%, COMBINED's share).
  That leaves 1,273 candidates, 255 reference samples and 962 reserved
  biopsies, and the five splits are a donor-grouped 5-fold partition of the
  candidates balanced on the class (253–256 non-members each), so no donor has
  biopsies on both sides of a split.

Files in `~/data/GSE193677/processed`:
`MSCCR_{candidates,reference,extras}_vst.tsv`, `MSCCR_meta.csv`,
`MSCCR_extras_meta.csv`, `MSCCR_splits.yaml`, `MSCCR_vst_fit.json`.

## The donor-linked question

This is what the cohort is for. `scripts/perturb/mscr_donor_linked.py` attacks
the reserved biopsy of a training donor — a second sample of the same organ
system, taken the same day, and the closest to a donor's training profile of the
three donor-linked designs in the paper:

| cohort | the adversary's second sample | probes |
|---|---|---|
| TCGA-COMBINED | another vial or lesion of the same tumour | 72 |
| GTEx | another tissue, or the same organ at another site | thousands, but a different organ |
| **MSCCR** | **another intestinal region of the same endoscopy** | **801 (candidate donors)** |

Reserved biopsies are grouped by how they differ from the donor's retained
ones — `other region, same state` (564 of candidate donors), `other region,
other state` (219), `same region, other state` (too few to score) — since that
is what the adversary's advantage should scale with. Unlike GTEx, the reserved
biopsy carries its own true class label, so nothing has to be guessed.

Donors of the reference set are excluded: they are non-members in every split,
so including them would mix "held out of this split" with "never in the cohort".

## Running it

`scripts/queue_mscr.sh` runs the queue in the paper's own order of importance:
the headline attack × generator grid (`configs/experiments/paper_grid_mscr.yaml`),
then MeLoMIA with per-record calibration (`melomia_prc_mscr.yaml`), then the
donor-linked attack, then fidelity and the DE / co-expression scores. Stamps go
to `logs/mscr/progress.log`. GPU 0 and cores 12–23,36–47 only, so another user
keeps GPU 1 and cores 0–11.

TabSyn and TabPFN are built separately, by
`scripts/queue_sota_new_cohorts.sh` (one worker per GPU; TabSyn builds its five
splits in one process, TabPFN one split per card at a time), and scored by
`scripts/score_new_cohort.sh MSCCR <generator>`.  Until those five splits exist,
`NOT_IN_PAPER` in `scripts/paper_figures.py` keeps those cells out of the
figures; empty that set once they land.

The DE / co-expression and table-building stages at the end of this queue write
one CSV covering every cohort, so they must not run while `queue_als.sh` is
also finishing: `scripts/finish_new_cohorts.sh` is the single pass that covers
both new cohorts.

### MeLoMIA's family-matched versions

A TabSyn or TabPFN column needs MeLoMIA with *that family's* shadows.
`MELOMIA_BACKEND` in `scripts/paper_figures.py` maps `tabsyn` to
`melomia_tabsyn` and `tabpfn` to `melomia_tabpfn` and accepts nothing else, so
a cohort without those two attacks loses the whole MeLoMIA row of those
columns rather than falling back to MeLoMIA-ND.  The fallback would understate
the leak anyway: on GTEx, MeLoMIA-ND reads the TabPFN release at 0.72 AUC,
where MeLoMIA-TabPFN reads TCGA-BRCA's at 0.96.

`melomia_tabpfn` (Daniil Filienko's design) had only ever run on TCGA-BRCA and
TCGA-COMBINED.  `configs/experiments/melomia_tabpfn_{mscr,als,gtex}.yaml` and
`scripts/queue_melomia_tabpfn_new.sh` add it here: per cohort, the stack
(cross-fitted pool terms plus 30 truncated TabPFN shadow releases, about 9 GPU-
minutes for the pool and a few hours for the shadows) is built once by
`--prepare-only`, which needs no target, and then serves all five splits and
every generator.  `melomia_tabsyn` is **not** built for this cohort and will not
be: its stack is roughly 60 GPU-hours and 15 GB, and Steven's call (2026-12-24)
is to fall back instead.  `cells` in `scripts/paper_figures.py` therefore fills
a MeLoMIA cell with the diffusion backend when the generator's own family has no
version on the cohort, as the paper already does for MVN and DP-PGM, and records
which backend filled it; `paper_figures.melomia_fallbacks()` lists them, and the
main-text figure's caption should be written from that list rather than by hand.

### Two cards, one of them greedy: how MeLoMIA-ND was lost

Every `melomia_nd` run for this cohort died of CUDA out-of-memory on 2026-12-25,
and nothing noticed until the paper grid was inspected: `results/index.csv` held
no MeLoMIA-ND row for MSCCR or ALS at all, while `logs/new_cohorts_drive/progress.log`
read `MeLoMIA-ND and fidelity scored for the challenge generators`.  The stage
had run, the fidelity half of it had succeeded, and the attack half had thrown.

The cause is TabPFN's `memory_saving_mode`, which defaults to `auto` and sizes
its batches to the memory free on the card.  `scripts/queue_sota_new_cohorts.sh`
was fitting the TabSyn and TabPFN targets on GPU 1, where it grew to about
44 GB of 49, and `scripts/queue_melomia_nd_new.sh` had been moved to that same
card to keep off GPU 0.  A NoisyDiffusion fit needs only a few GB, so it is the
one that loses: both cohorts stopped at synth-shadow 11 of 20, mid-`fit`, in
`optimizer.step`.  The tracebacks are in `logs/melomia_nd_new/*_prepare.log` and
`logs/{mscr,als}_score/melomia_nd_*.log`.

Three things made this worse than one failed stage.

  * `MELOMIA_DEFAULT` in `scripts/paper_figures.py` is MeLoMIA-ND, so a cohort
    without it loses the MeLoMIA row of its MVN, NoisyDiffusion and both DP-PGM
    columns -- four cells a cohort -- and the TabSyn column loses the fallback
    it was given on 2026-12-24.  `cells` returns no row rather than an empty
    one, so the table simply came out short instead of visibly blank.
  * The queue stamped `ND stack ready (exit 1)` and the driver went on.  A
    non-zero exit in a stamp is not a stop.
  * Nothing cross-checks `results/index.csv` against the grid the paper draws,
    so a missing attack is invisible until someone renders the table.

The repair is `scripts/queue_fill_gpu1.sh`: both cohorts at once on a card that
is now idle, resuming from the cached shadows (ALS had 18 of 20).  The lesson for
scheduling is narrow and worth keeping: **a TabPFN fit and a small torch fit must
not share a card.**  TabPFN shrinks when the card is busy and grows when it is
free, so it will take whatever it is given and the small job cannot reserve
against it.  `scripts/queue_gtex_tabpfn_helper.sh` waits for this repair to
finish for exactly that reason.

One result worth recording from the repair: MeLoMIA-ND reads the TabPFN release
at 0.629 AUC on MSCCR where MeLoMIA-TabPFN reads it at 0.952, and on GTEx the
same pair is 0.721 against BRCA's 0.957.  That is the clearest evidence yet that
a TabSyn or TabPFN column needs its family-matched backend and that the
diffusion fallback understates those generators badly -- see the section above.

## Results

(To be filled in as the queue completes — see `logs/mscr/progress.log` and the
MSCCR row of `TRACKER.md`.)

First number in: MahalaMIA against the MVN release reaches AUC 1.00 on the
biopsies it trained on and **0.72 on a different biopsy of the same donor**
(TPR 0.12 at 1% FPR; `other region, same state` 0.719, `other region, other
state` 0.662, split 1). For comparison, TCGA's second tumour sample gives 0.63
and GTEx's other tissue 0.59 — as expected, a second biopsy of the same organ
system on the same day carries more of the donor than another organ does.
