# ALS as a fifth cohort

Steven's advisor asked (2026-12-24) for a rare-disease cohort. MSCCR
(`docs/MSCCR.md`) is not one — inflammatory bowel disease affects roughly 1 in
100 to 1 in 200 people — so this is a second addition rather than a replacement.

The **NYGC ALS Consortium** post-mortem CNS series (GEO **GSE153960**, Prudencio
et al.) is the cohort. Amyotrophic lateral sclerosis affects about 1 in 20,000,
well inside any rare-disease definition, and the series is the largest bulk
RNA-seq ALS resource that is openly available. It satisfies the same three
criteria the fourth cohort had to: it is neither cancer nor GTEx, it has several
samples per donor (different CNS regions of the same donor), and it ships raw
counts.

## Why this cohort

| criterion | ALS |
|---|---|
| not cancer, not GTEx | a neurodegenerative disease of the central nervous system |
| rare disease | ALS prevalence ~1 in 20,000; the registry exists because no single centre has enough cases |
| several samples per donor | up to nine CNS regions per donor: cortex, spinal cord, cerebellum, hippocampus |
| raw counts | `GSE153960_Gene_counts_matrix_RSEM_Pasilla_...`, Ensembl-identified, all 978 landmark genes present |

It is also the smallest cohort in the paper — 498 training samples against 978
genes — which is the point of including it beside the others. Every other cohort
has more donors than genes; this one does not, so it probes the regime the
paper's "donors fewer than genes" section is about from the far side.

## The donors are deceased

The consortium's samples are post-mortem CNS tissue. Membership inference
against a release built from them is therefore not a risk to the donors
themselves, and most privacy law does not protect decedents. It is not a reason
to treat the cohort as a free pass either: ALS is familial in about 10% of cases,
and a donor's genome is largely shared with living relatives, so what a release
leaks about a donor is partly a statement about people who are alive. We treat
the cohort as we treat the others and do not argue the point further; this
paragraph and a footnote where the cohort is introduced are the whole of it.

## Data

Open access, in `~/data/GSE153960/raw` (outside the repository):

- `GSE153960_Gene_counts_matrix_RSEM_Pasilla_...txt.gz` — the count matrix. Its
  header omits the row-name column, so the first column is read as data and
  then set as the index (`EnsemblID`); versions are stripped from the ids.
  These are **RSEM expected counts**, not STAR counts, so they are not integers
  and are rounded on load. (TCGA, GTEx and MSCCR all ship integer counts; this
  is the one cohort where the rounding is not a no-op.)
- `GSE153960-GPL24676_series_matrix.txt.gz` and `GSE153960-GPL16791_...` — the
  series is split per sequencing platform, so there is no single series matrix
  for it. Only the first is used.

The full series is 1,838 GSM records over two platforms, 1,640 of which join to
the counts matrix, from 421 donors.

## NovaSeq only

Steven's instruction (2026-12-24). The series mixes HiSeq 2500 (GPL16791) and
NovaSeq 6000 (GPL24676); platform is the strongest batch axis in the data, and
mixing the two would put a technical split inside a cohort whose class label is
a diagnosis. Keeping NovaSeq alone leaves 999 samples from 295 donors — and,
usefully, a single library preparation (`Automated KAPA Total` for all 999), so
there is no batch axis left inside the cohort at all.

## Cohort `ALS`

`scripts/external/als_prepare.py`, registered by `configs/datasets/ALS.yaml`.

- **Label.** Diagnosis, collapsed to three classes: `ALS` 447, `Control` 107,
  `OtherNeuro` 71 among the candidates. The consortium's free-text diagnoses are
  mapped by `GROUP` in the prepare script; "ALS Spectrum MND" (with or without a
  second listed disorder) is ALS, "Non-Neurological Control" is Control, and
  everything else — other neurological disorders, other motor neuron disease,
  pre-symptomatic familial ALS — is OtherNeuro. Pre-fALS sits with OtherNeuro
  rather than ALS because those donors had no diagnosis at death.
- **Genes.** The 978 landmark genes in the challenge's order, all present
  directly; no alias map is needed, unlike MSCCR. One gene
  (`ENSG00000167183`) falls below the challenge's count filter and is kept
  anyway, so that the gene set matches the other cohorts exactly.
- **Transform.** The challenge's recipe: genes with at least one count in 10% of
  samples (33,169), DESeq2's VST (parametric trend, the class as design;
  pydeseq2), fitted on candidates and reference together. Trend coefficients
  0.3814 / 1.7120. The frozen transform reproduces the fitted values of cohort
  samples exactly (max abs error 0.0), so reserved regions can be placed in the
  release's space without refitting.
- **Donors are the unit, reference drawn first.** This is where ALS differs from
  MSCCR. MSCCR reserves one biopsy per multi-biopsy donor and then holds out
  reference donors; here the reference donors are drawn first (16%, COMBINED's
  share) and only then is one region reserved per *candidate* donor with more
  than one. With 999 samples and 295 donors, reserving first would spend probes
  on donors who can never be members. That leaves **625 candidates, 167 reference
  samples and 207 reserved regions**, and five donor-grouped folds balanced on
  the class (124–127 non-members each).

Files in `~/data/GSE153960/processed`:
`ALS_{candidates,reference,extras}_vst.tsv`, `ALS_meta.csv`,
`ALS_extras_meta.csv`, `ALS_splits.yaml`, `ALS_vst_fit.json`.

## The donor-linked question

`scripts/perturb/als_donor_linked.py` attacks the reserved region of a training
donor. Regions are grouped into families (`FAMILY`) — spinal cord, cortex,
cerebellum, hippocampus — and each reserved region is scored by how far it is
from the donor's retained ones: `same region family, other region` (148 probes)
or `other region family` (59). Reference donors are excluded, as in MSCCR,
because they are non-members in every split. The reserved region carries its own
true diagnosis, so no label has to be guessed.

Read beside the other three designs, ALS asks the question at the largest
anatomical distance: TCGA's second sample is the same tumour, MSCCR's is another
part of the same gut, GTEx's is another organ, and ALS's is another part of one
nervous system.

## DP-PGM: `pgg@bin_mean=corrected`

The challenge's winning generator has an off-by-one in the mean it falls back on
for a bin no training record occupies (`mia/generators/pgg.py`,
`_empty_bin_mean`). On the four cohorts the challenge covers the wrong index is
always in range and the released artifacts depend on it, so `bin_mean`
defaults to `as_released` and nothing is rebuilt. ALS has 11 empty bottom bins,
5 empty middle bins and **2 empty top bins** on split 1, and an empty top bin
makes the off-by-one read past the end of the quantile array. Since the
challenge never released an ALS target, there is no artifact to reproduce, so
ALS is built as `pgg@bin_mean=corrected`, which uses the bin's own interval.
`tests/test_pgg_bin_mean.py` pins both behaviours.

## Running it

`scripts/queue_als.sh`, in the same order as the MSCCR queue: the headline
attack × generator grid (`configs/experiments/paper_grid_als.yaml`), MeLoMIA with
per-record calibration (`melomia_prc_als.yaml`), the donor-linked attack, then
fidelity. Stamps go to `logs/als/progress.log`. The DE / co-expression and
table-building stages are deliberately not in this queue: they write one CSV
covering every cohort, so running them from two queues at once would lose rows.
Run them once both queues have stamped done, with
`scripts/finish_new_cohorts.sh`.

TabSyn and TabPFN are built by `scripts/queue_sota_new_cohorts.sh`, one worker
per GPU, and scored by `scripts/score_new_cohort.sh ALS <generator>`.

### A trap in the queue's `await`

`await <generator> [pids...]` waits for the PIDs it is given, then builds
whatever is still missing.  Only the first call is given the PIDs of builders
started outside the queue (`await mvn $WAIT_TARGETS`), so a later call such as
`await "$PGG"` checks for the targets, finds them absent because those outside
builders have not finished yet, and starts a *second*, serial build of the same
thing.  That happened on 2026-12-24: five parallel `pgg@bin_mean=corrected`
builds finished at 22:06, while a duplicate serial build launched at 21:12 was
still fitting split 1 and would have run to about 00:20 and then overwritten a
perfectly good target.  Killing it let the queue proceed within seconds, and
the five targets were untouched (they are written only at the end of a fit).

If you see two `build_targets.py` processes for one cohort and generator, that
is this; stop the serial one.  A proper fix is to pass the outside builders'
PIDs to every `await`, not only the first.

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

(To be filled in as the queue completes — see `logs/als/progress.log` and the
new-cohort row of `TRACKER.md`.)
