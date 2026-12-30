# New experiments, and where each one could go in the paper

A working ledger for the experiments finished after the 2026-12-20 draft, kept
so that Steven and I can go through them one at a time and decide what goes in,
where, and in what form.  Nothing here has been written into `paper/main.tex`
(Overleaf is canonical); the figures listed under "artifacts" are in
`paper/Fig/` and compile, but only `exposure`, `adversary` and `attack_grid`
are referenced by the current draft.

Each block has the same fields, so it can be read in any order:

- **Question** -- the thing the experiment answers, in one sentence.
- **What was run** -- the grid, so the Methods sentence can be written from it.
- **Headline** -- the claim, with the numbers that support it.
- **Artifacts** -- script, result file, figure, log.
- **Candidate home** -- section label in `main.tex`, and what form it takes.
- **Decisions for Steven** -- what I cannot settle alone.
- **Still missing** -- what would have to run before it is quotable.

Status key: **ready** (numbers complete, could be written up today),
**partial** (a gap that is filling), **open** (approved, not started).

Last updated 2026-12-29.

---

## 1. DP-CVAE: a second DP mechanism on the same epsilon ladder -- ready

**Question.** Is the DP-PGM result ("MAMA-MIA still reads the noisy
marginals") a fact about differential privacy, or a fact about *marginal-based*
differential privacy?

**What was run.** `dpcvae@epsilon=E,preprocess=fixed:0:24,private_labels=True`,
a conditional VAE trained with DP-SGD (Opacus; PRV accountant to epsilon=100,
RDP beyond), at nine epsilons `{0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000}`, five
splits, on all five cohorts -- 225 releases.  Seven shadow-free attacks per
release: MahalaMIA, MAMA-MIA v1 and v2, RedSigma, and four generic baselines
(MC, GAN-leaks, Conf-LR, Conf-RF).  MeLoMIA was deliberately left out; its
shadow stack costs more than the whole ladder and the ladder is already at
chance.

**Headline.** **DP-CVAE is at chance everywhere.** Over all five cohorts, nine
epsilons and seven attacks, the strongest attack of the suite reads
0.500-0.534, and the single highest cell in the whole 315-cell grid is 0.534
(ALS, epsilon=30, Conf-LR).  Raising epsilon by four orders of magnitude does
not move it.

The fidelity run says why, and it is the interesting half.  At epsilon=1000,
where the zCDP bound is already vacuous, the utility ratio is only GTEx 0.751,
COMBINED 0.640, BRCA 0.561, ALS 0.532, MSCCR 0.489 -- against 0.96-0.99 for the
same CVAE trained without DP -- and correlation MAE is 0.193 to 0.468 against
0.045 to 0.072 non-private.  **How far the ladder has to go before that changes
is experiment 11, and the answer is five more orders of magnitude.**

The clean comparison is against the other mechanism at the same epsilon.  At
epsilon=1000, DP-PGM reaches utility 0.84-0.99 and leaks at 0.673-0.971; DP-CVAE
reaches 0.49-0.75 and leaks at 0.504-0.511.  **Over the range any reader would
call private, DP-SGD is dominated on utility on every cohort, and gives
chance-level leakage in exchange.**  Whether that is a good trade is the policy
question; that it is the trade on offer is now measured.

One caveat on how the ALS result was read earlier.  On ALS the correlation MAE
is flat at 0.468-0.482 across the whole ladder -- the covariance genuinely never
returns -- and that single-cohort reading was the basis of the "marginals come
back, covariance never does" line.  Across five cohorts it does not hold in that
form: on BRCA, COMBINED and MSCCR the correlation MAE *rises* with epsilon
(BRCA 0.178 to 0.296), on GTEx it falls (0.253 to 0.193), and the Wasserstein
distance collapses on all five.  The survivable claim is the weaker and more
useful one: the marginals recover and the gene-gene structure does not recover
to anything near the non-private generator, on any cohort, at any epsilon.  ALS
is the extreme case and should be named as such rather than generalised from.

What does carry across is the mechanism-level sentence: **each mechanism leaks
through whatever it manages to preserve.**  DP-PGM measures marginals, preserves
marginals, and leaks through MAMA-MIA.  DP-SGD preserves marginals too but never
recovers the covariance, so it leaks nothing, and cannot support any analysis
that needs gene-gene structure, which for bulk RNA-seq is most of them.  This
dovetails with experiment 3 below, where covariance is the CVAE's dominant
leakage channel at 0.924 AUC.

**Artifacts.** `configs/experiments/dpcvae_eps_{brca,combined,gtex,msccr,als}.yaml`;
`mia/generators/dpcvae.py` (two fixes, see 7); `scripts/dp_ladders.py`;
`results/dp_ladders.csv`, `results/DP_LADDERS.md`;
`paper/Fig/dp_epsilon_both.{pdf,png}`, `paper/Fig/dp_frontier.{pdf,png}`;
logs under `logs/dp_study/dpcvae_*.log`.

**Candidate home.** The result belongs in `sec:noise`, as the second mechanism
on the epsilon figure.  The *interpretation* is the answer to
`sec:gov-dp` ("Is differential privacy appropriate for genomic data?"), which
is currently a section with a question and no evidence -- this gives it the
evidence, and the answer is a qualified no for anything covariance-shaped.
Probably one paragraph in each, sharing one figure.

**Decisions for Steven.** (a) Does DP-CVAE go in the generator table
`tab:generators`, or stay a Section-\ref{sec:noise}-only mechanism?  (b) Is the
"each mechanism leaks through what it preserves" line a Results sentence or a
Discussion sentence?  I think it is the thesis of the DP section and should be
stated once, early, in `sec:noise`.  (c) How hard to press the negative result
-- it is a clean finding, but a reviewer may read "we tried DP-SGD and it was
useless" as a weak baseline rather than as a statement about the mechanism.
The defence is the fidelity decomposition, which is why it should be in the
same figure.

**Still missing.** Nothing.  Fidelity for the four non-ALS cohorts landed
2026-12-29 18:57, so all five cohorts now carry a utility axis and all five
appear on the frontier plot.

---

## 2. The DP-PGM epsilon ladder on all five cohorts -- ready

**Question.** How does the privacy-utility frontier of the challenge's own DP
generator move with cohort size?

**What was run.** `pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16`
at the same nine epsilons, five splits, five cohorts, with MahalaMIA, MAMA-MIA
v1 and MAMA-MIA v2.  The three new cohorts were swept directly
(`scripts/pgm_eps_sweep.py`); BRCA's and COMBINED's v2 numbers already existed
in `results/index.csv` under the paper's tag and were read from there, so the
five-cohort ladder cost no extra compute beyond the three new cohorts.

**Headline.** **The smaller the cohort, the more it leaks at the same epsilon**,
and only one cohort has an operating point that is both usable and safe.
Strongest-attack AUC / utility ratio at epsilon=10 and epsilon=1000:

| cohort | donors trained on (median split) | eps=10 | eps=1000 |
|---|---|---|---|
| ALS | 501 | 0.729 / 0.82 | 0.946 / 0.84 |
| MSCCR | 1018 | 0.779 / 0.71 | 0.969 / 0.85 |
| TCGA-BRCA | 871 | 0.756 / 0.70 | 0.971 / 0.86 |
| GTEx | 2798 | 0.648 / 0.98 | 0.675 / 0.99 |
| TCGA-COMBINED | 3458 | 0.649 / 0.92 | 0.673 / 0.95 |

The three cohorts under ~1100 donors all go above 0.94 by epsilon=1000 while
utility is still climbing; the two above ~2700 never pass 0.68 at any epsilon.  The
practical reading for `sec:gov-release` is that **epsilon alone is not a
release criterion** -- the same epsilon buys very different exposure on a
500-donor cohort and a 3500-donor one, and the quantity that matters is
epsilon *per donor*, which no accountant reports.

**Artifacts.** `scripts/pgm_eps_sweep.py` (one change, see 7),
`results/pgm_eps_sweep.csv`, and the same ladder/frontier figures as 1.

**Candidate home.** `sec:noise` as the main result, replacing or absorbing the
existing single-cohort `epsilon_curve` figure; the cohort-size reading goes to
`sec:gov-release` as a recommendation with a number attached.

**Decisions for Steven.** The existing `epsilon_curve.pdf` is BRCA-only.  Keep
both (one clean cohort in the main text, five in the supplement), or replace it
with the five-cohort `dp_epsilon_both` and drop the old one?  I lean toward
replacing, because the cohort-size effect is the finding and a single cohort
hides it.

**Still missing.** Nothing.

---

## 3. Leakage channels: the attack grid read as mechanism -- ready

**Question.** Steven's own framing: use the full attack x generator grid as a
probe of which statistics each generator family actually preserves.

**What was run.** No new fits.  Every attack in the grid is labelled with the
statistic it reads -- covariance (MahalaMIA), per-gene scale (RedSigma),
marginals (MAMA-MIA v2), loss surface (MeLoMIA), nearest neighbour
(MC / GAN-leaks), density ratio (DOMIAS / GAN-leaks cal.), discriminator
(LOGAN / Conf-LR / Conf-RF) -- and the grid is read down its columns: for each
cohort x generator, the best AUC reachable through each channel.

**Headline.** **A generator's own channel is its strongest in only 67% of the
30 cohort x generator cells** (mean 0.851 AUC through the own channel).  The
exceptions are the informative part: the CVAE's own channel is the loss surface
(0.862 on the pooled read) but it leaks most through *covariance* (0.924);
Noisy-Diffusion leaks through the loss surface on BRCA (0.969) but through
covariance on COMBINED (0.839); TabSyn's strongest channel is the loss surface
(0.752) with nearest neighbour and density ratio close behind (0.763, 0.768),
which is a copying signature rather than an overfitting one.  DP-PGM is the one
clean case -- marginals 0.712, every other channel within 0.015 of chance.

**Artifacts.** `scripts/leakage_channels.py`, `results/leakage_channels.csv`,
`results/LEAKAGE_CHANNELS.md`.

**Candidate home.** This reframes `sec:grid` and gives `fig:heatmap` a thesis
rather than a description.  Two forms are possible and I would like a steer:
either a short paragraph in `sec:grid` pointing at the existing heat map, or a
sixth-row/seventh-row channel table of its own.  It also supplies the
transition into `sec:noise`, because "leaks through what it preserves" is the
same sentence at generator scale and at mechanism scale.

**Decisions for Steven.** (a) Is the channel labelling defensible as written?
It is a claim about each attack, and a reviewer could argue that MeLoMIA reads
more than the loss surface.  The honest framing is "the statistic the attack
was designed to read", not "the only statistic it can see", and the text should
say so.  (b) Main text or supplement.

**Still missing.** Nothing, though it will shift slightly when MeLoMIA-TabSyn
lands on GTEx and MSCCR (experiment 8), since those two cells currently fall
back to MeLoMIA-ND.

---

## 4. Post-hoc perturbation of a finished release -- ready

**Question.** If a data owner will not accept DP's utility cost, do the obvious
ad-hoc knobs -- add noise, average records together, shuffle -- buy anything?
And which of them actually attacks the channel the leak uses?

**What was run.** `scripts/adhoc_noise.py` takes a finished non-private release
and perturbs it, then re-attacks it as an ordinary target variant
(`mvn@release_noise=shuffle:0.5`), so every attack and the fidelity scorer
treat it like any other release.  Three perturbations: Gaussian noise at
{0.1, 0.25, 0.5, 1, 2} standard deviations; k-NN averaging over
{2, 3, 5, 10, 25} neighbours; and a per-gene row shuffle of a
{0.1, 0.25, 0.5, 0.75, 1.0} fraction of rows, which permutes rows
*independently within each gene* and so preserves every one-way marginal
exactly while destroying the joint structure.  Two cohorts (ALS, MSCCR), two
bases (MVN, CVAE), seven attacks, five splits -- 60 perturbed releases, 2100
scored runs, with fidelity on all of them.

**Headline.** Three findings, in increasing order of interest.

*k-NN averaging does not hide anyone.*  On MVN, MahalaMIA reads **1.000 at
every level on both cohorts**, including averaging over 25 neighbours, while
utility falls to 0.72-0.82.  Averaging records preserves the covariance almost
exactly, and the covariance is what the attack reads.  This is the cleanest
demonstration in the paper that a defence has to target the channel: it is pure
utility loss for no privacy at all.

*The row shuffle is the knob that works.*  Shuffling 75% of rows per gene takes
ALS/CVAE from 0.999 to **0.544 at utility 0.83**, and MSCCR/CVAE to 0.519 at
0.74.  It is the only perturbation that attacks the covariance directly, and it
is also the one that leaves the marginals untouched -- which is the mirror
image of DP-CVAE, where the marginals survive and the covariance does not.

*Gaussian noise is middling and expensive.*  Two standard deviations are needed
to reach AUC 0.56-0.61, at utility 0.61-0.86 and with correlation MAE blown out
to 0.22-0.39.

The comparison that should probably be the point of the section: on ALS/CVAE
the shuffle at 0.75 sits at **0.544 AUC / 0.83 utility**, while DP-PGM at the
same utility (epsilon=10, 0.82) reads **0.729**.  An unaccounted heuristic
dominates the accounted mechanism on the empirical frontier, and carries no
guarantee whatsoever.  That tension is worth stating plainly rather than
resolving.

**Artifacts.** `scripts/adhoc_noise.py`,
`configs/experiments/adhoc_noise_{als,msccr}.yaml`, the post-hoc section of
`results/DP_LADDERS.md`, the `adhoc:*` rows of `results/dp_ladders.csv`, and
the ad-hoc series on `paper/Fig/dp_frontier`.

**Candidate home.** `sec:noise` as a third subsection, or `sec:gov-release` as
the "if you will not use DP" paragraph.  The frontier figure already carries
all three mechanisms, so it may need no new float.

**Decisions for Steven.** (a) How prominent?  I think the k-NN result deserves
a sentence in the main text wherever we discuss defences, because "averaging
records protects people" is a belief a reader may arrive with.  (b) Do we
extend to the three larger cohorts and the DP-PGM base?  The script has
`--prune` for the disk cost; it is a few hours of CPU per cohort.  (c) Does the
"heuristic beats DP on the frontier" comparison go in, given it invites a
reviewer to ask why we recommend DP at all?  My view is yes, with the guarantee
asymmetry stated in the same breath.

**Still missing.** BRCA, COMBINED and GTEx; the DP-PGM and the SOTA generators
as bases.  Nothing blocking.

---

## 5. Prevalence sweep, with the metric fixed -- ready

**Question.** The challenge evaluates on a balanced candidate pool.  What
happens to a realistic one, where members are rare?

**What was run.** Candidate pools at prevalence {0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8} built from the
stored per-record scores of the existing grid, for every cohort and the
strongest attack per generator, reporting AUC, TPR at 1% FPR, PPV, AUPR, and
TPR at a precision floor of 50% and of 90%.

**Headline.** AUC and TPR-at-fixed-FPR are *mathematically invariant* to pool
prevalence -- they are computed within each class, so diluting the non-members
changes neither.  Only the precision-based metrics fall, and they fall hard.
The honest way to report a realistic pool is therefore **TPR at 90%
precision**, and at 1% prevalence MahalaMIA on ALS/CVAE still identifies 0.997
of members at that precision while MAMA-MIA on GTEx/DP-PGM identifies 0.002.

**Artifacts.** `scripts/prevalence_sweep.py`, `paper/Fig/prevalence.{pdf,png}`,
`paper/Fig/data/prevalence.csv`.

**Candidate home.** `sec:exp-threat`, one paragraph plus the figure; or the
supplement with a sentence in the main text.  The invariance argument is short
enough to state in the text and saves a reviewer the objection.

**Decisions for Steven.** Figure or sentence?  The invariance half is a
one-liner; the TPR-at-90%-precision half wants the figure.

**Still missing.** Nothing.

---

## 6. The adversary heat map -- ready (figure applied)

Steven's `heat_adv.py`, folded into `scripts/paper_figures.py` as
`fig_adversary()`.  Replaces `tab:adversary` with a heat map of the same 18
rows; the numbers are hard-coded from the table and round-trip identically.
Lives at `paper/Fig/adversary.{pdf,png}` with its data CSV.  `attack_grid`
moved to the supplement, label `fig:grid` unchanged.

**One concern to look at.**  In the exposure figure, the 2026-12-28 23:32 edit
made the designed-for marker filled in the family colour.  Whenever the
designed-for attack and the strongest of our attacks are both MeLoMIA -- which
is most cells -- the two markers are now the same filled shape in the same
colour and cannot be told apart, in the panel or in the legend.

---

## 7. Three fixes that changed what can be run -- ready

Small, but each one unblocked a result and each needs a Methods footnote at
most.

- `mia/attacks/generic.py`: the two confidence attacks now return a constant
  score when the release carries a single label, instead of raising.  A DP
  label histogram is a noisy count, and on a small or unbalanced cohort the
  noise can wipe out every class but one; sklearn refuses to fit, which used to
  stop the whole sweep.  A constant score is chance, which is the honest
  reading.  This cannot have changed any stored number, because the old code
  raised.
- `mia/generators/dpcvae.py`: Opacus would not calibrate the noise for the
  private label histogram below about epsilon=30, and the accountant needed
  switching from PRV to RDP above epsilon=100.
- `scripts/pgm_eps_sweep.py`: grids with no `mamamia_v2` block borrow the
  standard one, since every config in the repo that defines it gives it the
  same parameters.  In the end this was not needed -- the numbers were read
  from `results/index.csv` instead -- but it is harmless and left in.

---

## 8. MeLoMIA-TabSyn on the three new cohorts -- partial

**Question.** Fills the last hole in the attack grid: the shadow-based attack
against the strongest generator, on the cohorts that never had it.

**State as of 2026-12-30 22:15.**  Two of the five stages are closed and the
third is running on both cards.

| cohort | K | AUC | TPR at 1% FPR | replaces a fallback of |
|---|---|---|---|---|
| ALS | 10 | 0.8427 +- 0.017 | 0.540 | MeLoMIA-ND 0.660 |
| ALS | 20 | 0.8499 +- 0.015 | 0.578 | -- |
| MSCCR | 10 | 0.8165 +- 0.006 | 0.558 | MeLoMIA-ND 0.637 |
| BRCA | 10 / 30 | 0.6965 / 0.7059 | 0.370 / 0.383 | -- |
| COMBINED | 10 / 20 | 0.8048 / 0.8165 | 0.259 / 0.298 | -- |

Two readings are now firm enough to put in prose.  **The family-matched attack
is worth its cost on the new cohorts**: it gains about +0.18 AUC over the
MeLoMIA-ND substitution on both ALS and MSCCR, which is the opposite of what
BRCA predicted and is the same size of jump twice.  **K is close to saturated at
10**: K=20 wins on every cohort that has both stacks, by +0.007 (ALS), +0.012
(COMBINED) and +0.009 (BRCA at K=30), each within one standard deviation over
splits -- so a cohort reported at K=10 is not materially weaker, which is the
argument for shipping GTEx at K=10 if that is all that lands.

Only GTEx still falls back to MeLoMIA-ND in `fig:exposure` (0.620); MSCCR's
fallback can come out of the caption now.  GTEx K=10 is on its last base shadows
(5, 6, 8 on GPU 0, 7 on GPU 1).  Both cards have been in use since 22:11 on
2026-12-30, with GPU 1 on the K=20 label so the two cards claim disjoint
shadows: it builds 20 and 19, which only the K=20 stage needs, and prepays that
stage while GPU 0 finishes K=10.

**Candidate home.** `tab:grid` and `fig:exposure`, which already have the
slots.  No new prose beyond removing the fallback sentence from the caption.

**Decisions for Steven.** If GTEx K=10 does not land in time, do we ship the
MeLoMIA-ND fallback with the caption as it stands, or leave the cell blank?

---

## 9. Approved, not started -- open

Four analyses Steven approved in an earlier session.  A, B and D read stored
per-record `scores.csv` files and need no GPU.

- **A, who leaks.** Per-record score agreement across attacks and generators,
  then exposure against outlyingness, class rarity, library size and samples
  per donor.  Likely home: a new subsection of `sec:exp-ablations`, or
  `sec:gov-release` if the answer is actionable.
- **B, rare classes.** Exposure by stratum against stratum size.  Likely home:
  alongside A; it is the cohort-size result at within-cohort scale, so it may
  share a figure with the DP-PGM cohort-size finding in 2.
- **C, which genes carry it.** Per-gene attribution and whether the implicated
  genes are biologically coherent.  Needs new compute.  Likely home:
  `sec:quality`, next to the DE and co-expression results.
- **D, copy or covariance.** Nearest-synthetic-record distance for training
  versus held-out donors.  Likely home: `sec:grid`, as the direct test of the
  copying signature that experiment 3 infers from TabSyn's channel profile.

(E, leave-one-donor-out, was offered and not selected.)

---

## 10. The preprocessing gap -- open, needs a decision before any run

Diagnosed in an earlier session, nothing launched.  The release-preprocessing
ablation in `results/preprocess_ablation.csv` covers only TCGA, and only the
neural generators -- it has no MVN, no Noisy-Diffusion, neither DP-PGM, and no
TabPFN, and no cohort outside TCGA.  The normalisation arm of the mismatch grid
*is* extensible to the three new cohorts from raw counts.

`sec:preprocessing` is a section of the paper with a thin experimental basis,
so this is worth a decision rather than a drift.  The question for Steven is
whether to (a) extend the ablation to the missing generators on TCGA only,
(b) extend the normalisation arm to all five cohorts, or (c) narrow what
`sec:preprocessing` claims to what has actually been measured.  (c) is free.

---

## 11. How far up the ladder DP-SGD has to go -- partial

**Question.** Steven, 2026-12-29: at which epsilon do utility and the attacks
start working -- 10^4, 10^5?  And, as a follow-up, does raising the per-sample
gradient clip change the answer?

**The accounting point first, because it reframes the second question.**  The
clip is *free in epsilon*, and that is not an omission on our side.  In DP-SGD
the L2 sensitivity of the gradient sum **is** the clip C -- one sample can move
that sum by at most C -- and the mechanism adds noise of scale sigma*C.  The
ratio the accountant sees is sigma alone, so Opacus calibrates sigma from
(epsilon, delta, sample rate, epochs) and its calibration function takes no clip
argument at all.  Every clip arm spends exactly the epsilon in its name, and
`report()` records what was spent; on the shipped ladder those readings are 95%
of target at every rung (the other 5% buys the private label histogram), with
`dp_end_to_end: true` throughout.  So the clip is not a privacy axis.  It is the
bias-versus-noise trade *inside* one fixed budget: a small C biases every
per-sample gradient toward the clipping direction, a large C leaves the
gradients alone but multiplies the absolute noise by the same factor.  At
epsilon=10, sigma=6.88, so the noise on the gradient sum is 0.69 at C=0.1 and
68.8 at C=10.

**What was run.** The ladder extended to epsilon in {3000, 10^4, 10^5, 10^6} on
ALS and GTEx, five splits, the same seven attacks and the same fidelity metrics,
plus two arms at epsilon=10^6 that relax the clip from 0.1 to 1 and to 10.  The
accountant calibrates cleanly the whole way: sigma 0.53 at epsilon=1000, 0.26 at
10^4, 0.14 at 10^5, 0.068 at 10^6.  The non-private `cvae` target is the
epsilon=infinity endpoint and was already measured.  A clip sweep at the
epsilons that matter -- C in {0.3, 1, 3, 10} crossed with epsilon in
{10, 100, 1000}, ALS -- is still running.

**Headline.** Two answers, and they point opposite ways.

*The attacks never start working.*  Across the extended ladder the strongest
attack reads 0.501 to 0.520.  The highest cell anywhere, at any epsilon up to a
million, is **0.520** (ALS, epsilon=10^6, MahalaMIA); GTEx peaks at 0.507.  So
the chance-everywhere result is not an artifact of stopping the ladder at 1000.

*The utility does come back, but only absurdly late.*  It climbs monotonically
on GTEx -- 0.751 at epsilon=1000, 0.824 at 3000, 0.831 at 10^4, 0.887 at 10^5,
**0.916 at 10^6** against 0.993 non-private -- and correlation MAE falls 0.193 to
0.139 against 0.048.  ALS is noisier and caps lower: 0.532, 0.612, 0.558, 0.705,
0.658 against 0.964, with correlation MAE 0.468 to 0.283 against 0.051.  So DP-SGD
can reproduce most of this data, at an epsilon five orders of magnitude past
anything anyone would accept as a guarantee -- and even there it leaks nothing.

*Raising the clip makes it worse, not better.*  I predicted C=0.1 was too small
for 978 features and that the optimum would be nearer 1.  That was wrong, and
clearly so.  At epsilon=10^6 the utility ratio falls monotonically as the clip
rises: GTEx 0.916 (C=0.1) -> 0.566 (C=1) -> **0.096** (C=10), and ALS 0.658 ->
0.537 -> 0.366, with Wasserstein distance rising 0.25 -> 0.43 -> 1.09 on GTEx.
The reading that fits: the typical per-sample gradient norm is already at or
below 0.1, so clipping there barely bites, and raising C only multiplies the
noise.  The challenge baseline's untuned C=0.1 is near-optimal, and the utility
cap is therefore not a clipping artifact.  That closes an obvious reviewer
objection -- "you ran DP-SGD with one untuned hyperparameter and called the
mechanism inadequate" -- in the direction that strengthens the claim.

**Artifacts.** `configs/experiments/dpcvae_eps_high_{als,gtex}.yaml`,
`configs/experiments/dpcvae_clip_als.yaml`; `results/dpcvae_clip.csv` and the
clip section of `results/DP_LADDERS.md` (`clip_table` / `clip_markdown` in
`scripts/dp_ladders.py`, which also keeps the clip arms out of the main ladder
so they cannot collapse into one epsilon cell); logs under
`logs/dp_study/dpcvae_{high,clip}_*.log`.

**Candidate home.** The attack half is one sentence in `sec:noise` closing off
the "but you did not try a high enough epsilon" objection, and it is worth the
sentence precisely because it is a null.  The utility half belongs in
`sec:gov-dp`, since "DP-SGD can reproduce this data, at epsilon=10^6" is the
sharpest possible statement of the appropriateness question.  The clip result is
a Methods or appendix footnote; its job is to say the knob was tuned.

**Decisions for Steven.** (a) Does the extended ladder go on the epsilon figure
as published, making the x-axis span 0.1 to 10^6?  It would make the two
mechanisms' curves much harder to read against each other, so my inclination is
to keep the figure at 0.1-1000 and put 3000-10^6 in the supplement with a
sentence in the main text.  (b) Is the clip result worth a figure, or does the
footnote carry it?

**The clip sweep at realistic budgets landed 2026-12-29 23:57, and the ordering
holds everywhere.**  On ALS, C=0.1 is best or tied-best at epsilon 10, 100 and
1000, and the degradation as the clip rises is monotone in fidelity at every
budget: Wasserstein distance goes 16.3 -> 18.8 across C=0.1..10 at epsilon=10,
**1.47 -> 2.00 -> 10.6 -> 15.5 -> 17.1 at epsilon=100**, and 0.51 -> 0.73 ->
2.11 -> 11.6 -> 15.8 at epsilon=1000, where the utility ratio also falls 0.532
-> 0.412 -> 0.366 and then stays pinned at ALS's floor.  At epsilon=10 the
utility ratio is already at that floor for every clip, so only W1 can see the
difference -- and it still does.  Nothing in the sweep suggests a better clip
exists; the baseline's untuned 0.1 is the right end of the range on this data,
at every budget tested.

**One cell to be honest about.**  The highest attack reading anywhere in the
whole DP-CVAE study is **0.544**, at ALS / epsilon=100 / C=0.3, from Conf-LR
(splits 0.505, 0.508, 0.548, 0.574, 0.583; SE 0.016, so 2.75 SE above chance).
It is above the 0.534 ceiling quoted elsewhere in this ledger, so that figure
should be stated as 0.544 once the clip arms are counted.  Three reasons not to
read much into it, and one reason to check: it does not reproduce at the
neighbouring clips (0.508 at C=0.1, 0.512 at C=1) or at the neighbouring
epsilons; the clip arms contribute roughly 140 attack x arm cells, in which a
single 2.75-SE excursion is about what chance produces; and the zCDP bound at
epsilon=100 is already 1.000, so nothing is violated.  But if the paper wants to
quote a hard empirical ceiling for DP-SGD, that one cell deserves a
confirmation run at more splits rather than a footnote.

**Still missing.** Only ALS and GTEx have the high rungs, and only ALS has the
clip sweep; the other three cohorts stop at epsilon=1000 at the shipped clip.
