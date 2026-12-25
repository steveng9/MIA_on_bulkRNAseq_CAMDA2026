#!/bin/bash
# Hakime's experiment 3 (adversary restricted to k genes) on the three cohorts
# that never ran it.
#
# results/perturb/gene_subsets_default.csv covers BRCA and COMBINED only.
# Unlike the other two robustness studies this one is cohort-agnostic: it needs
# nothing but the release, its labels and an auxiliary set, all of which GTEx,
# MSCCR and ALS have.  (aux_mismatch.py and candidate_mismatch.py are NOT
# extensible this way -- they depend on an external matched cohort of the same
# tissue, GSE58135 for BRCA and the GDC/TOIL recomputes of the same TCGA
# samples, and no such companion exists for GTEx, MSCCR or ALS.)
#
# Settings follow scripts/perturb/run_default_mahalamia.sh exactly, so the new
# rows are comparable with the ones already in the table: the paper's MahalaMIA
# only, under the _default tag.
#
# Sequential by cohort on purpose.  All three would write the same CSV, which
# the script rebuilds by globbing the whole parts directory at the end, so three
# at once would race on that last write and whichever finished first could have
# its parts missed.  One cohort is about two minutes, so there is nothing to win.
#
#   nohup bash scripts/queue_fill_gene_subsets.sh > logs/fill_genes/nohup.log 2>&1 &
cd ~/MIA_on_bulkRNAseq_CAMDA2026
PY=/home/golobs/miniconda3/envs/recon_/bin/python
L=logs/fill_genes
mkdir -p $L
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PERTURB_TAG=_default PERTURB_ATTACKS="MahalaMIA"
stamp() { echo "### [$(date -u +%m-%d\ %H:%M)] $*" | tee -a $L/progress.log; }
TS="tabsyn@class_freq=train,diff_schedule=steps,latent_scale=std,preprocess=clip:0.001:0.999+standard"
PGM="pgm@binning=dp_quantile,edge_estimator=threshold,n_bins=16"

for ds in GTEX MSCCR ALS; do
  # ALS forks the challenge generator, so it has no plain `pgg` target.
  chal=pgg
  [ "$ds" = ALS ] && chal=pgg@bin_mean=corrected
  stamp "start $ds"
  nice -n 5 taskset -c 0-5,24-29 $PY -W ignore scripts/perturb/gene_subsets.py \
    --dataset "$ds" --jobs 8 --tag _default \
    --generators mvn cvae nd "$chal" "$PGM" "$TS" tabpfn > $L/$ds.log 2>&1
  stamp "end $ds (exit $?)"
done
stamp "FILL_GENES_DONE"
