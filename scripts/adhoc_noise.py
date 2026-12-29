#!/usr/bin/env python
"""Ad-hoc protection: perturb a finished release and re-attack it.

    python scripts/adhoc_noise.py --datasets ALS MSCCR --bases mvn cvae
    python scripts/adhoc_noise.py --datasets ALS --prune    # delete the releases after scoring

Steven's note (2026-12-28): the DP section should answer "is DP appropriate
here", which needs something to compare DP against.  Formal DP buys its
guarantee by adding noise *inside* the fit, where it also destroys the model.
The obvious cheaper thing a data holder might do instead is to perturb the
release *after* the fact, with no accounting at all.  This script does exactly
that, on the same cohorts, generators, attacks and fidelity metrics as the
epsilon ladders, so both land on one privacy-utility frontier
(`scripts/dp_ladders.py`).

Three perturbations, each a different thing to break:

  gaussian:s   add N(0, (s * sd_g)^2) to every released value, per gene g.
               Blurs everything at once; s is in units of the release's own
               per-gene spread, so it means the same thing on every cohort.
  shuffle:f    independently permute a fraction f of the rows within each gene.
               Every one-way marginal is preserved *exactly* and only the joint
               structure is destroyed -- so it isolates the covariance channel
               that MahalaMIA reads from the marginals MAMA-MIA reads.
  knn:k        replace each released row by the mean of itself and its k - 1
               nearest neighbours in the release.  Aggregation, not noise: the
               usual non-DP answer to "don't publish individuals".

The perturbed release is written as a target variant of its base
(`mvn@release_noise=shuffle:0.5`), so every attack, the fidelity scorer and
results/index.csv treat it as an ordinary release and nothing downstream had to
change.  These variants are not trainable: `build_target` would reject the
unknown parameter, which is the loud failure we want if something ever tries.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mia import datasets as D  # noqa: E402
from mia import targets as T  # noqa: E402

LEVELS = {
    "gaussian": [0.1, 0.25, 0.5, 1.0, 2.0],
    "shuffle": [0.1, 0.25, 0.5, 0.75, 1.0],
    "knn": [2, 3, 5, 10, 25],
}
ATTACKS = ["mahalamia", "mamamia_v2", "redsigma", "generic_mc", "generic_gan_leaks",
           "generic_conf_lr", "generic_conf_rf"]
GRID = {"BRCA": "paper_grid_brca.yaml", "COMBINED": "paper_grid_combined.yaml",
        "GTEX": "paper_grid_gtex.yaml", "MSCCR": "paper_grid_mscr.yaml",
        "ALS": "paper_grid_als.yaml"}


def perturb(X: np.ndarray, mode: str, level: float, rng: np.random.Generator) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if mode == "gaussian":
        return X + rng.normal(0.0, level * X.std(axis=0, keepdims=True), X.shape)
    if mode == "shuffle":
        out = X.copy()
        n = len(X)
        k = int(round(level * n))
        if k < 2:
            return out
        for j in range(X.shape[1]):          # a fresh set of rows for every gene
            idx = rng.choice(n, size=k, replace=False)
            out[idx, j] = out[rng.permutation(idx), j]
        return out
    if mode == "knn":
        k = int(level)
        # squared distances in blocks, so a big release does not need an n x n
        # matrix in one piece
        out = np.empty_like(X)
        sq = (X ** 2).sum(1)
        for i in range(0, len(X), 512):
            blk = X[i:i + 512]
            d = np.maximum(sq[i:i + 512, None] + sq[None, :] - 2 * blk @ X.T, 0)
            nn = np.argpartition(d, kth=min(k, len(X) - 1), axis=1)[:, :k]
            out[i:i + 512] = X[nn].mean(axis=1)
        return out
    raise ValueError(f"unknown mode {mode!r}")


def name(base: str, mode: str, level: float) -> str:
    lv = f"{level:g}"
    return f"{base}@release_noise={mode}:{lv}"


def write_variant(dataset: str, base: str, split: int, mode: str, level: float,
                  force: bool = False) -> str:
    gen = name(base, mode, level)
    if T.exists(dataset, gen, split) and not force:
        return gen
    src = T.load_target(dataset, base, split)
    # crc32, not hash(): Python salts string hashes per process, so a hash seed
    # would make the same variant unreproducible from one run to the next.
    tag = f"{base}|{mode}|{lv_key(level)}".encode()
    rng = np.random.default_rng(1000 * split + zlib.crc32(tag) % 9973)
    Xp = perturb(src["X"], mode, level, rng)
    f = T._files(dataset, gen, split)
    f["dir"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(Xp, columns=D.gene_names(dataset)).to_csv(f["X"], index=False,
                                                           float_format="%.5g")
    pd.DataFrame({"label": src["y_str"]}).to_csv(f["y"], index=False)
    f["meta"].write_text(json.dumps({
        "dataset": dataset, "generator": base, "target": gen, "split": split,
        "params": {"release_noise": f"{mode}:{level:g}"},
        "source": "post-hoc perturbation of a finished release",
        "base_target": base, "mode": mode, "level": level,
        "n_synthetic": int(len(Xp)), "built_by": "scripts/adhoc_noise.py",
    }, indent=2))
    return gen


def lv_key(level: float) -> str:
    return f"{level:g}"


def config(dataset: str, gens: list[str], out: Path) -> Path:
    grid = yaml.safe_load((ROOT / "configs" / "experiments" / GRID[dataset]).read_text())
    cfg = dict(name=f"adhoc_noise_{dataset.lower()}", dataset=dataset,
               notes="post-hoc perturbation of a finished release "
                     "(scripts/adhoc_noise.py); no retraining, no accounting",
               device="cuda", generators=gens, splits=[1, 2, 3, 4, 5],
               attacks={k: grid["attacks"][k] for k in ATTACKS if k in grid["attacks"]})
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, width=100))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--datasets", nargs="+", default=["ALS", "MSCCR"])
    p.add_argument("--bases", nargs="+", default=["mvn", "cvae"])
    p.add_argument("--modes", nargs="+", default=list(LEVELS))
    p.add_argument("--splits", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--prune", action="store_true",
                   help="delete the perturbed releases once they are scored")
    p.add_argument("--write-only", action="store_true")
    a = p.parse_args()

    py = "/home/golobs/miniconda3/envs/recon_/bin/python"
    for ds in a.datasets:
        gens = []
        for base in a.bases:
            for mode in a.modes:
                for level in LEVELS[mode]:
                    for s in a.splits:
                        if not T.exists(ds, base, s):
                            print(f"  {ds}/{base} split {s}: base not built, skipping")
                            continue
                        g = write_variant(ds, base, s, mode, level)
                    if T.exists(ds, name(base, mode, level), a.splits[0]):
                        gens.append(name(base, mode, level))
        print(f"{ds}: {len(gens)} perturbed releases", flush=True)
        if a.write_only or not gens:
            continue
        cfg = config(ds, gens, ROOT / "configs" / "experiments"
                     / f"adhoc_noise_{ds.lower()}.yaml")
        subprocess.run([py, "-W", "ignore", "scripts/run_experiment.py", str(cfg)],
                       cwd=ROOT, check=False)
        subprocess.run([py, "-W", "ignore", "scripts/eval_fidelity.py", "--dataset", ds,
                        "--generators", *gens], cwd=ROOT, check=False,
                       env={**os.environ, "CAMDA_FIDELITY_THREADS": "4"})
        if a.prune:
            for g in gens:
                for s in a.splits:
                    d = T._files(ds, g, s)["dir"]
                    if d.exists():
                        shutil.rmtree(d)
            print(f"{ds}: perturbed releases deleted; the rows stay in results/")


if __name__ == "__main__":
    main()
