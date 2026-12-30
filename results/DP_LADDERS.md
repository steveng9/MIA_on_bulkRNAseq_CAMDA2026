# Two DP mechanisms on one epsilon ladder

Written by `scripts/dp_ladders.py`; see its docstring for where each
number comes from.  AUC is the strongest attack of the suite that was
run on that mechanism, averaged over splits; utility is the TSTR macro
F1 of the release divided by the same classifier's score on real data.

## DP-CVAE (DP-SGD)

### TCGA-BRCA

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | redsigma | 0.514 | 0.062 | 15.360 | 0.178 | 0.508 |
| 0.3 | redsigma | 0.509 | 0.131 | 15.003 | 0.179 | 0.523 |
| 1 | mahalamia | 0.503 | 0.171 | 14.257 | 0.179 | 0.569 |
| 3 | redsigma | 0.507 | 0.171 | 12.883 | 0.179 | 0.682 |
| 10 | generic conf_lr | 0.503 | 0.236 | 1.266 | 0.212 | 0.909 |
| 30 | redsigma | 0.512 | 0.362 | 0.570 | 0.217 | 0.999 |
| 100 | generic conf_lr | 0.511 | 0.415 | 0.475 | 0.215 | 1.000 |
| 300 | redsigma | 0.509 | 0.455 | 0.478 | 0.233 | 1.000 |
| 1000 | generic conf_rf | 0.509 | 0.561 | 0.483 | 0.296 | 1.000 |

### TCGA-COMBINED

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | generic conf_rf | 0.506 | 0.023 | 12.431 | 0.186 | 0.508 |
| 0.3 | generic conf_lr | 0.504 | 0.022 | 11.795 | 0.187 | 0.523 |
| 1 | redsigma | 0.502 | 0.034 | 10.049 | 0.187 | 0.569 |
| 3 | generic mc | 0.501 | 0.073 | 0.716 | 0.230 | 0.682 |
| 10 | mamamia_v2 | 0.502 | 0.180 | 0.475 | 0.225 | 0.909 |
| 30 | generic conf_rf | 0.504 | 0.341 | 0.470 | 0.254 | 0.999 |
| 100 | mamamia_v2 | 0.502 | 0.505 | 0.431 | 0.288 | 1.000 |
| 300 | mamamia_v2 | 0.503 | 0.579 | 0.405 | 0.268 | 1.000 |
| 1000 | generic conf_rf | 0.504 | 0.640 | 0.376 | 0.234 | 1.000 |

### GTEx

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | generic conf_lr | 0.504 | 0.028 | 15.926 | 0.253 | 0.508 |
| 0.3 | mamamia_v2 | 0.503 | 0.024 | 15.221 | 0.253 | 0.523 |
| 1 | generic conf_rf | 0.503 | 0.045 | 13.550 | 0.253 | 0.569 |
| 3 | mahalamia | 0.501 | 0.116 | 1.264 | 0.279 | 0.682 |
| 10 | generic conf_lr | 0.503 | 0.241 | 0.567 | 0.275 | 0.909 |
| 30 | mamamia_v2 | 0.503 | 0.497 | 0.462 | 0.291 | 0.999 |
| 100 | generic conf_lr | 0.507 | 0.616 | 0.401 | 0.261 | 1.000 |
| 300 | generic conf_lr | 0.504 | 0.700 | 0.361 | 0.222 | 1.000 |
| 1000 | mamamia_v2 | 0.505 | 0.751 | 0.320 | 0.193 | 1.000 |
| 3000 | mamamia_v2 | 0.505 | 0.824 | 0.296 | 0.173 | -- |
| 10000 | mamamia_v2 | 0.506 | 0.831 | 0.275 | 0.160 | -- |
| 100000 | mamamia_v2 | 0.507 | 0.887 | 0.255 | 0.147 | -- |
| 1e+06 | mamamia_v2 | 0.506 | 0.916 | 0.246 | 0.139 | -- |

### MSCCR

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | generic conf_lr | 0.501 | 0.159 | 24.163 | 0.272 | 0.508 |
| 0.3 | generic conf_rf | 0.504 | 0.199 | 23.513 | 0.272 | 0.523 |
| 1 | generic conf_lr | 0.508 | 0.204 | 22.364 | 0.272 | 0.569 |
| 3 | generic conf_rf | 0.511 | 0.185 | 20.490 | 0.272 | 0.682 |
| 10 | redsigma | 0.501 | 0.233 | 5.425 | 0.275 | 0.909 |
| 30 | generic conf_rf | 0.502 | 0.435 | 1.341 | 0.285 | 0.999 |
| 100 | redsigma | 0.504 | 0.459 | 0.638 | 0.286 | 1.000 |
| 300 | generic conf_rf | 0.513 | 0.484 | 0.508 | 0.287 | 1.000 |
| 1000 | generic conf_rf | 0.506 | 0.489 | 0.477 | 0.286 | 1.000 |

### ALS

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | mamamia_v2 | 0.506 | 0.118 | 20.687 | 0.481 | 0.508 |
| 0.3 | mahalamia | 0.500 | 0.223 | 20.347 | 0.482 | 0.523 |
| 1 | generic conf_lr | 0.513 | 0.315 | 19.502 | 0.482 | 0.569 |
| 3 | generic conf_lr | 0.512 | 0.366 | 18.513 | 0.482 | 0.682 |
| 10 | generic conf_lr | 0.511 | 0.366 | 16.344 | 0.481 | 0.909 |
| 30 | generic conf_lr | 0.534 | 0.366 | 6.114 | 0.478 | 0.999 |
| 100 | generic conf_lr | 0.508 | 0.366 | 1.472 | 0.478 | 1.000 |
| 300 | generic conf_rf | 0.510 | 0.452 | 0.741 | 0.475 | 1.000 |
| 1000 | mamamia_v2 | 0.511 | 0.532 | 0.507 | 0.468 | 1.000 |
| 3000 | generic conf_lr | 0.507 | 0.612 | 0.480 | 0.454 | -- |
| 10000 | mamamia_v2 | 0.506 | 0.558 | 0.495 | 0.429 | -- |
| 100000 | mahalamia | 0.515 | 0.705 | 0.484 | 0.346 | -- |
| 1e+06 | mahalamia | 0.520 | 0.658 | 0.363 | 0.283 | -- |

## DP-PGM (noisy marginals)

### TCGA-BRCA

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | MAMA-MIA v1 | 0.500 | 0.198 | 8.741 | 0.180 | 0.508 |
| 0.3 | MahalaMIA | 0.508 | 0.177 | 8.493 | 0.233 | 0.523 |
| 1 | MAMA-MIA | 0.509 | 0.171 | 7.465 | 0.213 | 0.569 |
| 3 | MAMA-MIA | 0.567 | 0.486 | 3.738 | 0.173 | 0.682 |
| 10 | MAMA-MIA | 0.756 | 0.698 | 0.443 | 0.148 | 0.909 |
| 30 | MAMA-MIA | 0.894 | 0.830 | 0.154 | 0.135 | 0.999 |
| 100 | MAMA-MIA | 0.942 | 0.841 | 0.074 | 0.134 | 1.000 |
| 300 | MAMA-MIA | 0.964 | 0.871 | 0.054 | 0.135 | 1.000 |
| 1000 | MAMA-MIA | 0.971 | 0.862 | 0.048 | 0.135 | 1.000 |

### TCGA-COMBINED

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | MAMA-MIA | 0.501 | 0.036 | 7.058 | 0.183 | 0.508 |
| 0.3 | MAMA-MIA | 0.501 | 0.049 | 5.920 | 0.199 | 0.523 |
| 1 | MAMA-MIA | 0.527 | 0.538 | 1.967 | 0.177 | 0.569 |
| 3 | MAMA-MIA | 0.575 | 0.803 | 0.333 | 0.143 | 0.682 |
| 10 | MAMA-MIA | 0.649 | 0.922 | 0.100 | 0.130 | 0.909 |
| 30 | MAMA-MIA | 0.656 | 0.943 | 0.053 | 0.128 | 0.999 |
| 100 | MAMA-MIA | 0.678 | 0.952 | 0.041 | 0.126 | 1.000 |
| 300 | MAMA-MIA | 0.677 | 0.950 | 0.035 | 0.127 | 1.000 |
| 1000 | MAMA-MIA | 0.673 | 0.946 | 0.034 | 0.128 | 1.000 |

### GTEx

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | MAMA-MIA | 0.501 | 0.037 | 9.007 | 0.250 | 0.508 |
| 0.3 | MAMA-MIA | 0.508 | 0.085 | 7.787 | 0.261 | 0.523 |
| 1 | MAMA-MIA | 0.529 | 0.592 | 2.579 | 0.243 | 0.569 |
| 3 | MAMA-MIA | 0.568 | 0.911 | 0.405 | 0.191 | 0.682 |
| 10 | MAMA-MIA | 0.648 | 0.981 | 0.115 | 0.159 | 0.909 |
| 30 | MAMA-MIA | 0.667 | 0.987 | 0.057 | 0.154 | 0.999 |
| 100 | MAMA-MIA | 0.671 | 0.987 | 0.044 | 0.155 | 1.000 |
| 300 | MAMA-MIA | 0.679 | 0.988 | 0.043 | 0.154 | 1.000 |
| 1000 | MAMA-MIA | 0.675 | 0.988 | 0.036 | 0.154 | 1.000 |

### MSCCR

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | MAMA-MIA | 0.508 | 0.190 | 13.880 | 0.270 | 0.508 |
| 0.3 | MAMA-MIA v1 | 0.502 | 0.200 | 13.319 | 0.295 | 0.523 |
| 1 | MAMA-MIA | 0.513 | 0.250 | 10.469 | 0.284 | 0.569 |
| 3 | MAMA-MIA | 0.587 | 0.516 | 2.432 | 0.268 | 0.682 |
| 10 | MAMA-MIA | 0.779 | 0.706 | 0.280 | 0.261 | 0.909 |
| 30 | MAMA-MIA | 0.879 | 0.764 | 0.114 | 0.259 | 0.999 |
| 100 | MAMA-MIA | 0.946 | 0.839 | 0.059 | 0.258 | 1.000 |
| 300 | MAMA-MIA | 0.964 | 0.854 | 0.049 | 0.258 | 1.000 |
| 1000 | MAMA-MIA | 0.969 | 0.851 | 0.048 | 0.258 | 1.000 |

### ALS

| eps | strongest attack | AUC | utility | W1 | corr MAE | zCDP bound |
|---|---|---|---|---|---|---|
| 0.1 | MAMA-MIA v1 | 0.502 | 0.365 | 12.119 | 0.481 | 0.508 |
| 0.3 | MAMA-MIA v1 | 0.502 | 0.311 | 11.938 | 0.498 | 0.523 |
| 1 | MAMA-MIA | 0.508 | 0.366 | 11.059 | 0.498 | 0.569 |
| 3 | MAMA-MIA | 0.561 | 0.366 | 7.979 | 0.484 | 0.682 |
| 10 | MAMA-MIA | 0.729 | 0.822 | 1.210 | 0.478 | 0.909 |
| 30 | MAMA-MIA | 0.896 | 0.769 | 0.254 | 0.473 | 0.999 |
| 100 | MAMA-MIA | 0.890 | 0.843 | 0.096 | 0.472 | 1.000 |
| 300 | MAMA-MIA | 0.940 | 0.867 | 0.060 | 0.472 | 1.000 |
| 1000 | MAMA-MIA | 0.946 | 0.840 | 0.053 | 0.472 | 1.000 |

## Post-hoc perturbation of a finished release (no accounting)

The same attacks and the same fidelity metrics, on a release that was
perturbed after the fact rather than fitted privately.

### MSCCR, cvae, post-hoc Gaussian noise

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.998 | 0.979 | 0.184 | 0.045 |
| 0.25 | mahalamia | 0.968 | 0.942 | 0.170 | 0.050 |
| 0.5 | mahalamia | 0.846 | 0.921 | 0.131 | 0.075 |
| 1 | generic gan_leaks | 0.694 | 0.920 | 0.146 | 0.143 |
| 2 | generic gan_leaks | 0.582 | 0.746 | 0.621 | 0.217 |

### ALS, cvae, post-hoc Gaussian noise

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.986 | 0.931 | 0.170 | 0.049 |
| 0.25 | mahalamia | 0.939 | 0.952 | 0.157 | 0.049 |
| 0.5 | mahalamia | 0.851 | 0.915 | 0.123 | 0.095 |
| 1 | generic gan_leaks | 0.723 | 0.901 | 0.163 | 0.239 |
| 2 | mahalamia | 0.601 | 0.860 | 0.645 | 0.386 |

### MSCCR, cvae, k-NN averaging

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 2 | mahalamia | 0.999 | 0.901 | 0.227 | 0.051 |
| 3 | mahalamia | 0.999 | 0.883 | 0.254 | 0.060 |
| 5 | mahalamia | 0.998 | 0.857 | 0.286 | 0.074 |
| 10 | mahalamia | 0.998 | 0.822 | 0.327 | 0.096 |
| 25 | mahalamia | 0.996 | 0.705 | 0.374 | 0.124 |

### ALS, cvae, k-NN averaging

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 2 | mahalamia | 0.992 | 0.923 | 0.195 | 0.064 |
| 3 | mahalamia | 0.991 | 0.906 | 0.211 | 0.078 |
| 5 | mahalamia | 0.987 | 0.880 | 0.233 | 0.100 |
| 10 | mahalamia | 0.982 | 0.852 | 0.264 | 0.134 |
| 25 | mahalamia | 0.965 | 0.761 | 0.306 | 0.181 |

### MSCCR, cvae, per-gene row shuffle

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.844 | 0.918 | 0.187 | 0.070 |
| 0.25 | mahalamia | 0.702 | 0.904 | 0.187 | 0.127 |
| 0.5 | mahalamia | 0.597 | 0.779 | 0.187 | 0.204 |
| 0.75 | mahalamia | 0.519 | 0.739 | 0.187 | 0.252 |
| 1 | mamamia_v2 | 0.506 | 0.351 | 0.187 | 0.268 |

### ALS, cvae, per-gene row shuffle

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.855 | 0.946 | 0.173 | 0.089 |
| 0.25 | mahalamia | 0.737 | 0.931 | 0.173 | 0.203 |
| 0.5 | mahalamia | 0.612 | 0.882 | 0.173 | 0.356 |
| 0.75 | mahalamia | 0.544 | 0.829 | 0.173 | 0.449 |
| 1 | mamamia_v2 | 0.527 | 0.365 | 0.173 | 0.480 |

### MSCCR, mvn, post-hoc Gaussian noise

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 1.000 | 0.834 | 0.275 | 0.047 |
| 0.25 | mahalamia | 0.990 | 0.821 | 0.301 | 0.049 |
| 0.5 | mahalamia | 0.864 | 0.844 | 0.389 | 0.068 |
| 1 | mahalamia | 0.684 | 0.721 | 0.695 | 0.138 |
| 2 | mahalamia | 0.563 | 0.611 | 1.547 | 0.215 |

### ALS, mvn, post-hoc Gaussian noise

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 1.000 | 0.821 | 0.272 | 0.054 |
| 0.25 | mahalamia | 0.991 | 0.843 | 0.296 | 0.067 |
| 0.5 | mahalamia | 0.919 | 0.841 | 0.379 | 0.124 |
| 1 | mahalamia | 0.753 | 0.785 | 0.677 | 0.257 |
| 2 | mahalamia | 0.607 | 0.738 | 1.521 | 0.390 |

### MSCCR, mvn, k-NN averaging

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 2 | mahalamia | 1.000 | 0.817 | 0.145 | 0.068 |
| 3 | mahalamia | 1.000 | 0.754 | 0.117 | 0.086 |
| 5 | mahalamia | 1.000 | 0.805 | 0.127 | 0.109 |
| 10 | mahalamia | 1.000 | 0.778 | 0.167 | 0.136 |
| 25 | mahalamia | 1.000 | 0.715 | 0.226 | 0.165 |

### ALS, mvn, k-NN averaging

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 2 | mahalamia | 1.000 | 0.831 | 0.187 | 0.071 |
| 3 | mahalamia | 1.000 | 0.871 | 0.161 | 0.096 |
| 5 | mahalamia | 1.000 | 0.814 | 0.155 | 0.129 |
| 10 | mahalamia | 1.000 | 0.764 | 0.168 | 0.171 |
| 25 | mahalamia | 1.000 | 0.816 | 0.206 | 0.218 |

### MSCCR, mvn, per-gene row shuffle

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.895 | 0.818 | 0.270 | 0.065 |
| 0.25 | mahalamia | 0.723 | 0.788 | 0.270 | 0.120 |
| 0.5 | mahalamia | 0.596 | 0.760 | 0.270 | 0.201 |
| 0.75 | mahalamia | 0.514 | 0.686 | 0.270 | 0.251 |
| 1 | mamamia_v2 | 0.502 | 0.368 | 0.270 | 0.268 |

### ALS, mvn, per-gene row shuffle

| level | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.937 | 0.809 | 0.267 | 0.114 |
| 0.25 | mahalamia | 0.792 | 0.803 | 0.267 | 0.224 |
| 0.5 | mahalamia | 0.634 | 0.787 | 0.267 | 0.364 |
| 0.75 | mahalamia | 0.541 | 0.765 | 0.267 | 0.451 |
| 1 | mahalamia | 0.505 | 0.363 | 0.267 | 0.480 |

## The per-sample gradient clip, at a fixed and fully accounted epsilon

The clip is free in epsilon -- sensitivity and noise scale together, so
Opacus calibrates sigma from (epsilon, delta, sample rate, epochs) and
never sees the clip.  Each arm below spends the epsilon in its name.
This is the bias-versus-noise trade inside one budget, not a privacy axis.

### ALS, epsilon = 10

| clip | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | generic conf_lr | 0.511 | 0.366 | 16.344 | 0.481 |
| 0.3 | generic conf_rf | 0.508 | 0.366 | 16.808 | 0.481 |
| 1 | generic conf_rf | 0.507 | 0.366 | 17.411 | 0.481 |
| 3 | generic conf_rf | 0.507 | 0.366 | 18.076 | 0.482 |
| 10 | generic gan_leaks | 0.502 | 0.366 | 18.803 | 0.482 |

### ALS, epsilon = 100

| clip | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | generic conf_lr | 0.508 | 0.366 | 1.472 | 0.478 |
| 0.3 | generic conf_lr | 0.544 | 0.365 | 2.003 | 0.477 |
| 1 | generic conf_rf | 0.512 | 0.366 | 10.575 | 0.477 |
| 3 | generic conf_rf | 0.504 | 0.366 | 15.528 | 0.480 |
| 10 | generic conf_rf | 0.504 | 0.366 | 17.072 | 0.481 |

### ALS, epsilon = 1000

| clip | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mamamia_v2 | 0.511 | 0.532 | 0.507 | 0.468 |
| 0.3 | generic conf_lr | 0.511 | 0.412 | 0.727 | 0.476 |
| 1 | generic conf_rf | 0.507 | 0.366 | 2.109 | 0.476 |
| 3 | generic conf_rf | 0.506 | 0.366 | 11.569 | 0.477 |
| 10 | generic conf_rf | 0.511 | 0.366 | 15.847 | 0.481 |

### ALS, epsilon = 1e+06

| clip | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mahalamia | 0.520 | 0.658 | 0.363 | 0.283 |
| 1 | mamamia_v2 | 0.508 | 0.537 | 0.514 | 0.469 |
| 10 | generic conf_lr | 0.507 | 0.366 | 3.308 | 0.476 |

### GTEx, epsilon = 1e+06

| clip | strongest attack | AUC | utility | W1 | corr MAE |
|---|---|---|---|---|---|
| 0.1 | mamamia_v2 | 0.506 | 0.916 | 0.246 | 0.139 |
| 1 | generic conf_rf | 0.505 | 0.566 | 0.430 | 0.294 |
| 10 | redsigma | 0.501 | 0.096 | 1.090 | 0.283 |

