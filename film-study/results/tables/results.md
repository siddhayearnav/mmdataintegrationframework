# Film results: image and text

Made by `scripts/report.py` from the logs. Do not edit by hand. `run_ids.csv` lists the runs behind every cell.

## Correctness checks

- PASS: No shared films, plots or posters. no shared film, plot or poster
- PASS: Labels and split match the original records. 0 films disagree with the original records; 0 films outside their official split
- PASS: Metrics match a trusted library. largest difference from scikit-learn: 2.0e-09
- PASS: Baseline to beat. choosing every genre gives validation macro-F1 0.179; always giving the usual genre shares gives 0.030 and loss 0.288
- PASS: Can memorise 20 films. micro-F1 on those 20 films: 1.000 (must be 1)
- PASS: Masked modes have no effect. largest change in any prediction: 0
- PASS: Scrambled labels teach nothing. best validation loss 1.000 times the baseline's; mean AUC 0.513 (0.5 = chance)

## Table 1: Main results on the test set

| Model | Macro-F1 | Weighted F1 | Micro-F1 | Samples F1 |
|---|---|---|---|---|
| Always choose every genre | 0.178 | 0.347 | 0.195 | 0.191 |
| Text only | 0.539 ± 0.002 | 0.613 ± 0.006 | 0.625 ± 0.007 | 0.625 ± 0.006 |
| Image only | 0.258 ± 0.004 | 0.393 ± 0.004 | 0.425 ± 0.007 | 0.417 ± 0.006 |
| Prediction averaging | 0.392 ± 0.023 | 0.522 ± 0.014 | 0.558 ± 0.012 | 0.549 ± 0.016 |
| Concat fusion | 0.561 ± 0.002 | 0.634 ± 0.003 | 0.645 ± 0.004 | 0.646 ± 0.005 |
| Ours (attention + gate) | 0.565 ± 0.004 | 0.634 ± 0.007 | 0.644 ± 0.007 | 0.646 ± 0.007 |

test split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the 23 genres, averaged. Higher is better for all four.

## Table 2: Is our model really better?

| Ours against | Measure | Difference | 95% interval | p | p after Holm | Verdict |
|---|---|---|---|---|---|---|
| Text only | Macro-F1 | +0.0258 | +0.0205 to +0.0311 | 0.0002 | 0.0012 | ours is better |
| Text only | Weighted F1 | +0.0209 | +0.0176 to +0.0241 | 0.0002 | 0.0012 | ours is better |
| Concat fusion | Macro-F1 | +0.0036 | -0.0003 to +0.0076 | 0.0742 | 0.1884 | no clear difference |
| Concat fusion | Weighted F1 | +0.0006 | -0.0016 to +0.0030 | 0.5827 | 0.5827 | no clear difference |
| Ours without attention | Macro-F1 | +0.0041 | -0.0002 to +0.0085 | 0.0628 | 0.1884 | no clear difference |
| Ours without attention | Weighted F1 | +0.0037 | +0.0011 to +0.0062 | 0.0038 | 0.0152 | ours is better |

test split. The opponents are the best single mode and the best simple fusion on validation, and our own model with attention taken out. Scores are averaged over seeds and whole films are resampled. A positive difference favours ours.

## Table 3: Macro-F1 with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Plot text removed | Text only | 0.539 ± 0.002 | 0.455 ± 0.003 | 0.352 ± 0.004 | 0.214 ± 0.004 | 0.030 ± 0.000 |
| Plot text removed | Image only | 0.258 ± 0.004 | 0.258 ± 0.004 | 0.258 ± 0.004 | 0.258 ± 0.004 | 0.258 ± 0.004 |
| Plot text removed | Concat fusion | 0.561 ± 0.002 | 0.489 ± 0.003 | 0.404 ± 0.005 | 0.300 ± 0.007 | 0.176 ± 0.011 |
| Plot text removed | Ours (attention + gate) | 0.565 ± 0.004 | 0.496 ± 0.004 | 0.413 ± 0.005 | 0.313 ± 0.006 | 0.203 ± 0.011 |
| Plot text removed | Prediction averaging | 0.392 ± 0.023 | 0.355 ± 0.018 | 0.324 ± 0.012 | 0.290 ± 0.006 | 0.258 ± 0.004 |
| Poster image removed | Text only | 0.539 ± 0.002 | 0.539 ± 0.002 | 0.539 ± 0.002 | 0.539 ± 0.002 | 0.539 ± 0.002 |
| Poster image removed | Image only | 0.258 ± 0.004 | 0.221 ± 0.003 | 0.170 ± 0.002 | 0.109 ± 0.003 | 0.030 ± 0.000 |
| Poster image removed | Concat fusion | 0.561 ± 0.002 | 0.552 ± 0.005 | 0.537 ± 0.008 | 0.523 ± 0.010 | 0.512 ± 0.013 |
| Poster image removed | Ours (attention + gate) | 0.565 ± 0.004 | 0.561 ± 0.003 | 0.554 ± 0.002 | 0.546 ± 0.002 | 0.543 ± 0.004 |
| Poster image removed | Prediction averaging | 0.392 ± 0.023 | 0.440 ± 0.016 | 0.477 ± 0.009 | 0.510 ± 0.004 | 0.539 ± 0.002 |

test split. The percentage is the share of films that lose the mode. Every model loses the same ones. A model with nothing left to use answers with the training shares.

## Table 4: Cost

| Model | Parameters | Training s per run | s per epoch | Inference ms, one film | ms per film, batch of 64 |
|---|---|---|---|---|---|
| Text only | 257,047 | 452 | 23.8 | 0.93 | 0.418 |
| Image only | 254,615 | 1011 | 25.8 | 0.92 | 0.341 |
| Concat fusion | 254,343 | 692 | 32.6 | 1.32 | 0.448 |
| Ours (attention + gate) | 265,465 | 945 | 44.4 | 1.82 | 0.547 |
| Ours without attention | 264,065 | 793 | 28.7 | 1.40 | 0.467 |

Measured on one CPU core. Training times come from runs that shared the machine with three others. They cover the fusion model only, not making the features. Peak GPU memory was not measured: there was no GPU.

## Table 6: Macro-F1 with signals shuffled between films

| Model | Correct | Poster image shuffled | Plot text shuffled |
|---|---|---|---|
| Concat fusion | 0.561 ± 0.002 | 0.466 ± 0.007 | 0.133 ± 0.003 |
| Prediction averaging | 0.392 ± 0.023 | 0.203 ± 0.029 | 0.109 ± 0.006 |
| Ours (attention + gate) | 0.565 ± 0.004 | 0.486 ± 0.005 | 0.132 ± 0.005 |

test split. If shuffling does not lower the score, the model is not using that mode.

## Table 7: Ablations

| Model | Macro-F1 | Weighted F1 | Micro-F1 | Samples F1 |
|---|---|---|---|---|
| Ours (attention + gate) | 0.565 ± 0.004 | 0.634 ± 0.007 | 0.644 ± 0.007 | 0.646 ± 0.007 |
| Ours without attention | 0.561 ± 0.004 | 0.631 ± 0.003 | 0.640 ± 0.005 | 0.642 ± 0.005 |
| Ours without gate | 0.571 ± 0.006 | 0.638 ± 0.003 | 0.647 ± 0.001 | 0.647 ± 0.002 |
| Ours without modality dropout | 0.561 ± 0.004 | 0.626 ± 0.004 | 0.634 ± 0.004 | 0.634 ± 0.004 |

test split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the 23 genres, averaged. Higher is better for all four.

## Table 8: Train, validation and test gap

| Model | Train macro-F1 | Validation macro-F1 | Test macro-F1 | Loss curves |
|---|---|---|---|---|
| Text only | 0.701 ± 0.042 | 0.557 ± 0.005 | 0.539 ± 0.002 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Image only | 0.595 ± 0.083 | 0.274 ± 0.007 | 0.258 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Concat fusion | 0.730 ± 0.055 | 0.575 ± 0.005 | 0.561 ± 0.002 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours (attention + gate) | 0.731 ± 0.047 | 0.579 ± 0.003 | 0.565 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without attention | 0.787 ± 0.021 | 0.579 ± 0.005 | 0.561 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without gate | 0.752 ± 0.026 | 0.582 ± 0.003 | 0.571 ± 0.006 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without modality dropout | 0.803 ± 0.042 | 0.576 ± 0.005 | 0.561 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |

All scores use the epoch with the best validation macro-F1.

## Table 9: F1 for each genre

| Genre (films) | Text only | Image only | Prediction averaging | Concat fusion | Ours (attention + gate) |
|---|---|---|---|---|---|
| Drama (4,142) | 0.763 ± 0.007 | 0.654 ± 0.009 | 0.758 ± 0.007 | 0.777 ± 0.009 | 0.776 ± 0.010 |
| Comedy (2,611) | 0.656 ± 0.012 | 0.569 ± 0.007 | 0.673 ± 0.014 | 0.688 ± 0.012 | 0.694 ± 0.012 |
| Romance (1,590) | 0.477 ± 0.022 | 0.324 ± 0.038 | 0.386 ± 0.039 | 0.499 ± 0.027 | 0.496 ± 0.030 |
| Thriller (1,567) | 0.569 ± 0.013 | 0.383 ± 0.019 | 0.483 ± 0.024 | 0.613 ± 0.018 | 0.599 ± 0.033 |
| Crime (1,163) | 0.627 ± 0.010 | 0.220 ± 0.013 | 0.437 ± 0.041 | 0.618 ± 0.019 | 0.618 ± 0.013 |
| Action (1,044) | 0.594 ± 0.022 | 0.343 ± 0.027 | 0.490 ± 0.041 | 0.624 ± 0.023 | 0.618 ± 0.024 |
| Adventure (821) | 0.532 ± 0.022 | 0.321 ± 0.013 | 0.432 ± 0.022 | 0.539 ± 0.025 | 0.548 ± 0.026 |
| Horror (825) | 0.700 ± 0.024 | 0.398 ± 0.028 | 0.601 ± 0.042 | 0.743 ± 0.005 | 0.733 ± 0.012 |
| Documentary (629) | 0.786 ± 0.019 | 0.229 ± 0.031 | 0.610 ± 0.054 | 0.787 ± 0.013 | 0.780 ± 0.009 |
| Mystery (617) | 0.366 ± 0.036 | 0.077 ± 0.015 | 0.137 ± 0.042 | 0.390 ± 0.030 | 0.406 ± 0.039 |
| Sci-Fi (586) | 0.676 ± 0.013 | 0.284 ± 0.022 | 0.566 ± 0.041 | 0.684 ± 0.006 | 0.688 ± 0.007 |
| Fantasy (585) | 0.489 ± 0.026 | 0.212 ± 0.021 | 0.339 ± 0.034 | 0.464 ± 0.017 | 0.481 ± 0.025 |
| Family (518) | 0.566 ± 0.016 | 0.440 ± 0.025 | 0.546 ± 0.030 | 0.617 ± 0.014 | 0.605 ± 0.013 |
| Biography (411) | 0.415 ± 0.012 | 0.023 ± 0.019 | 0.089 ± 0.043 | 0.437 ± 0.009 | 0.434 ± 0.034 |
| War (401) | 0.655 ± 0.018 | 0.128 ± 0.025 | 0.378 ± 0.034 | 0.632 ± 0.017 | 0.641 ± 0.018 |
| History (345) | 0.373 ± 0.041 | 0.042 ± 0.024 | 0.069 ± 0.038 | 0.380 ± 0.053 | 0.409 ± 0.012 |
| Music (311) | 0.594 ± 0.017 | 0.024 ± 0.011 | 0.182 ± 0.057 | 0.556 ± 0.015 | 0.549 ± 0.027 |
| Animation (306) | 0.484 ± 0.023 | 0.548 ± 0.010 | 0.597 ± 0.034 | 0.637 ± 0.018 | 0.642 ± 0.011 |
| Musical (253) | 0.254 ± 0.022 | 0.098 ± 0.026 | 0.091 ± 0.012 | 0.266 ± 0.024 | 0.289 ± 0.029 |
| Western (210) | 0.756 ± 0.025 | 0.296 ± 0.026 | 0.624 ± 0.063 | 0.767 ± 0.020 | 0.781 ± 0.016 |
| Sport (191) | 0.675 ± 0.030 | 0.161 ± 0.026 | 0.386 ± 0.048 | 0.650 ± 0.012 | 0.664 ± 0.012 |
| Short (142) | 0.264 ± 0.041 | 0.066 ± 0.024 | 0.093 ± 0.039 | 0.276 ± 0.035 | 0.287 ± 0.040 |
| Film-Noir (102) | 0.129 ± 0.053 | 0.095 ± 0.042 | 0.056 ± 0.036 | 0.268 ± 0.042 | 0.259 ± 0.033 |

test split.

---

Validation tables, for checking each step. Do not report these as final results.

## Table V1: All models on validation

| Model | Macro-F1 | Weighted F1 | Micro-F1 | Samples F1 |
|---|---|---|---|---|
| Always choose every genre | 0.179 | 0.350 | 0.196 | 0.192 |
| Text only | 0.557 ± 0.005 | 0.621 ± 0.005 | 0.631 ± 0.006 | 0.630 ± 0.006 |
| Image only | 0.274 ± 0.007 | 0.400 ± 0.003 | 0.430 ± 0.006 | 0.420 ± 0.006 |
| Prediction averaging | 0.400 ± 0.022 | 0.524 ± 0.015 | 0.558 ± 0.014 | 0.547 ± 0.017 |
| Concat fusion | 0.575 ± 0.005 | 0.638 ± 0.004 | 0.648 ± 0.005 | 0.646 ± 0.004 |
| Ours (attention + gate) | 0.579 ± 0.003 | 0.641 ± 0.009 | 0.649 ± 0.010 | 0.648 ± 0.009 |
| Ours without attention | 0.579 ± 0.005 | 0.638 ± 0.005 | 0.647 ± 0.007 | 0.645 ± 0.009 |
| Ours without gate | 0.582 ± 0.003 | 0.641 ± 0.004 | 0.650 ± 0.003 | 0.649 ± 0.002 |
| Ours without modality dropout | 0.576 ± 0.005 | 0.632 ± 0.003 | 0.639 ± 0.004 | 0.637 ± 0.005 |

valid split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the 23 genres, averaged. Higher is better for all four.

## Table V2: Macro-F1 with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Plot text removed | Text only | 0.557 ± 0.005 | 0.468 ± 0.004 | 0.372 ± 0.005 | 0.218 ± 0.006 | 0.030 ± 0.000 |
| Plot text removed | Image only | 0.274 ± 0.007 | 0.274 ± 0.007 | 0.274 ± 0.007 | 0.274 ± 0.007 | 0.274 ± 0.007 |
| Plot text removed | Concat fusion | 0.575 ± 0.005 | 0.499 ± 0.007 | 0.422 ± 0.007 | 0.306 ± 0.011 | 0.179 ± 0.014 |
| Plot text removed | Ours (attention + gate) | 0.579 ± 0.003 | 0.507 ± 0.007 | 0.437 ± 0.005 | 0.330 ± 0.008 | 0.209 ± 0.007 |
| Plot text removed | Prediction averaging | 0.400 ± 0.022 | 0.365 ± 0.015 | 0.337 ± 0.013 | 0.303 ± 0.009 | 0.274 ± 0.007 |
| Poster image removed | Text only | 0.557 ± 0.005 | 0.557 ± 0.005 | 0.557 ± 0.005 | 0.557 ± 0.005 | 0.557 ± 0.005 |
| Poster image removed | Image only | 0.274 ± 0.007 | 0.233 ± 0.004 | 0.182 ± 0.004 | 0.115 ± 0.002 | 0.030 ± 0.000 |
| Poster image removed | Concat fusion | 0.575 ± 0.005 | 0.564 ± 0.008 | 0.548 ± 0.008 | 0.536 ± 0.010 | 0.518 ± 0.013 |
| Poster image removed | Ours (attention + gate) | 0.579 ± 0.003 | 0.574 ± 0.006 | 0.565 ± 0.004 | 0.560 ± 0.006 | 0.550 ± 0.007 |
| Poster image removed | Prediction averaging | 0.400 ± 0.022 | 0.449 ± 0.013 | 0.484 ± 0.009 | 0.529 ± 0.003 | 0.557 ± 0.005 |

valid split. The percentage is the share of films that lose the mode. Every model loses the same ones. A model with nothing left to use answers with the training shares.

## Table V3: Macro-F1 with signals shuffled between films

| Model | Correct | Poster image shuffled | Plot text shuffled |
|---|---|---|---|
| Concat fusion | 0.575 ± 0.005 | 0.475 ± 0.008 | 0.133 ± 0.005 |
| Prediction averaging | 0.400 ± 0.022 | 0.202 ± 0.031 | 0.107 ± 0.006 |
| Ours (attention + gate) | 0.579 ± 0.003 | 0.498 ± 0.004 | 0.136 ± 0.007 |

valid split. If shuffling does not lower the score, the model is not using that mode.

## Automatic warnings

- None
- Repeated seed: validation macro-F1 0.5771, then 0.5771 (mm_imdb-ours-s0-98fe67e0)
