# Sleep results

Made by `scripts/report.py` from the logs. Do not edit by hand. `run_ids.csv` lists the runs behind every cell.

## Correctness checks

- PASS: No shared people or windows. no shared person, window or copied recording
- PASS: Labels and signals match the recordings. 0 of 4142 labels and largest signal difference 2.0e-07 against a second, independent reader
- PASS: Metrics match a trusted library. largest difference from scikit-learn: 4.2e-17
- PASS: Baseline to beat. always answering N2 gives validation accuracy 40.6%, macro-F1 0.115
- PASS: Can memorise 20 windows. 100% of those 20 windows right (must be 100%)
- PASS: Masked modes have no effect. largest change in any prediction: 0
- PASS: Scrambled labels teach nothing. mean kappa over 24 scrambles +0.007, standard error 0.009 (0 = chance; limits 0.05 and 2 standard errors); single scrambles from -0.087 to +0.098. An earlier version of this check failed, see first_check/

## Table 1: Main results on the test set

| Model | Macro-F1 | Accuracy | Cohen's kappa |
|---|---|---|---|
| Always answer N2 | 0.116 | 0.406 | 0.000 |
| Brain waves only | 0.684 ± 0.008 | 0.772 ± 0.007 | 0.684 ± 0.011 |
| Eye movement only | 0.634 ± 0.015 | 0.709 ± 0.014 | 0.597 ± 0.017 |
| Muscle activity only | 0.316 ± 0.007 | 0.500 ± 0.007 | 0.274 ± 0.010 |
| Prediction averaging | 0.689 ± 0.016 | 0.795 ± 0.007 | 0.707 ± 0.011 |
| Concat fusion | 0.728 ± 0.004 | 0.789 ± 0.011 | 0.711 ± 0.013 |
| Ours (attention + gate) | 0.741 ± 0.004 | 0.797 ± 0.005 | 0.724 ± 0.005 |

test split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the five stages, averaged. Higher is better for all three.

## Table 2: Is our model really better?

| Ours against | Measure | Difference | 95% interval | p | p after Holm | Verdict |
|---|---|---|---|---|---|---|
| Brain waves only | Macro-F1 | +0.0565 | +0.0443 to +0.0705 | 0.0002 | 0.0012 | ours is better |
| Brain waves only | Accuracy | +0.0253 | +0.0136 to +0.0365 | 0.0002 | 0.0012 | ours is better |
| Concat fusion | Macro-F1 | +0.0127 | +0.0060 to +0.0204 | 0.0002 | 0.0012 | ours is better |
| Concat fusion | Accuracy | +0.0086 | +0.0014 to +0.0176 | 0.0142 | 0.0284 | ours is better |
| Ours without attention | Macro-F1 | +0.0142 | +0.0033 to +0.0272 | 0.0060 | 0.0180 | ours is better |
| Ours without attention | Accuracy | +0.0044 | -0.0067 to +0.0161 | 0.4492 | 0.4492 | no clear difference |

test split. The opponents are the best single mode and the best simple fusion on validation, and our own model with attention taken out. Scores are averaged over seeds and whole people are resampled. A positive difference favours ours.

## Table 3: Macro-F1 with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Brain waves removed | Brain waves only | 0.684 ± 0.008 | 0.591 ± 0.007 | 0.478 ± 0.006 | 0.329 ± 0.005 | 0.116 ± 0.000 |
| Brain waves removed | Eye movement only | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 |
| Brain waves removed | Muscle activity only | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 |
| Brain waves removed | Concat fusion | 0.728 ± 0.004 | 0.700 ± 0.006 | 0.668 ± 0.012 | 0.637 ± 0.020 | 0.605 ± 0.028 |
| Brain waves removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.716 ± 0.007 | 0.691 ± 0.010 | 0.666 ± 0.013 | 0.640 ± 0.015 |
| Brain waves removed | Prediction averaging | 0.689 ± 0.016 | 0.665 ± 0.017 | 0.642 ± 0.015 | 0.618 ± 0.016 | 0.594 ± 0.017 |
| Eye movement removed | Brain waves only | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 |
| Eye movement removed | Eye movement only | 0.634 ± 0.015 | 0.551 ± 0.014 | 0.448 ± 0.011 | 0.314 ± 0.007 | 0.116 ± 0.000 |
| Eye movement removed | Muscle activity only | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 |
| Eye movement removed | Concat fusion | 0.728 ± 0.004 | 0.721 ± 0.005 | 0.712 ± 0.008 | 0.704 ± 0.011 | 0.693 ± 0.014 |
| Eye movement removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.733 ± 0.005 | 0.725 ± 0.006 | 0.716 ± 0.007 | 0.706 ± 0.009 |
| Eye movement removed | Prediction averaging | 0.689 ± 0.016 | 0.683 ± 0.016 | 0.675 ± 0.016 | 0.669 ± 0.017 | 0.659 ± 0.018 |
| Muscle activity removed | Brain waves only | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 |
| Muscle activity removed | Eye movement only | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 |
| Muscle activity removed | Muscle activity only | 0.316 ± 0.007 | 0.290 ± 0.005 | 0.259 ± 0.004 | 0.208 ± 0.002 | 0.116 ± 0.000 |
| Muscle activity removed | Concat fusion | 0.728 ± 0.004 | 0.724 ± 0.005 | 0.719 ± 0.005 | 0.714 ± 0.005 | 0.711 ± 0.006 |
| Muscle activity removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.735 ± 0.005 | 0.731 ± 0.005 | 0.726 ± 0.004 | 0.721 ± 0.004 |
| Muscle activity removed | Prediction averaging | 0.689 ± 0.016 | 0.692 ± 0.014 | 0.698 ± 0.012 | 0.702 ± 0.011 | 0.705 ± 0.010 |
| Brain waves and Eye movement removed | Brain waves only | 0.684 ± 0.008 | 0.591 ± 0.007 | 0.478 ± 0.006 | 0.329 ± 0.005 | 0.116 ± 0.000 |
| Brain waves and Eye movement removed | Eye movement only | 0.634 ± 0.015 | 0.551 ± 0.014 | 0.448 ± 0.011 | 0.314 ± 0.007 | 0.116 ± 0.000 |
| Brain waves and Eye movement removed | Muscle activity only | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 | 0.316 ± 0.007 |
| Brain waves and Eye movement removed | Concat fusion | 0.728 ± 0.004 | 0.644 ± 0.005 | 0.545 ± 0.006 | 0.429 ± 0.011 | 0.277 ± 0.026 |
| Brain waves and Eye movement removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.656 ± 0.005 | 0.555 ± 0.006 | 0.433 ± 0.011 | 0.267 ± 0.023 |
| Brain waves and Eye movement removed | Prediction averaging | 0.689 ± 0.016 | 0.611 ± 0.015 | 0.524 ± 0.012 | 0.427 ± 0.010 | 0.316 ± 0.007 |
| Brain waves and Muscle activity removed | Brain waves only | 0.684 ± 0.008 | 0.591 ± 0.007 | 0.478 ± 0.006 | 0.329 ± 0.005 | 0.116 ± 0.000 |
| Brain waves and Muscle activity removed | Eye movement only | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 | 0.634 ± 0.015 |
| Brain waves and Muscle activity removed | Muscle activity only | 0.316 ± 0.007 | 0.290 ± 0.005 | 0.259 ± 0.004 | 0.208 ± 0.002 | 0.116 ± 0.000 |
| Brain waves and Muscle activity removed | Concat fusion | 0.728 ± 0.004 | 0.695 ± 0.003 | 0.661 ± 0.004 | 0.629 ± 0.008 | 0.597 ± 0.012 |
| Brain waves and Muscle activity removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.707 ± 0.007 | 0.674 ± 0.010 | 0.640 ± 0.013 | 0.607 ± 0.016 |
| Brain waves and Muscle activity removed | Prediction averaging | 0.689 ± 0.016 | 0.674 ± 0.014 | 0.662 ± 0.013 | 0.648 ± 0.014 | 0.634 ± 0.015 |
| Eye movement and Muscle activity removed | Brain waves only | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 | 0.684 ± 0.008 |
| Eye movement and Muscle activity removed | Eye movement only | 0.634 ± 0.015 | 0.551 ± 0.014 | 0.448 ± 0.011 | 0.314 ± 0.007 | 0.116 ± 0.000 |
| Eye movement and Muscle activity removed | Muscle activity only | 0.316 ± 0.007 | 0.290 ± 0.005 | 0.259 ± 0.004 | 0.208 ± 0.002 | 0.116 ± 0.000 |
| Eye movement and Muscle activity removed | Concat fusion | 0.728 ± 0.004 | 0.714 ± 0.005 | 0.698 ± 0.006 | 0.683 ± 0.009 | 0.664 ± 0.011 |
| Eye movement and Muscle activity removed | Ours (attention + gate) | 0.741 ± 0.004 | 0.726 ± 0.005 | 0.709 ± 0.006 | 0.692 ± 0.006 | 0.672 ± 0.008 |
| Eye movement and Muscle activity removed | Prediction averaging | 0.689 ± 0.016 | 0.688 ± 0.013 | 0.688 ± 0.011 | 0.688 ± 0.009 | 0.684 ± 0.008 |

test split. The percentage is the share of windows that lose the mode. Every model loses the same ones. A model with nothing left to use answers with the training shares.

## Table 4: Cost

| Model | Parameters | Training s per run | s per epoch | Inference ms, one window | ms per window, batch of 64 |
|---|---|---|---|---|---|
| Brain waves only | 260,805 | 171 | 11.6 | 0.91 | 0.106 |
| Eye movement only | 263,389 | 125 | 10.5 | 0.88 | 0.105 |
| Muscle activity only | 266,117 | 194 | 10.6 | 0.88 | 0.098 |
| Concat fusion | 263,769 | 206 | 16.6 | 1.52 | 0.166 |
| Ours (attention + gate) | 254,668 | 521 | 26.6 | 2.64 | 0.366 |
| Ours without attention | 267,176 | 325 | 18.2 | 1.46 | 0.160 |

Measured on one CPU core. Training times come from runs that shared the machine with three others. They cover the fusion model only, not making the features. Peak GPU memory was not measured: there was no GPU.

## Table 5: Two modes against three

| Model | Macro-F1 | Accuracy | Cohen's kappa |
|---|---|---|---|
| Brain waves only | 0.684 ± 0.008 | 0.772 ± 0.007 | 0.684 ± 0.011 |
| Eye movement only | 0.634 ± 0.015 | 0.709 ± 0.014 | 0.597 ± 0.017 |
| Muscle activity only | 0.316 ± 0.007 | 0.500 ± 0.007 | 0.274 ± 0.010 |
| Ours, brain + eye | 0.726 ± 0.004 | 0.798 ± 0.009 | 0.721 ± 0.010 |
| Ours, brain + muscle | 0.716 ± 0.006 | 0.789 ± 0.007 | 0.708 ± 0.009 |
| Ours, eye + muscle | 0.653 ± 0.011 | 0.710 ± 0.016 | 0.602 ± 0.016 |
| Ours (attention + gate) | 0.741 ± 0.004 | 0.797 ± 0.005 | 0.724 ± 0.005 |

test split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the five stages, averaged. Higher is better for all three.

## Table 6: Macro-F1 with signals shuffled between windows

| Model | Correct | Eye movement shuffled | Muscle activity shuffled | Eye movement and Muscle activity shuffled |
|---|---|---|---|---|
| Concat fusion | 0.728 ± 0.004 | 0.606 ± 0.011 | 0.690 ± 0.005 | 0.528 ± 0.009 |
| Prediction averaging | 0.689 ± 0.016 | 0.525 ± 0.021 | 0.674 ± 0.015 | 0.399 ± 0.030 |
| Ours (attention + gate) | 0.741 ± 0.004 | 0.621 ± 0.010 | 0.701 ± 0.007 | 0.554 ± 0.012 |

test split. If shuffling does not lower the score, the model is not using that mode.

## Table 7: Ablations

| Model | Macro-F1 | Accuracy | Cohen's kappa |
|---|---|---|---|
| Ours (attention + gate) | 0.741 ± 0.004 | 0.797 ± 0.005 | 0.724 ± 0.005 |
| Ours without attention | 0.727 ± 0.008 | 0.793 ± 0.008 | 0.715 ± 0.012 |
| Ours without gate | 0.742 ± 0.006 | 0.799 ± 0.006 | 0.726 ± 0.007 |
| Ours without modality dropout | 0.733 ± 0.006 | 0.793 ± 0.008 | 0.717 ± 0.009 |

test split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the five stages, averaged. Higher is better for all three.

## Table 8: Train, validation and test gap

| Model | Train macro-F1 | Validation macro-F1 | Test macro-F1 | Loss curves |
|---|---|---|---|---|
| Brain waves only | 0.752 ± 0.021 | 0.681 ± 0.002 | 0.684 ± 0.008 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Eye movement only | 0.700 ± 0.057 | 0.608 ± 0.005 | 0.634 ± 0.015 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Muscle activity only | 0.348 ± 0.010 | 0.320 ± 0.014 | 0.316 ± 0.007 | no clear overfitting or underfitting (3 of 5 runs); overfitting by the last epoch: validation loss rose while training loss fell (2 of 5 runs) |
| Concat fusion | 0.800 ± 0.018 | 0.708 ± 0.008 | 0.728 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours (attention + gate) | 0.834 ± 0.016 | 0.711 ± 0.004 | 0.741 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours, brain + eye | 0.809 ± 0.030 | 0.714 ± 0.004 | 0.726 ± 0.004 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours, brain + muscle | 0.773 ± 0.012 | 0.694 ± 0.004 | 0.716 ± 0.006 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours, eye + muscle | 0.717 ± 0.015 | 0.639 ± 0.005 | 0.653 ± 0.011 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without attention | 0.809 ± 0.015 | 0.711 ± 0.007 | 0.727 ± 0.008 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without gate | 0.830 ± 0.014 | 0.711 ± 0.006 | 0.742 ± 0.006 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |
| Ours without modality dropout | 0.846 ± 0.024 | 0.702 ± 0.008 | 0.733 ± 0.006 | overfitting by the last epoch: validation loss rose while training loss fell (5 of 5 runs) |

All scores use the epoch with the best validation macro-F1.

## Table 9: F1 for each stage

| Stage (windows) | Brain waves only | Eye movement only | Muscle activity only | Prediction averaging | Concat fusion | Ours (attention + gate) |
|---|---|---|---|---|---|---|
| Wake (6,388) | 0.890 ± 0.010 | 0.812 ± 0.010 | 0.628 ± 0.006 | 0.885 ± 0.009 | 0.892 ± 0.015 | 0.897 ± 0.008 |
| N1 (1,905) | 0.300 ± 0.019 | 0.293 ± 0.024 | 0.021 ± 0.022 | 0.250 ± 0.045 | 0.380 ± 0.026 | 0.399 ± 0.018 |
| N2 (9,183) | 0.831 ± 0.006 | 0.767 ± 0.010 | 0.524 ± 0.013 | 0.837 ± 0.007 | 0.832 ± 0.016 | 0.835 ± 0.004 |
| N3 (2,256) | 0.772 ± 0.025 | 0.676 ± 0.045 | 0.000 ± 0.000 | 0.750 ± 0.035 | 0.789 ± 0.012 | 0.801 ± 0.003 |
| REM (2,883) | 0.629 ± 0.009 | 0.622 ± 0.015 | 0.404 ± 0.011 | 0.723 ± 0.009 | 0.749 ± 0.011 | 0.773 ± 0.008 |

test split.

---

Validation tables, for checking each step. Do not report these as final results.

## Table V1: All models on validation

| Model | Macro-F1 | Accuracy | Cohen's kappa |
|---|---|---|---|
| Always answer N2 | 0.115 | 0.406 | 0.000 |
| Brain waves only | 0.681 ± 0.002 | 0.768 ± 0.005 | 0.676 ± 0.006 |
| Eye movement only | 0.608 ± 0.005 | 0.698 ± 0.005 | 0.574 ± 0.006 |
| Muscle activity only | 0.320 ± 0.014 | 0.503 ± 0.010 | 0.274 ± 0.019 |
| Prediction averaging | 0.673 ± 0.017 | 0.776 ± 0.007 | 0.678 ± 0.012 |
| Concat fusion | 0.708 ± 0.008 | 0.777 ± 0.013 | 0.692 ± 0.014 |
| Ours (attention + gate) | 0.711 ± 0.004 | 0.781 ± 0.005 | 0.698 ± 0.006 |
| Ours, brain + eye | 0.714 ± 0.004 | 0.785 ± 0.009 | 0.699 ± 0.010 |
| Ours, brain + muscle | 0.694 ± 0.004 | 0.777 ± 0.002 | 0.690 ± 0.004 |
| Ours, eye + muscle | 0.639 ± 0.005 | 0.722 ± 0.006 | 0.613 ± 0.005 |
| Ours without attention | 0.711 ± 0.007 | 0.783 ± 0.008 | 0.698 ± 0.012 |
| Ours without gate | 0.711 ± 0.006 | 0.781 ± 0.006 | 0.698 ± 0.008 |
| Ours without modality dropout | 0.702 ± 0.008 | 0.775 ± 0.008 | 0.689 ± 0.010 |

valid split, mean ± standard deviation over 5 seeds. Macro-F1 is the main score: the F1 of the five stages, averaged. Higher is better for all three.

## Table V2: Macro-F1 with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| Brain waves removed | Brain waves only | 0.681 ± 0.002 | 0.592 ± 0.002 | 0.480 ± 0.003 | 0.334 ± 0.002 | 0.115 ± 0.000 |
| Brain waves removed | Eye movement only | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 |
| Brain waves removed | Muscle activity only | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 |
| Brain waves removed | Concat fusion | 0.708 ± 0.008 | 0.683 ± 0.004 | 0.652 ± 0.011 | 0.614 ± 0.023 | 0.576 ± 0.035 |
| Brain waves removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.689 ± 0.005 | 0.663 ± 0.005 | 0.631 ± 0.006 | 0.602 ± 0.009 |
| Brain waves removed | Prediction averaging | 0.673 ± 0.017 | 0.645 ± 0.017 | 0.618 ± 0.017 | 0.587 ± 0.017 | 0.554 ± 0.016 |
| Eye movement removed | Brain waves only | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 |
| Eye movement removed | Eye movement only | 0.608 ± 0.005 | 0.529 ± 0.007 | 0.431 ± 0.006 | 0.302 ± 0.004 | 0.115 ± 0.000 |
| Eye movement removed | Muscle activity only | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 |
| Eye movement removed | Concat fusion | 0.708 ± 0.008 | 0.704 ± 0.007 | 0.693 ± 0.007 | 0.683 ± 0.006 | 0.674 ± 0.007 |
| Eye movement removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.705 ± 0.003 | 0.699 ± 0.003 | 0.691 ± 0.004 | 0.684 ± 0.006 |
| Eye movement removed | Prediction averaging | 0.673 ± 0.017 | 0.667 ± 0.016 | 0.663 ± 0.016 | 0.655 ± 0.016 | 0.648 ± 0.017 |
| Muscle activity removed | Brain waves only | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 |
| Muscle activity removed | Eye movement only | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 |
| Muscle activity removed | Muscle activity only | 0.320 ± 0.014 | 0.293 ± 0.011 | 0.255 ± 0.008 | 0.202 ± 0.005 | 0.115 ± 0.000 |
| Muscle activity removed | Concat fusion | 0.708 ± 0.008 | 0.704 ± 0.007 | 0.697 ± 0.008 | 0.693 ± 0.007 | 0.688 ± 0.008 |
| Muscle activity removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.706 ± 0.006 | 0.704 ± 0.007 | 0.700 ± 0.007 | 0.698 ± 0.005 |
| Muscle activity removed | Prediction averaging | 0.673 ± 0.017 | 0.677 ± 0.014 | 0.685 ± 0.012 | 0.689 ± 0.009 | 0.694 ± 0.008 |
| Brain waves and Eye movement removed | Brain waves only | 0.681 ± 0.002 | 0.592 ± 0.002 | 0.480 ± 0.003 | 0.334 ± 0.002 | 0.115 ± 0.000 |
| Brain waves and Eye movement removed | Eye movement only | 0.608 ± 0.005 | 0.529 ± 0.007 | 0.431 ± 0.006 | 0.302 ± 0.004 | 0.115 ± 0.000 |
| Brain waves and Eye movement removed | Muscle activity only | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 | 0.320 ± 0.014 |
| Brain waves and Eye movement removed | Concat fusion | 0.708 ± 0.008 | 0.630 ± 0.006 | 0.534 ± 0.006 | 0.421 ± 0.009 | 0.272 ± 0.022 |
| Brain waves and Eye movement removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.631 ± 0.005 | 0.537 ± 0.007 | 0.419 ± 0.016 | 0.266 ± 0.030 |
| Brain waves and Eye movement removed | Prediction averaging | 0.673 ± 0.017 | 0.602 ± 0.019 | 0.525 ± 0.018 | 0.434 ± 0.017 | 0.320 ± 0.014 |
| Brain waves and Muscle activity removed | Brain waves only | 0.681 ± 0.002 | 0.592 ± 0.002 | 0.480 ± 0.003 | 0.334 ± 0.002 | 0.115 ± 0.000 |
| Brain waves and Muscle activity removed | Eye movement only | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 | 0.608 ± 0.005 |
| Brain waves and Muscle activity removed | Muscle activity only | 0.320 ± 0.014 | 0.293 ± 0.011 | 0.255 ± 0.008 | 0.202 ± 0.005 | 0.115 ± 0.000 |
| Brain waves and Muscle activity removed | Concat fusion | 0.708 ± 0.008 | 0.680 ± 0.005 | 0.648 ± 0.008 | 0.616 ± 0.012 | 0.585 ± 0.018 |
| Brain waves and Muscle activity removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.682 ± 0.005 | 0.650 ± 0.006 | 0.612 ± 0.007 | 0.578 ± 0.009 |
| Brain waves and Muscle activity removed | Prediction averaging | 0.673 ± 0.017 | 0.658 ± 0.015 | 0.643 ± 0.012 | 0.626 ± 0.008 | 0.608 ± 0.005 |
| Eye movement and Muscle activity removed | Brain waves only | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 | 0.681 ± 0.002 |
| Eye movement and Muscle activity removed | Eye movement only | 0.608 ± 0.005 | 0.529 ± 0.007 | 0.431 ± 0.006 | 0.302 ± 0.004 | 0.115 ± 0.000 |
| Eye movement and Muscle activity removed | Muscle activity only | 0.320 ± 0.014 | 0.293 ± 0.011 | 0.255 ± 0.008 | 0.202 ± 0.005 | 0.115 ± 0.000 |
| Eye movement and Muscle activity removed | Concat fusion | 0.708 ± 0.008 | 0.697 ± 0.007 | 0.684 ± 0.009 | 0.672 ± 0.009 | 0.659 ± 0.013 |
| Eye movement and Muscle activity removed | Ours (attention + gate) | 0.711 ± 0.004 | 0.696 ± 0.003 | 0.685 ± 0.005 | 0.672 ± 0.008 | 0.661 ± 0.012 |
| Eye movement and Muscle activity removed | Prediction averaging | 0.673 ± 0.017 | 0.675 ± 0.013 | 0.679 ± 0.009 | 0.680 ± 0.007 | 0.681 ± 0.002 |

valid split. The percentage is the share of windows that lose the mode. Every model loses the same ones. A model with nothing left to use answers with the training shares.

## Table V3: Macro-F1 with signals shuffled between windows

| Model | Correct | Eye movement shuffled | Muscle activity shuffled | Eye movement and Muscle activity shuffled |
|---|---|---|---|---|
| Concat fusion | 0.708 ± 0.008 | 0.577 ± 0.016 | 0.677 ± 0.007 | 0.516 ± 0.013 |
| Prediction averaging | 0.673 ± 0.017 | 0.508 ± 0.027 | 0.665 ± 0.021 | 0.393 ± 0.028 |
| Ours (attention + gate) | 0.711 ± 0.004 | 0.597 ± 0.006 | 0.678 ± 0.011 | 0.546 ± 0.012 |

valid split. If shuffling does not lower the score, the model is not using that mode.

## Automatic warnings

- None
- Repeated seed: validation macro-F1 0.7074, then 0.7074 (sleep_edf-ours-s0-62f334e1)
