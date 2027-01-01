# Results

Made by `scripts/report.py` from the logs. Do not edit by hand. `run_ids.csv` lists the runs behind every cell.

## Correctness checks

- PASS: No shared clips or videos. no shared clip, video or re-upload
- PASS: Labels match clips. 0 clips disagree with the label file; labels run from -3 to 3
- PASS: Metrics match a trusted library. largest difference from scikit-learn and SciPy: 3.3e-16
- PASS: Average-guess baseline. validation MAE 1.419, accuracy 57.4%; a useful model must beat this
- PASS: Can memorise 20 clips. MAE on those 20 clips: 0.007 (must be under 0.1)
- PASS: Masked modes have no effect. largest change in any prediction: 0
- PASS: Shuffled labels teach nothing. validation MAE 1.414 against a baseline of 1.419

## Table 1: Main results on the test set

| Model | MAE (lower is better) | Correlation | Accuracy % | F1 % | Accuracy % with neutral | F1 % with neutral |
|---|---|---|---|---|---|---|
| Text only | 0.951 ± 0.013 | 0.647 ± 0.015 | 76.8 ± 1.1 | 76.9 ± 1.1 | 75.4 ± 1.3 | 75.4 ± 1.4 |
| Audio only | 1.434 ± 0.027 | 0.244 ± 0.007 | 54.5 ± 1.4 | 52.5 ± 2.7 | 55.5 ± 1.2 | 53.4 ± 2.4 |
| Video only | 1.436 ± 0.028 | 0.130 ± 0.015 | 52.4 ± 2.8 | 50.7 ± 4.3 | 53.5 ± 2.5 | 51.6 ± 3.9 |
| Prediction averaging | 1.171 ± 0.014 | 0.637 ± 0.014 | 73.8 ± 0.8 | 73.8 ± 0.9 | 73.7 ± 0.5 | 73.6 ± 0.6 |
| Concat fusion | 0.956 ± 0.024 | 0.651 ± 0.024 | 77.4 ± 0.5 | 77.5 ± 0.5 | 76.0 ± 0.4 | 76.0 ± 0.4 |
| Ours (attention + gate) | 0.966 ± 0.011 | 0.650 ± 0.018 | 76.9 ± 0.8 | 77.0 ± 0.8 | 75.8 ± 0.8 | 75.9 ± 0.8 |

test split, mean ± standard deviation over seeds. Accuracy and F1 compare negative with positive and leave out clips labelled 0; the last two columns count neutral as non-negative.

## Table 2: Is our model really better?

| Ours against | Measure | Difference | 95% interval | p | p after Holm | Verdict |
|---|---|---|---|---|---|---|
| Text only | MAE | +0.0148 | -0.0199 to +0.0542 | 0.4298 | 1.0000 | no clear difference |
| Text only | Accuracy | +0.0006 | -0.0197 to +0.0212 | 0.9599 | 1.0000 | no clear difference |
| Concat fusion | MAE | +0.0101 | -0.0181 to +0.0390 | 0.5051 | 1.0000 | no clear difference |
| Concat fusion | Accuracy | -0.0058 | -0.0218 to +0.0094 | 0.4540 | 1.0000 | no clear difference |
| Ours without attention | MAE | +0.0023 | -0.0207 to +0.0291 | 0.8705 | 1.0000 | no clear difference |
| Ours without attention | Accuracy | -0.0052 | -0.0198 to +0.0092 | 0.4790 | 1.0000 | no clear difference |

test split. The opponents are the best single mode and the best simple fusion on validation, and our own model with attention taken out. Errors are averaged over seeds, then whole videos are resampled. MAE: negative favours ours. Accuracy: positive favours ours.

## Table 3: MAE with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| text removed | Text only | 0.951 ± 0.013 | 1.092 ± 0.010 | 1.224 ± 0.008 | 1.377 ± 0.005 | 1.464 ± 0.000 |
| text removed | Audio only | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 |
| text removed | Video only | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 |
| text removed | Concat fusion | 0.956 ± 0.024 | 1.073 ± 0.020 | 1.190 ± 0.018 | 1.320 ± 0.016 | 1.402 ± 0.016 |
| text removed | Ours (attention + gate) | 0.966 ± 0.011 | 1.088 ± 0.019 | 1.196 ± 0.027 | 1.344 ± 0.038 | 1.438 ± 0.051 |
| text removed | Prediction averaging | 1.171 ± 0.014 | 1.229 ± 0.014 | 1.287 ± 0.012 | 1.361 ± 0.012 | 1.412 ± 0.013 |
| audio removed | Text only | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 |
| audio removed | Audio only | 1.434 ± 0.027 | 1.453 ± 0.021 | 1.467 ± 0.016 | 1.479 ± 0.010 | 1.464 ± 0.000 |
| audio removed | Video only | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 |
| audio removed | Concat fusion | 0.956 ± 0.024 | 0.958 ± 0.022 | 0.964 ± 0.021 | 0.965 ± 0.020 | 0.969 ± 0.019 |
| audio removed | Ours (attention + gate) | 0.966 ± 0.011 | 0.968 ± 0.013 | 0.971 ± 0.013 | 0.973 ± 0.015 | 0.973 ± 0.015 |
| audio removed | Prediction averaging | 1.171 ± 0.014 | 1.149 ± 0.014 | 1.125 ± 0.013 | 1.100 ± 0.015 | 1.082 ± 0.016 |
| video removed | Text only | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 |
| video removed | Audio only | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 |
| video removed | Video only | 1.436 ± 0.028 | 1.452 ± 0.018 | 1.474 ± 0.016 | 1.475 ± 0.009 | 1.464 ± 0.000 |
| video removed | Concat fusion | 0.956 ± 0.024 | 0.956 ± 0.027 | 0.962 ± 0.030 | 0.958 ± 0.035 | 0.958 ± 0.041 |
| video removed | Ours (attention + gate) | 0.966 ± 0.011 | 0.965 ± 0.011 | 0.969 ± 0.012 | 0.964 ± 0.013 | 0.961 ± 0.011 |
| video removed | Prediction averaging | 1.171 ± 0.014 | 1.149 ± 0.013 | 1.128 ± 0.012 | 1.099 ± 0.013 | 1.084 ± 0.016 |
| text and audio removed | Text only | 0.951 ± 0.013 | 1.092 ± 0.010 | 1.224 ± 0.008 | 1.377 ± 0.005 | 1.464 ± 0.000 |
| text and audio removed | Audio only | 1.434 ± 0.027 | 1.453 ± 0.021 | 1.467 ± 0.016 | 1.479 ± 0.010 | 1.464 ± 0.000 |
| text and audio removed | Video only | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 | 1.436 ± 0.028 |
| text and audio removed | Concat fusion | 0.956 ± 0.024 | 1.082 ± 0.018 | 1.207 ± 0.013 | 1.345 ± 0.009 | 1.428 ± 0.010 |
| text and audio removed | Ours (attention + gate) | 0.966 ± 0.011 | 1.104 ± 0.019 | 1.225 ± 0.025 | 1.384 ± 0.026 | 1.496 ± 0.037 |
| text and audio removed | Prediction averaging | 1.171 ± 0.014 | 1.236 ± 0.016 | 1.295 ± 0.017 | 1.379 ± 0.021 | 1.436 ± 0.028 |
| text and video removed | Text only | 0.951 ± 0.013 | 1.092 ± 0.010 | 1.224 ± 0.008 | 1.377 ± 0.005 | 1.464 ± 0.000 |
| text and video removed | Audio only | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 | 1.434 ± 0.027 |
| text and video removed | Video only | 1.436 ± 0.028 | 1.452 ± 0.018 | 1.474 ± 0.016 | 1.475 ± 0.009 | 1.464 ± 0.000 |
| text and video removed | Concat fusion | 0.956 ± 0.024 | 1.076 ± 0.023 | 1.203 ± 0.022 | 1.334 ± 0.021 | 1.412 ± 0.020 |
| text and video removed | Ours (attention + gate) | 0.966 ± 0.011 | 1.080 ± 0.027 | 1.194 ± 0.029 | 1.329 ± 0.034 | 1.416 ± 0.045 |
| text and video removed | Prediction averaging | 1.171 ± 0.014 | 1.233 ± 0.014 | 1.299 ± 0.015 | 1.373 ± 0.018 | 1.434 ± 0.027 |
| audio and video removed | Text only | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 | 0.951 ± 0.013 |
| audio and video removed | Audio only | 1.434 ± 0.027 | 1.453 ± 0.021 | 1.467 ± 0.016 | 1.479 ± 0.010 | 1.464 ± 0.000 |
| audio and video removed | Video only | 1.436 ± 0.028 | 1.452 ± 0.018 | 1.474 ± 0.016 | 1.475 ± 0.009 | 1.464 ± 0.000 |
| audio and video removed | Concat fusion | 0.956 ± 0.024 | 0.955 ± 0.025 | 0.966 ± 0.029 | 0.962 ± 0.034 | 0.962 ± 0.039 |
| audio and video removed | Ours (attention + gate) | 0.966 ± 0.011 | 0.966 ± 0.009 | 0.971 ± 0.008 | 0.962 ± 0.005 | 0.959 ± 0.002 |
| audio and video removed | Prediction averaging | 1.171 ± 0.014 | 1.111 ± 0.008 | 1.060 ± 0.005 | 0.991 ± 0.010 | 0.951 ± 0.013 |

test split. The percentage is the share of clips that lose the mode. Every model loses the same clips. A model with nothing left to use answers with the training average.

## Table 4: Cost

| Model | Parameters | Training s per run | s per epoch | Inference ms, one clip | ms per clip, batch of 64 | Peak training memory MB |
|---|---|---|---|---|---|---|
| Text only | 254,209 | 21.8 | 1.43 | 1.18 | 0.161 | TBD (needs a GPU) |
| Audio only | 265,945 | 17.6 | 1.57 | 0.96 | 0.109 | TBD (needs a GPU) |
| Video only | 256,169 | 15.6 | 1.59 | 0.87 | 0.135 | TBD (needs a GPU) |
| Concat fusion | 252,001 | 46.9 | 2.35 | 1.87 | 0.321 | TBD (needs a GPU) |
| Ours (attention + gate) | 265,988 | 59.5 | 2.97 | 3.73 | 0.448 | TBD (needs a GPU) |
| Ours without attention | 259,564 | 46.6 | 2.48 | 2.39 | 0.268 | TBD (needs a GPU) |

Inference measured on cpu (4 cores); training on cpu (4 cores). Times cover the fusion model only, not the feature extraction that came before it.

## Table 5: Two modes against three

| Model | MAE (lower is better) | Correlation | Accuracy % | F1 % | Accuracy % with neutral | F1 % with neutral |
|---|---|---|---|---|---|---|
| Text only | 0.951 ± 0.013 | 0.647 ± 0.015 | 76.8 ± 1.1 | 76.9 ± 1.1 | 75.4 ± 1.3 | 75.4 ± 1.4 |
| Ours, text + audio | 0.960 ± 0.030 | 0.659 ± 0.020 | 77.2 ± 1.4 | 77.3 ± 1.4 | 75.9 ± 1.4 | 75.9 ± 1.4 |
| Ours, text + video | 0.957 ± 0.024 | 0.648 ± 0.011 | 76.4 ± 0.7 | 76.5 ± 0.6 | 75.4 ± 0.5 | 75.4 ± 0.5 |
| Ours, audio + video | 1.439 ± 0.063 | 0.189 ± 0.049 | 56.2 ± 4.1 | 55.7 ± 4.9 | 56.8 ± 3.6 | 56.2 ± 4.4 |
| Ours (attention + gate) | 0.966 ± 0.011 | 0.650 ± 0.018 | 76.9 ± 0.8 | 77.0 ± 0.8 | 75.8 ± 0.8 | 75.9 ± 0.8 |

test split, mean ± standard deviation over seeds. Accuracy and F1 compare negative with positive and leave out clips labelled 0; the last two columns count neutral as non-negative.

## Table 6: MAE with audio and video shuffled between clips

| Model | Correct | Audio shuffled | Video shuffled | Both shuffled |
|---|---|---|---|---|
| Concat fusion | 0.956 ± 0.024 | 0.978 ± 0.016 | 0.969 ± 0.026 | 0.990 ± 0.022 |
| Prediction averaging | 1.171 ± 0.014 | 1.215 ± 0.010 | 1.193 ± 0.012 | 1.236 ± 0.009 |
| Ours (attention + gate) | 0.966 ± 0.011 | 0.984 ± 0.015 | 0.980 ± 0.020 | 0.996 ± 0.024 |

test split. If shuffling does not raise the error, the model is not using that mode.

## Table 7: Ablations

| Model | MAE (lower is better) | Correlation | Accuracy % | F1 % | Accuracy % with neutral | F1 % with neutral |
|---|---|---|---|---|---|---|
| Ours (attention + gate) | 0.966 ± 0.011 | 0.650 ± 0.018 | 76.9 ± 0.8 | 77.0 ± 0.8 | 75.8 ± 0.8 | 75.9 ± 0.8 |
| Ours without attention | 0.964 ± 0.027 | 0.648 ± 0.014 | 77.4 ± 1.5 | 77.5 ± 1.5 | 75.9 ± 1.2 | 75.9 ± 1.2 |
| Ours without gate | 0.988 ± 0.034 | 0.657 ± 0.005 | 77.0 ± 0.5 | 77.2 ± 0.5 | 75.9 ± 0.4 | 75.9 ± 0.4 |
| Ours without modality dropout | 0.968 ± 0.023 | 0.651 ± 0.010 | 77.3 ± 0.4 | 77.4 ± 0.4 | 76.1 ± 0.4 | 76.1 ± 0.4 |

test split, mean ± standard deviation over seeds. Accuracy and F1 compare negative with positive and leave out clips labelled 0; the last two columns count neutral as non-negative.

## Table 8: Train, validation and test gap

| Model | Train MAE | Validation MAE | Test MAE | Loss curves |
|---|---|---|---|---|
| Text only | 0.454 ± 0.066 | 0.886 ± 0.014 | 0.951 ± 0.013 | overfitting after the best epoch: validation got worse while training improved |
| Audio only | 1.253 ± 0.012 | 1.330 ± 0.006 | 1.434 ± 0.027 | no clear overfitting or underfitting; overfitting after the best epoch: validation got worse while training improved |
| Video only | 1.154 ± 0.024 | 1.377 ± 0.025 | 1.436 ± 0.028 | overfitting after the best epoch: validation got worse while training improved |
| Concat fusion | 0.439 ± 0.106 | 0.886 ± 0.026 | 0.956 ± 0.024 | overfitting after the best epoch: validation got worse while training improved |
| Ours (attention + gate) | 0.386 ± 0.109 | 0.871 ± 0.009 | 0.966 ± 0.011 | overfitting after the best epoch: validation got worse while training improved |
| Ours, text + audio | 0.467 ± 0.069 | 0.871 ± 0.024 | 0.960 ± 0.030 | overfitting after the best epoch: validation got worse while training improved |
| Ours, text + video | 0.403 ± 0.097 | 0.882 ± 0.020 | 0.957 ± 0.024 | overfitting after the best epoch: validation got worse while training improved |
| Ours, audio + video | 1.007 ± 0.088 | 1.309 ± 0.042 | 1.439 ± 0.063 | no clear overfitting or underfitting; overfitting after the best epoch: validation got worse while training improved |
| Ours without attention | 0.419 ± 0.053 | 0.884 ± 0.012 | 0.964 ± 0.027 | no clear overfitting or underfitting; overfitting after the best epoch: validation got worse while training improved |
| Ours without gate | 0.470 ± 0.100 | 0.887 ± 0.014 | 0.988 ± 0.034 | no clear overfitting or underfitting; overfitting after the best epoch: validation got worse while training improved |
| Ours without modality dropout | 0.369 ± 0.115 | 0.863 ± 0.012 | 0.968 ± 0.023 | no clear overfitting or underfitting; overfitting after the best epoch: validation got worse while training improved |

---

Validation tables, for checking each step. Do not report these as final results.

## Table V1: All models on validation

| Model | MAE (lower is better) | Correlation | Accuracy % | F1 % | Accuracy % with neutral | F1 % with neutral |
|---|---|---|---|---|---|---|
| Text only | 0.886 ± 0.014 | 0.705 ± 0.004 | 81.2 ± 0.8 | 81.3 ± 0.8 | 79.6 ± 0.8 | 79.7 ± 0.8 |
| Audio only | 1.330 ± 0.006 | 0.267 ± 0.008 | 64.0 ± 1.2 | 62.4 ± 1.8 | 65.0 ± 0.8 | 63.5 ± 1.4 |
| Video only | 1.377 ± 0.025 | 0.223 ± 0.077 | 59.1 ± 2.0 | 49.7 ± 3.7 | 61.0 ± 1.4 | 52.0 ± 3.2 |
| Prediction averaging | 1.085 ± 0.021 | 0.699 ± 0.015 | 79.4 ± 3.0 | 78.9 ± 3.2 | 79.4 ± 2.7 | 78.9 ± 2.9 |
| Concat fusion | 0.886 ± 0.026 | 0.706 ± 0.019 | 81.7 ± 1.5 | 81.7 ± 1.5 | 80.3 ± 1.5 | 80.4 ± 1.5 |
| Ours (attention + gate) | 0.871 ± 0.009 | 0.709 ± 0.012 | 82.2 ± 1.6 | 82.2 ± 1.6 | 80.8 ± 1.4 | 80.8 ± 1.4 |
| Ours, text + audio | 0.871 ± 0.024 | 0.715 ± 0.019 | 82.6 ± 2.2 | 82.6 ± 2.2 | 81.0 ± 2.1 | 81.1 ± 2.1 |
| Ours, text + video | 0.882 ± 0.020 | 0.704 ± 0.008 | 82.2 ± 1.2 | 82.2 ± 1.2 | 81.0 ± 1.2 | 81.0 ± 1.2 |
| Ours, audio + video | 1.309 ± 0.042 | 0.347 ± 0.051 | 65.7 ± 3.4 | 62.2 ± 4.7 | 66.6 ± 3.1 | 63.2 ± 4.3 |
| Ours without attention | 0.884 ± 0.012 | 0.702 ± 0.010 | 81.5 ± 1.6 | 81.5 ± 1.5 | 80.0 ± 1.3 | 80.1 ± 1.3 |
| Ours without gate | 0.887 ± 0.014 | 0.710 ± 0.018 | 83.5 ± 1.1 | 83.5 ± 1.1 | 82.1 ± 1.3 | 82.1 ± 1.3 |
| Ours without modality dropout | 0.863 ± 0.012 | 0.715 ± 0.013 | 83.0 ± 1.0 | 82.9 ± 1.0 | 81.6 ± 0.8 | 81.6 ± 0.8 |

valid split, mean ± standard deviation over seeds. Accuracy and F1 compare negative with positive and leave out clips labelled 0; the last two columns count neutral as non-negative.

## Table V2: MAE with modes missing

| Removed | Model | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|---|
| text removed | Text only | 0.886 ± 0.014 | 1.027 ± 0.013 | 1.122 ± 0.006 | 1.268 ± 0.007 | 1.419 ± 0.000 |
| text removed | Audio only | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 |
| text removed | Video only | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 |
| text removed | Concat fusion | 0.886 ± 0.026 | 1.012 ± 0.027 | 1.110 ± 0.024 | 1.245 ± 0.018 | 1.386 ± 0.021 |
| text removed | Ours (attention + gate) | 0.871 ± 0.009 | 0.989 ± 0.018 | 1.092 ± 0.011 | 1.230 ± 0.024 | 1.367 ± 0.037 |
| text removed | Prediction averaging | 1.085 ± 0.021 | 1.144 ± 0.022 | 1.200 ± 0.015 | 1.265 ± 0.016 | 1.331 ± 0.014 |
| audio removed | Text only | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 |
| audio removed | Audio only | 1.330 ± 0.006 | 1.358 ± 0.006 | 1.394 ± 0.005 | 1.399 ± 0.006 | 1.419 ± 0.000 |
| audio removed | Video only | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 |
| audio removed | Concat fusion | 0.886 ± 0.026 | 0.884 ± 0.024 | 0.885 ± 0.021 | 0.886 ± 0.021 | 0.890 ± 0.023 |
| audio removed | Ours (attention + gate) | 0.871 ± 0.009 | 0.874 ± 0.007 | 0.878 ± 0.006 | 0.882 ± 0.009 | 0.880 ± 0.010 |
| audio removed | Prediction averaging | 1.085 ± 0.021 | 1.061 ± 0.024 | 1.048 ± 0.024 | 1.024 ± 0.025 | 0.998 ± 0.025 |
| video removed | Text only | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 |
| video removed | Audio only | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 |
| video removed | Video only | 1.377 ± 0.025 | 1.399 ± 0.014 | 1.396 ± 0.017 | 1.404 ± 0.012 | 1.419 ± 0.000 |
| video removed | Concat fusion | 0.886 ± 0.026 | 0.887 ± 0.024 | 0.903 ± 0.022 | 0.912 ± 0.021 | 0.909 ± 0.018 |
| video removed | Ours (attention + gate) | 0.871 ± 0.009 | 0.876 ± 0.007 | 0.879 ± 0.012 | 0.888 ± 0.011 | 0.881 ± 0.010 |
| video removed | Prediction averaging | 1.085 ± 0.021 | 1.067 ± 0.019 | 1.044 ± 0.019 | 1.026 ± 0.014 | 1.005 ± 0.014 |
| text and audio removed | Text only | 0.886 ± 0.014 | 1.027 ± 0.013 | 1.122 ± 0.006 | 1.268 ± 0.007 | 1.419 ± 0.000 |
| text and audio removed | Audio only | 1.330 ± 0.006 | 1.358 ± 0.006 | 1.394 ± 0.005 | 1.399 ± 0.006 | 1.419 ± 0.000 |
| text and audio removed | Video only | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 | 1.377 ± 0.025 |
| text and audio removed | Concat fusion | 0.886 ± 0.026 | 1.014 ± 0.030 | 1.118 ± 0.026 | 1.257 ± 0.018 | 1.400 ± 0.017 |
| text and audio removed | Ours (attention + gate) | 0.871 ± 0.009 | 0.991 ± 0.019 | 1.113 ± 0.016 | 1.254 ± 0.019 | 1.397 ± 0.031 |
| text and audio removed | Prediction averaging | 1.085 ± 0.021 | 1.150 ± 0.026 | 1.230 ± 0.017 | 1.302 ± 0.022 | 1.377 ± 0.025 |
| text and video removed | Text only | 0.886 ± 0.014 | 1.027 ± 0.013 | 1.122 ± 0.006 | 1.268 ± 0.007 | 1.419 ± 0.000 |
| text and video removed | Audio only | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 | 1.330 ± 0.006 |
| text and video removed | Video only | 1.377 ± 0.025 | 1.399 ± 0.014 | 1.396 ± 0.017 | 1.404 ± 0.012 | 1.419 ± 0.000 |
| text and video removed | Concat fusion | 0.886 ± 0.026 | 1.018 ± 0.026 | 1.119 ± 0.020 | 1.258 ± 0.014 | 1.400 ± 0.010 |
| text and video removed | Ours (attention + gate) | 0.871 ± 0.009 | 1.008 ± 0.029 | 1.093 ± 0.027 | 1.248 ± 0.032 | 1.384 ± 0.047 |
| text and video removed | Prediction averaging | 1.085 ± 0.021 | 1.144 ± 0.016 | 1.185 ± 0.013 | 1.260 ± 0.015 | 1.330 ± 0.006 |
| audio and video removed | Text only | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 | 0.886 ± 0.014 |
| audio and video removed | Audio only | 1.330 ± 0.006 | 1.358 ± 0.006 | 1.394 ± 0.005 | 1.399 ± 0.006 | 1.419 ± 0.000 |
| audio and video removed | Video only | 1.377 ± 0.025 | 1.399 ± 0.014 | 1.396 ± 0.017 | 1.404 ± 0.012 | 1.419 ± 0.000 |
| audio and video removed | Concat fusion | 0.886 ± 0.026 | 0.886 ± 0.020 | 0.905 ± 0.013 | 0.916 ± 0.011 | 0.914 ± 0.013 |
| audio and video removed | Ours (attention + gate) | 0.871 ± 0.009 | 0.882 ± 0.004 | 0.892 ± 0.008 | 0.907 ± 0.009 | 0.897 ± 0.007 |
| audio and video removed | Prediction averaging | 1.085 ± 0.021 | 1.032 ± 0.018 | 1.013 ± 0.017 | 0.947 ± 0.010 | 0.886 ± 0.014 |

valid split. The percentage is the share of clips that lose the mode. Every model loses the same clips. A model with nothing left to use answers with the training average.

## Table V3: MAE with audio and video shuffled between clips

| Model | Correct | Audio shuffled | Video shuffled | Both shuffled |
|---|---|---|---|---|
| Concat fusion | 0.886 ± 0.026 | 0.898 ± 0.032 | 0.909 ± 0.023 | 0.925 ± 0.022 |
| Prediction averaging | 1.085 ± 0.021 | 1.124 ± 0.018 | 1.104 ± 0.014 | 1.146 ± 0.012 |
| Ours (attention + gate) | 0.871 ± 0.009 | 0.896 ± 0.007 | 0.901 ± 0.013 | 0.927 ± 0.007 |

valid split. If shuffling does not raise the error, the model is not using that mode.

## Automatic warnings

- None
- Repeated seed: validation MAE 0.8668, then 0.8668 (mosi-ours-s0-59abb130)
