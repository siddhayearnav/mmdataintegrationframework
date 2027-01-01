# Plan, written before any model was trained on the sleep data

**Question.** The paper calls the framework "unified". It was built on text, voice and face video. Does the same
network work on a very different kind of data, and does fusion help there?

**Data.** Sleep-EDF Expanded, Sleep Cassette part (PhysioNet, ODC-By 1.0). 78 healthy people aged 25 to 101, one night
each. Three modes: brain waves (EEG, 2 channels), eye movement (EOG), chin muscle activity (EMG). Task: name the sleep
stage of each 30-second window: Wake, N1, N2, N3 (stages 3 and 4 joined) or REM.

**Split.** By person, within age blocks: 45 train, 13 validation, 20 test. There is no official split.
300 random windows per training person, 400 per validation person, the whole night for test people.

**What is the same as on MOSI.** Encoder, cross-modal attention, masks, gate, modality dropout, about 260,000 parameters,
tuning grid (8 settings per model), stopping rule (patience 8), optimiser and 5 seeds.
**What had to change.** The input features, the last layer (5 outputs, not 1), the loss (cross-entropy, not absolute
error), the scores, and the batch size (128, not 64).

**Main score.** Macro-F1: the F1 of each stage, averaged, so rare stages count as much as common ones. It also picks the
settings and the best epoch, on validation. Accuracy, Cohen's kappa and F1 per stage are reported beside it.

**Significance tests, fixed now.** Ours against (a) the best single mode on validation, (b) the best of concat and
prediction averaging on validation, (c) ours without attention. Each on macro-F1 and accuracy: 6 tests, Holm corrected.
Paired bootstrap over whole people, 10,000 draws, scores averaged over the 5 seeds.

**Known limits, stated in advance.**
- Experts scored the stages by looking mainly at the brain waves, so that mode has a built-in advantage.
- The eye electrodes also pick up some brain activity, so "eye only" is not purely eye movement.
- The muscle signal was stored once per second, which is coarse.
- Healthy volunteers only, and one night each. 20 test people give wide intervals.

**Test set.** Opened once, by `scripts/final_test.py`, after every model is final. If our model does not win, the paper says so.

**Change made before any experiment, 26 December 2026.** The first scrambled-labels check failed: kappa 0.071 against a
limit of 0.05, from one scramble scored at the best of its 20 epochs. The authors approved a new version: 24 scrambles, the
last of 8 epochs, the average must be below 0.05 and within two standard errors of 0. The failed result is kept in the
logs, in `first_check/`, and the paper should mention the change.
