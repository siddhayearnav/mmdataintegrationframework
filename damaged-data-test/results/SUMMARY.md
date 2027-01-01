# Damaged signals: what was tried and what worked (28 December 2026)

A trial on the sleep data, training and validation people only. The current model, its results and the paper were not touched.
Scores are macro-F1, mean of 5 seeds, on a second night from the 13 validation people (15,736 windows). The plan was written first (../PLAN_sleep.md).

## The problem is real
Undamaged, the current model scores 0.727. With damage in every window it falls to 0.633, below its 0.637 when the damaged signals are simply hidden.
With badly damaged brain waves it falls to 0.284, against 0.630 when they are hidden. The gate hardly reacts: 0.589 of the weight before, 0.467 after.

## Two ideas
1. **Damage training.** The model is unchanged. In half the training windows, one or two signals are damaged on purpose (noise, loose sensor, slow drift).
2. **Soft mask.** Damage training, plus a trust value from 0 to 1 for every 2-second step, used in attention, averaging and gate in place of the yes/no mask.

## Results (damage types never trained on: pops, clipping, another moment's signal leaking in)
| Model | Undamaged | Mixed damage (main score) | Brain waves badly damaged | Eye signal badly damaged |
|---|---|---|---|---|
| Current model | 0.727 | 0.633 | 0.284 | 0.490 |
| Simple joining, as in the paper | 0.717 | 0.638 | 0.430 | 0.566 |
| Simple joining + damage training | 0.723 | 0.657 | 0.524 | 0.617 |
| **Current design + damage training** | 0.734 | **0.670** | 0.528 | 0.619 |
| Current design + damage training, no gate | 0.740 | 0.672 | 0.526 | 0.619 |
| Current design + damage training + soft mask | 0.731 | 0.666 | 0.538 | 0.645 |
| Simple joining + damage training + soft mask | 0.716 | 0.649 | 0.529 | 0.625 |
| Soft mask without the trust lesson | 0.727 | 0.667 | 0.549 | 0.651 |

## Reading, by the rule fixed in advance
- The soft mask beat the current model (+0.034, corrected p 0.0008) but lost slightly to damage training alone (-0.003, corrected p 0.041).
  The plan said: then damage training did the work, and the soft mask is not worth adding.
- The soft mask was better when a signal was badly damaged (+0.011 brain, +0.026 eye). These were extra looks, not planned tests.
- Why it didn't win: trust fell for signals that look broken, but stayed at about 0.97 when another moment's brain or eye signal leaked in, because that looks healthy.

## Damage training (extra comparisons, not among the four planned tests, p not corrected)
- Against the current model: +0.037 with mixed damage (95% interval 0.028 to 0.045), +0.007 undamaged (0.001 to 0.012).
- Against simple joining with the same training: +0.012 with mixed damage (0.006 to 0.020). With one badly damaged signal: no clear difference.
- The drop caused by mixed damage shrinks from 0.094 to 0.064, about a third. So the problem is reduced, not solved.
- The gate now reacts more (brain waves 0.588 to 0.359), but a model without the gate scores the same. The gate is still not what helps.
- With badly damaged brain waves, hiding them by hand would still be better (0.642 against 0.528).

## Not new
Training on corrupted inputs and estimating quality per modality are both published:
QMF (arxiv.org/abs/2306.02050), UDML (arxiv.org/abs/2603.19681), dynamic quality perception (arxiv.org/abs/2607.06943),
QA-MoE (aclanthology.org/2026.acl-long.1461). Present it as applying a known method to this framework.

## Limits
- 13 validation people, whose first night was used to pick the models. This is not a final test, and all sleep test people are already used.
- We made the damage; no naturally bad recordings were tested. Settings were not tuned again for the new training.
- The sentiment study was not repeated with damaged data.

Run IDs: folders in logs-sleep; the published models are in ../../sleep-study/results/logs. All scores: sleep_scores_published_models.json, sleep_scores_new_models.json. Tests: sleep_compare.json.

# Repeat on films (29 December 2026)
Plan: ../PLAN_film.md, written before training. Plot texts and posters were damaged before BERT and the vision transformer read them. Macro-F1, mean of 5 seeds, on 1,300 validation films. No test film was used.

| Model | Undamaged | Mixed damage, new types (main score) | Plot badly damaged | Poster badly damaged |
|---|---|---|---|---|
| Published ours | 0.571 | 0.439 | 0.164 | 0.523 |
| Published joining | 0.564 | 0.429 | 0.179 | 0.511 |
| **Ours + damage training** | 0.582 | **0.456** | 0.199 | 0.546 |
| Joining + damage training | 0.575 | 0.452 | 0.192 | 0.535 |

- Planned comparison 1, against published ours: +0.017 (0.008 to 0.026), corrected p 0.0004. By the rule fixed in advance, it repeats.
- Planned comparison 2, against joining with the same training: +0.004 (-0.004 to 0.012), corrected p 0.29. No clear difference.
- The drop caused by damage hardly shrinks (0.132 to 0.126). Most of the gain also shows on undamaged films (+0.011), so it is a general one.
- The rebuilt features gave the published models their logged validation scores (0.577 and 0.577 for seed 0). A first attempt used the wrong
  vision transformer file and was thrown away before any comparison: the right one is S_32-i21k-300ep-lr_0.001-aug_medium1-wd_0.03-do_0.0-sd_0.0.npz.
- Scores: film_scores.json. Tests: film_compare.json. Runs: logs-film.
