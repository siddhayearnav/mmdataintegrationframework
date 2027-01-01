# Plan: a fix for damaged signals. Written 28 December 2026, before any of these models was trained

**Problem.** The current model knows only "signal there" or "signal missing". It was never shown a damaged signal, its gate reads
each signal only after attention has already mixed them, and nothing tells it what "bad" looks like.

**Idea (soft mask).** Give every 2-second step of every signal a trust value from 0 to 1, worked out before any mixing, and use it in all three
places where the current model uses its yes/no mask: attention, averaging, gate. Trust 1 everywhere = the current model. Trust 0 = signal missing.
A small network per signal learns the trust value from signals we damage on purpose: target = exp(-average distance the features moved from
their undamaged version, in standard deviations). No human labels are needed.

**Data.** Sleep-EDF, the original 45 training and 13 validation people only. No test person is touched.
Models stop and are picked on the validation people's first night (original windows). They are compared on the same people's SECOND night,
used nowhere before. Same people, so this is a trial, not a final test.

**Damage, done to the raw signal, in half-random strength, over part or all of a window.**
Training: noise, loose sensor, slow drift. Measuring only, never trained on: pops, clipping, crosstalk (another moment's signal leaking in).
Training hits half the windows, in one signal (70%) or two (30%). "Mixed" measuring hits every window the same way.

**Models, 5 seeds each.** current and concat as published (not retrained); then, all with the same damage training, stopping rule and the
settings tuned in the original study: concat, current design, current design + soft mask, concat + soft mask, soft mask without the trust lesson.
Stopping: best average of macro-F1 on undamaged and on damaged (training types) validation windows, patience 8.

**Main score.** Macro-F1 on night two, mixed damage of the types never trained on.
**Four comparisons fixed now** (paired bootstrap over people, 10,000 draws, Holm): current design + soft mask against
(1) the current model, (2) the current design with damage training only, (3) concat with damage training, (4) concat + soft mask.
**"It works" needs** (1) and (2) with corrected p below 0.05, and at most 0.01 lost on undamaged signals against the current model.
If only (1) holds, damage training did the work and the soft mask is not worth adding.
**Known limits.** 13 people. The damage is made by us, not found in the wild. One data set.
