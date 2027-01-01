# Out-of-sync test. Written 28 December 2026, before any model saw the new recordings

**Question.** On sleep, our model (attention + gate) beat simple joining (concat). Does that advantage shrink when the
signals no longer line up in time? If not, timing is not why attention won, and the timing-aware idea should be dropped.

**Models.** The 15 finished sleep models, unchanged: ours, concat, ours without attention, seeds 0 to 4. No training, no tuning.

**New people.** Sleep-EDF Expanded, Sleep Telemetry part: 22 people, none used so far. Placebo night only for the main result
(temazepam changes sleep). The temazepam night of the same people is a repeat check, reported separately.
The old 20 test people are run as well, but their test set was opened before, so they only show whether the pattern is alike.

**Making the new recordings comparable** (decided without looking at labels or scores). The old recorder cut brain and eye signals
below 0.5 Hz: the same filter is applied. It stored the muscle signal as an envelope once per second (above 16 Hz, made
positive, below 0.7 Hz): the same steps are applied, then one single scale factor for all nights sets the group median to
the training median, and values are limited to 5 as on the old recorder.

**Test A, fine timing (inside the 30-second window).** Every window is rotated by a random number of 2-second steps.
"Together": all three signals by the same amount, so they still line up. "Apart": each signal by a different amount.
Each signal on its own is treated identically in both, so only the lining-up differs. 10 random draws.
**Test B, coarse timing.** Eye and muscle signals are taken from 30 seconds earlier or later (scores averaged) while brain waves stay.

**Measure.** Shrinkage = (rival gap when in time) - (rival gap when out of time), in macro-F1. Rivals: concat, and ours without attention.
2 tests x 2 rivals = 4 tests, Holm corrected. Paired bootstrap over whole people, 10,000 draws, scores averaged over seeds and draws.

**Reading the result, fixed now.**
- First, does our advantage over concat hold on the new people with normal timing? If its 95% interval includes 0, say so: there is then little to shrink.
- "Timing matters" needs a corrected p below 0.05 with positive shrinkage against concat in A or B.
- Otherwise: if the top of the 95% interval is below half of the normal advantage, "timing is not the reason"; if not, "can't tell".

**Also shown, no test.** The gap at delays of 6, 14, 30, 60 and 300 seconds.

**Known limits.** The models were trained on lined-up signals, so this shows what the trained models use, not what they would learn
from out-of-time data. The new people had trouble falling asleep and were recorded with another device in hospital. Test A
can only see timing at 2-second resolution, and the muscle signal is coarser still.
