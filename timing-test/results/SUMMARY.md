# Out-of-sync test in plain words

**Question.** Does attention's lead over simple joining shrink when the sleep signals are shifted out of time with each other?

**Setup.** The 15 finished sleep models, unchanged (5 seeds each: ours, simple joining, ours without attention). 22 people never used
before (Sleep-EDF telemetry part, placebo night, 21,013 half-minute windows). The test and how to read it were written down first (PLAN.md).
Scores are macro-F1; intervals are 95%, from resampling whole people; p is Holm-corrected over the 4 planned tests.

**Results on the new people**

| Signals | Simple joining | Ours | Lead |
|---|---|---|---|
| Normal timing | 0.702 | 0.720 | +0.018 (0.008 to 0.026) |
| Mixed up inside each 30 s window | 0.702 | 0.720 | +0.017 (0.008 to 0.026) |
| Eye and muscle 30 s off | 0.695 | 0.708 | +0.013 (0.004 to 0.022) |
| Eye and muscle 5 min off | 0.641 | 0.659 | +0.019 (0.009 to 0.027) |

- Fine timing: no effect. Shrinkage +0.0001 (-0.0002 to +0.0003), p = 0.54. Rotating changed only about 1.5% of the answers in a rehearsal model.
- 30 seconds off: the lead shrinks by 0.0043 (0.0017 to 0.0070), p = 0.0016, about a quarter of it.
- Against ours without attention: the lead is +0.0077 (0.0002 to 0.0153), and shrinks by 0.0042 at 30 s (p = 0.037).
- Same pattern on the same people's sleeping-pill night (30 s: -0.0069 of 0.0209) and on the earlier 20 test people (-0.0030 of 0.0127).

**Reading, by the rule fixed in advance.** "Timing matters" is met, but only through the 30-second shift, not through fine timing.

**What it means for timing-aware fusion.** The design would fall back to simple joining when signals are out of time. Our model stayed ahead
of simple joining at every shift tested, so on this data that fallback would lose score, not gain it. Recommendation: don't build it as designed.
This last step is a conclusion from the table, not one of the planned tests.

**May be claimed.** Our model's lead over simple joining on sleep holds on 22 further people, recorded with another device.
**May not be claimed.** That attention won because it lines signals up moment by moment, or that timing explains most of the lead.

**Limits**
- The models learned from lined-up signals. This shows what they use, not what they would learn from shifted data.
- A 30 s shift also brings in signals from a slightly different moment of sleep, so it isn't timing alone. Why the lead over simple joining returns at 5 minutes isn't explained.
- The new recorder stores muscle activity differently. It was converted and scaled with one factor; 27% of its values reach the old recorder's ceiling (4% in the earlier test people).
- The new people had mild trouble falling asleep. On the 13 validation people our model did not lead (-0.002, -0.010 to +0.011).
- One data set. This says nothing about films or MOSI.
