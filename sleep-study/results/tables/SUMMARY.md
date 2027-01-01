# Sleep study in plain words

**What was tested.** The network from the MOSI study, with only the inputs and the last layer changed, had to name the sleep
stage of every 30 seconds of the night from three signals: brain waves, eye movement and chin muscle activity. 78 people,
one night each. 45 trained the models, 13 chose the settings, and 20 people nobody had touched gave the final scores.

**What came out (test set, 5 seeds; macro-F1, higher is better).** Brain waves alone 0.684, simple joining 0.728, our model 0.741.
All three signals beat any one signal. Our model beat brain waves alone and simple joining on both scores after correction.

**What may be claimed**
- Joining the signals helps here: +0.057 macro-F1 over the best single signal (95% interval 0.044 to 0.071).
- Attention fusion beats simple joining here, by a small margin: +0.013 (0.006 to 0.020).
- Attention helps macro-F1 (+0.014 over our model without it), but not accuracy (no clear difference).
- The model really uses the extra signals: giving it another window's eye signal drops macro-F1 from 0.741 to 0.621.

**What may not be claimed**
- That the gate helps. Without it the model scored 0.742, the same.
- That our model is always best when signals are missing. With only one signal left it falls below the model built for that
  signal alone: 0.672 against 0.684 for brain waves, 0.607 against 0.634 for eye movement, 0.267 against 0.316 for muscle.
- That our model is cheaper. It took about 2.5 times as long to train as simple joining, and is slower to run.
- That this carries over to patients. These were healthy volunteers, one night each, and only 20 test people.

**Must be mentioned**
- The first scrambled-labels check failed (0.071 against a limit of 0.05). It was replaced, with the authors' approval, before any
  experiment, by a check over 24 scrambles, which passed (+0.007). Both results are in the logs.
- On validation our model and simple joining were almost level (0.711 and 0.708). The gap is clearer on the test people.
- The p-values cover the choice of people, not the choice of data split or tuning.
- Experts scored the stages mainly from the brain waves, so that signal has a built-in advantage.

**Questions an examiner may ask**
- *Why macro-F1 and not accuracy?* 41% of the windows are one stage (N2). Accuracy rewards guessing it; macro-F1 treats all five stages alike.
- *Why resample people, not windows?* Windows from one night resemble each other. Counting them as independent would make the result look more certain than it is.
- *Why did fusion help here and not on MOSI?* These experiments don't prove why. A likely reason is that here the signals carry
  different information, while in MOSI the words already say most of it. The per-stage table fits that: REM rose from 0.629 with brain waves alone to 0.773.
