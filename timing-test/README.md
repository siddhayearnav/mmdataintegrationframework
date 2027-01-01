# Does timing explain why attention won on sleep?

On the sleep data our model beat simple joining. This test shifts the signals out of time with each other, without any new training,
and looks at whether that lead shrinks. It uses 22 people no model had seen.

**Answer:** only a little. The lead holds on the new people (0.720 against 0.702 macro-F1) and shrinks by about a quarter when the
signals are 30 seconds apart. `results/SUMMARY.md` has the full reading, and `PLAN.md` was written before the test.

| File | What it does |
|---|---|
| `timing_test.py` | Prepares the recordings, runs the 15 finished sleep models and writes the reports |
| `recompute_scores.py` | Computes the key numbers again with scikit-learn |
| `draw_chart.py` | Draws `results/lead_by_delay.png` |

Running it needs the sleep study's trained models and data, and the Sleep Telemetry files from PhysioNet in `work/raw_st/`:

```
python timing_test.py prepare new new_drug old
python timing_test.py run new new_drug old
python timing_test.py report new new_drug old
```

It also needs `xlrd`, to read PhysioNet's list of people.
