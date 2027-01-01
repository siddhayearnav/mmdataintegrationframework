# The same framework on sleep recordings

**Question:** the network was built for text, voice and face video. Does it also work on brain waves, eye movement and
chin muscle activity, and does joining them help? The model names the sleep stage of every 30 seconds of the night.

Read `PLAN.md` first: it fixed the scores and significance tests before any model was trained.

```
pip install -r requirements.txt
python -m pytest -q tests                     # 48 tests of the code
python scripts/prepare_data.py                # downloads 3.8 GB from PhysioNet (no account) and verifies checksums
python scripts/check.py                       # correctness checks; stops if one fails
python scripts/run_level.py tune              # then 1, 2, 3, 4, 5, 6, in that order
python scripts/final_test.py --yes-use-the-test-set   # once, when every model is final
python scripts/report.py                      # tables and charts, from the logs only
```

Stopped halfway? Run the same command again: finished runs are skipped. `--smoke` rehearses everything on a tiny sample.

| File | What it does | How to explain it |
|---|---|---|
| `sleepfusion/data.py` | Cuts the night into 30-second windows | Splits people, not windows, so nobody is in both training and test |
| `sleepfusion/models.py` | The network | Copied from the MOSI study. Only the number of outputs can differ, and a test proves it |
| `sleepfusion/train.py` | Trains one model | Same stopping rule for all; keeps the epoch with the best validation macro-F1 |
| `sleepfusion/evaluate.py` | Removes or shuffles signals | Every model loses the same signals on the same windows |
| `sleepfusion/stats.py` | Significance test | Resamples whole people, because windows of one night are not independent |

**Why macro-F1?** People spend about 40% of these windows in one stage (N2). Accuracy rewards guessing it; macro-F1 counts all five stages equally.

**Data:** Sleep-EDF Expanded, Open Data Commons Attribution License 1.0. Cite Kemp et al. (2000) and PhysioNet
as <https://www.physionet.org/content/sleep-edfx/1.0.0/> asks.

The comment at the top of `models.py` still uses an old folder name, `msa-fusion`. It now is `sentiment-study`. The file is kept
unchanged because every log stores a fingerprint of the code that made it.

## Results

`results/logs/` has one folder per training run: its settings, library versions, loss per epoch and scores. `results/tables/`
has the tables and charts made from them, and `run_ids.csv` there names the runs behind every table cell.
Trained weights and per-sample predictions are not in the repository (see the main README).

`extra-checks/` holds checks made outside the main code: the scores recomputed from the raw predictions, and the two
diagnoses of the scrambled-labels check that failed at first (explained at the end of `PLAN.md`).
