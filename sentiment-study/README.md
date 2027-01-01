# Multimodal sentiment analysis on CMU-MOSI

**Question:** how much do voice and face video add to text for sentiment prediction, and does attention
fusion beat simpler fusion, including when modes are missing?

Each clip is a few seconds of a YouTube movie review. The model reads the words, the voice and the face, and
predicts one number from -3 (very negative) to +3 (very positive).

## Run it

The easiest way is `notebook.ipynb` on Kaggle or Colab: it holds all of this code and saves progress. By hand:

```
pip install -r requirements.txt
python -m pytest -q                        # 38 tests of the code, under a minute
python scripts/prepare_data.py             # downloads 367 MB and checks the file
python scripts/check.py                    # correctness checks; stops if one fails
python scripts/run_level.py tune           # then 1, 2, 3, 4, 5, 6, in that order
python scripts/report.py                   # tables and charts; run it after every step
python scripts/final_test.py --yes-use-the-test-set   # once, when every model is final
python scripts/report.py                   # fills in the test tables
```

- **Stopped halfway?** Run the same command again. Finished runs are skipped, and an unfinished one carries on from its last epoch.
- **Smoke test:** add `--smoke` to `check.py`, `run_level.py`, `final_test.py` and `report.py`. It uses about 64 clips
  and 2 epochs, writes to `runs_smoke/`, and never opens the test set. Its numbers mean nothing.
- **Time:** about 2 hours for everything on a 4-core CPU (estimate from timed epochs).

## What each part does

| File | What it does | How to explain it |
|---|---|---|
| `configs/mosi.yaml` | Every setting | Nothing that affects a result is hidden in the code |
| `msa/data.py` | Loads and cleans the data | Averages and spreads come from training clips only, so nothing leaks from validation or test |
| `msa/models.py` | The models | All share one encoder and about 260,000 parameters, so a gap in score comes from the fusion |
| `msa/train.py` | Trains one model | Same stopping rule for all; keeps the epoch with the best validation MAE |
| `msa/evaluate.py` | Removes or shuffles modes | Every model loses the same modes on the same clips |
| `msa/metrics.py` | Scores | Each formula is tested against scikit-learn or SciPy |
| `msa/stats.py` | Significance test | Resamples whole videos, because clips from one video are not independent |
| `scripts/check.py` | Correctness checks | They must pass before any experiment is allowed to start |
| `scripts/run_level.py` | Experiments, in order | A step refuses to start until the ones before it are finished |
| `scripts/final_test.py` | Uses the test set | Works once, then locks all further training |
| `scripts/report.py` | Tables and charts | Reads the logs only. Anything not run shows as TBD |

### How a missing mode works

Each mode has a mask that marks its real time steps. Padding is masked, and a missing mode is a mode whose mask is
empty. Masked values are erased before the encoder, hidden from attention, and given a gate weight of 0. A test puts
huge garbage values there and confirms that the prediction does not change at all.

### Choices to defend

- **Modality dropout is used for concat fusion too.** Otherwise our model could win on missing modes because of how it was trained, not because of attention.
- **Accuracy leaves out clips labelled exactly 0.** They are neither positive nor negative. The version that counts them as non-negative is reported as well.
- **Text comes from a frozen BERT.** Voice and video use older, simpler features, so the findings hold for these features, not for every possible voice or video feature.
- **"Ours without attention" is a must-have.** It gets its own tuning, because it shows whether modelling cross-modal relations helps.
- **5 seeds, but the test is on clips.** With 5 seeds, a two-sided Wilcoxon signed-rank test can't go below p = 0.0625, so it could never show significance.

## What a run saves

`runs/<run_id>/` holds `config.json` (settings and seed), `environment.json` (library versions, device, code
fingerprint), `epochs.json` (loss and MAE per epoch), `metrics.json`, `best.pt` and the predictions.
`report/run_ids.csv` links each table cell to its runs.

## Data and terms

The features come from the [MMSA project](https://github.com/thuiar/MMSA), which prepared them from
[CMU-MOSI](https://arxiv.org/abs/1606.06259). No licence for the data itself was found. Use it for research, cite both,
and do not put the data in this repo. MMSA does not say what its 5 audio and 20 video numbers measure, and the file
has no speaker IDs, so speaker overlap between splits can't be ruled out.

## Was a smaller model tried?

Yes. `scripts/size_check.py` trains every must-have model at a quarter of the size, on train and validation only, before the test set is used. In the full MOSI run it did not help, so the normal size was kept. See `size_check.json` in the logs.

## Results

`results/logs/` has one folder per training run: its settings, library versions, loss per epoch and scores. `results/tables/`
has the tables and charts made from them, and `run_ids.csv` there names the runs behind every table cell.
Trained weights and per-sample predictions are not in the repository (see the main README).
