# The same framework on film posters and plots

**Question:** image only, text only, or both? The model reads a film's poster and plot summary and chooses its genres.

Read `PLAN.md` first: it fixed the scores and significance tests before any model was trained.

```
pip install -r requirements.txt
python -m pytest -q tests                     # 34 tests of the code
python scripts/prepare_data.py --archive mmimdb.tar.gz --weights weights   # 8.1 GB archive from archive.org/details/mmimdb
python scripts/check.py                       # correctness checks; stops if one fails
python scripts/run_level.py tune              # then 1, 2, 3, 5, 6, in that order
python scripts/final_test.py --yes-use-the-test-set   # once, when every model is final
python scripts/report.py                      # tables and charts, from the logs only
```

`weights` needs BERT base uncased (weights and vocabulary) and the ViT-S/32 ImageNet-21k file from Google's `vit_models/augreg`.

| File | What it does | How to explain it |
|---|---|---|
| `scripts/prepare_data.py` | Turns plots and posters into features | BERT and the vision transformer are frozen, so only our small fusion model learns |
| `filmfusion/models.py` | The network | Copied from the MOSI study; only the number of outputs differs |
| `filmfusion/train.py` | Trains one model | Same stopping rule for all; keeps the epoch with the best validation macro-F1 |
| `filmfusion/evaluate.py` | Removes or shuffles modes | Every model loses the same modes on the same films |
| `filmfusion/stats.py` | Significance test | Resamples films, 10,000 times |

**Data:** MM-IMDb, Arevalo et al. (2017), <https://arxiv.org/abs/1702.01992>. The authors state no licence, so do not pass the data on.

The comment at the top of `models.py` still uses an old folder name, `msa-fusion`. It now is `sentiment-study`. The file is kept
unchanged because every log stores a fingerprint of the code that made it.

## Results

`results/logs/` has one folder per training run: its settings, library versions, loss per epoch and scores. `results/tables/`
has the tables and charts made from them, and `run_ids.csv` there names the runs behind every table cell.
Trained weights and per-sample predictions are not in the repository (see the main README).

`extra-checks/` holds the scores recomputed from the raw predictions, without the project's own scoring code.
