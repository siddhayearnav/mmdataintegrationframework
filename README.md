# Advancing Insights Through Multi-Modal Data Integration

A unified framework for complex data analysis.

One small neural network that joins different kinds of data, tested on three unrelated problems. Each kind of data gets its own encoder,
attention lets them look at each other, and a gate decides how much each one counts. The question everywhere is the same:
**does joining help, and does attention beat simply putting the inputs side by side?**

## What came out

Scores on the test sets, average of 5 training runs.

| Study | Inputs | Best single input | Simple joining | Our model | Is ours better than simple joining? |
|---|---|---|---|---|---|
| [Sentiment](sentiment-study) (error, lower is better) | words, voice, face | 0.951 | 0.956 | 0.966 | No clear difference |
| [Sleep stages](sleep-study) (macro-F1, higher is better) | brain waves, eyes, muscle | 0.684 | 0.728 | **0.741** | Yes, by a small margin |
| [Film genres](film-study) (macro-F1, higher is better) | plot, poster | 0.539 | 0.561 | 0.565 | No clear difference |

Joining clearly helped for sleep and films, but not for sentiment, where voice and face added no measurable gain over the words.
Attention did not win everywhere, and the gate showed no benefit in any of the three studies.

## What is where

| Folder | What it holds |
|---|---|
| [data-checks](data-checks) | Checks of the sentiment data, done before any training |
| [sentiment-study](sentiment-study) | Study 1: film reviews from text, voice and face video (CMU-MOSI) |
| [sleep-study](sleep-study) | Study 2: sleep stages from brain waves, eye movement and muscle activity (Sleep-EDF) |
| [film-study](film-study) | Study 3: film genres from plot and poster (MM-IMDb) |
| [timing-test](timing-test) | Follow-up: does attention win on sleep because the signals line up in time? |
| [damaged-data-test](damaged-data-test) | Follow-up: what happens when an input is damaged, and a training method that helps |
| [paper](paper) | The paper, its figures, and the numbers behind it |

Each study folder has the same layout: the network and training code, `configs/` with every setting, `scripts/` to run it,
`tests/`, and `results/` with the log of every run. Start with the README in a folder.

## Try it

```
cd sentiment-study
pip install -r requirements.txt
python -m pytest -q tests
```

The tests need no dataset. The README in each folder gives the steps for a full run.

## Following a number to its source

Every score in the paper comes from a saved run. `paper/source/run_ids_*.csv` names the runs behind each table, and each run has a folder
with that name in the `results/logs/` of its study. In the three studies each log also stores a fingerprint of the code
that made it. The code in `msa/`, `sleepfusion/` and `filmfusion/` still matches the fingerprints of all final runs, so it should not be edited
without training again. (40 early tuning runs of the sentiment study came from another version of that code.)

## What is left out

- **The datasets.** CMU-MOSI and MM-IMDb state no licence, so they can't be passed on. The scripts explain or do the download.
- **Trained weights and per-sample predictions.** They are large (over 1 GB), and the predictions also contain the datasets' labels.
