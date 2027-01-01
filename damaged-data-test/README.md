# What if an input is there, but damaged?

The main studies remove whole inputs. Here they stay but are damaged: noise, a loose sensor, typos, a covered poster.

**Two ideas were tried.** *Damage training* leaves the model as it is and damages half of its training examples on purpose.
*Soft mask* adds a small part that learns how far to trust each piece of the signal.

**What came out** (macro-F1, damage types never trained on):

| Data | Our model | With damage training |
|---|---|---|
| Sleep | 0.633 | 0.670 |
| Films | 0.439 | 0.456 |

Damage training helped on both. The soft mask did not beat it, so it was dropped. The damage was made by us, and the scores are from
validation data, not a final test. `results/SUMMARY.md` has all numbers and limits. Both plans were written before training.

| File in `damaged/` | What it does |
|---|---|
| `download_nights.py`, `cut_windows.py` | Get the sleep recordings and cut them into 30-second windows |
| `damage.py` | The ways a signal is damaged |
| `soft_mask_model.py` | The model with the soft mask |
| `train.py` | Trains one sleep model |
| `damage_conditions.py`, `measure.py`, `compare.py` | Make the test conditions, score every model, run the planned comparisons |
| `gate_and_trust.py` | Shows how the gate reacts to damage |
| `film_damage.py`, `film_train_and_measure.py` | The same test on film plots and posters |
| `draw_diagram.py` | Draws `results/diagram.png` |

Run everything from this folder, for example `python -m damaged.train ours_hurt 0`. In the code, `hurt` means trained with damage,
`soft` means with the soft mask, and `old` means the finished model of the main study. Measuring the `old` models needs their weights.
