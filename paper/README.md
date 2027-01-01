# The paper

`Multi-Modal Data Integration paper.docx` is the current paper, 11 pages.

## Where its numbers come from

`source/` holds the numbers and figures of the paper:

| File | What it does |
|---|---|
| `collect_*.py` | Recompute the scores from the saved predictions, compare them with the tables of each study, and write the result files |
| `results_*.json` | The result files: every score used in the paper |
| `run_ids_*.csv` | The training runs behind every table, so a number can be followed to its log in `results/logs/` of that study |
| `figures.py` and the `.png` files | The diagrams and charts |

Running the `collect` scripts needs the per-sample predictions, which are not in the repository.
