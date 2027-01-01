"""Collects the damaged-data numbers for the paper from damaged-data-test/results.

Run: python collect_damaged_data.py
Writes results_damaged_data.json and run_ids_damaged_data.csv.
"""

import json
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
Q = f"{HERE.parents[1]}/damaged-data-test/results/"
J = lambda f: json.load(open(Q + f))
sleep, film = {**J("sleep_scores_published_models.json"), **J("sleep_scores_new_models.json")}, J("film_scores.json")


def cell(d, c):
    v = [r[c] for r in d.values()]
    return [st.mean(v), st.pstdev(v)]


def pick(S, names, conds):
    return {n: {c: cell(S[n], c) for c in conds} for n in names}


out = {
    "sleep": pick(
        sleep,
        ["old_concat", "concat_hurt", "old_ours", "ours_hurt", "ours_hurt_no_gate", "ours_soft"],
        ["clean", "mixed_new", "mixed_new+hidden_by_hand", "severe_eeg", "severe_eeg+hidden_by_hand"],
    ),
    "film": pick(film, ["old_concat", "concat_hurt", "old_ours", "ours_hurt"], ["clean", "mixed_new"]),
    "sleep_tests": J("sleep_compare.json"),
    "film_tests": J("film_compare.json"),
    "windows": 15736,
    "films": 1300,
}
json.dump(out, open(HERE / "results_damaged_data.json", "w"), indent=1)
runs = [f"sleep,{n},{k.split('__')[1]}" for n in out["sleep"] for k in sleep[n]] + [
    f"film,{n},{k}" for n in out["film"] for k in film[n]
]
open(HERE / "run_ids_damaged_data.csv", "w").write("study,model,run\n" + "\n".join(runs) + "\n")
print(len(runs), "runs")
