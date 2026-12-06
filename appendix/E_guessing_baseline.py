"""Random-guessing baseline on each model's free-form (closed-book) errors. See Appendix E.

Usage: python E_guessing_baseline.py [E_question_scores.csv]
"""
import ast
import sys
from math import comb
from pathlib import Path

import pandas as pd

KMAX = 7  # list questions with more than 7 correct answers are left out

csv = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("E_question_scores.csv")
d = pd.read_csv(csv, dtype={"gold": str})
d["score"] = d["score"].map(lambda s: 1.0 if s == "True" else 0.0 if s == "False" else float(s))

# Some rows hold the setting in break_down instead of test_type.
m = d["test_type"].isna()
d.loc[m, "test_type"] = d.loc[m, "break_down"]
cb = d[d.test_type == "closed_book"].copy()

# K = number of correct answers (list questions only).
cb["K"] = 1
lr = cb.type == "List"
cb.loc[lr, "K"] = [len(ast.literal_eval(g)) for g in cb.loc[lr, "gold"]]
cb = cb[~(lr & (cb.K > KMAX))]

# Min/Max questions of the original tables (ext = 0) whose answer is a tie are left out.
# Tied questions of the new tables (ext = 1) are kept.
n_gold = cb.gold.map(lambda g: len(ast.literal_eval(g)) if str(g).startswith("[") else 1)
cb = cb[~((cb.ext == 0) & cb.type.isin(["Min", "Max"]) & (n_gold > 1))]
assert len(cb) == 4604 * 10, len(cb)

# Free-form error: anything below a perfect score (a list is right only at F1 = 1).
cb["wrong"] = cb.score < 1 - 1e-9


def chance(row):
    """Probability that a random guesser gets the multiple-choice version right."""
    if row.type in ("Min", "Max") and row.n_tied > 1:
        # Tied Min/Max (new tables): multi-select with 2T options, T correct, scored like List.
        k = int(row.n_tied)
    elif row.type != "List":
        return 1 / 3  # RR-Single, Count, untied Min/Max: one of three options
    else:
        k = int(row.K)
    # 2K options, K correct. Pick the subset size uniformly from 1..2K, then a subset of that size uniformly.
    return 1 / (2 * k * comb(2 * k, k))


cb["n_tied"] = cb.gold.map(lambda g: len(ast.literal_eval(g)) if str(g).startswith("[") else 1)
cb["chance"] = cb.apply(chance, axis=1)
w = cb[cb.wrong]
per_model = w.groupby("model").chance.mean().mul(100).round(1)
print(per_model.sort_values().to_string())
print("pooled", round(w.chance.mean() * 100, 1))
print("mean of models", round(per_model.mean(), 1))
