"""Offline tests for the rephrasing preservation check (no LLM calls).

Run from llm_generation/:  python -m pytest test_rephrase_check.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

from prompts_generation import _preserves_filter_values  # noqa: E402

Q_EQ = "Count the number of rows where the `Country` column equals 'Ghana'"
Q_IN = "Count the number of rows where the `Country` column is either 'Cote d'Ivoire' or 'Ghana'"
Q_GE = "Count the number of rows where the `Goals` column is greater than 1000 inclusive"
Q_BETWEEN = "Count the number of rows where the `Year` column is between 1990 and 2000.5 inclusive"


def test_quoted_value_kept_or_dropped():
    assert _preserves_filter_values(Q_EQ, "How many players come from ghana?")
    assert not _preserves_filter_values(Q_EQ, "How many players come from Togo?")


def test_apostrophe_inside_value_does_not_split_it():
    assert _preserves_filter_values(Q_IN, "How many players are from Cote d'Ivoire or Ghana?")
    assert not _preserves_filter_values(Q_IN, "How many players are from Cote d'Ivoire or Togo?")


def test_numeric_thresholds_must_survive():
    assert _preserves_filter_values(Q_GE, "How many players scored at least 1,000 goals?")
    assert not _preserves_filter_values(Q_GE, "How many players scored at least 500 goals?")
    assert not _preserves_filter_values(Q_GE, "How many players scored at least a thousand goals?")
    assert _preserves_filter_values(Q_BETWEEN, "How many seasons from 1990 to 2000.5?")
    assert not _preserves_filter_values(Q_BETWEEN, "How many seasons from 1990 to 2001?")
