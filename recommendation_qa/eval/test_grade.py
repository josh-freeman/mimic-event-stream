"""Oracle unit tests for :mod:`recommendation_qa.eval.grade` (CPU-only, no GPU / vLLM).

All fixtures are synthetic log-prob dicts and hand-built result records with
hand-computed expected accuracies, so a failure means the grading contract
changed — not that a model regressed.

Run under the repo venv::

    cd /home/joshinou/mimic-event-stream
    .venv/bin/python -m pytest recommendation_qa/eval/test_grade.py -q
"""
from __future__ import annotations

import math

import pytest

from recommendation_qa.eval import grade


# --------------------------------------------------------------------------- #
# logprobs_to_letter: argmax + deterministic tie-break                        #
# --------------------------------------------------------------------------- #
def test_argmax_picks_highest_logprob() -> None:
    lp = {"A": -2.0, "B": -0.1, "C": -5.0, "D": -3.3}
    assert grade.logprobs_to_letter(lp) == "B"


def test_argmax_with_neg_inf_missing_letters() -> None:
    # Letters absent from top-k arrive as -inf; a finite option must win.
    lp = {"A": float("-inf"), "B": float("-inf"), "C": -0.7, "D": float("-inf")}
    assert grade.logprobs_to_letter(lp) == "C"


def test_tie_breaks_to_lexicographically_smallest() -> None:
    # B and D tie for the max; deterministic winner is the smaller letter.
    lp = {"A": -1.0, "B": -0.5, "C": -2.0, "D": -0.5}
    assert grade.logprobs_to_letter(lp) == "B"


def test_tie_all_equal_returns_A() -> None:
    lp = {"E": 0.0, "A": 0.0, "C": 0.0}
    assert grade.logprobs_to_letter(lp) == "A"


def test_all_neg_inf_returns_first_letter() -> None:
    # Degenerate: nothing scored. Still deterministic (smallest letter).
    lp = {"B": float("-inf"), "A": float("-inf")}
    assert grade.logprobs_to_letter(lp) == "A"


def test_empty_logprobs_raises() -> None:
    with pytest.raises(ValueError):
        grade.logprobs_to_letter({})


# --------------------------------------------------------------------------- #
# is_correct                                                                  #
# --------------------------------------------------------------------------- #
def test_is_correct_exact() -> None:
    assert grade.is_correct("A", "A") is True
    assert grade.is_correct("A", "B") is False


def test_is_correct_normalizes_case_and_space() -> None:
    assert grade.is_correct(" a ", "A") is True
    assert grade.is_correct("e", "E") is True


# --------------------------------------------------------------------------- #
# accuracy_slices: hand-computed expectations                                 #
# --------------------------------------------------------------------------- #
def _records() -> list[dict]:
    # 4 items. Overall correct = 3/4 = 0.75.
    #   cohort c1: items 0,1 -> correct 1/2 = 0.5
    #   cohort c2: items 2,3 -> correct 2/2 = 1.0
    #   ground_truth_type rule: items 0,2 -> correct 2/2 = 1.0
    #   ground_truth_type observed: items 1,3 -> correct 1/2 = 0.5
    return [
        {"is_correct": True, "cohort": "c1", "ground_truth_type": "rule"},
        {"is_correct": False, "cohort": "c1", "ground_truth_type": "observed"},
        {"is_correct": True, "cohort": "c2", "ground_truth_type": "rule"},
        {"is_correct": True, "cohort": "c2", "ground_truth_type": "observed"},
    ]


def test_overall_accuracy() -> None:
    agg = grade.accuracy_slices(_records(), by=["cohort"])
    assert agg["overall"]["n"] == 4
    assert agg["overall"]["correct"] == 3
    assert math.isclose(agg["overall"]["accuracy"], 0.75)


def test_slice_by_cohort() -> None:
    agg = grade.accuracy_slices(_records(), by=["cohort"])
    cohort = agg["slices"]["cohort"]
    assert cohort["c1"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert cohort["c2"] == {"n": 2, "correct": 2, "accuracy": 1.0}


def test_slice_by_ground_truth_type() -> None:
    agg = grade.accuracy_slices(_records(), by=["ground_truth_type"])
    gtt = agg["slices"]["ground_truth_type"]
    assert math.isclose(gtt["rule"]["accuracy"], 1.0)
    assert math.isclose(gtt["observed"]["accuracy"], 0.5)
    assert gtt["rule"]["n"] == 2 and gtt["observed"]["n"] == 2


def test_multiple_keys_at_once() -> None:
    agg = grade.accuracy_slices(_records(), by=["cohort", "ground_truth_type"])
    assert set(agg["slices"].keys()) == {"cohort", "ground_truth_type"}


def test_missing_slice_value_bucketed_unknown() -> None:
    recs = [{"is_correct": True}, {"is_correct": False, "cohort": "c1"}]
    agg = grade.accuracy_slices(recs, by=["cohort"])
    assert agg["slices"]["cohort"]["unknown"] == {
        "n": 1,
        "correct": 1,
        "accuracy": 1.0,
    }


def test_empty_records_edge() -> None:
    agg = grade.accuracy_slices([], by=["cohort", "dataset"])
    assert agg["overall"] == {"n": 0, "correct": 0, "accuracy": 0.0}
    assert agg["slices"] == {"cohort": {}, "dataset": {}}


# --------------------------------------------------------------------------- #
# summary_rows: CSV-shaped flattening                                         #
# --------------------------------------------------------------------------- #
def test_summary_rows_shape_and_order() -> None:
    rows = grade.summary_rows(_records(), by=["cohort"], mode="thinking")
    # First row is always overall.
    assert rows[0] == {
        "slice_type": "overall",
        "slice_value": "all",
        "mode": "thinking",
        "n": 4,
        "accuracy": 0.75,
    }
    # Then cohort rows, sorted by value.
    cohort_rows = [r for r in rows if r["slice_type"] == "cohort"]
    assert [r["slice_value"] for r in cohort_rows] == ["c1", "c2"]
    for r in rows:
        assert set(r.keys()) == {
            "slice_type",
            "slice_value",
            "mode",
            "n",
            "accuracy",
        }
        assert r["mode"] == "thinking"


def test_summary_rows_empty() -> None:
    rows = grade.summary_rows([], by=["cohort"], mode="nonthinking")
    assert rows == [
        {
            "slice_type": "overall",
            "slice_value": "all",
            "mode": "nonthinking",
            "n": 0,
            "accuracy": 0.0,
        }
    ]
