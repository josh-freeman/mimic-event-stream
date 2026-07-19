from __future__ import annotations

import json
from collections import Counter

import pytest

from tte.rl.make_split import Candidate, _panelize, _partition, _validate_panels


def _c(i: int, *, subject: int | None = None, key: str | None = None,
       display: str | None = None, source: str = "inputevents") -> Candidate:
    action = key or f"action-{i}"
    return Candidate(
        qa_id=f"qa-{i:03d}",
        subject_id=subject if subject is not None else 1000 + i,
        vignette=f"timeline {i}",
        task_question="Which action is recorded next?",
        correct_key=f"{source}:{action}",
        correct_display=display or f"Start input: Action {i}",
    )


def test_panel_has_four_patients_actions_and_balanced_letters():
    rows = _panelize([_c(i) for i in range(8)], salt="test", max_items=8)
    assert len(rows) == 8
    panels: dict[str, list[dict]] = {}
    for row in rows:
        panels.setdefault(row["candidate_set_id"], []).append(row)
    assert len(panels) == 2
    for members in panels.values():
        assert len({m["subject_id"] for m in members}) == 4
        assert len({m["correct_key"] for m in members}) == 4
        assert Counter(m["answer"] for m in members) == Counter("ABCD")
        assert len({json.dumps(m["options"], sort_keys=True) for m in members}) == 1
        assert all(set(m["options"]) == set("ABCD") for m in members)


def test_each_option_identity_is_correct_exactly_one_quarter_of_appearances():
    rows = _panelize([_c(i) for i in range(12)], salt="propensity", max_items=12)
    appearances: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for row in rows:
        appearances.update(row["option_keys"])
        correct[row["correct_key"]] += 1
    assert set(appearances) == set(correct)
    assert all(appearances[key] == 4 * correct[key] for key in correct)


def test_panelization_is_input_order_independent():
    candidates = [_c(i) for i in range(12)]
    forward = _panelize(candidates, salt="stable", max_items=12)
    reverse = _panelize(list(reversed(candidates)), salt="stable", max_items=12)
    assert forward == reverse


def test_duplicate_constraints_never_share_a_panel():
    candidates = [
        _c(1, subject=10, key="a", display="A"),
        _c(2, subject=10, key="b", display="B"),
        _c(3, subject=30, key="c", display="C"),
        _c(4, subject=40, key="d", display="D"),
        _c(5, subject=50, key="e", display="A"),
        _c(6, subject=60, key="f", display="F"),
    ]
    rows = _panelize(candidates, salt="constraints", max_items=4)
    assert len(rows) == 4
    assert len({r["subject_id"] for r in rows}) == 4
    assert len({r["correct_key"] for r in rows}) == 4
    assert len({r["options"][r["answer"]] for r in rows}) == 4


def test_incomplete_panels_are_dropped():
    with pytest.raises(AssertionError):
        _panelize([_c(i) for i in range(3)], salt="short", max_items=4)


def test_max_items_must_preserve_whole_panels():
    with pytest.raises(ValueError, match="multiple of 4"):
        _panelize([_c(i) for i in range(8)], salt="bad-cap", max_items=6)


def test_patient_partition_is_stable_and_disjoint():
    assignments = {
        sid: _partition(sid, eval_frac=0.15, val_frac=0.05)
        for sid in range(1000)
    }
    assert set(assignments.values()) == {"train", "val", "eval"}
    assert assignments == {
        sid: _partition(sid, eval_frac=0.15, val_frac=0.05)
        for sid in reversed(range(1000))
    }


def test_validator_rejects_repeated_patient():
    rows = _panelize([_c(i) for i in range(4)], salt="validate", max_items=4)
    rows[1]["subject_id"] = rows[0]["subject_id"]
    with pytest.raises(AssertionError, match="repeated patient"):
        _validate_panels(rows, split="broken")
