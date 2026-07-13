"""Oracle unit tests for the bulk action/test QAs on hand-built streams + a demo smoke.

Hand-built streams give literal, known-answer items so the graded triple, the
leakage guard, determinism, and the null-last rule are checked without any data
access. The demo smoke (skipped if the demo dir is absent) builds a handful of items
end-to-end. No network.
"""
from __future__ import annotations

import os
from datetime import datetime

import pytest

from mimic_event_stream.events import Event, Role, TimeResolution, order_stream
from tte.qa import items as I
from tte.qa import vocab
from tte.qa.pipeline import ACTION_SPEC, TEST_SPEC, build_streams, generate_items

_DEMO_DIR = "/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo"


def _ev(minute, role, table, code, label, value, seq, value_num=None):
    return Event(
        subject_id=7, visit_id=100, stay_id=None,
        event_time=datetime(2150, 4, 12, 8, minute),
        time_resolution=TimeResolution.MINUTE, time_imputed=False,
        role=role, source_table=table, code=code, label_text=label,
        value=value, seq=seq, value_num=value_num,
    )


def _stream_cond_then_two_actions():
    """condition@:00, norepinephrine input@:10, furosemide Rx@:20."""
    return order_stream([
        _ev(0, Role.CONDITION, "labevents", "50912", "Creatinine",
            "Creatinine: 2.4 mg/dL", 1, 2.4),
        _ev(10, Role.ACTION, "inputevents", "221906", "Norepinephrine",
            "Input Norepinephrine 4 mg", 2, 4.0),
        _ev(20, Role.ACTION, "prescriptions", "gsn1", "Furosemide",
            "Rx Furosemide 40 mg", 3),
    ])


def test_decision_points_observed_next_action():
    stream = _stream_cond_then_two_actions()
    dps = list(I.iter_decision_points(stream, vocab.action_class))
    # Two action events → two distinct decision timestamps (t0 = :00 and :10).
    assert len(dps) == 2
    dp0, dp1 = dps
    assert dp0.t0 == datetime(2150, 4, 12, 8, 0)
    assert dp0.correct_key == "inputevents:norepinephrine"      # first action after :00
    assert dp1.t0 == datetime(2150, 4, 12, 8, 10)
    assert dp1.correct_key == "prescriptions:furosemide"        # first action after :10


def test_leakage_guard_answer_not_in_vignette():
    stream = _stream_cond_then_two_actions()
    dp = next(I.iter_decision_points(stream, vocab.action_class))
    item = I.build_item(
        dp, dataset="mimic4", task_id="action_prediction",
        question="q", null=vocab.NULL_ACTION, global_rank={}, global_display={},
    )
    # The correct (future) action event's render must not appear in history.
    assert "Norepinephrine" not in item["vignette"]
    assert "Creatinine" in item["vignette"]          # the ≤t0 condition IS shown


def test_correct_option_matches_and_null_is_last():
    stream = _stream_cond_then_two_actions()
    dp = list(I.iter_decision_points(stream, vocab.action_class))[1]  # answer=furosemide
    item = I.build_item(
        dp, dataset="mimic4", task_id="action_prediction", question="q",
        null=vocab.NULL_ACTION,
        global_rank={"inputevents:norepinephrine": 0},
        global_display={"inputevents:norepinephrine": "Start infusion / input: Norepinephrine"},
    )
    letters = sorted(item["options"])
    last = letters[-1]
    assert item["options"][last] == vocab.NULL_ACTION[1]          # null is last letter
    assert item["correct_answer"] != last                          # answer is never null
    assert "Furosemide" in item["options"][item["correct_answer"]] # correct text = observed action
    # The other patient action (norepinephrine) is a plausible distractor.
    assert any("Norepinephrine" in v for v in item["options"].values())


def test_determinism_byte_identical():
    stream = _stream_cond_then_two_actions()
    dp = next(I.iter_decision_points(stream, vocab.action_class))
    kw = dict(dataset="mimic4", task_id="action_prediction", question="q",
              null=vocab.NULL_ACTION, global_rank={}, global_display={})
    a = I.build_item(dp, **kw)
    b = I.build_item(dp, **kw)
    assert a == b and a["qa_id"] == b["qa_id"]


def test_test_task_uses_condition_events():
    stream = _stream_cond_then_two_actions()
    # add a second, later lab so there's a decision point whose answer is a test
    stream = order_stream(list(stream) + [
        _ev(30, Role.CONDITION, "labevents", "50971", "Potassium",
            "Potassium: 5.1 mmol/L", 4, 5.1),
    ])
    dps = list(I.iter_decision_points(stream, vocab.test_class))
    keys = {d.correct_key for d in dps}
    assert "labevents:potassium" in keys


@pytest.mark.skipif(not os.path.isdir(_DEMO_DIR), reason="demo data unavailable")
@pytest.mark.parametrize("spec", [ACTION_SPEC, TEST_SPEC])
def test_demo_smoke(spec):
    from mimic_event_stream.loaders import DemoLoader

    loader = DemoLoader(root=_DEMO_DIR)
    subjects = loader.subject_ids[:5]
    streams = build_streams(loader, subject_ids=subjects)
    items = generate_items(streams, dataset="mimic4", spec=spec, max_per_subject=5)
    assert items, "expected at least one demo item"
    for it in items[:20]:
        assert set(it["options"]) >= {"A", "B"}
        assert it["correct_answer"] in it["options"]
        assert it["ground_truth_type"] == "observed"
        # null option is always the last letter
        last = sorted(it["options"])[-1]
        assert it["options"][last] in {vocab.NULL_ACTION[1], vocab.NULL_TEST[1]}
