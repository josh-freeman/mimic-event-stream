"""Oracle tests for multi-turn action chains (Session 3) on a hand-built stream."""
from __future__ import annotations

from datetime import datetime

from mimic_event_stream.events import Event, Role, TimeResolution, order_stream
from tte.qa import multiturn
from tte.qa.pipeline import MULTITURN_SPEC


def _ev(minute, role, table, code, label, value, seq):
    return Event(
        subject_id=9, visit_id=1, stay_id=None,
        event_time=datetime(2150, 1, 1, 10, minute),
        time_resolution=TimeResolution.MINUTE, time_imputed=False,
        role=role, source_table=table, code=code, label_text=label, value=value, seq=seq,
    )


def _three_action_stream():
    """condition@:00, norepi@:10, vasopressin@:20, furosemide@:30 → 3 decision points."""
    return order_stream([
        _ev(0, Role.CONDITION, "labevents", "1", "Lactate", "Lactate: 4.0 mmol/L", 1),
        _ev(10, Role.ACTION, "inputevents", "221906", "Norepinephrine", "Input Norepinephrine", 2),
        _ev(20, Role.ACTION, "inputevents", "222315", "Vasopressin", "Input Vasopressin", 3),
        _ev(30, Role.ACTION, "prescriptions", "g", "Furosemide", "Rx Furosemide", 4),
    ])


def test_chain_structure_and_observed_answers():
    stream = _three_action_stream()
    global_rank, global_display = {}, {}
    turns = multiturn.build_chain(
        stream, dataset="mimic4_demo", spec=MULTITURN_SPEC,
        global_rank=global_rank, global_display=global_display, min_len=2, max_len=5,
    )
    # 3 action events, each with strictly-earlier history → 3 turns.
    assert len(turns) == 3
    cids = {t["metadata"]["chain_id"] for t in turns}
    assert len(cids) == 1                                     # one chain
    assert [t["metadata"]["turn_index"] for t in turns] == [0, 1, 2]
    # prior_action_keys accumulates the revealed answers.
    assert turns[0]["metadata"]["prior_action_keys"] == []
    assert turns[1]["metadata"]["prior_action_keys"] == ["inputevents:norepinephrine"]
    assert turns[2]["metadata"]["prior_action_keys"] == [
        "inputevents:norepinephrine", "inputevents:vasopressin",
    ]
    # each turn's correct option text is the observed next action.
    assert "Norepinephrine" in turns[0]["options"][turns[0]["correct_answer"]]
    assert "Vasopressin" in turns[1]["options"][turns[1]["correct_answer"]]
    assert "Furosemide" in turns[2]["options"][turns[2]["correct_answer"]]
    # unique qa_id per turn.
    assert len({t["qa_id"] for t in turns}) == 3
    # distinct task so the eval summary splits multi-turn from single-turn action.
    assert all(t["task_id"] == "multiturn_action" for t in turns)


def test_chain_id_includes_dataset():
    """Same patient/stream in two datasets must NOT collide into one merged chain."""
    stream = _three_action_stream()
    kw = dict(spec=MULTITURN_SPEC, global_rank={}, global_display={}, min_len=2, max_len=5)
    demo = multiturn.build_chain(stream, dataset="mimic4_demo", **kw)
    full = multiturn.build_chain(stream, dataset="mimic4_full", **kw)
    assert demo[0]["metadata"]["chain_id"] != full[0]["metadata"]["chain_id"]


def test_chain_min_len_filter():
    # Only one action → fewer than min_len=2 decision points → no chain.
    stream = order_stream([
        _ev(0, Role.CONDITION, "labevents", "1", "Lactate", "Lactate: 4.0", 1),
        _ev(10, Role.ACTION, "inputevents", "221906", "Norepinephrine", "Input Norepinephrine", 2),
    ])
    turns = multiturn.build_chain(
        stream, dataset="mimic4_demo", spec=MULTITURN_SPEC,
        global_rank={}, global_display={}, min_len=2, max_len=5,
    )
    assert turns == []
