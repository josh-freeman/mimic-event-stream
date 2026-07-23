"""CPU unit tests for the logprob grading logic (Session 4), with a stub scorer.

No GPU / vLLM: the model-facing scorer is stubbed so the deterministic grading
(argmax, correctness, aggregation, whole-chain) is verified on CPU.
"""
from __future__ import annotations

import json

from tte.eval import grade


class StubScorer:
    """Assigns the highest logprob to a chosen letter per prompt substring match."""

    def __init__(self, prefer: dict[str, str]):
        self.prefer = prefer  # qa_id substring -> letter to prefer

    def score_letters(self, prompt: str, letters):
        want = "A"
        for needle, letter in self.prefer.items():
            if needle in prompt:
                want = letter
        return {L: (1.0 if L == want else 0.0) for L in letters}


def _item(qa_id, options, correct, dataset="mimic4_demo", task="action_prediction", meta=None):
    return {
        "qa_id": qa_id, "dataset": dataset, "task_id": task,
        "vignette": f"VIG-{qa_id}", "question": "which action?",
        "options": json.dumps(options), "correct_answer": correct,
        "metadata": json.dumps(meta or {}),
    }


def test_render_prompt_lists_all_options():
    it = _item("q1", {"A": "start X", "B": "no action"}, "A")
    p = grade.render_mcq_prompt(it)
    assert "A. start X" in p and "B. no action" in p and "which action?" in p


def test_predict_is_argmax_with_alpha_tiebreak():
    assert grade.predict({"A": 0.5, "B": 0.5}) == "A"     # tie → alphabetical
    assert grade.predict({"A": 0.1, "B": 0.9}) == "B"
    assert grade.predict({}) == ""


def test_grade_item_correct_and_incorrect():
    it = _item("VIGCORR", {"A": "x", "B": "y"}, "B")
    scorer = StubScorer({"VIG-VIGCORR": "B"})
    rec = grade.grade_item(it, scorer)
    assert rec["predicted"] == "B" and rec["is_correct"]
    rec2 = grade.grade_item(_item("VIGWRONG", {"A": "x", "B": "y"}, "A"),
                            StubScorer({"VIG-VIGWRONG": "B"}))
    assert rec2["predicted"] == "B" and not rec2["is_correct"]


def test_grade_items_batch_fallback_matches_single():
    items = [_item("a", {"A": "x", "B": "y"}, "A"), _item("b", {"A": "x", "B": "y"}, "B")]
    scorer = StubScorer({"VIG-b": "B"})  # stub has no score_letters_batch → fallback path
    batch = grade.grade_items(items, scorer)
    single = [grade.grade_item(it, scorer) for it in items]
    assert batch == single
    assert batch[0]["predicted"] == "A" and batch[1]["predicted"] == "B"


def test_aggregate_per_item_and_majority():
    items = [
        _item("a", {"A": "x", "B": "y"}, "A"),
        _item("b", {"A": "x", "B": "y"}, "A"),
        _item("c", {"A": "x", "B": "y"}, "B"),
    ]
    scorer = StubScorer({})  # always predicts A
    recs = [grade.grade_item(it, scorer) for it in items]
    rows = grade.aggregate(recs, model="Qwen/Qwen3-4B", mode="nothink")
    per = [r for r in rows if r["scope"] == "per_item"][0]
    assert per["n"] == 3
    assert per["accuracy"] == round(2 / 3, 4)           # A correct for a,b not c
    assert per["majority_baseline"] == round(2 / 3, 4)  # majority class A = 2/3


def test_aggregate_whole_chain():
    meta0 = {"chain_id": "ch1", "turn_index": 0}
    meta1 = {"chain_id": "ch1", "turn_index": 1}
    items = [
        _item("t0", {"A": "x", "B": "y"}, "A", task="multiturn_action", meta=meta0),
        _item("t1", {"A": "x", "B": "y"}, "A", task="multiturn_action", meta=meta1),
    ]
    recs = [grade.grade_item(it, StubScorer({})) for it in items]  # both predict A → both right
    rows = grade.aggregate(recs, model="Qwen/Qwen3-4B", mode="nothink")
    whole = [r for r in rows if r["scope"] == "whole_chain"][0]
    assert whole["accuracy"] == 1.0 and whole["n"] == 1
