"""Verifiers environment: single-turn action-prediction MCQ with a verifiable reward.

Standalone (verifiers + datasets + stdlib only) so it installs into prime-rl's separate
venv without the `tte` package. The prompt+answer are precomputed by
`tte.rl.make_split` (byte-identical to the eval prompt); this env just serves them and
grades the model's generated answer letter.

Reward = 1.0 if the parsed answer letter == the observed-next action letter, else 0.0,
plus a 0.1 format bonus for emitting a valid answer. Config selects the split via `args`,
e.g. `args = { data_dir = "...", split = "train" }` and a separate eval entry with
`split = "eval"` (prime-rl env-id reuse for held-out eval).

FORMAT CONTRACT (must stay identical to eval_ceiling.py / gen_sft_data.py): the policy is
instructed via SYSTEM_PROMPT to end its reply with a line `Answer: X`. The grader parses the
last `Answer: X` (after stripping any reasoning), falling back to the FIRST standalone A-E
letter — never the last stray letter in the explanation, which previously let a rambling
non-answer that merely mentioned an option last be scored "correct". Keep this parser, the
SYSTEM_PROMPT, and the counterparts in gen_sft_data.py / eval_ceiling.py in sync.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import verifiers as vf
from datasets import Dataset

# matches "Answer: C", "answer is E", "the answer is A", "answer = D" -- but NOT "option A"
_ANSWER = re.compile(r"answer\s*(?:is|:|=|-)?\s*\**\s*([A-E])\b", re.I)
_LETTER = re.compile(r"\b([A-E])\b")

SYSTEM_PROMPT = (
    "You are a clinical decision model. You receive a patient's role-tagged event timeline "
    "up to a decision point and five options (A-E); exactly one is the actual next recorded "
    "action. Reason briefly if useful, then end your reply with a line in EXACTLY this "
    "format:\nAnswer: X\nwhere X is one of A, B, C, D, or E. Output nothing after that line."
)


def _completion_text(completion) -> str:
    """Assistant text from a completion (string or list-of-messages)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return ""


def extract_letter(text: str) -> str:
    """Parse the declared answer: the last `Answer: X` after any reasoning, else the FIRST
    standalone A-E letter. Empty string when nothing parseable is present."""
    raw = _completion_text(text) if not isinstance(text, str) else text
    zone = re.split(r"</think>", raw)[-1] if "</think>" in raw else raw
    ms = _ANSWER.findall(zone)
    if ms:
        return ms[-1].upper()
    hits = _LETTER.findall(zone)
    return hits[0].upper() if hits else ""


def load_environment(data_dir: str = ".", split: str = "train", num_examples: int = -1, **kwargs):
    path = Path(data_dir) / f"action_{split}.jsonl"
    rows = [json.loads(line) for line in path.open()]
    if num_examples and num_examples > 0:
        rows = rows[:num_examples]
    dataset = Dataset.from_list([
        {"question": r["question"], "answer": r["answer"], "info": {"qa_id": r["qa_id"]}}
        for r in rows
    ])
    parser = vf.Parser(extract_fn=extract_letter)

    def correct_answer(completion, answer, **_) -> float:
        return 1.0 if extract_letter(_completion_text(completion)) == answer else 0.0

    def format_letter(completion, **_) -> float:
        x = extract_letter(_completion_text(completion))
        return 0.1 if (len(x) == 1 and x in "ABCDE") else 0.0

    rubric = vf.Rubric(funcs=[correct_answer, format_letter], weights=[1.0, 1.0], parser=parser)
    return vf.SingleTurnEnv(dataset=dataset, system_prompt=SYSTEM_PROMPT, parser=parser, rubric=rubric)
