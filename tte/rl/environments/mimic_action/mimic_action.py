"""Verifiers environment: single-turn action-prediction MCQ with a verifiable reward.

Standalone (verifiers + datasets + stdlib only) so it installs into prime-rl's separate
venv without the `tte` package. The prompt+answer are precomputed by
`tte.rl.make_split` (byte-identical to the eval prompt); this env just serves them and
grades the model's generated answer letter.

Reward = 1.0 if the parsed answer letter == the observed-next action letter, else 0.0,
plus a 0.1 format bonus for emitting exactly one valid option letter. Config selects the
split via `args`, e.g. `args = { data_dir = "...", split = "train" }` and a separate
eval entry with `split = "eval"` (prime-rl env-id reuse for held-out eval).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import verifiers as vf
from datasets import Dataset

_LETTER = re.compile(r"\b([A-E])\b")


def _completion_text(completion) -> str:
    """Assistant text from a completion (string or list-of-messages)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return ""


def extract_letter(text: str) -> str:
    """The last standalone option letter A–E in the text (deterministic), else ''."""
    matches = _LETTER.findall(_completion_text(text) if not isinstance(text, str) else text)
    return matches[-1] if matches else ""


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
        return 0.1 if extract_letter(_completion_text(completion)) in "ABCDE" else 0.0

    rubric = vf.Rubric(funcs=[correct_answer, format_letter], weights=[1.0, 1.0], parser=parser)
    return vf.SingleTurnEnv(dataset=dataset, system_prompt="", parser=parser, rubric=rubric)
