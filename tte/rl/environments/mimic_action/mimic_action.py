"""Verifiers environment: single-turn action-prediction MCQ with a verifiable reward.

Standalone (verifiers + datasets + stdlib only) so it installs into prime-rl's separate
venv without the `tte` package. The prompt+answer are precomputed by
`tte.rl.make_split` (byte-identical to the eval prompt); this env just serves them and
grades the model's generated answer letter.

Reward = 1.0 if the parsed answer letter == the observed-next action letter, else 0.0,
plus a 0.1 format bonus for emitting a valid option letter in the answer zone. Config
selects the split via `args`, e.g. `args = { data_dir = "...", split = "train" }` and a
separate eval entry with `split = "eval"` (prime-rl env-id reuse for held-out eval).

The answer is parsed ONLY from the post-reasoning "answer zone" — the text after a single
well-formed </think> (or the whole completion when no <think> is used). Completions with
malformed reasoning (unclosed or repeated <think>, which the 1.7B policy emits ~78% of the
time) yield no answer and score 0. This stops the earlier failure mode where the grader
scooped the *last A–E letter anywhere in the chain-of-thought* — so a truncated ramble that
merely mentioned an option last was scored "correct". The reward now requires the model to
close its reasoning and state an answer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import verifiers as vf
from datasets import Dataset

_LETTER = re.compile(r"\b([A-E])\b")
_THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.S)


def _completion_text(completion) -> str:
    """Assistant text from a completion (string or list-of-messages)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return ""


def _answer_zone(text: str) -> str | None:
    """The region the answer must come from: text after a single well-formed </think>,
    or the whole text when no <think> is used. None when reasoning is malformed (unclosed
    or repeated <think>), so letters buried in the chain-of-thought cannot be mined."""
    opens, closes = text.count("<think>"), text.count("</think>")
    if opens == 0 and closes == 0:
        return text
    if opens == 1 and closes == 1:
        m = _THINK_BLOCK.search(text)
        if m and m.group(1).strip():
            return text[m.end():]
    return None


def extract_letter(text: str) -> str:
    """The answer letter: the last A–E in the answer zone only (post-reasoning), else ''."""
    raw = _completion_text(text) if not isinstance(text, str) else text
    zone = _answer_zone(raw)
    if zone is None:
        return ""
    matches = _LETTER.findall(zone)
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
