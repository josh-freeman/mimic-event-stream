"""Deterministic, CPU-testable grading for the bulk QAs.

Grading is by **option log-probability**: each option letter is scored, argmax is the
prediction — no output parsing (Session 4). The model-facing scorer is injected (a
vLLM backend on GPU, or a stub in tests), so all the grading logic here is pure and
unit-tested on CPU.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Protocol


class LetterScorer(Protocol):
    """Returns a log-probability for each candidate answer letter given a prompt."""

    def score_letters(self, prompt: str, letters: list[str]) -> dict[str, float]: ...


def option_items(item: dict) -> list[tuple[str, str]]:
    """Sorted (letter, text) options from a QA item (options may be a JSON string)."""
    opts = item["options"]
    if isinstance(opts, str):
        opts = json.loads(opts)
    return sorted(opts.items())


def render_mcq_prompt(item: dict) -> str:
    """Plain-text MCQ prompt (vignette + question + lettered options).

    The chat template / thinking mode is applied by the backend around this body;
    keeping the body here makes prompt construction testable without a tokenizer.
    """
    lines = [item["vignette"], "", item["question"], ""]
    for letter, text in option_items(item):
        lines.append(f"{letter}. {text}")
    lines.append("")
    lines.append("Answer with the single letter of the best option.")
    return "\n".join(lines)


def predict(scores: dict[str, float]) -> str:
    """Argmax letter; ties broken alphabetically so the prediction is deterministic."""
    if not scores:
        return ""
    return max(sorted(scores), key=lambda L: scores[L])


def _record(item: dict, scores: dict[str, float]) -> dict:
    """Build a per-item prediction record from its scored options (no row prose)."""
    pred = predict(scores)
    meta = item.get("metadata")
    if isinstance(meta, str):
        meta = json.loads(meta)
    return {
        "qa_id": item["qa_id"],
        "dataset": item["dataset"],
        "task_id": item["task_id"],
        "chain_id": (meta or {}).get("chain_id"),
        "turn_index": (meta or {}).get("turn_index"),
        "correct_answer": item["correct_answer"],
        "predicted": pred,
        "is_correct": bool(pred == item["correct_answer"]),
        "scores": {L: round(float(s), 6) for L, s in scores.items()},
    }


def grade_item(item: dict, scorer: LetterScorer) -> dict:
    """Score one item and return a per-item prediction record."""
    letters = [L for L, _ in option_items(item)]
    return _record(item, scorer.score_letters(render_mcq_prompt(item), letters))


def grade_items(items: list[dict], scorer: LetterScorer) -> list[dict]:
    """Grade a batch of items. Uses the scorer's `score_letters_batch` (one vLLM
    generate() over all prompts — the fast path) when available, else falls back to
    per-item scoring (stub scorers in tests). Records preserve item order."""
    prompts = [render_mcq_prompt(it) for it in items]
    letters = [[L for L, _ in option_items(it)] for it in items]
    if hasattr(scorer, "score_letters_batch"):
        scores_list = scorer.score_letters_batch(prompts, letters)
    else:
        scores_list = [scorer.score_letters(p, ls) for p, ls in zip(prompts, letters)]
    return [_record(it, sc) for it, sc in zip(items, scores_list)]


def _majority_accuracy(records: list[dict]) -> float:
    if not records:
        return 0.0
    counts = Counter(r["correct_answer"] for r in records)
    top = max(counts.values())
    return top / len(records)


def aggregate(records: list[dict], *, model: str, mode: str) -> list[dict]:
    """Accuracy + majority floor per (dataset, task_id), plus whole-chain for multi-turn."""
    rows: list[dict] = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        groups.setdefault((r["dataset"], r["task_id"]), []).append(r)
    for (ds, task), recs in sorted(groups.items()):
        n = len(recs)
        acc = sum(r["is_correct"] for r in recs) / n if n else 0.0
        rows.append({
            "model": model, "mode": mode, "dataset": ds, "task_id": task,
            "scope": "per_item", "accuracy": round(acc, 4),
            "majority_baseline": round(_majority_accuracy(recs), 4), "n": n,
        })
        if any(r.get("chain_id") for r in recs):
            rows.append(_whole_chain_row(recs, model, mode, ds, task))
    return rows


def _whole_chain_row(recs: list[dict], model: str, mode: str, ds: str, task: str) -> dict:
    chains: dict[str, list[dict]] = {}
    for r in recs:
        if r.get("chain_id"):
            chains.setdefault(r["chain_id"], []).append(r)
    n_chains = len(chains) or 1
    whole = sum(1 for v in chains.values() if all(x["is_correct"] for x in v))
    return {
        "model": model, "mode": mode, "dataset": ds, "task_id": task,
        "scope": "whole_chain", "accuracy": round(whole / n_chains, 4),
        "majority_baseline": "", "n": len(chains),
    }
