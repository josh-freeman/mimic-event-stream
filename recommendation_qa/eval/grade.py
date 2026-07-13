"""Pure grading helpers for the Qwen3 recommendation-QA evaluation harness (Task 3).

This module is intentionally dependency-light: **stdlib only**, no GPU / vLLM /
torch imports. It exists so the grading logic — turning per-option log-probs into
a predicted letter and aggregating accuracy across scientific slices — can be
oracle-unit-tested on CPU without any model.

Grading contract (per `recommendation_qa/prompts/task3_qwen3_eval.md`):
  * Prediction = argmax over option-letter log-probabilities (no output-format
    parsing). Ties break deterministically to the lexicographically smallest
    letter so re-runs are byte-identical.
  * Correctness = predicted letter == graded ``correct_answer`` letter.
  * Accuracy is reported overall and sliced by ``cohort`` (C1/C2/C3/generic),
    ``ground_truth_type`` (rule vs observed), ``dataset`` (mimic4 vs ehrshot =
    ID vs OOD), and ``mode`` (thinking vs non-thinking).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Mapping, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "logprobs_to_letter",
    "is_correct",
    "accuracy_slices",
    "summary_rows",
]


def logprobs_to_letter(option_logprobs: Mapping[str, float]) -> str:
    """Return the option letter with the highest log-probability.

    Args:
        option_logprobs: Mapping of option letter (e.g. ``"A"``) to its scalar
            log-probability. Letters absent from the model's top-k are expected
            to be passed as ``float("-inf")`` by the caller.

    Returns:
        The winning option letter. On a tie (equal log-probs) the
        lexicographically smallest letter is returned, so grading is
        deterministic and reproducible.

    Raises:
        ValueError: If ``option_logprobs`` is empty (no letter to pick).
    """
    if not option_logprobs:
        raise ValueError("logprobs_to_letter: empty option_logprobs")

    best_letter: str = ""
    best_lp: float = float("-inf")
    first = True
    # Iterate letters in lexicographic order and only replace on a *strictly*
    # greater log-prob, so equal-valued ties keep the earlier (smaller) letter.
    for letter in sorted(option_logprobs):
        lp = float(option_logprobs[letter])
        if first or lp > best_lp:
            best_lp = lp
            best_letter = letter
            first = False
    return best_letter


def is_correct(pred: str, gold: str) -> bool:
    """Return whether a predicted letter matches the graded gold letter.

    Comparison is case-insensitive and whitespace-insensitive so that a stray
    space or lowercase letter never causes a spurious miss.

    Args:
        pred: Predicted option letter.
        gold: Graded ``correct_answer`` letter.

    Returns:
        ``True`` iff the normalized letters are equal.
    """
    return pred.strip().upper() == gold.strip().upper()


def accuracy_slices(
    records: Sequence[Mapping[str, object]],
    by: Sequence[str],
) -> Dict[str, object]:
    """Aggregate accuracy overall and per single-key slice.

    Args:
        records: Per-item result dicts. Each must carry a boolean ``is_correct``
            key plus any slice keys named in ``by`` (e.g. ``cohort``,
            ``ground_truth_type``, ``dataset``, ``mode``). Missing slice values
            are bucketed under the string ``"unknown"``.
        by: Slice keys to marginalize over (one breakdown per key).

    Returns:
        A plain (JSON/CSV-serializable) dict::

            {
              "overall": {"n": int, "correct": int, "accuracy": float},
              "slices": {
                 <key>: {<value>: {"n": int, "correct": int, "accuracy": float}}
              }
            }

        With empty ``records``, ``overall`` reports ``n=0`` / ``accuracy=0.0``
        and every requested key maps to an empty dict.
    """
    total = len(records)
    total_correct = sum(1 for r in records if bool(r.get("is_correct")))
    overall = {
        "n": total,
        "correct": total_correct,
        "accuracy": (total_correct / total) if total else 0.0,
    }

    slices: Dict[str, Dict[str, Dict[str, object]]] = {}
    for key in by:
        groups: Dict[str, Dict[str, object]] = {}
        for r in records:
            value = r.get(key)
            bucket = "unknown" if value is None else str(value)
            grp = groups.setdefault(bucket, {"n": 0, "correct": 0})
            grp["n"] = int(grp["n"]) + 1  # type: ignore[assignment]
            if bool(r.get("is_correct")):
                grp["correct"] = int(grp["correct"]) + 1  # type: ignore[assignment]
        for grp in groups.values():
            n = int(grp["n"])  # type: ignore[arg-type]
            grp["accuracy"] = (int(grp["correct"]) / n) if n else 0.0  # type: ignore[arg-type]
        slices[key] = groups

    return {"overall": overall, "slices": slices}


def summary_rows(
    records: Sequence[Mapping[str, object]],
    by: Sequence[str],
    mode: str,
) -> List[Dict[str, object]]:
    """Flatten :func:`accuracy_slices` into commit-safe summary.csv rows.

    Each row has the columns ``slice_type``, ``slice_value``, ``mode``, ``n``,
    ``accuracy`` — the schema the runner writes to ``summary.csv``. The overall
    row uses ``slice_type="overall"`` / ``slice_value="all"``.

    Args:
        records: Per-item result dicts (see :func:`accuracy_slices`).
        by: Slice keys to marginalize over.
        mode: The decoding mode label (``"thinking"`` / ``"nonthinking"``) that
            these records belong to; written verbatim into every row.

    Returns:
        A deterministically-ordered list of row dicts.
    """
    agg = accuracy_slices(records, by)
    overall = agg["overall"]  # type: ignore[index]
    rows: List[Dict[str, object]] = [
        {
            "slice_type": "overall",
            "slice_value": "all",
            "mode": mode,
            "n": overall["n"],  # type: ignore[index]
            "accuracy": round(float(overall["accuracy"]), 6),  # type: ignore[index]
        }
    ]
    slices: Dict[str, Dict[str, Dict[str, object]]] = agg["slices"]  # type: ignore[assignment]
    for slice_type in by:
        groups = slices.get(slice_type, {})
        for slice_value in sorted(groups):
            grp = groups[slice_value]
            rows.append(
                {
                    "slice_type": slice_type,
                    "slice_value": slice_value,
                    "mode": mode,
                    "n": grp["n"],
                    "accuracy": round(float(grp["accuracy"]), 6),  # type: ignore[arg-type]
                }
            )
    return rows
