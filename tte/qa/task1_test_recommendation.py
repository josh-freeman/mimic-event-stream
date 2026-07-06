"""Task 1 — deterministic diagnostic-test-recommendation QA builder.

Graded triple (question / options / correct_answer) is computed from sourced rules
or observed stream events — NEVER an LLM (CONVENTIONS §4). `qa_id` is a content
hash over canonical inputs (no timestamps) → byte-identical re-runs. An optional
paraphraser may reword ONLY the vignette prose (reused from recommendation_qa).

Two regimes (CONVENTIONS §; Task 1 spec "Ground truth"):
  * observed — correct = the next lab/measurement actually resulted after t0.
  * rule     — correct = the guideline-indicated next test (KDIGO → creatinine;
               lactate>2 → repeat lactate), tagged with its source.

Option assembly is position-unbiased: the correct test plus deterministically
ranked distractors are ORDERED by (freq_rank, itemid) and only THEN lettered, so
the correct letter tracks clinical frequency, not slot 0. Null ("No test indicated
now") is ALWAYS the last letter.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Iterable

from .recommendation_qa import IdentityParaphraser, Paraphraser
from .test_vocab import (
    NULL_TEST_KEY,
    NULL_TEST_LABEL,
    cohort_vocab,
    test_by_key,
)

TASK_ID = "task1_test_recommendation"
QUESTION = (
    "Given the patient's metrics and role-tagged timeline up to the decision "
    "point, which diagnostic test would you recommend ordering next?"
)
_MAX_REAL_OPTIONS = 4  # + null → up to 5 letters (CONVENTIONS §5: 2-5 options)


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def select_test_options(
    cohort: str, correct_key: str, n_real: int = _MAX_REAL_OPTIONS
) -> tuple[dict[str, str], str, str]:
    """Deterministic option letters for a Task-1 item.

    Returns (options, correct_letter, null_letter). Real options = the correct
    test + its (n_real-1) NEAREST cohort tests by frequency rank (deterministic,
    tie-break: more-frequent first, then itemid). Choosing frequency-*neighbors*
    (rather than always the top-frequency tests) keeps distractors clinically
    plausible AND spreads the correct answer across letters instead of pinning
    every less-common test to the last real slot. All chosen options are then
    re-ordered canonically by (freq_rank, itemid) and lettered; null appended
    last. If `correct_key` is the null key, the correct letter is the null letter.
    """
    vocab = cohort_vocab(cohort)  # already sorted (freq_rank, itemid)
    correct_test = test_by_key(cohort, correct_key)
    if correct_test is None:
        chosen = list(vocab[: max(0, n_real)])
    else:
        others = [t for t in vocab if t.key != correct_key]
        # nearest by |freq_rank - correct|, tie-break: lower rank first, then itemid
        others.sort(key=lambda t: (abs(t.freq_rank - correct_test.freq_rank),
                                   t.freq_rank, t.itemids or (10**9,)))
        chosen = [correct_test] + others[: max(0, n_real - 1)]
    chosen = sorted(chosen, key=lambda t: (t.freq_rank, t.itemids or (10**9,)))
    letters = [chr(ord("A") + i) for i in range(len(chosen))]
    options = {L: t.label for L, t in zip(letters, chosen)}
    null_letter = chr(ord("A") + len(chosen))
    options[null_letter] = NULL_TEST_LABEL
    if correct_key == NULL_TEST_KEY or correct_test is None:
        correct_letter = null_letter
    else:
        idx = [t.key for t in chosen].index(correct_key)
        correct_letter = letters[idx]
    return options, correct_letter, null_letter


def _canonical_hash(
    case_id: str,
    cohort: str,
    dataset: str,
    regime: str,
    correct_key: str,
    options: dict[str, str],
    vignette: str,
    key_data_points: list[str],
) -> str:
    payload = {
        "task": TASK_ID,
        "case_id": case_id,
        "cohort": cohort,
        "dataset": dataset,
        "regime": regime,
        "correct_key": correct_key,
        "options": options,
        "vignette": vignette,
        "kdp": sorted(key_data_points),
    }
    return _sha16(json.dumps(payload, sort_keys=True, default=str))


def build_test_reco_qa(
    *,
    case_id: str,
    cohort: str,
    dataset: str,
    regime: str,
    correct_key: str,
    vignette: str,
    key_data_points: Iterable[str],
    t0: datetime | None = None,
    source_event_ids: Iterable[object] = (),
    rule_source: str = "",
    observed_source: str = "",
    n_real: int = _MAX_REAL_OPTIONS,
    paraphraser: Paraphraser | None = None,
) -> dict:
    """Build one deterministic Task-1 test-recommendation QA item (schema §5).

    `regime` is "rule" or "observed" (→ ground_truth_type). `correct_key` is a
    canonical test key in the cohort vocab (or the null key). `vignette` is the
    pre-rendered, data-safe history ≤ t0 (caller builds it; the paraphraser may
    reword only this). Graded fields are always the deterministic values.
    """
    if regime not in {"rule", "observed"}:
        raise ValueError(f"regime must be 'rule' or 'observed', got {regime!r}")
    paraphraser = paraphraser or IdentityParaphraser()
    kdp = list(key_data_points)
    options, correct_letter, _null = select_test_options(cohort, correct_key, n_real)
    vig = paraphraser(vignette)
    qa_hash = _canonical_hash(
        case_id, cohort, dataset, regime, correct_key, options, vignette, kdp
    )
    grader_source = rule_source if regime == "rule" else (observed_source or "stream:next_event")
    model_name = (
        "deterministic-template"
        if isinstance(paraphraser, IdentityParaphraser)
        else "deterministic-template+small-llm-paraphrase"
    )
    return {
        "qa_id": f"{dataset}_{TASK_ID}_{cohort}_{case_id}_{qa_hash}",
        "task_id": TASK_ID,
        "cohort": cohort,
        "dataset": dataset,
        "ground_truth_type": regime,
        "vignette": vig,
        "question": QUESTION,
        "options": options,
        "correct_answer": correct_letter,
        "key_data_points": kdp,
        "difficulty": "deterministic",
        "metadata": {
            "t0": t0.isoformat() if isinstance(t0, datetime) else None,
            "source_event_ids": list(source_event_ids),
            "grader": {"regime": regime, "source": grader_source, "correct_test_key": correct_key},
            "generator": {
                "model": model_name,
                "temperature": 0.0,
                "rationale": rule_source or observed_source or "observed next-result from stream",
            },
        },
    }
