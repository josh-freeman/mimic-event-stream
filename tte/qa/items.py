"""Core of the bulk QAs: decision points, deterministic distractors, MCQ items.

`p(next_event | history_{≤t0})`. For each decision point t0 in a patient's stream:
render events ≤ t0 as the vignette, ask which action/test comes next, correct =
the *observed* next event of the target role, distractors = other classes plausible
in context but not taken (deterministic, seeded from the item). The null option is
ALWAYS the last letter. The graded triple is pure data — never an LLM (CONVENTIONS
§4). `qa_id` is a content hash (no run timestamps) → byte-identical re-runs.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterator

from mimic_event_stream.events import Event, Role

from . import vocab
from .render import vignette

# A classifier maps an Event -> (class_key, option_display) or None.
Classifier = Callable[[Event], "tuple[str, str] | None"]


@dataclass(frozen=True)
class DecisionPoint:
    subject_id: int
    t0: datetime
    history: tuple[Event, ...]
    correct_key: str
    correct_display: str
    source_event_ids: tuple[int, ...]


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def iter_decision_points(
    stream: list[Event], classifier: Classifier
) -> Iterator[DecisionPoint]:
    """Yield one decision point per distinct decision timestamp.

    For each target-role event A that has strictly-earlier history, t0 = the latest
    event_time in the stream that is < A.event_time, and the answer is the FIRST
    target event after t0 (A). Dedup by t0 so a minute with several bundled orders
    yields a single item. History is every event with event_time ≤ t0 → strictly
    before A, so the answer never leaks into its own vignette (leakage guard).
    """
    n = len(stream)
    seen_t0: set[datetime] = set()
    for i in range(n):
        ev = stream[i]
        cls = classifier(ev)
        if cls is None:
            continue
        t0 = None
        for j in range(i - 1, -1, -1):
            if stream[j].event_time < ev.event_time:
                t0 = stream[j].event_time
                break
        if t0 is None or t0 in seen_t0:
            continue
        seen_t0.add(t0)
        history = tuple(e for e in stream if e.event_time <= t0)
        if not history:
            continue
        key, display = cls
        yield DecisionPoint(
            subject_id=ev.subject_id,
            t0=t0,
            history=history,
            correct_key=key,
            correct_display=display,
            source_event_ids=(int(ev.seq),),
        )


def patient_class_pool(stream: list[Event], classifier: Classifier) -> dict[str, str]:
    """All classes present anywhere in a patient's stream: key → display."""
    pool: dict[str, str] = {}
    for ev in stream:
        cls = classifier(ev)
        if cls is not None:
            pool.setdefault(cls[0], cls[1])
    return pool


def choose_distractors(
    correct_key: str,
    patient_pool: dict[str, str],
    global_rank: dict[str, int],
    global_display: dict[str, str],
    n: int,
) -> list[tuple[str, str]]:
    """Deterministically pick ≤ n distractor classes.

    Priority 1: other classes in THIS patient's timeline (plausible in context but
    not the one taken next), ranked by global frequency (common first), tie-break by
    key. Priority 2 (top-up): globally most-frequent classes not already used.
    """
    def rank(key: str) -> tuple[int, str]:
        return (global_rank.get(key, 1_000_000), key)

    chosen: list[tuple[str, str]] = []
    used = {correct_key}
    for key in sorted((k for k in patient_pool if k != correct_key), key=rank):
        if len(chosen) >= n:
            break
        chosen.append((key, patient_pool[key]))
        used.add(key)
    if len(chosen) < n:
        for key in sorted((k for k in global_display if k not in used), key=rank):
            if len(chosen) >= n:
                break
            chosen.append((key, global_display[key]))
            used.add(key)
    return chosen


def assemble_options(
    case_id: str,
    correct: tuple[str, str],
    distractors: list[tuple[str, str]],
    null: tuple[str, str],
) -> tuple[dict[str, str], str, list[str]]:
    """Order real options deterministically (seed = case_id), null = LAST letter.

    Returns (options letter→text, correct_letter, ordered_keys). Ordering is seeded
    from `case_id` only (independent of the options themselves), so the correct
    answer is not positionally biased yet stays reproducible.
    """
    real = [correct, *distractors]
    real.sort(key=lambda kd: _sha16(case_id + "|" + kd[0]))
    letters = [chr(ord("A") + i) for i in range(len(real) + 1)]
    options = {L: disp for L, (_k, disp) in zip(letters, real)}
    options[letters[-1]] = null[1]
    ordered_keys = [k for k, _ in real] + [null[0]]
    correct_letter = letters[[k for k, _ in real].index(correct[0])]
    return options, correct_letter, ordered_keys


def _key_data_points(dp: DecisionPoint, k: int = 5) -> list[str]:
    """A few salient recent facts (rendered condition values nearest t0) + answer."""
    conds = [e for e in dp.history if e.role is Role.CONDITION]
    kdp = [c.value.replace("\n", " ").strip() for c in conds[-k:]]
    kdp.append(f"observed_next={dp.correct_key}")
    return kdp


def build_item(
    dp: DecisionPoint,
    *,
    dataset: str,
    task_id: str,
    question: str,
    null: tuple[str, str],
    global_rank: dict[str, int],
    global_display: dict[str, str],
    n_options: int = 4,
    max_history: int = 40,
) -> dict:
    """Build one deterministic MCQ item (schema per CONVENTIONS §5).

    `n_options` bounds the number of real (non-null) options. Ground truth is the
    observed next event → `ground_truth_type="observed"`, grader source
    `stream:next_event`.
    """
    case_id = _sha16(f"{dp.subject_id}|{dp.t0.isoformat()}|{task_id}|{dp.correct_key}")
    pool = {}  # patient pool is supplied via history-derived classes below
    # Distractors from patient context (history classes) + global top-up.
    classifier = vocab.action_class if "action" in task_id else vocab.test_class
    pool = patient_class_pool(list(dp.history), classifier)
    distractors = choose_distractors(
        dp.correct_key, pool, global_rank, global_display, n=max(1, n_options - 1)
    )
    options, correct_letter, ordered_keys = assemble_options(
        case_id, (dp.correct_key, dp.correct_display), distractors, null
    )
    vig = vignette(list(dp.history), max_events=max_history)
    kdp = _key_data_points(dp)
    payload = {
        "task": task_id, "dataset": dataset, "case_id": case_id,
        "t0": dp.t0.isoformat(), "correct_key": dp.correct_key,
        "options": options, "vignette": vig, "kdp": sorted(kdp),
    }
    qa_hash = _sha16(json.dumps(payload, sort_keys=True, default=str))
    return {
        "qa_id": f"{dataset}_{task_id}_{case_id}_{qa_hash}",
        "task_id": task_id,
        "cohort": "generic",
        "dataset": dataset,
        "ground_truth_type": "observed",
        "vignette": vig,
        "question": question,
        "options": options,
        "correct_answer": correct_letter,
        "key_data_points": kdp,
        "difficulty": "deterministic",
        "metadata": {
            "t0": dp.t0.isoformat(),
            "subject_id": int(dp.subject_id),
            "source_event_ids": list(dp.source_event_ids),
            "n_options": len(options),
            "option_keys": ordered_keys,
            "grader": {
                "regime": "observed",
                "source": "stream:next_event",
                "correct_action_key": dp.correct_key,
            },
            "generator": {
                "model": "deterministic-template",
                "temperature": 0.0,
                "rationale": "observed next target-role event after t0",
            },
        },
    }


def global_frequency(
    streams: list[list[Event]], classifier: Classifier
) -> tuple[dict[str, int], dict[str, str]]:
    """(rank, display) tables over all classes in a corpus of streams.

    rank[key] = 0 for the most frequent class (ties broken by key) → a deterministic
    distractor ordering. display[key] = a representative option string.
    """
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for stream in streams:
        for ev in stream:
            cls = classifier(ev)
            if cls is not None:
                counts[cls[0]] += 1
                display.setdefault(cls[0], cls[1])
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    rank = {key: i for i, (key, _n) in enumerate(ordered)}
    return rank, display
