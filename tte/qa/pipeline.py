"""Build role-tagged streams and generate bulk QA items for a dataset.

Shared by the action (S1), test (S2), and multi-turn (S3) generators. A `TaskSpec`
picks the target-role classifier, the fixed question, and the null option; the rest
of the pipeline (decision points → distractors → items → balance) is task-agnostic.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

from mimic_event_stream.builder import build_stream
from mimic_event_stream.events import Event

from . import items as _items
from . import vocab

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    question: str
    classifier: Callable[[Event], "tuple[str, str] | None"]
    null: tuple[str, str]
    n_options: int = 4
    max_history: int = 40


ACTION_SPEC = TaskSpec(
    task_id="action_prediction",
    question=(
        "Given the role-tagged clinical timeline up to the decision point, which "
        "action is recorded next for this patient?"
    ),
    classifier=vocab.action_class,
    null=vocab.NULL_ACTION,
)
MULTITURN_SPEC = TaskSpec(
    task_id="multiturn_action",  # distinct task so eval splits it from single-turn action
    question=(
        "Given the role-tagged clinical timeline up to the decision point, which "
        "action is recorded next for this patient?"
    ),
    classifier=vocab.action_class,
    null=vocab.NULL_ACTION,
)
TEST_SPEC = TaskSpec(
    task_id="test_prediction",
    question=(
        "Given the role-tagged clinical timeline up to the decision point, which "
        "diagnostic test or lab is resulted next for this patient?"
    ),
    classifier=vocab.test_class,
    null=vocab.NULL_TEST,
)


def build_streams(loader, subject_ids: list[int] | None = None) -> dict[int, list[Event]]:
    """Build the ordered stream for each subject (MIMIC path via `build_stream`)."""
    sids = subject_ids if subject_ids is not None else loader.subject_ids
    streams: dict[int, list[Event]] = {}
    for sid in sids:
        try:
            stream = build_stream(loader, sid)
        except Exception as exc:  # noqa: BLE001 — one bad subject must not kill a run
            logger.warning("subject %s failed to build: %s", sid, exc)
            continue
        if stream:
            streams[sid] = stream
    return streams


def generate_items(
    streams: dict[int, list[Event]],
    *,
    dataset: str,
    spec: TaskSpec,
    max_per_subject: int | None = 40,
) -> list[dict]:
    """Generate MCQ items for one dataset from prebuilt streams.

    Global class frequencies (for distractor ranking / top-up) are computed once
    over the whole corpus. `max_per_subject` caps decision points per subject
    (earliest by t0) so a few long ICU stays cannot dominate the benchmark.
    """
    global_rank, global_display = _items.global_frequency(
        list(streams.values()), spec.classifier
    )
    out: list[dict] = []
    # Pop each stream after use so peak RAM stays bounded on large subject sets
    # (the caller passes the same dict object, so this frees it for GC too).
    for sid in sorted(streams):
        stream = streams.pop(sid)
        dps = list(_items.iter_decision_points(stream, spec.classifier))
        dps.sort(key=lambda d: d.t0)
        if max_per_subject is not None:
            dps = dps[:max_per_subject]
        for dp in dps:
            out.append(
                _items.build_item(
                    dp,
                    dataset=dataset,
                    task_id=spec.task_id,
                    question=spec.question,
                    null=spec.null,
                    global_rank=global_rank,
                    global_display=global_display,
                    n_options=spec.n_options,
                    max_history=spec.max_history,
                )
            )
    return out
