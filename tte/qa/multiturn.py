"""Session 3 — multi-turn action-chain QAs.

A chain takes several sequential action decision points t0<t1<…<t_{k} within ONE
patient and turns them into a conversation: each turn asks for the next action given
history ≤ t_i; the correct answer is the observed action at t_i. Because the stream is
causally ordered, history ≤ t_i already contains the actions answered at t_0…t_{i-1},
so the "reveal the previous action" step is automatic and the leakage guard (history
strictly < the answered event) holds per turn.

Each turn is a standard MCQ item (same builder as Session 1) plus `chain_id` +
`turn_index` + `chain_len` + `prior_action_keys` in metadata. Chain length is capped
(2–5) and its distribution reported.
"""
from __future__ import annotations

import hashlib
from typing import Iterator

from mimic_event_stream.events import Event

from . import items as _items
from .pipeline import TaskSpec


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_chain(
    stream: list[Event],
    *,
    dataset: str,
    spec: TaskSpec,
    global_rank: dict[str, int],
    global_display: dict[str, str],
    min_len: int = 2,
    max_len: int = 5,
) -> list[dict]:
    """Build up to one action chain for a patient → a list of per-turn items.

    Uses the first `max_len` sequential action decision points (deterministic, by
    t0). Returns [] if fewer than `min_len` decision points exist.
    """
    dps = sorted(
        _items.iter_decision_points(stream, spec.classifier), key=lambda d: d.t0
    )[:max_len]
    if len(dps) < min_len:
        return []
    # dataset MUST be in the hash: the same patient can appear in both the demo and
    # the full sample with an identical t0 sequence, which would otherwise collide
    # into one merged chain (and corrupt the chain-length distribution).
    chain_id = _sha16(
        f"{dataset}|{dps[0].subject_id}|{spec.task_id}|"
        + ",".join(d.t0.isoformat() for d in dps)
    )
    prior: list[str] = []
    turns: list[dict] = []
    for idx, dp in enumerate(dps):
        item = _items.build_item(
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
        item["metadata"]["chain_id"] = chain_id
        item["metadata"]["turn_index"] = idx
        item["metadata"]["chain_len"] = len(dps)
        item["metadata"]["prior_action_keys"] = list(prior)
        item["qa_id"] = f"{item['qa_id']}_t{idx}"  # unique per turn within the chain
        turns.append(item)
        prior.append(dp.correct_key)
    return turns


def generate_chains(
    streams: dict[int, list[Event]],
    *,
    dataset: str,
    spec: TaskSpec,
    min_len: int = 2,
    max_len: int = 5,
) -> list[dict]:
    """Generate multi-turn chain items for a dataset from prebuilt streams."""
    stream_list = list(streams.values())
    global_rank, global_display = _items.global_frequency(stream_list, spec.classifier)
    out: list[dict] = []
    for sid in sorted(streams):
        out.extend(
            build_chain(
                streams[sid], dataset=dataset, spec=spec,
                global_rank=global_rank, global_display=global_display,
                min_len=min_len, max_len=max_len,
            )
        )
    return out


def chains(items: list[dict]) -> dict[str, list[dict]]:
    """Group turn items by chain_id, each sorted by turn_index."""
    by: dict[str, list[dict]] = {}
    for it in items:
        by.setdefault(it["metadata"]["chain_id"], []).append(it)
    for cid in by:
        by[cid].sort(key=lambda x: x["metadata"]["turn_index"])
    return by


def iter_chain_lengths(items: list[dict]) -> Iterator[int]:
    for turns in chains(items).values():
        yield len(turns)
