"""Core event model for the role-tagged patient event stream.

One patient's history = one time-ordered list of `Event`s. Every event carries a
`role` (condition | action | label) and an honest `time_resolution`. Storage
granularity is always a minute-precision datetime so the stream is sortable;
the TRUE precision lives in `time_resolution`, never in the timestamp itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum
from typing import Any


class Role(IntEnum):
    """Causal role of an event. Lower value sorts first on ties.

    condition < action < label so that, at an identical timestamp, a measured
    biological state precedes an intervention precedes a clinician inference.
    """

    CONDITION = 0
    ACTION = 1
    LABEL = 2


class TimeResolution(IntEnum):
    """Honest precision of an event's timestamp. Lower value = finer/more trusted.

    Used as a sort tie-breaker so that, at the same minute, a genuinely
    minute-precise event sorts before a coarse imputed one anchored to that minute.
    """

    MINUTE = 0
    HOUR = 1
    DAY = 2
    ADMISSION = 3
    NONE = 4


# Source-table sort rank: only used to break ties when event_time, resolution and
# role are all equal. Kept explicit (not alphabetical) so ordering is auditable.
SOURCE_TABLE_RANK: dict[str, int] = {
    "admissions": 0,
    "labevents": 1,
    "chartevents": 2,
    "outputevents": 2,  # a measured output (urine) — same rank tier as chartevents
    "omr": 3,
    "inputevents": 4,
    "prescriptions": 5,
    "procedureevents": 6,
    "microbiologyevents": 6,  # a diagnostic action — same tier as procedureevents
    "procedures_icd": 7,
    "drgcodes": 8,
    "diagnoses_icd": 9,
    # EHRSHOT / OMOP domains (condition_occurrence last: it is a label)
    "measurement": 10,
    "observation": 11,
    "drug_exposure": 12,
    "device_exposure": 13,
    "procedure_occurrence": 14,
    "visit_occurrence": 15,
    "condition_occurrence": 16,
}
_UNKNOWN_TABLE_RANK = 99


@dataclass(frozen=True)
class Event:
    """A single point on the patient timeline.

    `value` is a pre-rendered, data-safe string (value + unit). `code` is the
    raw source identifier (itemid / icd_code / drug key); `label_text` is the
    human-readable name. `seq` is seq_num (admission-level) or source row id,
    used only as the final deterministic tie-breaker.
    """

    subject_id: int
    visit_id: int | None  # hadm_id — the admission, the causal grouping unit
    stay_id: int | None  # ICU stay id when applicable, else None
    event_time: datetime
    time_resolution: TimeResolution
    time_imputed: bool
    role: Role
    source_table: str
    code: str
    label_text: str
    value: str
    seq: int
    extra: dict[str, Any] | None = None
    value_num: float | None = None  # parsed numeric value (for value-aware dedup)


def sort_key(ev: Event) -> tuple[datetime, int, int, int, int]:
    """Deterministic total order over events.

    (event_time, resolution_rank, role_rank, source_table_rank, seq).
    Every component is integer/datetime so the order is stable and reproducible.
    """
    return (
        ev.event_time,
        int(ev.time_resolution),
        int(ev.role),
        SOURCE_TABLE_RANK.get(ev.source_table, _UNKNOWN_TABLE_RANK),
        ev.seq,
    )


def order_stream(events: list[Event]) -> list[Event]:
    """Return events in causal order using the deterministic sort key."""
    return sorted(events, key=sort_key)
