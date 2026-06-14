"""F-2: drop `chartevents` Labs-category echoes of `labevents`.

The ICU `chartevents` 'Labs' category re-charts values that also resolve in
`labevents` (same analyte, same minute, same value), so the same biological
state is counted twice — both as `condition`. `labevents` is the authoritative
lab source (resulted values + flags + lab itemids); the chartevents echo is a
bedside transcription. We keep the lab and drop the chartevents echo.

An echo is matched conservatively: same `subject_id`, same `event_time` (minute),
same analyte token, and same numeric value. Chart-only point-of-care items
(e.g. finger-stick glucose with no same-minute lab) are NOT dropped.
"""
from __future__ import annotations

import re

from .events import Event, Role

_QUALIFIERS = (
    "whole blood", "blood", "serum", "plasma", "arterial", "venous",
    "calc", "calculated", "measured",
)


def analyte_token(label_text: str) -> str:
    """Coarse analyte identity: drop parentheticals, units, and sample qualifiers."""
    s = re.sub(r"\(.*?\)", "", label_text.lower())
    s = re.sub(r"[^a-z ]", " ", s)
    for q in _QUALIFIERS:
        s = s.replace(q, " ")
    return " ".join(s.split())


def first_float(value: str) -> float | None:
    """First numeric token in a rendered value string, or None if non-numeric."""
    m = re.search(r"-?\d+\.?\d*", value)
    return float(m.group()) if m else None


def _code_int(code: str) -> int:
    try:
        return int(code)
    except (TypeError, ValueError):
        return -1


def dedup_chart_lab_echoes(events: list[Event], labs_itemids: set[int]) -> list[Event]:
    """Drop Labs-category chartevents conditions that echo a same-minute lab."""
    if not labs_itemids:
        return events
    lab_keys: dict[tuple[int, object], set[tuple[str, float | None]]] = {}
    for e in events:
        if e.role is Role.CONDITION and e.source_table == "labevents":
            key = (e.subject_id, e.event_time)
            lab_keys.setdefault(key, set()).add((analyte_token(e.label_text), first_float(e.value)))

    out: list[Event] = []
    for e in events:
        if (
            e.role is Role.CONDITION
            and e.source_table == "chartevents"
            and _code_int(e.code) in labs_itemids
        ):
            val = first_float(e.value)
            if val is not None and (analyte_token(e.label_text), val) in lab_keys.get(
                (e.subject_id, e.event_time), ()
            ):
                continue  # echo of an authoritative lab -> drop
        out.append(e)
    return out
