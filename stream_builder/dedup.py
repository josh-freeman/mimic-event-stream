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

# Specimen source words that do NOT change analyte identity (safe to strip).
# Stripped at WORD boundaries (substring stripping mangled words, e.g.
# 'Calcium'->'ium' via 'calc'; audit DEDUP-2). arterial/venous and
# calc/calculated/measured are intentionally NOT stripped: they distinguish
# genuinely different measurements (arterial vs venous gas, calc vs measured).
_SPECIMEN_RE = re.compile(r"\b(?:whole blood|blood|serum|plasma)\b")

# Qualifiers that mark a DISTINCT measurement; kept in the token so a qualified
# item never merges with a generic-name lab (e.g. drug Peak/Trough/Random).
_DISTINGUISHING = ("peak", "trough", "random")


def analyte_token(label_text: str) -> str:
    """Coarse analyte identity for echo matching.

    Drops parentheticals, units, and specimen source (serum/plasma/blood) at word
    boundaries, but PRESERVES distinguishing qualifiers (peak/trough/random) so a
    qualified measurement is never silently merged with a generic one.
    """
    s = label_text.lower()
    keep = [d for d in _DISTINGUISHING if re.search(rf"\b{d}\b", s)]
    s = re.sub(r"\(.*?\)", " ", s)       # drop parentheticals (units, specimen, qualifiers)
    s = re.sub(r"[^a-z ]", " ", s)       # letters only
    s = _SPECIMEN_RE.sub(" ", s)         # word-boundary specimen strip
    base = " ".join(s.split())
    if keep:
        base = " ".join([base, *keep]).strip()
    return base


def first_float(value: str) -> float | None:
    """First numeric token in a rendered value string, or None if non-numeric.

    NOTE: this parses the FIRST digit run anywhere in the string, including a
    digit inside the analyte name (e.g. 'pO2', 'HCO3'). It is value-BLIND and
    must not be used as a dedup key — use `Event.value_num` (audit DEDUP-1).
    Retained only as a last-resort fallback for events lacking value_num.
    """
    m = re.search(r"-?\d+\.?\d*", value)
    return float(m.group()) if m else None


def _num(e: Event) -> float | None:
    """Authoritative numeric value for dedup: the parsed-at-extraction value_num,
    falling back to first_float only when value_num is absent."""
    return e.value_num if e.value_num is not None else first_float(e.value)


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
            lab_keys.setdefault(key, set()).add((analyte_token(e.label_text), _num(e)))

    out: list[Event] = []
    for e in events:
        if (
            e.role is Role.CONDITION
            and e.source_table == "chartevents"
            and _code_int(e.code) in labs_itemids
        ):
            val = _num(e)
            if val is not None and (analyte_token(e.label_text), val) in lab_keys.get(
                (e.subject_id, e.event_time), ()
            ):
                continue  # echo of an authoritative lab -> drop
        out.append(e)
    return out
