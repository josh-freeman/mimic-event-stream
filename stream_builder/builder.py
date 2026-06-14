"""Stream builder: run every registered extractor for a patient and order the
result into one causally-sorted, role-tagged event stream.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import pandas as pd

from .dedup import dedup_chart_lab_echoes
from .events import Event, Role, TimeResolution, order_stream
from .extractors import registered
from .loaders import DemoLoader

# Gap inserted between the last real admission event and its discharge-coded
# labels, so labels are strictly last within the admission (leakage guard).
_LABEL_GAP = timedelta(minutes=1)


@dataclass(frozen=True)
class Visit:
    """A hospital admission boundary, used for rendering and invariant checks."""

    hadm_id: int
    admittime: datetime | None
    dischtime: datetime | None


def build_stream(loader: DemoLoader, subject_id: int) -> list[Event]:
    """Return the ordered event stream for one subject across all sources.

    Admission-level labels are re-anchored after the last real event of their
    admission (F-5/F-6 fix) so a discharge diagnosis can never precede a
    post-discharge lab/med of the same admission — preserving the leakage guard.
    """
    events: list[Event] = []
    for _name, extractor in registered().items():
        events.extend(extractor(loader, subject_id))
    events = dedup_chart_lab_echoes(events, _labs_itemids(loader))  # F-2
    events = _reanchor_admission_labels(events)
    return order_stream(events)


def _labs_itemids(loader: DemoLoader) -> set[int]:
    """itemids whose d_items category is 'Labs' (chartevents lab echoes)."""
    di = loader.d_items
    try:
        return {int(i) for i in di.index[di["category"] == "Labs"]}
    except Exception:  # noqa: BLE001 - structure unexpected -> dedup becomes a no-op
        return set()


def _reanchor_admission_labels(events: list[Event]) -> list[Event]:
    """Move each admission-resolution label to just after the last non-label
    event of the same admission (visit_id). Conditions/actions are untouched.
    """
    # last non-label event_time per admission
    last_real: dict[int, datetime] = {}
    for e in events:
        if e.role is Role.LABEL or e.visit_id is None:
            continue
        prev = last_real.get(e.visit_id)
        if prev is None or e.event_time > prev:
            last_real[e.visit_id] = e.event_time

    out: list[Event] = []
    for e in events:
        if (
            e.role is Role.LABEL
            and e.time_resolution is TimeResolution.ADMISSION
            and e.visit_id in last_real
        ):
            anchor = max(e.event_time, last_real[e.visit_id] + _LABEL_GAP)
            out.append(replace(e, event_time=anchor))
        else:
            out.append(e)
    return out


def visits_for(loader: DemoLoader, subject_id: int) -> list[Visit]:
    """Admission boundaries for a subject, sorted by admit time."""
    df = loader.admissions_for(subject_id)
    visits: list[Visit] = []
    for _, r in df.iterrows():
        visits.append(
            Visit(
                hadm_id=int(r["hadm_id"]),
                admittime=_dt(r.get("admittime")),
                dischtime=_dt(r.get("dischtime")),
            )
        )
    return sorted(visits, key=lambda v: (v.admittime or datetime.max))


def _dt(v: object) -> datetime | None:
    if v is None or pd.isna(v):
        return None
    return pd.Timestamp(v).to_pydatetime()
