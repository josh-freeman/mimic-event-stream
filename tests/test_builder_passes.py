"""Oracle unit tests for the builder passes: orphan re-link (F-7/F7-1),
label re-anchor (F-5/LEAK-2), provenance, and idempotence/ordering.

Hand-built Events + Visits with literal expected outputs, so these catch a
wrong boundary / wrong gate that a test mirroring the production window check
cannot (audit F7-1, LEAK-2, TEST-TAUTOLOGY). No demo data required.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from mimic_event_stream.builder import (
    Visit,
    _reanchor_admission_labels,
    _relink_orphan_events,
)
from mimic_event_stream.events import Event, Role, TimeResolution

A0 = datetime(2020, 1, 1, 10, 0)


def _ev(role, t, *, visit_id=None, resolution=TimeResolution.MINUTE, source="labevents", value="x"):
    return Event(
        subject_id=1,
        visit_id=visit_id,
        stay_id=None,
        event_time=t,
        time_resolution=resolution,
        time_imputed=False,
        role=role,
        source_table=source,
        code="c",
        label_text="l",
        value=value,
        seq=0,
    )


# --------------------------------------------------------------------------- #
# F-7 / F7-1: orphan re-linking, overlap safety, provenance
# --------------------------------------------------------------------------- #
def test_orphan_inside_single_window_is_relinked_and_flagged():
    visits = [Visit(hadm_id=100, admittime=A0, dischtime=A0 + timedelta(hours=2))]
    orphan = _ev(Role.CONDITION, A0 + timedelta(hours=1))
    out = _relink_orphan_events([orphan], visits)
    assert out[0].visit_id == 100
    assert (out[0].extra or {}).get("hadm_imputed") is True


def test_native_linked_event_is_untouched_no_provenance_flag():
    visits = [Visit(hadm_id=100, admittime=A0, dischtime=A0 + timedelta(hours=2))]
    native = _ev(Role.CONDITION, A0 + timedelta(hours=1), visit_id=100)
    out = _relink_orphan_events([native], visits)
    assert out[0].visit_id == 100
    assert (out[0].extra or {}) == {}  # no hadm_imputed on a natively-linked event


def test_orphan_outside_all_windows_stays_outpatient():
    visits = [Visit(hadm_id=100, admittime=A0, dischtime=A0 + timedelta(hours=2))]
    orphan = _ev(Role.CONDITION, A0 + timedelta(days=3))  # post-discharge / outpatient
    out = _relink_orphan_events([orphan], visits)
    assert out[0].visit_id is None
    assert "hadm_imputed" not in (out[0].extra or {})


def test_orphan_in_overlapping_windows_is_not_silently_misattributed():
    """F7-1: when admissions overlap, an orphan in >1 window is ambiguous and must
    NOT be silently assigned to the first one; leave it unlinked and flag it."""
    visits = [
        Visit(hadm_id=100, admittime=A0, dischtime=A0 + timedelta(hours=2)),
        Visit(hadm_id=200, admittime=A0 + timedelta(hours=1), dischtime=A0 + timedelta(hours=8)),
    ]
    orphan = _ev(Role.CONDITION, A0 + timedelta(hours=1, minutes=30))  # in BOTH windows
    out = _relink_orphan_events([orphan], visits)
    assert out[0].visit_id is None, "ambiguous orphan must not be silently linked"
    assert (out[0].extra or {}).get("hadm_ambiguous") is True


# --------------------------------------------------------------------------- #
# F-5 / LEAK-2: label re-anchor must not depend on ADMISSION resolution
# --------------------------------------------------------------------------- #
def test_admission_label_is_reanchored_after_last_real_event():
    cond = _ev(Role.CONDITION, A0 + timedelta(minutes=10), visit_id=100)
    label = _ev(Role.LABEL, A0, visit_id=100, resolution=TimeResolution.ADMISSION, source="diagnoses_icd")
    out = _reanchor_admission_labels([cond, label])
    new_label = next(e for e in out if e.role is Role.LABEL)
    assert new_label.event_time > cond.event_time


def test_non_admission_resolution_label_is_still_reanchored():
    """LEAK-2: a timed (e.g. DAY-resolution) label of an admission must still be
    pushed after that admission's conditions, or it bypasses the guard."""
    cond = _ev(Role.CONDITION, A0 + timedelta(minutes=10), visit_id=100)
    label = _ev(Role.LABEL, A0, visit_id=100, resolution=TimeResolution.DAY, source="diagnoses_icd")
    out = _reanchor_admission_labels([cond, label])
    new_label = next(e for e in out if e.role is Role.LABEL)
    assert new_label.event_time > cond.event_time, "non-ADMISSION label was not reanchored"


def test_reanchor_is_idempotent():
    cond = _ev(Role.CONDITION, A0 + timedelta(minutes=10), visit_id=100)
    label = _ev(Role.LABEL, A0, visit_id=100, resolution=TimeResolution.ADMISSION, source="diagnoses_icd")
    once = _reanchor_admission_labels([cond, label])
    twice = _reanchor_admission_labels(once)
    assert [e.event_time for e in once] == [e.event_time for e in twice]


def test_relink_then_reanchor_keeps_label_after_relinked_orphan():
    """Pass-order invariant: an orphan condition inside a window must be re-linked
    BEFORE re-anchor so the label lands after it (audit TEST-ORDERING)."""
    visits = [Visit(hadm_id=100, admittime=A0, dischtime=A0 + timedelta(hours=2))]
    orphan = _ev(Role.CONDITION, A0 + timedelta(hours=1))            # visit_id=None, inside window
    label = _ev(Role.LABEL, A0, visit_id=100, resolution=TimeResolution.ADMISSION, source="diagnoses_icd")
    relinked = _relink_orphan_events([orphan, label], visits)
    out = _reanchor_admission_labels(relinked)
    cond_t = next(e for e in out if e.role is Role.CONDITION).event_time
    label_t = next(e for e in out if e.role is Role.LABEL).event_time
    assert label_t > cond_t
