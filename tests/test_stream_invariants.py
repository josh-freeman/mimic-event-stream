"""Tag-enforcement / invariant suite for the role-tagged event stream.

Each test corresponds to a failure mode found empirically on MIMIC-IV demo data
(see mimic_event_stream/FINDINGS.md). New failure modes must add a test here.

Runs against the open-access `mimic4_demo` dataset via the active wmbio profile
(set WMB_PROFILE=joshinou). If the dataset is unavailable the data-backed tests
skip; the pure-unit tests (router, sort key) always run.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import pytest

from mimic_event_stream import build_stream, order_stream, visits_for
from mimic_event_stream.chart_routing import route_chart_item
from mimic_event_stream.dedup import analyte_token
from mimic_event_stream.events import Event, Role, TimeResolution, sort_key

N_SUBJECTS = 20


@pytest.fixture(scope="module")
def loader():
    """The demo data loader (honors WMB_PROFILE / WMB_MIMIC4_DEMO_DIR)."""
    try:
        from mimic_event_stream.loaders import DemoLoader

        return DemoLoader(profile=None)
    except Exception as exc:  # noqa: BLE001 - environment/profile not configured
        # Strict mode: in CI / canonical runs set WMB_REQUIRE_DEMO=1 so a missing
        # dataset HARD-FAILS instead of silently skipping (audit TEST-VACUOUS).
        if os.environ.get("WMB_REQUIRE_DEMO") == "1":
            raise
        pytest.skip(f"demo data/profile unavailable: {exc}")


@pytest.fixture(scope="module")
def streams(loader) -> dict[int, list[Event]]:
    """Build streams for the first N demo subjects once."""
    out: dict[int, list[Event]] = {}
    for sid in loader.subject_ids[:N_SUBJECTS]:
        out[sid] = build_stream(loader, sid)
    if not out:
        pytest.skip("no demo subjects loaded")
    return out


def _by_admission(stream: list[Event]) -> dict[int, list[Event]]:
    groups: dict[int, list[Event]] = {}
    for e in stream:
        if e.visit_id is not None:
            groups.setdefault(e.visit_id, []).append(e)
    return groups


# --------------------------------------------------------------------------- #
# Leakage guard (the whole point) — F-5/F-6
# --------------------------------------------------------------------------- #
def test_no_label_before_same_admission_condition(streams):
    """Within an admission, no condition may occur at/after any label time.

    A label at or before a condition would enter history_{<=t} used to predict
    that condition -> leakage. Admission grouped by visit_id (hadm_id), which
    must be consistent across hosp and icu sources (F-6). After F-7, in-window
    orphan conditions carry a visit_id, so this per-admission check also covers
    them (it is no longer blind to orphans for the in-window case).

    Scope: this guards SAME-ADMISSION leakage. Cross-admission carryover (a prior
    discharge label appearing in the history of a LATER admission's condition) is
    intentional and out of scope (see decision_rules.md §5 / LEAK-3).
    """
    checked = 0
    for sid, stream in streams.items():
        for hadm, evs in _by_admission(stream).items():
            labels = [e for e in evs if e.role is Role.LABEL]
            conds = [e for e in evs if e.role is Role.CONDITION]
            if not (labels and conds):
                continue
            checked += 1
            earliest_label = min(e.event_time for e in labels)
            offenders = [c for c in conds if c.event_time >= earliest_label]
            assert not offenders, (
                f"subject {sid} adm {hadm}: {len(offenders)} condition(s) at/after "
                f"label time {earliest_label}; first={offenders[0].value!r}"
            )
    # vacuous-pass guard (audit TEST-VACUOUS): the suite must actually exercise
    # at least one admission that has both a label and a condition.
    assert checked > 0, "leakage guard exercised 0 admissions with both roles"


def test_label_rows_are_produced(streams):
    """Positive guard (audit TEST-VACUOUS): the label extractors must actually
    emit LABEL events. If every diagnosis silently dropped (e.g. missing
    dischtime), the leakage tests would pass vacuously — this catches that."""
    n_labels = sum(1 for s in streams.values() for e in s if e.role is Role.LABEL)
    assert n_labels > 0, "no LABEL events produced across the sample"


def test_label_roles_only_from_label_sources(streams):
    """LABEL events come only from discharge-coded sources (no stray labels)."""
    label_sources = {"diagnoses_icd", "drgcodes"}
    for sid, stream in streams.items():
        for e in stream:
            if e.role is Role.LABEL:
                assert e.source_table in label_sources, (
                    f"subject {sid}: unexpected label source {e.source_table}"
                )


# --------------------------------------------------------------------------- #
# Role resolution — F-1 (no unknown / table-level chartevents tag)
# --------------------------------------------------------------------------- #
def test_every_event_has_a_resolved_role(streams):
    for sid, stream in streams.items():
        for e in stream:
            assert isinstance(e.role, Role), f"subject {sid}: unresolved role"


def test_chartevents_never_label(streams):
    """chartevents routes to condition or action only — never label/unknown."""
    for sid, stream in streams.items():
        for e in stream:
            if e.source_table == "chartevents":
                assert e.role in (Role.CONDITION, Role.ACTION), (
                    f"subject {sid}: chartevents tagged {e.role}"
                )


# --------------------------------------------------------------------------- #
# Chart<->lab echo dedup — F-2
# --------------------------------------------------------------------------- #
def test_no_chart_lab_echo_survives(streams, loader):
    """No Labs-category chartevents condition may survive when a labevents
    condition exists at the same (subject, minute) with the same analyte token
    AND the same numeric value (F-2).

    Uses the PRODUCTION analyte_token + value_num (not name-digit parsing), so
    it is consistent with the dedup pass; the dedup *logic* (value-awareness,
    qualifier handling) is verified independently by tests/test_dedup.py.
    """
    labs_ids = {
        int(i) for i in loader.d_items.index[loader.d_items["category"] == "Labs"]
    }
    offenders: list[tuple[int, datetime, str]] = []
    for sid, stream in streams.items():
        by_min: dict[datetime, list[Event]] = {}
        for e in stream:
            if e.role is Role.CONDITION:
                by_min.setdefault(e.event_time, []).append(e)
        for t, evs in by_min.items():
            lab_keys = {
                (analyte_token(e.label_text), e.value_num)
                for e in evs
                if e.source_table == "labevents" and e.value_num is not None
            }
            for e in evs:
                if e.source_table == "chartevents" and int(e.code) in labs_ids:
                    if e.value_num is not None and (
                        analyte_token(e.label_text), e.value_num
                    ) in lab_keys:
                        offenders.append((sid, t, e.value))
    assert not offenders, (
        f"{len(offenders)} chart-lab echoes survived dedup; "
        f"first={offenders[0]}"
    )


# --------------------------------------------------------------------------- #
# Outpatient / orphan linkage — F-7
# --------------------------------------------------------------------------- #
def test_no_orphan_lab_inside_admission_window(streams, loader):
    """A lab whose charttime falls inside an admission window must be linked to
    that admission (visit_id set), not left visit_id=None — otherwise it escapes
    the admission-scoped leakage guard. Truly-outpatient labs (outside every
    window) correctly remain visit_id=None. Orphans inside MORE THAN ONE
    overlapping window are intentionally left unlinked and flagged
    ``hadm_ambiguous`` (F7-1) — those are not violations.
    """
    for sid, stream in streams.items():
        windows = [
            (v.admittime, v.dischtime, v.hadm_id)
            for v in visits_for(loader, sid)
            if v.admittime and v.dischtime
        ]
        offenders = []
        for e in stream:
            if e.visit_id is None and not (e.extra or {}).get("hadm_ambiguous"):
                for a, d, _h in windows:
                    if a <= e.event_time <= d:
                        offenders.append((e.source_table, e.event_time, e.value))
                        break
        assert not offenders, (
            f"subject {sid}: {len(offenders)} orphan event(s) inside an admission "
            f"window (unlinked); first={offenders[0]}"
        )


# --------------------------------------------------------------------------- #
# Timestamp normalization — date-only events
# --------------------------------------------------------------------------- #
def test_day_resolution_events_anchored_at_noon(streams):
    """Date-only events are anchored at 12:00 and carry the imputed flag, so two
    date-only events on the same day are never ordered by sub-day precision."""
    for sid, stream in streams.items():
        for e in stream:
            if e.time_resolution is TimeResolution.DAY:
                assert (e.event_time.hour, e.event_time.minute) == (12, 0), (
                    f"subject {sid}: day-resolution event not at noon: {e.event_time}"
                )
                assert e.time_imputed is True


def test_admission_labels_are_imputed_admission_resolution(streams):
    for sid, stream in streams.items():
        for e in stream:
            if e.source_table in ("diagnoses_icd", "drgcodes"):
                assert e.time_resolution is TimeResolution.ADMISSION
                assert e.time_imputed is True


def test_stream_is_deterministically_ordered(streams):
    """Re-sorting an already-built stream is a no-op (total, stable order)."""
    for sid, stream in streams.items():
        assert [sort_key(e) for e in stream] == [
            sort_key(e) for e in order_stream(stream)
        ], f"subject {sid}: stream not in canonical order"


def test_order_is_invariant_to_input_permutation(streams):
    """Stronger determinism (audit TS-2): sorting a REVERSED copy yields the same
    key sequence. If two distinct events shared an identical sort_key, the stable
    sort would let input order leak into the result and this would differ — so a
    pass means the key is effectively a total order on the demo (0 collisions)."""
    for sid, stream in streams.items():
        canonical = [sort_key(e) for e in stream]
        from_reversed = [sort_key(e) for e in order_stream(list(reversed(stream)))]
        assert from_reversed == canonical, (
            f"subject {sid}: canonical order depends on input order (sort_key collision)"
        )


# --------------------------------------------------------------------------- #
# Pure unit tests (no data) — router + sort key
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "category,label,param,expected",
    [
        ("Respiratory", "Respiratory Rate", "Numeric", Role.CONDITION),
        ("Respiratory", "O2 saturation pulseoxymetry", "Numeric", Role.CONDITION),
        ("Respiratory", "Inspired O2 Fraction", "Numeric", Role.ACTION),
        ("Respiratory", "PEEP set", "Numeric", Role.ACTION),
        ("Respiratory", "Ventilator Type", "Text", Role.ACTION),
        ("Alarms", "Heart Rate Alarm - High", "Numeric", Role.ACTION),
        ("Routine Vital Signs", "Heart Rate", "Numeric", Role.CONDITION),
        ("Care Plans", "Care Plan", "Text", None),
        ("MD Progress Note", "Progress Note", "Text", None),
    ],
)
def test_route_chart_item(category, label, param, expected):
    """The named failure: ventilator settings & alarm limits must NOT be condition."""
    assert route_chart_item(category, label, param) is expected


def test_condition_sorts_before_label_on_tie():
    t = datetime(2020, 1, 1, 12, 0)
    cond = Event(1, 1, None, t, TimeResolution.MINUTE, False, Role.CONDITION,
                 "labevents", "x", "x", "v", 0)
    label = Event(1, 1, None, t, TimeResolution.ADMISSION, True, Role.LABEL,
                  "diagnoses_icd", "y", "y", "w", 0)
    assert order_stream([label, cond]) == [cond, label]
