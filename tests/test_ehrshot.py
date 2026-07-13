"""Oracle unit tests for the EHRSHOT (OMOP flat-timeline) extractor.

EHRSHOT ships as one flat event table per patient
(patient_id, start, end, code='VOCAB/concept_id', value, unit, visit_id,
omop_table). These tests build synthetic rows by hand — NO credentialed EHRSHOT
data is loaded — and assert the same role-tagged, causally-ordered Event stream
the MIMIC builder produces.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest

from mimic_event_stream.ehrshot import build_ehrshot_stream, route_omop_event
from mimic_event_stream.events import Role, TimeResolution


def _rows(records: list[dict]) -> pd.DataFrame:
    cols = ["patient_id", "start", "end", "code", "value", "unit", "visit_id", "omop_table"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in records])


# --------------------------------------------------------------------------- #
# OMOP domain -> role
# --------------------------------------------------------------------------- #
def test_omop_table_role_mapping():
    assert route_omop_event("measurement") is Role.CONDITION
    # observation is routed by value-presence (F-1 analogue): numeric -> condition,
    # valueless coded finding -> excluded.
    assert route_omop_event("observation", "LOINC/8327-9", 37.2) is Role.CONDITION
    assert route_omop_event("observation", "SNOMED/229819007", None) is None
    assert route_omop_event("drug_exposure") is Role.ACTION
    assert route_omop_event("procedure_occurrence") is Role.ACTION
    assert route_omop_event("device_exposure") is Role.ACTION
    # a recorded diagnosis is a clinician inference -> label (== MIMIC diagnoses_icd)
    assert route_omop_event("condition_occurrence") is Role.LABEL
    # structural / non-physical rows are excluded from the event stream
    assert route_omop_event("visit_occurrence") is None
    assert route_omop_event("person") is None
    assert route_omop_event("note") is None
    assert route_omop_event("death") is None
    assert route_omop_event("totally_unknown_table") is None


# --------------------------------------------------------------------------- #
# build_ehrshot_stream: roles, timestamps, exclusion, ordering
# --------------------------------------------------------------------------- #
def test_build_maps_rows_to_role_tagged_events_in_order():
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 09:00", "code": "RxNorm/123",
         "value": "", "unit": "", "visit_id": 50, "omop_table": "drug_exposure"},
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/2160-0",
         "value": "1.1", "unit": "mg/dL", "visit_id": 50, "omop_table": "measurement"},
        {"patient_id": 7, "start": "2020-01-01", "code": "SNOMED/73211009",
         "value": "", "unit": "", "visit_id": 50, "omop_table": "condition_occurrence"},
        {"patient_id": 7, "start": "2020-01-01 10:00", "code": "Visit/IP",
         "value": "", "unit": "", "visit_id": 50, "omop_table": "visit_occurrence"},
    ])
    stream = build_ehrshot_stream(rows, patient_id=7)

    # visit_occurrence is excluded; the other three become events
    assert len(stream) == 3
    tables = [e.source_table for e in stream]
    assert "visit_occurrence" not in tables

    by_table = {e.source_table: e for e in stream}
    assert by_table["measurement"].role is Role.CONDITION
    assert by_table["measurement"].value_num == 1.1
    assert by_table["drug_exposure"].role is Role.ACTION
    assert by_table["condition_occurrence"].role is Role.LABEL
    assert all(e.subject_id == 7 and e.visit_id == 50 for e in stream)

    # deterministic causal order (already sorted)
    from mimic_event_stream.events import sort_key
    assert [sort_key(e) for e in stream] == sorted(sort_key(e) for e in stream)


def test_date_only_condition_is_day_resolution_at_noon():
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01", "code": "SNOMED/1",
         "value": "", "unit": "", "visit_id": 1, "omop_table": "condition_occurrence"},
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/1",
         "value": "5", "unit": "x", "visit_id": 1, "omop_table": "measurement"},
    ])
    stream = build_ehrshot_stream(rows, patient_id=7)
    cond = next(e for e in stream if e.source_table == "condition_occurrence")
    meas = next(e for e in stream if e.source_table == "measurement")
    assert cond.time_resolution is TimeResolution.DAY
    assert (cond.event_time.hour, cond.event_time.minute) == (12, 0)
    assert cond.time_imputed is True
    assert meas.time_resolution is TimeResolution.MINUTE
    assert meas.time_imputed is False


def test_condition_label_sorts_after_same_time_measurement():
    """At an identical timestamp a measurement (condition) must precede a recorded
    diagnosis (label) — the leakage tie-break, same as MIMIC."""
    t = "2020-01-01 12:00"
    rows = _rows([
        {"patient_id": 7, "start": t, "code": "SNOMED/1", "value": "", "unit": "",
         "visit_id": 1, "omop_table": "condition_occurrence"},
        {"patient_id": 7, "start": t, "code": "LOINC/1", "value": "5", "unit": "x",
         "visit_id": 1, "omop_table": "measurement"},
    ])
    stream = build_ehrshot_stream(rows, patient_id=7)
    roles = [e.role for e in stream]
    assert roles == [Role.CONDITION, Role.LABEL]


def test_numeric_observation_is_condition_and_provisional():
    """A MEASURED observation (numeric value) is a condition — but still flagged
    `obs_provisional` until the concept is vetted (some numeric observations are
    clinician-derived scores, the Q4 nuance)."""
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/8327-9",
         "value": "37.2", "unit": "Cel", "visit_id": 1, "omop_table": "observation"},
    ])
    e = build_ehrshot_stream(rows, patient_id=7)[0]
    assert e.role is Role.CONDITION
    assert e.value_num == 37.2
    assert (e.extra or {}).get("obs_provisional") is True


def test_valueless_observation_is_excluded():
    """A valueless coded finding/status (e.g. SNOMED tobacco-use social history)
    is NOT a measured biological state — it is EXCLUDED from the physical stream
    rather than mislabeled as a condition (the F-1 trap). Empirically these are
    528/538 observation concepts in the demo sample (~55% of observation rows)."""
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "SNOMED/229819007",
         "value": "", "unit": "", "visit_id": 1, "omop_table": "observation"},
    ])
    assert build_ehrshot_stream(rows, patient_id=7) == []


def test_coded_nonnumeric_observation_is_excluded():
    """A coded categorical answer (value='Former smoker') is a status, not a
    numeric measurement -> excluded too (value_num is None)."""
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "SNOMED/229819007",
         "value": "Former smoker", "unit": "", "visit_id": 1, "omop_table": "observation"},
    ])
    assert build_ehrshot_stream(rows, patient_id=7) == []


def test_measurement_is_not_flagged_provisional():
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/2160-0",
         "value": "1.1", "unit": "mg/dL", "visit_id": 1, "omop_table": "measurement"},
    ])
    e = build_ehrshot_stream(rows, patient_id=7)[0]
    assert (e.extra or {}).get("obs_provisional") is None


def test_vetted_inference_observation_is_promoted_to_label():
    """Vetted: a clinician-inference observation (postoperative diagnosis,
    adverse drug reaction) is valueless — value-presence would EXCLUDE it, but it
    is a real inference and must be a LABEL (workflow auto-apply override)."""
    for code in ("LOINC/29742-4", "SNOMED/62014003"):
        rows = _rows([
            {"patient_id": 7, "start": "2020-01-01 08:30", "code": code,
             "value": "", "unit": "", "visit_id": 1, "omop_table": "observation"},
        ])
        out = build_ehrshot_stream(rows, patient_id=7)
        assert len(out) == 1 and out[0].role is Role.LABEL, code
        assert (out[0].extra or {}).get("obs_provisional") is None  # vetted, not provisional


def test_numeric_social_history_observation_is_not_a_condition():
    """Vetted fix: a NUMERIC smoking-history concept (cigarettes/day, smoking
    duration) carries a value but is social-history CONTEXT, not biology — the
    value-presence rule wrongly routed it to condition. Until a `context` role
    exists it is excluded via override, not mislabeled as a predicted condition."""
    for code in ("LOINC/8663-7", "LOINC/67741-9"):
        rows = _rows([
            {"patient_id": 7, "start": "2020-01-01 08:30", "code": code,
             "value": "1.0", "unit": "", "visit_id": 1, "omop_table": "observation"},
        ])
        assert build_ehrshot_stream(rows, patient_id=7) == [], code


def test_genuine_vital_observation_still_condition():
    """Guard: the real vitals (SpO2, body temperature) are untouched by the
    overrides and remain condition."""
    for code in ("LOINC/LP21258-6", "LOINC/8327-9"):
        rows = _rows([
            {"patient_id": 7, "start": "2020-01-01 08:30", "code": code,
             "value": "98.0", "unit": "%", "visit_id": 1, "omop_table": "observation"},
        ])
        out = build_ehrshot_stream(rows, patient_id=7)
        assert len(out) == 1 and out[0].role is Role.CONDITION, code


def test_curated_observation_override_wins_even_when_valueless():
    """A clinician-curated override routes a concept to its role (and clears the
    provisional flag) even with no value — the mechanism the vetted concept map
    uses (e.g. promote a social/context concept, or mark an inference as label)."""
    from mimic_event_stream import ehrshot
    code = "SNOMED/__test_curated__"
    ehrshot._OBSERVATION_OVERRIDES[code] = Role.LABEL
    try:
        rows = _rows([
            {"patient_id": 7, "start": "2020-01-01 08:30", "code": code,
             "value": "", "unit": "", "visit_id": 1, "omop_table": "observation"},
        ])
        e = build_ehrshot_stream(rows, patient_id=7)[0]
        assert e.role is Role.LABEL
        assert (e.extra or {}).get("obs_provisional") is None
    finally:
        del ehrshot._OBSERVATION_OVERRIDES[code]


def test_integer_measurement_renders_without_trailing_dot_zero():
    """A whole-number value should render as '120', not '120.0' (pandas float
    coercion). value_num stays numeric regardless."""
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/1",
         "value": 120.0, "unit": "mg/dL", "visit_id": 1, "omop_table": "measurement"},
    ])
    e = build_ehrshot_stream(rows, patient_id=7)[0]
    assert "120.0" not in e.value and "120" in e.value
    assert e.value_num == 120.0


def test_other_patients_rows_are_ignored():
    rows = _rows([
        {"patient_id": 7, "start": "2020-01-01 08:30", "code": "LOINC/1", "value": "5",
         "unit": "x", "visit_id": 1, "omop_table": "measurement"},
        {"patient_id": 8, "start": "2020-01-01 08:30", "code": "LOINC/1", "value": "9",
         "unit": "x", "visit_id": 2, "omop_table": "measurement"},
    ])
    stream = build_ehrshot_stream(rows, patient_id=7)
    assert len(stream) == 1 and stream[0].subject_id == 7


# --------------------------------------------------------------------------- #
# Optional smoke test on real (licensed) EHRSHOT data — skipped unless opted in.
# Run with: WMB_EHRSHOT_CSV=/path/ehrshot.csv WMB_EHRSHOT_PID=<id> pytest -q
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not os.environ.get("WMB_EHRSHOT_CSV"),
    reason="set WMB_EHRSHOT_CSV (+ WMB_EHRSHOT_PID) to smoke-test real EHRSHOT",
)
def test_real_ehrshot_smoke():
    from mimic_event_stream.ehrshot import load_ehrshot_patient
    from mimic_event_stream.events import sort_key

    csv = os.environ["WMB_EHRSHOT_CSV"]
    pid = int(os.environ.get("WMB_EHRSHOT_PID", "0"))
    rows = load_ehrshot_patient(csv, pid)
    stream = build_ehrshot_stream(rows, pid)
    assert all(isinstance(e.role, Role) for e in stream)
    assert [sort_key(e) for e in stream] == sorted(sort_key(e) for e in stream)
