"""Oracle unit tests for chart<->lab echo dedup (F-2).

These build Events by hand with literal expected outputs, so they catch
wrong-key / wrong-value bugs that a test re-implementing dedup's own logic
cannot (audit DEDUP-1, DEDUP-2, TEST-TAUTOLOGY). No demo data required.
"""
from __future__ import annotations

from datetime import datetime

from mimic_event_stream.dedup import analyte_token, dedup_chart_lab_echoes
from mimic_event_stream.events import Event, Role, TimeResolution

T = datetime(2020, 1, 1, 12, 0)


def _cond(source: str, code: str, label: str, value: str, value_num: float | None) -> Event:
    return Event(
        subject_id=1,
        visit_id=10,
        stay_id=None,
        event_time=T,
        time_resolution=TimeResolution.MINUTE,
        time_imputed=False,
        role=Role.CONDITION,
        source_table=source,
        code=code,
        label_text=label,
        value=value,
        seq=0,
        value_num=value_num,
    )


# --------------------------------------------------------------------------- #
# DEDUP-1: dedup must compare the measured VALUE, not a digit in the analyte name
# --------------------------------------------------------------------------- #
def test_different_values_same_analyte_are_not_echoes():
    """A chart pO2=95 and a lab pO2=110 are DIFFERENT readings -> chart survives.

    Regression for DEDUP-1: first_float('pO2: 95') parsed the '2' in 'pO2',
    making every pO2 reading key on 2.0 and collide regardless of value.
    """
    lab = _cond("labevents", "999", "pO2", "pO2: 110", 110.0)
    chart = _cond("chartevents", "1", "pO2", "pO2: 95", 95.0)
    out = dedup_chart_lab_echoes([lab, chart], labs_itemids={1})
    assert chart in out, "chart reading with a different value must NOT be deduped"
    assert len(out) == 2


def test_equal_values_same_analyte_are_echoes():
    """Same analyte + same value at same minute -> chart echo dropped, lab kept."""
    lab = _cond("labevents", "999", "pO2", "pO2: 95", 95.0)
    chart = _cond("chartevents", "1", "pO2", "pO2: 95", 95.0)
    out = dedup_chart_lab_echoes([lab, chart], labs_itemids={1})
    assert lab in out and chart not in out
    assert len(out) == 1


def test_chart_only_point_of_care_is_kept():
    """A chart item with no same-minute lab of that analyte is kept."""
    chart = _cond("chartevents", "1", "Glucose finger stick", "Glucose finger stick: 120", 120.0)
    out = dedup_chart_lab_echoes([chart], labs_itemids={1})
    assert out == [chart]


# --------------------------------------------------------------------------- #
# DEDUP-2: distinguishing qualifiers must not be stripped; words must not mangle
# --------------------------------------------------------------------------- #
def test_trough_is_a_distinct_measurement_not_an_echo():
    """A drug Trough level is a distinct measurement from a generic level.

    Regression for DEDUP-2: parenthetical stripping collapsed 'Tobramycin
    (Trough)' to 'tobramycin', silently dropping the trough against a lab.
    """
    lab = _cond("labevents", "999", "Tobramycin", "Tobramycin: 1.5", 1.5)
    chart = _cond("chartevents", "1", "Tobramycin (Trough)", "Tobramycin (Trough): 1.5", 1.5)
    out = dedup_chart_lab_echoes([lab, chart], labs_itemids={1})
    assert chart in out, "Peak/Trough/Random levels must NOT dedup against a generic level"


def test_specimen_qualifier_still_merges():
    """Specimen source (serum) does not change analyte identity -> still an echo."""
    lab = _cond("labevents", "999", "Sodium", "Sodium: 140", 140.0)
    chart = _cond("chartevents", "1", "Sodium (serum)", "Sodium (serum): 140", 140.0)
    out = dedup_chart_lab_echoes([lab, chart], labs_itemids={1})
    assert chart not in out and lab in out


def test_analyte_token_does_not_mangle_words():
    """Regression for the substring-strip bug: 'Calcium' -> 'calcium', not 'ium'."""
    assert analyte_token("Calcium") == "calcium"
    assert analyte_token("Calculated Total CO2") == "calculated total co"
