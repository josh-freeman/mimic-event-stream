"""Oracle unit tests for chart<->lab echo dedup (F-2 / DEDUP-1, DEDUP-2).

These use hand-built `Event` lists with literal expected outcomes, so they are
INDEPENDENT of the production dedup implementation (unlike the data-backed
invariant, which must not simply re-run the same key function). They pin:
- dedup compares the TRUE numeric value (`value_num`), not a digit scraped from
  the analyte name (DEDUP-1: "HCO3: 21" must not parse to 3);
- the same analyte at DIFFERENT values is never merged;
- distinguishing modifiers (Peak/Trough/Random) are not collapsed (DEDUP-2);
- analyte_token does not mangle real words (substring vs word-boundary).
"""
from __future__ import annotations

from datetime import datetime

from mimic_event_stream.dedup import analyte_token, dedup_chart_lab_echoes
from mimic_event_stream.events import Event, Role, TimeResolution

T = datetime(2180, 1, 1, 12, 0)
CHART_LAB_ITEMID = 220645  # a Labs-category chartevents itemid


def _ev(source, code, label, value_str, value_num, role=Role.CONDITION):
    return Event(
        subject_id=1,
        visit_id=10,
        stay_id=None,
        event_time=T,
        time_resolution=TimeResolution.MINUTE,
        time_imputed=False,
        role=role,
        source_table=source,
        code=str(code),
        label_text=label,
        value=value_str,
        seq=0,
        value_num=value_num,
    )


def _dedup(chart_events, lab_events):
    out = dedup_chart_lab_echoes(chart_events + lab_events, {CHART_LAB_ITEMID})
    return [e for e in out if e.source_table == "chartevents"]


def test_true_echo_same_value_is_dropped():
    chart = _ev("chartevents", CHART_LAB_ITEMID, "Sodium (serum)", "Sodium (serum): 140.0", 140.0)
    lab = _ev("labevents", 50983, "Sodium", "Sodium: 140.0", 140.0)
    assert _dedup([chart], [lab]) == []  # echo of the authoritative lab -> dropped


def test_same_analyte_different_value_is_kept():
    """DEDUP-1: 'HCO3: 21' vs 'HCO3: 28' must NOT be treated as equal. The buggy
    first_float reads the '3' in HCO3 for both, wrongly merging distinct values."""
    chart = _ev("chartevents", CHART_LAB_ITEMID, "HCO3 (serum)", "HCO3 (serum): 28.0", 28.0)
    lab = _ev("labevents", 50882, "HCO3", "HCO3: 21.0", 21.0)
    survivors = _dedup([chart], [lab])
    assert len(survivors) == 1 and survivors[0].value_num == 28.0


def test_chart_only_point_of_care_item_is_kept():
    chart = _ev("chartevents", CHART_LAB_ITEMID, "Glucose fingerstick", "Glucose fingerstick: 95.0", 95.0)
    assert len(_dedup([chart], [])) == 1  # no same-minute lab -> keep


def test_peak_trough_not_merged_against_generic_lab():
    """DEDUP-2: a Trough drug level is a distinct measurement from a generic
    same-named lab and must not be silently dropped even at an equal value."""
    chart = _ev("chartevents", CHART_LAB_ITEMID, "Tobramycin (Trough)", "Tobramycin (Trough): 1.5", 1.5)
    lab = _ev("labevents", 50992, "Tobramycin", "Tobramycin: 1.5", 1.5)
    assert len(_dedup([chart], [lab])) == 1  # distinct -> kept


def test_analyte_token_does_not_mangle_words():
    assert analyte_token("Calcium") == "calcium"          # not "ium" (was: substring strip of 'calc')
    assert analyte_token("Sodium (serum)") == "sodium"     # sample qualifier dropped
    assert "trough" in analyte_token("Tobramycin (Trough)")  # modifier preserved
