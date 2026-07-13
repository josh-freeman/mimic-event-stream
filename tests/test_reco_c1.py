"""Oracle unit tests for C1 (AKI-RRT) eligibility — hand-built timelines, literal
expected outputs. No MIMIC data required. Thresholds per KDIGO 2012 (see
recommendation_qa/eligibility/c1_aki_rrt.py for citations)."""
from datetime import datetime

import pytest

from recommendation_qa.eligibility.c1_aki_rrt import (
    AKIStage,
    RRT_PROCEDURE_ITEMIDS,
    c1_eligible,
    first_rrt_initiation,
    kdigo_creatinine_stage,
    kdigo_stage,
    kdigo_urine_output_stage,
)


# ---- KDIGO creatinine staging (baseline 1.0 mg/dL) ----
@pytest.mark.parametrize(
    "baseline,peak,rise48,on_rrt,expected",
    [
        (1.0, 1.2, 0.1, False, AKIStage.NONE),    # <1.5x and <0.3 rise
        (1.0, 1.2, 0.3, False, AKIStage.STAGE1),  # 0.3 mg/dL absolute rise -> stage 1
        (1.0, 1.6, 0.6, False, AKIStage.STAGE1),  # 1.6x -> stage 1
        (1.0, 2.0, 1.0, False, AKIStage.STAGE2),  # 2.0x -> stage 2
        (1.0, 2.9, 1.9, False, AKIStage.STAGE2),  # 2.9x -> stage 2
        (1.0, 3.0, 2.0, False, AKIStage.STAGE3),  # 3.0x -> stage 3
        (3.5, 4.2, 0.7, False, AKIStage.STAGE3),  # SCr>=4.0 with acute rise (0.7) -> stage 3
        (1.0, 1.0, 0.0, True, AKIStage.STAGE3),   # on RRT -> auto stage 3
    ],
)
def test_kdigo_creatinine_stage(baseline, peak, rise48, on_rrt, expected):
    assert kdigo_creatinine_stage(baseline, peak, rise48, on_rrt) == expected


def test_kdigo_creatinine_4mg_without_acute_is_not_stage3():
    # 4.2/3.5 = 1.2x, rise 0.1 -> not acute -> ratio 1.2 < 1.5 -> NONE on ratio,
    # absolute-4.0 rule requires an acute component, so it does NOT auto-stage3.
    assert kdigo_creatinine_stage(3.5, 4.2, 0.1) == AKIStage.NONE


def test_kdigo_creatinine_rejects_nonpositive_baseline():
    with pytest.raises(ValueError):
        kdigo_creatinine_stage(0.0, 2.0, 1.0)


# ---- KDIGO urine-output staging (consecutive hourly mL/kg/h) ----
def test_uo_none_when_adequate():
    assert kdigo_urine_output_stage([1.0] * 24) == AKIStage.NONE


def test_uo_stage1_6h_below_0_5():
    assert kdigo_urine_output_stage([0.4] * 6 + [1.0] * 6) == AKIStage.STAGE1


def test_uo_stage2_12h_below_0_5():
    assert kdigo_urine_output_stage([0.4] * 12) == AKIStage.STAGE2


def test_uo_stage3_24h_below_0_3():
    assert kdigo_urine_output_stage([0.2] * 24) == AKIStage.STAGE3


def test_uo_stage3_anuria_12h():
    assert kdigo_urine_output_stage([0.0] * 12) == AKIStage.STAGE3


def test_uo_requires_consecutive_hours():
    # 5 low + 1 normal + 5 low: longest run below 0.5 is 5 (<6) -> NONE.
    assert kdigo_urine_output_stage([0.4] * 5 + [1.0] + [0.4] * 5) == AKIStage.NONE


def test_uo_empty_is_none():
    assert kdigo_urine_output_stage([]) == AKIStage.NONE


# ---- overall stage = max(creatinine, UO) ----
def test_overall_takes_max_of_creatinine_and_uo():
    # creatinine stage 1, UO stage 3 -> overall 3
    assert kdigo_stage(1.0, 1.6, 0.6, hourly_uo_ml_kg_h=[0.0] * 12) == AKIStage.STAGE3


# ---- RRT initiation detection ----
def test_first_rrt_initiation_picks_earliest_acute_rrt():
    evs = [
        (225441, datetime(2150, 1, 2, 8, 0)),   # hemodialysis, later
        (999999, datetime(2150, 1, 1, 0, 0)),   # non-RRT itemid, ignored
        (225802, datetime(2150, 1, 1, 12, 0)),  # CRRT, earliest RRT
    ]
    assert first_rrt_initiation(evs) == datetime(2150, 1, 1, 12, 0)


def test_first_rrt_initiation_none_when_no_rrt():
    assert first_rrt_initiation([(50912, datetime(2150, 1, 1, 0, 0))]) is None


def test_rrt_itemid_set_is_the_documented_six():
    assert set(RRT_PROCEDURE_ITEMIDS) == {225802, 225803, 225809, 225955, 225805, 225441}


# ---- end-to-end eligibility ----
def test_c1_eligible_stage2_no_rrt():
    e = c1_eligible(1.0, 2.0, 1.0, procedure_events=[])
    assert e.eligible and e.aki_stage == AKIStage.STAGE2 and not e.received_rrt


def test_c1_excludes_esrd_even_if_staged():
    e = c1_eligible(1.0, 3.0, 2.0, procedure_events=[], is_esrd=True)
    assert not e.eligible and "ESRD" in e.reason


def test_c1_stage1_not_eligible_by_default_threshold():
    e = c1_eligible(1.0, 1.6, 0.3, procedure_events=[])
    assert not e.eligible and e.aki_stage == AKIStage.STAGE1


def test_c1_rrt_forces_stage3_and_records_time():
    t = datetime(2150, 6, 1, 3, 0)
    e = c1_eligible(1.0, 1.1, 0.1, procedure_events=[(225802, t)])
    assert e.eligible and e.received_rrt and e.rrt_time == t
    assert e.aki_stage == AKIStage.STAGE3  # RRT auto-stages to 3


def test_c1_akiki_threshold_requires_stage3():
    # stage 2 patient is NOT eligible under an AKIKI-style stage-3 gate
    e = c1_eligible(1.0, 2.0, 1.0, procedure_events=[], min_stage=AKIStage.STAGE3)
    assert not e.eligible and e.aki_stage == AKIStage.STAGE2
