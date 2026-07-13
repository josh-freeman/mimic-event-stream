"""C1 — AKI RRT-initiation-timing eligibility (KDIGO 2012).

Pure, sourced functions over simple typed inputs so they are oracle-unit-testable
on hand-built timelines (no MIMIC needed). The MIMIC binding (which itemids /
labs feed these) is documented in recommendation_qa/PHENOTYPE_INVENTORY.md (C1).

Sources (cited, not guessed):
  * KDIGO Clinical Practice Guideline for AKI, Kidney Int Suppl 2012;2:1-138.
    - AKI = any of: SCr rise >=0.3 mg/dL within 48 h; SCr >=1.5x baseline within
      7 d; urine output <0.5 mL/kg/h for >=6 h.
    - Creatinine stages: 1 = 1.5-1.9x baseline OR >=0.3 mg/dL rise;
      2 = 2.0-2.9x baseline; 3 = >=3.0x baseline OR SCr >=4.0 mg/dL (with acute
      injury) OR initiation of RRT.
    - Urine-output stages: 1 = <0.5 mL/kg/h for 6-12 h; 2 = <0.5 for >=12 h;
      3 = <0.3 for >=24 h OR anuria for >=12 h.
  * STARRT-AKI, Bagshaw/Wald et al., NEJM 2020;383:240-251 — accelerated vs
    standard RRT in KDIGO stage 2-3 AKI (default eligibility threshold here).
  * AKIKI, Gaudry et al., NEJM 2016;375:122-133 — early vs delayed RRT in KDIGO
    stage 3.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum

# Acute RRT initiation markers (icu/procedureevents itemids; verified in d_items).
# Chronic intermittent HD in an ESRD patient is excluded separately via `is_esrd`.
RRT_PROCEDURE_ITEMIDS: dict[int, str] = {
    225802: "Dialysis - CRRT",
    225803: "Dialysis - CVVHD",
    225809: "Dialysis - CVVHDF",
    225955: "Dialysis - SCUF",
    225805: "Peritoneal Dialysis",
    225441: "Hemodialysis",
}

# KDIGO absolute thresholds (mg/dL).
_SCR_ABS_RISE_48H = 0.3   # stage 1 trigger
_SCR_STAGE3_ABS = 4.0     # stage 3 if reached with acute injury


class AKIStage(IntEnum):
    NONE = 0
    STAGE1 = 1
    STAGE2 = 2
    STAGE3 = 3


def kdigo_creatinine_stage(
    baseline_scr: float,
    peak_scr: float,
    max_rise_48h: float,
    on_rrt: bool = False,
) -> AKIStage:
    """KDIGO creatinine-based AKI stage.

    Args:
        baseline_scr: reference serum creatinine (mg/dL). In MIMIC, lowest
            inpatient SCr or an eGFR-75 back-estimate (no outpatient SCr exists;
            see PHENOTYPE_INVENTORY C1 baseline risk).
        peak_scr: highest serum creatinine in the AKI window (mg/dL).
        max_rise_48h: largest absolute SCr increase within any rolling 48 h (mg/dL).
        on_rrt: True if the patient received RRT (KDIGO auto stage 3).

    Returns:
        AKIStage. Ratio uses peak/baseline; the 0.3 mg/dL rule is a stage-1 floor.
    """
    if on_rrt:
        return AKIStage.STAGE3
    if baseline_scr <= 0:
        raise ValueError("baseline_scr must be > 0 mg/dL")
    ratio = peak_scr / baseline_scr
    # Stage 3: >=3x baseline, or SCr >=4.0 with an acute component.
    acute = (max_rise_48h >= _SCR_ABS_RISE_48H) or (ratio >= 1.5)
    if ratio >= 3.0 or (peak_scr >= _SCR_STAGE3_ABS and acute):
        return AKIStage.STAGE3
    if ratio >= 2.0:
        return AKIStage.STAGE2
    if ratio >= 1.5 or max_rise_48h >= _SCR_ABS_RISE_48H:
        return AKIStage.STAGE1
    return AKIStage.NONE


def _longest_run_below(rates: list[float], threshold: float) -> int:
    """Longest consecutive run (count) of hourly rates strictly below threshold."""
    best = run = 0
    for r in rates:
        run = run + 1 if r < threshold else 0
        best = max(best, run)
    return best


def kdigo_urine_output_stage(hourly_rates_ml_kg_h: list[float]) -> AKIStage:
    """KDIGO urine-output AKI stage from consecutive hourly UO rates (mL/kg/h).

    Anuria is treated as rate < 0.05 mL/kg/h. Stages require *consecutive* hours
    (the list must be in chronological order, one entry per hour).
    """
    if not hourly_rates_ml_kg_h:
        return AKIStage.NONE
    anuria = _longest_run_below(hourly_rates_ml_kg_h, 0.05)
    below_03 = _longest_run_below(hourly_rates_ml_kg_h, 0.3)
    below_05 = _longest_run_below(hourly_rates_ml_kg_h, 0.5)
    if anuria >= 12 or below_03 >= 24:
        return AKIStage.STAGE3
    if below_05 >= 12:
        return AKIStage.STAGE2
    if below_05 >= 6:
        return AKIStage.STAGE1
    return AKIStage.NONE


def kdigo_stage(
    baseline_scr: float,
    peak_scr: float,
    max_rise_48h: float,
    hourly_uo_ml_kg_h: list[float] | None = None,
    on_rrt: bool = False,
) -> AKIStage:
    """Overall KDIGO stage = max(creatinine stage, urine-output stage)."""
    scr_stage = kdigo_creatinine_stage(baseline_scr, peak_scr, max_rise_48h, on_rrt)
    uo_stage = kdigo_urine_output_stage(hourly_uo_ml_kg_h or [])
    return AKIStage(max(int(scr_stage), int(uo_stage)))


def first_rrt_initiation(
    procedure_events: list[tuple[int, datetime]],
) -> datetime | None:
    """Earliest acute-RRT start time from (itemid, starttime) pairs, else None.

    Only itemids in RRT_PROCEDURE_ITEMIDS count. This is the C1 treatment anchor /
    candidate time-zero (timestamped `procedureevents.starttime`); discharge-coded
    ICD dialysis codes are intentionally NOT used (no timestamp).
    """
    starts = [t for iid, t in procedure_events if iid in RRT_PROCEDURE_ITEMIDS]
    return min(starts) if starts else None


@dataclass(frozen=True)
class C1Eligibility:
    eligible: bool
    aki_stage: AKIStage
    received_rrt: bool
    rrt_time: datetime | None
    reason: str


def c1_eligible(
    baseline_scr: float,
    peak_scr: float,
    max_rise_48h: float,
    procedure_events: list[tuple[int, datetime]],
    hourly_uo_ml_kg_h: list[float] | None = None,
    is_esrd: bool = False,
    min_stage: AKIStage = AKIStage.STAGE2,
) -> C1Eligibility:
    """C1 eligibility for the AKI-RRT-timing trial.

    Eligible iff: NOT chronic ESRD, AND KDIGO stage >= `min_stage`
    (default STAGE2 per STARRT-AKI; pass STAGE3 for an AKIKI-style cohort).
    RRT receipt does not gate eligibility (it is the treatment, and forces stage 3);
    it is reported so the clone-censor arms (early vs delayed/never) can be assigned.
    """
    rrt_time = first_rrt_initiation(procedure_events)
    received_rrt = rrt_time is not None
    stage = kdigo_stage(
        baseline_scr, peak_scr, max_rise_48h, hourly_uo_ml_kg_h, on_rrt=received_rrt
    )
    if is_esrd:
        return C1Eligibility(False, stage, received_rrt, rrt_time, "excluded: chronic ESRD")
    if stage < min_stage:
        return C1Eligibility(
            False, stage, received_rrt, rrt_time, f"AKI stage {int(stage)} < {int(min_stage)}"
        )
    return C1Eligibility(True, stage, received_rrt, rrt_time, "eligible")
