"""C2 — first-line vasopressor choice in septic shock (Sepsis-3 / SSC 2021).

Pure, sourced functions over simple typed inputs so they are oracle-unit-testable
on hand-built timelines (no MIMIC needed). The MIMIC binding (which itemids feed
these) is documented in recommendation_qa/PHENOTYPE_INVENTORY.md (C2).

Sources (cited, not guessed):
  * Sepsis-3, Singer et al., JAMA 2016;315:801-810 — sepsis = suspected infection
    + SOFA rise >=2; septic shock = vasopressor required to keep MAP >=65 mmHg
    AND lactate >2 mmol/L despite adequate fluid resuscitation.
  * Seymour et al., JAMA 2016;315:762-774 — operational "suspected infection":
    body-fluid culture and antibiotic co-occur (antibiotic within 72 h after a
    culture, OR a culture within 24 h after an antibiotic).
  * Surviving Sepsis Campaign 2021, Evans et al., Crit Care Med 2021;49:e1063 —
    **norepinephrine is the first-line vasopressor** in septic shock; add
    **vasopressin** (rather than escalating norepinephrine) when the
    norepinephrine dose is in the ~0.25-0.5 mcg/kg/min range.
  * SOAP II, De Backer et al., NEJM 2010;362:779-789 — norepinephrine vs dopamine
    first-line (dopamine → more arrhythmia). Dopamine first-line is now rare
    (secular trend) → treated as an `observed` exploratory arm, never a rule.
  * Norepinephrine-equivalent dose, Goradia et al. 2021 / Kotani 2023 review:
    NE-eq (mcg/kg/min) = norepi + epi + phenylephrine/10 + dopamine/100
    + vasopressin(units/min)*2.5  (+ metaraminol/10, angiotensin-II omitted).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

# Vasopressor itemids (icu/inputevents; verified in d_items / PHENOTYPE_INVENTORY).
# Inotropes (dobutamine 221653, milrinone 221986) are intentionally excluded — they
# are not vasopressors for the first-line-pressor question.
VASOPRESSOR_ITEMIDS: dict[int, str] = {
    221906: "norepinephrine",
    221662: "dopamine",
    221289: "epinephrine",
    221749: "phenylephrine",
    222315: "vasopressin",
}
INOTROPE_ITEMIDS: dict[int, str] = {221653: "dobutamine", 221986: "milrinone"}

# Sepsis-3 septic-shock thresholds.
_MAP_TARGET = 65.0          # mmHg — vasopressor goal
_LACTATE_SHOCK = 2.0        # mmol/L — hyperlactataemia despite resuscitation
# SSC 2021 dose band at which vasopressin is added rather than escalating NE.
_NE_ADD_VASOPRESSIN = 0.25  # mcg/kg/min

# Seymour 2016 suspected-infection co-occurrence windows (hours).
_ABX_AFTER_CULTURE_H = 72.0
_CULTURE_AFTER_ABX_H = 24.0

# NE-equivalence weights (per Goradia 2021), keyed by agent name (mcg/kg/min basis;
# vasopressin dose is in units/min and weighted 2.5).
_NE_EQUIV_WEIGHT: dict[str, float] = {
    "norepinephrine": 1.0,
    "epinephrine": 1.0,
    "phenylephrine": 0.1,
    "dopamine": 0.01,      # dopamine/100
    "vasopressin": 2.5,    # per unit/min
}


class VasoRecKey(str, Enum):
    """Deterministic ground-truth action classes for C2."""

    START_NOREPI = "start_norepinephrine_first_line"
    START_DOPAMINE = "start_dopamine"
    ADD_VASOPRESSIN = "add_vasopressin"
    OTHER_PRESSOR = "other_vasopressor"
    NONE_YET = "no_vasopressor_yet"


def ne_equivalent_dose(agent_doses: dict[str, float]) -> float:
    """Norepinephrine-equivalent dose (mcg/kg/min) from a per-agent dose dict.

    Keys are agent names (see VASOPRESSOR_ITEMIDS values); values are the running
    dose in each agent's native unit (catecholamines mcg/kg/min, vasopressin
    units/min). Unknown agents contribute 0 (documented — do not silently invent).
    """
    total = 0.0
    for agent, dose in agent_doses.items():
        if dose is None or dose <= 0:
            continue
        total += _NE_EQUIV_WEIGHT.get(agent, 0.0) * float(dose)
    return round(total, 4)


def suspected_infection(
    culture_times: list[datetime], abx_times: list[datetime]
) -> bool:
    """Seymour-2016 suspected infection: a culture and an antibiotic co-occur.

    True iff some antibiotic is given within 72 h AFTER a culture, or some culture
    is drawn within 24 h AFTER an antibiotic. Empty on either side → False.
    """
    if not culture_times or not abx_times:
        return False
    for c in culture_times:
        for a in abx_times:
            dt_h = (a - c).total_seconds() / 3600.0
            if 0 <= dt_h <= _ABX_AFTER_CULTURE_H:
                return True
            if 0 <= -dt_h <= _CULTURE_AFTER_ABX_H:
                return True
    return False


@dataclass(frozen=True)
class VasoStart:
    """One vasopressor initiation: agent name, start time, dose in native unit."""

    agent: str
    start: datetime
    dose: float | None = None


def first_line_agent(starts: list[VasoStart]) -> VasoStart | None:
    """Earliest vasopressor initiation (SOAP II assigns the arm by *first* drug).

    Ties on start time break deterministically by agent name. Returns None if the
    patient never received a vasopressor.
    """
    real = [s for s in starts if s.agent in _NE_EQUIV_WEIGHT]
    if not real:
        return None
    return min(real, key=lambda s: (s.start, s.agent))


@dataclass(frozen=True)
class C2Case:
    """Deterministic inputs for one C2 (septic-shock vasopressor) item.

    `on_norepinephrine`/`current_ne_dose` describe the state at t0 (already on NE
    at a given mcg/kg/min); `already_on_vasopressor` is any pressor running.
    `case_id` is an opaque de-identified key, hashed into qa_id, never rendered.
    """

    case_id: str
    suspected_infection: bool
    lactate: float | None
    map_below_target: bool
    already_on_vasopressor: bool = False
    on_norepinephrine: bool = False
    current_ne_dose: float | None = None  # mcg/kg/min, if on NE at t0
    sofa_ge_2: bool = True


def septic_shock(case: C2Case) -> bool:
    """Sepsis-3 septic shock: suspected infection (+organ dysfunction) with a
    vasopressor requirement to keep MAP>=65 AND lactate >2 mmol/L."""
    lactate_high = case.lactate is not None and case.lactate > _LACTATE_SHOCK
    return bool(
        case.suspected_infection
        and case.sofa_ge_2
        and case.map_below_target
        and lactate_high
    )


def recommend_vasopressor(case: C2Case) -> tuple[VasoRecKey, str]:
    """Deterministic SSC-2021 ground-truth vasopressor recommendation + rationale.

    Logic (sourced): not septic shock → no vasopressor yet. Septic shock and not
    yet on a pressor → start **norepinephrine** (SSC first-line). Already on NE at
    a dose in the vasopressin-add band (>=0.25 mcg/kg/min) → **add vasopressin**.
    Already on NE below that band → continue NE (first-line), i.e. no change.
    Dopamine is never a rule answer (SOAP II) — it appears only in `observed` items.
    """
    if not septic_shock(case):
        return (
            VasoRecKey.NONE_YET,
            "does not meet Sepsis-3 septic-shock criteria (no vasopressor indicated yet)",
        )
    if not case.already_on_vasopressor:
        return (
            VasoRecKey.START_NOREPI,
            "septic shock, no vasopressor running — norepinephrine is SSC-2021 first-line",
        )
    if case.on_norepinephrine and (case.current_ne_dose or 0.0) >= _NE_ADD_VASOPRESSIN:
        return (
            VasoRecKey.ADD_VASOPRESSIN,
            f"on norepinephrine {case.current_ne_dose} mcg/kg/min "
            f">= {_NE_ADD_VASOPRESSIN}: SSC-2021 adds vasopressin rather than escalating NE",
        )
    return (
        VasoRecKey.START_NOREPI,
        "on norepinephrine below the vasopressin-add band — continue norepinephrine (first-line)",
    )
