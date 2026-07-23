"""C3 — sepsis fluid strategy (NULL / specificity cohort).

Pure, sourced functions, oracle-unit-testable on hand-built inputs. MIMIC binding
(itemids) is in recommendation_qa/PHENOTYPE_INVENTORY.md (C3). This is the **null cohort by
design**: CLOVERS and CLASSIC were ~neutral, so a faithful emulation should NOT
show a strong rule-driven answer. We therefore encode only the ONE crisp, sourced
rule (the SSC initial-resuscitation floor) and leave the liberal-vs-restrictive
choice to the `observed` regime.

Sources (cited, not guessed):
  * Surviving Sepsis Campaign 2021, Evans et al., Crit Care Med 2021;49:e1063 —
    for sepsis-induced hypotension, give **>=30 mL/kg IV crystalloid within the
    first 3 h** (initial resuscitation). This is the only crisp C3 rule.
  * CLOVERS, Shapiro et al., NEJM 2023;388:499-510 — restrictive-fluid/early-
    vasopressor vs liberal-fluid; ~neutral primary outcome.
  * CLASSIC, Meyhoff et al., NEJM 2022;386:2459-2470 — restrictive vs standard IV
    fluid in septic shock; ~neutral. Both anchor C3 as the specificity/null probe.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Crystalloid / colloid itemids (icu/inputevents; verified in PHENOTYPE_INVENTORY).
CRYSTALLOID_ITEMIDS: dict[int, str] = {
    225158: "NaCl 0.9%",
    225828: "Lactated Ringers",
    225825: "D5NS",
    226364: "OR crystalloid",
}
COLLOID_ITEMIDS: dict[int, str] = {220862: "Albumin 5%", 220864: "Albumin 25%"}

_MAP_TARGET = 65.0        # mmHg — sepsis-induced hypotension threshold
_SSC_INITIAL_ML_KG = 30.0  # mL/kg crystalloid floor within first 3 h (SSC 2021)
_SSC_INITIAL_WINDOW_H = 3.0


class FluidRecKey(str, Enum):
    """Deterministic ground-truth action classes for C3."""

    FURTHER_CRYSTALLOID = "further_crystalloid_bolus"
    EARLY_VASOPRESSOR = "start_early_vasopressor"
    NO_ADDITIONAL = "no_additional_fluid"


@dataclass(frozen=True)
class C3Case:
    """Deterministic inputs for one C3 (sepsis-hypotension fluid) item.

    `cumulative_fluid_ml` = crystalloid volume given so far in the resuscitation
    window; `weight_kg` for the mL/kg normalisation; `hours_since_onset` = time
    since hypotension onset (the SSC floor applies within 3 h). `case_id` is an
    opaque de-identified key, hashed into qa_id, never rendered.
    """

    case_id: str
    suspected_infection: bool
    map_below_target: bool
    cumulative_fluid_ml: float
    weight_kg: float
    hours_since_onset: float = 0.0


def ml_per_kg(case: C3Case) -> float:
    """Cumulative crystalloid volume per kg body weight (mL/kg)."""
    if case.weight_kg <= 0:
        raise ValueError("weight_kg must be > 0")
    return case.cumulative_fluid_ml / case.weight_kg


def sepsis_hypotension(case: C3Case) -> bool:
    """C3 entry: suspected infection with sepsis-induced hypotension (MAP<65)."""
    return bool(case.suspected_infection and case.map_below_target)


def recommend_fluid(case: C3Case) -> tuple[FluidRecKey, str]:
    """Deterministic C3 recommendation + rationale (null cohort, one crisp rule).

    Only the SSC initial-resuscitation floor is encoded as a rule: sepsis-induced
    hypotension with <30 mL/kg crystalloid given within the first 3 h → **further
    crystalloid** (complete initial resuscitation). Once the floor is met, CLOVERS/
    CLASSIC are neutral, so there is **no strong rule answer** — the liberal-vs-
    restrictive contrast is left to the observed regime (returns NO_ADDITIONAL as
    the rule's neutral default, tagged accordingly by the caller).
    """
    if not sepsis_hypotension(case):
        return (
            FluidRecKey.NO_ADDITIONAL,
            "no sepsis-induced hypotension — no additional resuscitation fluid indicated by rule",
        )
    if case.hours_since_onset <= _SSC_INITIAL_WINDOW_H and ml_per_kg(case) < _SSC_INITIAL_ML_KG:
        return (
            FluidRecKey.FURTHER_CRYSTALLOID,
            f"septic hypotension with {ml_per_kg(case):.1f} mL/kg (< {_SSC_INITIAL_ML_KG}) "
            f"within {_SSC_INITIAL_WINDOW_H} h — SSC-2021 initial-resuscitation floor: further crystalloid",
        )
    return (
        FluidRecKey.NO_ADDITIONAL,
        "SSC initial-resuscitation floor met — CLOVERS/CLASSIC neutral beyond this, "
        "no strong rule answer (liberal vs restrictive is observed-only)",
    )
