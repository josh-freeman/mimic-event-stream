"""Item-level role routing for `chartevents` (fixes F-1).

`chartevents` is heterogeneous: one table holds measured vitals (condition),
ventilator/alarm settings and interventions (action), and free-text care
documentation (neither — excluded). A table-level tag is wrong, so we route per
item using `d_items` (category, label, param_type).

Design goals:
- The named failure — *ventilator settings / alarm limits tagged condition* — is
  fixed with high precision (settings & limits -> action).
- Pure documentation (care plans, progress notes, skin assessments) is EXCLUDED
  from the physical event stream rather than silently mislabeled.
- Every routing decision is auditable here; ambiguous buckets are flagged in
  FINDINGS.md with a documented provisional default (not silently guessed).

`route_chart_item` returns `Role.CONDITION`, `Role.ACTION`, or `None` (exclude).
"""
from __future__ import annotations

import re

from .events import Role

# --------------------------------------------------------------------------- #
# Category-level defaults. EXCLUDE => not a condition/action/label event.
# --------------------------------------------------------------------------- #
_EXCLUDE = "exclude"

_CATEGORY_ROLE: dict[str, str] = {
    # --- measurements (condition) ---
    "Routine Vital Signs": Role.CONDITION,
    "Hemodynamics": Role.CONDITION,
    "Cardiovascular": Role.CONDITION,
    "Cardiovascular (Pulses)": Role.CONDITION,
    "Cardiovascular (Pacer Data)": Role.CONDITION,  # provisional (FINDINGS Q4)
    "Pulmonary": Role.CONDITION,
    # Respiratory mixes measured values (RR, SpO2, airway pressures -> condition)
    # and ventilator settings (-> action). Default to condition; settings are
    # caught by the setting overrides below before this default (ROLE-1).
    "Respiratory": Role.CONDITION,
    "Neurological": Role.CONDITION,
    "GI/GU": Role.CONDITION,
    "Labs": Role.CONDITION,  # NOTE: duplicates labevents -> dedup deferred (F-2)
    "Toxicology": Role.CONDITION,
    "General": Role.CONDITION,
    "PiCCO": Role.CONDITION,
    "NICOM": Role.CONDITION,
    "Pain/Sedation": Role.CONDITION,  # assessments; meds overridden below
    # --- interventions / settings (action) ---
    "Alarms": Role.ACTION,
    "Treatments": Role.ACTION,
    "Dialysis": Role.ACTION,
    "Restraint/Support Systems": Role.ACTION,
    "Access Lines - Invasive": Role.ACTION,
    "Access Lines - Peripheral": Role.ACTION,
    "Intubation": Role.ACTION,
    "PA Line Insertion": Role.ACTION,
    "CVL Insertion": Role.ACTION,
    "Arterial Line Insertion": Role.ACTION,
    "PICC Line Insertion": Role.ACTION,
    "Bronchoscopy": Role.ACTION,
    "Thoracentesis": Role.ACTION,
    "Paracentesis": Role.ACTION,
    "Lumbar Puncture": Role.ACTION,
    "ECMO": Role.ACTION,
    "Impella": Role.ACTION,
    "IABP": Role.ACTION,
    "Durable VAD": Role.ACTION,
    "Centrimag": Role.ACTION,
    "Tandem Heart": Role.ACTION,
    "Heartware": Role.ACTION,
    "Medications": Role.ACTION,
    "Nutrition - Enteral": Role.ACTION,
    # --- documentation / notes / administrative (exclude from physical stream) ---
    "Care Plans": _EXCLUDE,
    "MD Progress Note": _EXCLUDE,
    "OT Notes": _EXCLUDE,
    "Adm History/FHPA": _EXCLUDE,
    "Family Mtg Note": _EXCLUDE,
    "Pastoral Care Note": _EXCLUDE,
    "Case Management": _EXCLUDE,
    "Generic Proc Note": _EXCLUDE,
    "Swallow Evaluation": _EXCLUDE,
    "Skin - Impairment": _EXCLUDE,
    "Skin - Incisions": _EXCLUDE,
    "Skin - Assessment": _EXCLUDE,
    "ADT": _EXCLUDE,
    "SBNET": _EXCLUDE,
    "RNTriggerNote": _EXCLUDE,
    "Triggers Note": _EXCLUDE,
    "RDOS": _EXCLUDE,
    "OB-GYN": _EXCLUDE,
    # raw inputs to severity scores: documentation, not measurements
    "ApacheII Parameters": _EXCLUDE,
    "ApacheIV Parameters": _EXCLUDE,
    "Scores - APACHE II": _EXCLUDE,  # clinician-derived severity score (label-ish)
    "Scores - APACHE IV": _EXCLUDE,
    "Scores - APACHE IV (2)": _EXCLUDE,
}

# --------------------------------------------------------------------------- #
# Label-level overrides. Checked BEFORE the category default. Order matters:
# the first matching rule wins. Patterns target the high-confidence failure
# (settings & alarm limits) regardless of which category they sit in.
# --------------------------------------------------------------------------- #

# Ventilator / airway SETTINGS that live in 'Respiratory' but are actions.
_RESP_SETTING_LABELS = {
    "Inspired O2 Fraction",
    "PEEP set",
    "Ventilator Type",
    "Ventilator Mode",
    "Apnea Interval",
    "Flow Pattern",
    "Flow Sensitivity",
    "Flow Rate (variable/fixed)",
    "Slope",
    "Humidification",
    "O2 Delivery Device(s)",
    "Inspiratory Time",
    "Inspiratory Ratio",
    "Expiratory Ratio",
    "Tidal Volume (set)",
    "Respiratory Rate (Set)",
}

# Pure metadata inside otherwise-condition categories.
_METADATA_LABELS = {
    "Temperature Site",
    "Pain Assessment Method",
    "Parameters Checked",
    "NBP Alarm Source",
    "ABP Alarm Source",
    "ETT Location",
}

# Med-administration items inside Pain/Sedation -> action.
_PAIN_ACTION_LABELS = {
    "Pain Management",
    "PCA medication",
    "PCA dose",
    "PCA attempt",
    "PCA inject",
    "Daily Wake Up",
    "Daily Wake Up Deferred",
}

# Care goals (not a measured state, not an intervention) -> exclude.
_GOAL_LABELS = {
    "Goal Richmond-RAS Scale",
    "Pain Level Acceptable",
    "Pain Goal",
}

# Alarm / limit -> action. Anchored on 'alarm' / 'desat limit' / the whole word
# 'limit' — but NOT bare 'high'/'low', which appear in fall-risk and other
# measurement labels (ROLE-2). '\blimit\b' is safe: it does not match the
# fall-risk labels ('High risk (>51) Interventions') that motivated ROLE-2.
_ALARM_RE = re.compile(r"\balarm\b|desat limit|\blimit\b", re.IGNORECASE)

# Explicit setting marker: a parenthetical '(Set)' or a trailing ' set'.
_SET_RE = re.compile(r"\(set\)|\bset$", re.IGNORECASE)

# Ventilator settings recurring across labels regardless of the closed allowlist
# (ROLE-1), incl. non-invasive ventilation (BiPap EPAP/IPAP, CPAP): PEEP,
# pressure-support (PSV), inspiratory pressure (Pinsp), FiO2, EPAP/IPAP/CPAP.
_VENT_SETTING_RE = re.compile(
    r"\b(peep|psv|pinsp|pressure support|fio2|inspired o2|epap|ipap|bipap|cpap)\b",
    re.IGNORECASE,
)

# Respiratory drug interventions (nebulizers, metered-dose inhalers) -> action,
# so routing does not silently depend on these sitting in the 'Medications'
# category (some are charted under 'Respiratory').
_RESP_INTERVENTION_RE = re.compile(r"\bneb\b|nebuliz|\bmdi\b|inhaler", re.IGNORECASE)


def route_chart_item(category: object, label: object, param_type: object) -> Role | None:
    """Route one chartevents item to a role, or None to exclude it.

    Precedence: explicit label overrides -> alarm/setting patterns ->
    category default -> param_type fallback.
    """
    cat = "" if category is None else str(category)
    lab = "" if label is None else str(label)
    ptype = "" if param_type is None else str(param_type)

    # 1) explicit label overrides
    if lab in _METADATA_LABELS or lab in _GOAL_LABELS:
        return None
    if lab in _RESP_SETTING_LABELS or lab in _PAIN_ACTION_LABELS:
        return Role.ACTION

    # 2) ventilator settings + resp interventions + alarm/limits + "(Set)" -> action
    if (
        _VENT_SETTING_RE.search(lab)
        or _RESP_INTERVENTION_RE.search(lab)
        or _ALARM_RE.search(lab)
        or _SET_RE.search(lab)
    ):
        return Role.ACTION

    # 3) category default
    mapped = _CATEGORY_ROLE.get(cat)
    if mapped == _EXCLUDE:
        return None
    if isinstance(mapped, Role):
        return mapped

    # 4) unmapped category: numeric => condition, else documentation => exclude
    if ptype in ("Numeric", "Numeric with tag"):
        return Role.CONDITION
    return None
