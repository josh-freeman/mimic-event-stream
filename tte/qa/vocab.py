"""Canonical action / test *classes* for the bulk next-event QAs.

A raw stream `Event` is high-cardinality (thousands of distinct drugs/labs). An MCQ
needs a *bounded, comparable* option: the **class** of an action/test, name-level,
with the specific dose/value stripped (the value stays in the vignette, never in an
option, so it cannot hint the answer). Every mapping here is deterministic.

Roles (mimic_event_stream.events.Role): the *answer* space for the action task is the
ACTION-role events from the intervention tables; for the test task it is the
CONDITION-role measurement events (labs/vitals). Both tasks share this module so
Sessions 1 and 2 stay one coherent artifact.
"""
from __future__ import annotations

import re

from mimic_event_stream.events import Event, Role

# Action-role source tables that constitute a real *ordered intervention*. (A
# CONDITION-role output like urine volume is not an action; a LABEL diagnosis is a
# post-hoc inference, never a decision-point answer.)
ACTION_SOURCES: frozenset[str] = frozenset(
    {"prescriptions", "inputevents", "procedureevents", "microbiologyevents",
     "procedures_icd", "drug_exposure", "procedure_occurrence", "device_exposure"}
)
# Condition-role measurement tables that constitute a *diagnostic test / lab*.
TEST_SOURCES: frozenset[str] = frozenset(
    {"labevents", "chartevents", "measurement", "observation"}
)

# The null option — ALWAYS the last letter (CONVENTIONS / session prompts).
NULL_ACTION: tuple[str, str] = ("no_action", "No action now / continue current management")
NULL_TEST: tuple[str, str] = ("no_test", "No test indicated now")

# Human-readable verb per action source (name-level option text).
_ACTION_VERB: dict[str, str] = {
    "prescriptions": "Administer medication",
    "inputevents": "Start infusion / input",
    "procedureevents": "Perform procedure",
    "microbiologyevents": "Obtain culture",
    "procedures_icd": "Perform coded procedure",
    "drug_exposure": "Administer medication",
    "procedure_occurrence": "Perform procedure",
    "device_exposure": "Apply device",
}

_WS = re.compile(r"\s+")
_DOSE = re.compile(r"\b\d+(?:\.\d+)?\b")


def _norm(text: str) -> str:
    """Lowercase, drop bare dose numbers, collapse whitespace → a stable class key."""
    t = _DOSE.sub("", str(text).lower())
    t = t.replace("culture:", "").strip()
    return _WS.sub(" ", t).strip(" :,-")


def action_class(ev: Event) -> tuple[str, str] | None:
    """(class_key, option_display) for an action event, or None if not an action.

    class_key = ``<source>:<normalized name>`` (bounded, dose-free). option_display
    is a verbose, value-free instruction shown as an MCQ option.
    """
    if ev.role is not Role.ACTION or ev.source_table not in ACTION_SOURCES:
        return None
    name = _class_name(ev)
    if not name:
        return None
    key = f"{ev.source_table}:{_norm(name)}"
    verb = _ACTION_VERB.get(ev.source_table, "Perform action")
    return key, f"{verb}: {name}"


def test_class(ev: Event) -> tuple[str, str] | None:
    """(class_key, option_display) for a diagnostic-test/measurement event, else None."""
    if ev.role is not Role.CONDITION or ev.source_table not in TEST_SOURCES:
        return None
    name = _class_name(ev)
    if not name:
        return None
    key = f"{ev.source_table}:{_norm(name)}"
    return key, f"Order test: {name}"


def _class_name(ev: Event) -> str:
    """Best human name for an event's class: label_text, else the value head."""
    name = (ev.label_text or "").strip()
    if name and not name.lower().startswith("item:"):
        return name
    # EHRSHOT label_text is the bare code; fall back to it. Else the value string.
    head = (ev.value or "").split(":")[0].strip()
    return name or head


def is_action_event(ev: Event) -> bool:
    return action_class(ev) is not None


def is_test_event(ev: Event) -> bool:
    return test_class(ev) is not None
