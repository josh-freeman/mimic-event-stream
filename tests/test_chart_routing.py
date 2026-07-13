"""Oracle unit tests for chartevents item-level role routing (F-1 / ROLE-*).

Covers the regression where ventilator settings outside a closed allowlist fell
through to CONDITION (ROLE-1) and where a bare 'high'/'low'/'set' anywhere in a
label forced ACTION (ROLE-2). No demo data required.
"""
from __future__ import annotations

import pytest

from mimic_event_stream.chart_routing import route_chart_item
from mimic_event_stream.events import Role


# --------------------------------------------------------------------------- #
# ROLE-1: ventilator settings in 'Respiratory' must be ACTION, not CONDITION,
# while measured respiratory values stay CONDITION.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label,expected",
    [
        ("PEEP", Role.ACTION),            # setting (not in the old allowlist)
        ("PSV Level", Role.ACTION),       # pressure-support setting
        ("Pinsp", Role.ACTION),           # inspiratory pressure setting
        ("Inspired O2 Fraction", Role.ACTION),  # FiO2 setting
        ("Respiratory Rate (Set)", Role.ACTION),  # explicit (Set)
        ("Respiratory Rate", Role.CONDITION),     # measured vital
        ("O2 saturation pulseoxymetry", Role.CONDITION),  # SpO2 measurement
        ("Mean Airway Pressure", Role.CONDITION),         # measured
    ],
)
def test_respiratory_settings_vs_measurements(label, expected):
    assert route_chart_item("Respiratory", label, "Numeric") is expected


# --------------------------------------------------------------------------- #
# ROLE-2: bare high/low/set must not blanket-route to ACTION; alarms still do.
# --------------------------------------------------------------------------- #
def test_fall_risk_label_with_high_is_not_action():
    """'High risk (>51) Interventions' is a fall-risk assessment, not an action.

    Regression for ROLE-2: the alarm/limit regex matched bare 'high'/'low'.
    """
    assert route_chart_item("Risk Assessment", "High risk (>51) Interventions", "Numeric") is not Role.ACTION
    assert route_chart_item("Risk Assessment", "Low risk (5-15) Interventions", "Numeric") is not Role.ACTION


def test_alarm_limits_still_route_to_action():
    assert route_chart_item("Alarms", "Heart Rate Alarm - High", "Numeric") is Role.ACTION
    assert route_chart_item("Alarms", "O2 Saturation Pulseoxymetry Alarm - Low", "Numeric") is Role.ACTION


# --------------------------------------------------------------------------- #
# ROLE-1 (NIV / limits / nebulizers): regressions caught by the verification pass
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "label",
    ["BiPap EPAP", "BiPap IPAP", "EPAP", "IPAP", "CPAP"],
)
def test_niv_settings_route_to_action(label):
    """Non-invasive ventilation settings are interventions, not measured state."""
    assert route_chart_item("Respiratory", label, "Numeric") is Role.ACTION


def test_ventilator_limit_routes_to_action():
    """A 'Limit' in Respiratory is a vent alarm limit -> action (the \\blimit\\b
    token must survive; it does not match fall-risk 'High risk' labels)."""
    assert route_chart_item("Respiratory", "High Pressure Limit", "Numeric") is Role.ACTION
    assert route_chart_item("Respiratory", "Low Minute Volume Limit", "Numeric") is Role.ACTION


def test_respiratory_nebulizer_is_an_intervention():
    """A nebulizer/MDI charted under Respiratory is a drug intervention -> action,
    not silently dependent on the 'Medications' category."""
    assert route_chart_item("Respiratory", "Albuterol Neb", "Text") is Role.ACTION
    assert route_chart_item("Respiratory", "MDI puff", "Text") is Role.ACTION
