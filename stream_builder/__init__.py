"""Role-tagged patient event-stream builder (Abugoot world model).

Converts per-table records into ONE causally-ordered stream of Events, each
tagged condition | action | label. Two sources are supported with the SAME Event
model and leakage semantics: MIMIC-IV (`build_stream`) and EHRSHOT/OMOP flat
timelines (`build_ehrshot_stream`). See decision_rules.md for the spec.
"""
from __future__ import annotations

from .builder import Visit, build_stream, visits_for
from .ehrshot import build_ehrshot_stream, load_ehrshot_patient, route_omop_event
from .events import Event, Role, TimeResolution, order_stream, sort_key
from .extractors import register, registered
from .loaders import DemoLoader
from .render import render_timeline

__all__ = [
    "Event",
    "Role",
    "TimeResolution",
    "order_stream",
    "sort_key",
    "DemoLoader",
    "build_stream",
    "visits_for",
    "Visit",
    "build_ehrshot_stream",
    "load_ehrshot_patient",
    "route_omop_event",
    "register",
    "registered",
    "render_timeline",
]
