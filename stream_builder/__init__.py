"""Role-tagged patient event-stream builder for MIMIC (Abugoot world model).

Converts per-table MIMIC records into ONE causally-ordered stream of Events,
each tagged condition | action | label. See decision_rules.md for the spec.
"""
from __future__ import annotations

from .builder import Visit, build_stream, visits_for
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
    "register",
    "registered",
    "render_timeline",
]
