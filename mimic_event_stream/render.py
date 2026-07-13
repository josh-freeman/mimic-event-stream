"""Human-readable timeline renderer: time | resolution | role | source | value.

Intended for eyeballing real demo patients. Visit boundaries (admit / discharge)
are printed inline so diagnosis-timing problems are visible at a glance.
"""
from __future__ import annotations

from datetime import datetime

from .builder import Visit, build_stream, visits_for
from .events import Event, Role
from .loaders import DemoLoader

_ROLE_GLYPH = {Role.CONDITION: "C", Role.ACTION: "A", Role.LABEL: "L"}


def _fmt_time(ev: Event) -> str:
    return ev.event_time.strftime("%Y-%m-%d %H:%M")


def _trunc(s: str, n: int) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def render_timeline(
    loader: DemoLoader,
    subject_id: int,
    max_events: int | None = None,
    value_width: int = 60,
) -> str:
    """Render one subject's ordered stream as an aligned text timeline."""
    stream = build_stream(loader, subject_id)
    visits = visits_for(loader, subject_id)
    disch_marks = {
        v.dischtime.replace(second=0, microsecond=0): v
        for v in visits
        if v.dischtime is not None
    }

    lines: list[str] = []
    lines.append(f"=== subject_id={subject_id}  ({len(stream)} events, "
                 f"{len(visits)} visit(s)) ===")
    for v in visits:
        a = v.admittime.strftime("%Y-%m-%d %H:%M") if v.admittime else "?"
        d = v.dischtime.strftime("%Y-%m-%d %H:%M") if v.dischtime else "?"
        lines.append(f"    visit {v.hadm_id}: admit {a}  ->  discharge {d}")
    lines.append("-" * 96)
    lines.append(f"{'time':16} {'res':5} {'r':1} {'source':15} value")
    lines.append("-" * 96)

    shown = stream if max_events is None else stream[:max_events]
    for ev in shown:
        lines.append(
            f"{_fmt_time(ev):16} "
            f"{ev.time_resolution.name[:5].lower():5} "
            f"{_ROLE_GLYPH[ev.role]:1} "
            f"{ev.source_table:15} "
            f"{_trunc(ev.value, value_width)}"
        )
    if max_events is not None and len(stream) > max_events:
        lines.append(f"... (+{len(stream) - max_events} more events)")
    return "\n".join(lines)
