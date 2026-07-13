"""Verbose, deterministic vignette rendering for the bulk QAs.

Format fixes (session prompts): roles are spelled out — `[Action]`, `[Condition]`,
`[Label]` — never bare `[A, C, L]`; each event line is verbose (metric name, value +
unit, and time). No LLM: this is a pure string template. The rendered value already
carries the name + unit + flag from the extractor, so we prefix role + ISO time.
"""
from __future__ import annotations

from mimic_event_stream.events import Event, Role

ROLE_WORD: dict[Role, str] = {
    Role.CONDITION: "Condition",
    Role.ACTION: "Action",
    Role.LABEL: "Label",
}


def render_event(ev: Event) -> str:
    """One verbose timeline line: ``[Condition] 2150-04-12 08:30 — Creatinine: 2.4 mg/dL``."""
    when = ev.event_time.strftime("%Y-%m-%d %H:%M")
    res = ev.time_resolution.name.lower()
    value = (ev.value or ev.label_text or ev.code or "").replace("\n", " ").strip()
    return f"[{ROLE_WORD[ev.role]}] {when} ({res}) — {value}"


def render_history(history: list[Event], max_events: int = 40) -> str:
    """Render events (already ≤ t0) as the vignette body, newest `max_events` kept.

    Truncation keeps the most recent events (closest to the decision point) and
    notes how many earlier events were elided, so the vignette stays bounded and the
    prompt length is stable across patients.
    """
    n = len(history)
    shown = history if n <= max_events else history[n - max_events:]
    lines: list[str] = []
    if n > max_events:
        lines.append(f"(… {n - max_events} earlier events omitted …)")
    lines.extend(render_event(e) for e in shown)
    return "\n".join(lines)


def vignette(history: list[Event], max_events: int = 40) -> str:
    """Full vignette: a fixed preamble + the role-tagged timeline up to t0."""
    body = render_history(history, max_events=max_events)
    return (
        "Role-tagged clinical event timeline for one patient, in causal order up to "
        "the decision point (each line: [Role] time (resolution) — metric: value unit):\n"
        + body
    )
