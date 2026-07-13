"""Descriptive statistics over the role-tagged event stream, for MIMIC-IV demo
and EHRSHOT, to make the two datasets comparable at a glance.

Everything emitted is AGGREGATE (counts, means, medians, distributions) — no raw
patient rows. MIMIC uses the full open-access demo (100 patients). EHRSHOT is
large and access-controlled, so a deterministic `patient_id % K` sample is drawn
in a single streaming pass; the sample size is reported.

Run:
    WMB_MIMIC4_DEMO_DIR=/path/to/mimic4_demo \
    EHRSHOT_CSV=/path/to/EHRSHOT_ASSETS/data/ehrshot.csv \
    python -m mimic_event_stream.descriptive_stats
"""
from __future__ import annotations

import json
import os
import statistics as st
from collections import Counter

import pandas as pd

from .builder import build_stream
from .ehrshot import build_ehrshot_stream
from .events import Event, Role
from .loaders import DemoLoader

try:
    from .code_names import resolve as _resolve_name
except Exception:  # noqa: BLE001 - name resolution is optional enrichment
    def _resolve_name(c: str) -> str:
        return c

_EHRSHOT_COLS = ["patient_id", "start", "code", "value", "unit", "visit_id", "omop_table"]


# --------------------------------------------------------------------------- #
# per-patient summary (dataset-agnostic, computed from a built stream)
# --------------------------------------------------------------------------- #
def _patient_summary(stream: list[Event]) -> dict:
    visits = {e.visit_id for e in stream if e.visit_id is not None}
    roles = Counter(e.role for e in stream)
    times = [e.event_time for e in stream]
    span_days = (max(times) - min(times)).days if len(times) > 1 else 0
    labels = [e for e in stream if e.role is Role.LABEL]
    return {
        "n_events": len(stream),
        "n_visits": len(visits),
        "n_condition": roles.get(Role.CONDITION, 0),
        "n_action": roles.get(Role.ACTION, 0),
        "n_label": roles.get(Role.LABEL, 0),
        "span_days": span_days,
        "label_kinds": Counter(_label_kind(e) for e in labels),
        "label_texts": Counter(e.label_text for e in labels),
    }


def _label_kind(e: Event) -> str:
    """A coarse label kind: MIMIC source table, or EHRSHOT code vocabulary."""
    if "/" in e.code:  # EHRSHOT 'VOCAB/concept_id'
        return e.code.split("/", 1)[0]
    return e.source_table


def _aggregate(summaries: list[dict], cohort: str) -> dict:
    n = len(summaries)
    ev = [s["n_events"] for s in summaries]
    vis = [s["n_visits"] for s in summaries]
    single = [s for s in summaries if s["n_visits"] <= 1]
    multi = [s for s in summaries if s["n_visits"] >= 2]
    roles = Counter()
    kinds = Counter()
    texts = Counter()
    for s in summaries:
        roles["condition"] += s["n_condition"]
        roles["action"] += s["n_action"]
        roles["label"] += s["n_label"]
        kinds.update(s["label_kinds"])
        texts.update(s["label_texts"])
    tot_events = sum(ev)
    return {
        "cohort": cohort,
        "n_patients": n,
        "total_events": tot_events,
        "total_visits": sum(vis),
        "events_per_patient": _dist(ev),
        "visits_per_patient": _dist(vis),
        "pct_single_visit": 100 * len(single) / n if n else 0,
        "pct_multi_visit": 100 * len(multi) / n if n else 0,
        "single_visit_events_mean": st.mean([s["n_events"] for s in single]) if single else 0,
        "multi_visit_events_mean": st.mean([s["n_events"] for s in multi]) if multi else 0,
        "single_visit_events_total": sum(s["n_events"] for s in single),
        "multi_visit_events_total": sum(s["n_events"] for s in multi),
        "events_per_visit": tot_events / sum(vis) if sum(vis) else 0,
        "role_counts": roles,
        "role_pct": {k: 100 * v / sum(roles.values()) for k, v in roles.items()} if sum(roles.values()) else {},
        "labels_per_patient": _dist([s["n_label"] for s in summaries]),
        "median_span_days": st.median([s["span_days"] for s in summaries]) if summaries else 0,
        "max_span_days": max((s["span_days"] for s in summaries), default=0),
        "label_kinds": kinds,
        "top_labels": texts.most_common(10),
        # raw per-patient arrays (counts only) for distribution figures
        "_visits": vis,
        "_spans": [s["span_days"] for s in summaries],
        "_events": ev,
    }


def _dist(xs: list[int]) -> dict:
    if not xs:
        return {"mean": 0, "median": 0, "min": 0, "max": 0}
    return {
        "mean": round(st.mean(xs), 1),
        "median": st.median(xs),
        "min": min(xs),
        "max": max(xs),
    }


# --------------------------------------------------------------------------- #
# dataset drivers
# --------------------------------------------------------------------------- #
def mimic_stats() -> dict:
    ld = DemoLoader(profile=None)
    summaries = [_patient_summary(build_stream(ld, sid)) for sid in ld.subject_ids]
    agg = _aggregate(summaries, "MIMIC-IV demo (full, 100 patients)")
    # ICD version mix straight from the raw label table (not stored on Event).
    dx = ld.diagnoses_icd
    agg["icd_version_mix"] = Counter(dx["icd_version"].dropna().astype(int).tolist())
    return agg


def ehrshot_stats(csv_path: str, k: int = 13, residue: int = 0) -> dict:
    kept: list[pd.DataFrame] = []
    for chunk in pd.read_csv(csv_path, usecols=_EHRSHOT_COLS, chunksize=500_000, low_memory=False):
        kept.append(chunk[chunk["patient_id"] % k == residue])
    rows = pd.concat(kept, ignore_index=True)
    rows["start"] = pd.to_datetime(rows["start"], errors="coerce")
    summaries = [
        _patient_summary(build_ehrshot_stream(g, pid))
        for pid, g in rows.groupby("patient_id")
    ]
    return _aggregate(summaries, f"EHRSHOT (sample: patient_id %% {k} == {residue})")


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _fmt(a: dict) -> str:
    L = [f"### {a['cohort']}", ""]
    L.append(f"- patients: {a['n_patients']:,} | total events: {a['total_events']:,} | total visits: {a['total_visits']:,}")
    ev, vis = a["events_per_patient"], a["visits_per_patient"]
    L.append(f"- events/patient: mean {ev['mean']}, median {ev['median']}, range {ev['min']}-{ev['max']:,}")
    L.append(f"- visits/patient: mean {vis['mean']}, median {vis['median']}, range {vis['min']}-{vis['max']}")
    L.append(f"- events/visit (overall): {a['events_per_visit']:.1f}")
    L.append(f"- single-visit patients: {a['pct_single_visit']:.0f}%  |  multi-visit: {a['pct_multi_visit']:.0f}%")
    L.append(f"- events/patient — single-visit: mean {a['single_visit_events_mean']:.0f}  |  multi-visit: mean {a['multi_visit_events_mean']:.0f}")
    L.append(f"- share of all events — single-visit pts: {100*a['single_visit_events_total']/a['total_events']:.0f}%  |  multi-visit pts: {100*a['multi_visit_events_total']/a['total_events']:.0f}%")
    rp = a["role_pct"]
    L.append(f"- roles: condition {rp.get('condition',0):.1f}% | action {rp.get('action',0):.1f}% | label {rp.get('label',0):.1f}%  (counts {dict(a['role_counts'])})")
    lp = a["labels_per_patient"]
    L.append(f"- labels/patient: mean {lp['mean']}, median {lp['median']}, max {lp['max']}")
    L.append(f"- timeline span/patient (days): median {a['median_span_days']}, max {a['max_span_days']:,}")
    L.append(f"- label kinds: {dict(a['label_kinds'].most_common())}")
    if "icd_version_mix" in a:
        L.append(f"- ICD version mix (diagnoses): {dict(a['icd_version_mix'])}")
    L.append(f"- top labels: {[_resolve_name(t) for t, _ in a['top_labels']]}")
    return "\n".join(L)


def _json_safe(a: dict) -> dict:
    """Aggregate + per-patient count arrays for plotting (no raw clinical rows)."""
    return {
        "cohort": a["cohort"],
        "n_patients": a["n_patients"],
        "total_events": a["total_events"],
        "pct_single_visit": a["pct_single_visit"],
        "role_counts": dict(a["role_counts"]),
        "role_pct": a["role_pct"],
        "label_kinds": dict(a["label_kinds"]),
        "top_labels": [(_resolve_name(t), t, n) for t, n in a["top_labels"]],
        "visits_per_patient": a["_visits"],
        "span_days_per_patient": a["_spans"],
        "events_per_patient": a["_events"],
    }


def main() -> None:
    print("# Descriptive statistics — role-tagged event stream\n")
    bundle: dict[str, dict] = {}
    m = mimic_stats()
    bundle["mimic"] = _json_safe(m)
    print(_fmt(m))
    csv = os.environ.get("EHRSHOT_CSV")
    if csv and os.path.exists(csv):
        e = ehrshot_stats(csv, k=int(os.environ.get("EHRSHOT_SAMPLE_K", "13")))
        bundle["ehrshot"] = _json_safe(e)
        print()
        print(_fmt(e))
    else:
        print("\n(EHRSHOT skipped: set EHRSHOT_CSV to the licensed ehrshot.csv path.)")
    out = os.environ.get("STATS_JSON")
    if out:
        with open(out, "w") as fh:
            json.dump(bundle, fh)
        print(f"\n[stats JSON written to {out}]")


if __name__ == "__main__":
    main()
