"""EHRSHOT (OMOP flat-timeline) -> role-tagged event stream.

EHRSHOT already ships as one flat event table per patient — exactly the shape the
MIMIC builder works hard to assemble:

    patient_id, start, end, code='VOCAB/concept_id', value, unit, visit_id, omop_table

So integration reuses the same `Event` model, `Role`/`TimeResolution` enums, and
deterministic `sort_key`. Only two things differ from MIMIC:

1. Role comes from the OMOP DOMAIN (`omop_table`), not a MIMIC table name:
   measurement/observation -> condition, drug/procedure/device -> action,
   condition_occurrence -> label (a recorded diagnosis is a clinician inference,
   exactly like MIMIC `diagnoses_icd`). visits / person / notes / death are
   structural or out-of-scope and excluded from the physical stream.

2. Diagnoses carry a REAL (if often date-only) timestamp, unlike MIMIC's
   untimestamped `diagnoses_icd`. We therefore do NOT re-anchor labels to an
   admission boundary (EHRSHOT visits are frequently outpatient and there is no
   discharge anchor). Causal validity rests on the recorded timestamps + the
   role tie-break (condition < action < label at an equal time) + the benchmark's
   own `prediction_time` cutoff applied at training/eval time.

Vocabulary note: codes stay in native OMOP form (`LOINC/...`, `SNOMED/...`). A
shared MIMIC<->OMOP code space (for one model over both datasets) is a separate
ETL concern and intentionally NOT done here.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from .events import Event, Role, order_stream

# OMOP domain (omop_table) -> role. Absent / structural domains -> excluded.
# `observation` is deliberately NOT here — it is heterogeneous and routed
# concept-by-concept via _route_observation (the EHRSHOT analogue of F-1).
_OMOP_ROLE: dict[str, Role] = {
    "measurement": Role.CONDITION,        # labs, vitals
    "drug_exposure": Role.ACTION,
    "procedure_occurrence": Role.ACTION,
    "device_exposure": Role.ACTION,
    "condition_occurrence": Role.LABEL,   # recorded diagnosis = clinician inference
}
# Structural / non-physical / out-of-scope rows: not part of the event stream.
_OMOP_EXCLUDE: frozenset[str] = frozenset(
    {"visit_occurrence", "visit_detail", "person", "note", "death"}
)

# Curated concept -> role overrides for the `observation` domain, keyed by the
# full 'VOCAB/concept_id' string. A value of None means "force EXCLUDE". These
# are the vetted corrections from the full-data concept classification (803
# concepts; see ehrshot_observation_classified.csv) — fixes the cases the blunt
# value-presence rule gets wrong:
#   - clinician inferences with no numeric value -> LABEL (value-presence would
#     wrongly exclude them);
#   - numeric SOCIAL-HISTORY concepts -> EXCLUDE (value-presence would wrongly
#     tag a smoking pack/day count as a predicted biological condition).
# Only HIGH-confidence, current-schema-expressible calls are encoded here; the
# 545 `context` concepts await the proposed `context` role (see FINDINGS).
_OBSERVATION_OVERRIDES: dict[str, Role | None] = {
    # clinician inferences (valueless) -> label, not dropped
    "LOINC/29742-4": Role.LABEL,    # Postoperative diagnosis (recorded inference)
    "SNOMED/62014003": Role.LABEL,  # Adverse reaction to drug (causal attribution)
    # numeric but social-history / functional status -> exclude (NOT a measured
    # biological condition); recover under a future `context` role
    "LOINC/8663-7": None,           # Cigarettes smoked current (pack/day)
    "LOINC/67741-9": None,          # Smoking tobacco use duration
    "SNOMED/249194006": None,       # Functional / mobility status finding
}


def _route_observation(code: object, value_num: float | None = None) -> Role | None:
    """Role for an OMOP `observation` row — the EHRSHOT analogue of chartevents F-1.

    The `observation` domain is overwhelmingly heterogeneous: a full-data scan
    found only **6 of 803** distinct observation concepts carry a numeric value;
    the other 797 are bare coded findings / status (tobacco & alcohol social
    history, "history of …", etc.). So we route **empirically by value-presence**,
    exactly as F-1 used `d_items.param_type`:
      - a numeric value  -> CONDITION (a measured biological quantity), while
      - no numeric value -> EXCLUDED (a status/finding, NOT a measured state —
        tagging it condition is the F-1 trap, e.g. "smoking status" as biology).
    A clinician-curated override in ``_OBSERVATION_OVERRIDES`` takes precedence
    over both (e.g. to promote a social/context concept, or mark an
    inference-like observation as a label).
    """
    if code is not None and str(code) in _OBSERVATION_OVERRIDES:
        return _OBSERVATION_OVERRIDES[str(code)]
    return Role.CONDITION if value_num is not None else None


def route_omop_event(
    omop_table: object, code: object = None, value_num: float | None = None
) -> Role | None:
    """Route one EHRSHOT row to a role, or None to exclude it.

    Role is decided by the OMOP domain. `observation` is routed by value-presence
    (`_route_observation`). Unknown / structural domains return None (excluded)
    rather than being silently defaulted to a physical role.
    """
    table = "" if omop_table is None else str(omop_table)
    if table in _OMOP_EXCLUDE:
        return None
    if table == "observation":
        return _route_observation(code, value_num)
    return _OMOP_ROLE.get(table)


def _value_num(value: object) -> float | None:
    """Numeric value if the OMOP `value` is numeric, else None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_value(raw_val: object) -> str:
    """Render a value for display: whole numbers without a trailing '.0' (pandas
    coerces numeric columns to float64), other numerics via %g, and genuine
    non-numeric strings as-is. Consistent with value_num."""
    num = _value_num(raw_val)
    if num is not None:
        return str(int(num)) if num == int(num) else ("%g" % num)
    if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
        return ""
    return str(raw_val).strip()


def _resolve_time(ts: pd.Timestamp) -> tuple[datetime, bool, bool]:
    """Return (event_time, is_date_only, imputed).

    OMOP EHR timestamps are frequently date-only (midnight) for conditions and
    procedures. A midnight timestamp is treated as DAY resolution and anchored at
    noon (imputed), mirroring MIMIC's date-only handling; any non-midnight time is
    minute-precise and trusted.
    """
    dt = ts.to_pydatetime()
    if (dt.hour, dt.minute, dt.second, dt.microsecond) == (0, 0, 0, 0):
        return datetime(dt.year, dt.month, dt.day, 12, 0), True, True
    return dt.replace(second=0, microsecond=0), False, False


def ehrshot_events(rows: pd.DataFrame, patient_id: int) -> list[Event]:
    """Map one patient's EHRSHOT rows to role-tagged Events (unordered)."""
    from .events import TimeResolution

    df = rows[(rows["patient_id"] == patient_id) & rows["start"].notna()]
    out: list[Event] = []
    for seq, (_, r) in enumerate(df.iterrows()):
        raw_val = r.get("value")
        value_num = _value_num(raw_val)
        role = route_omop_event(r.get("omop_table"), r.get("code"), value_num)
        if role is None:
            continue
        event_time, is_day, imputed = _resolve_time(pd.Timestamp(r["start"]))
        resolution = TimeResolution.DAY if is_day else TimeResolution.MINUTE
        code = "" if r.get("code") is None else str(r.get("code"))
        # A value-routed observation is still provisional until its concept is
        # vetted (some numeric observations are clinician-derived scores — Q4);
        # a curated override is treated as confirmed (no flag).
        extra = None
        if str(r.get("omop_table")) == "observation" and code not in _OBSERVATION_OVERRIDES:
            extra = {"obs_provisional": True}
        val_s = _render_value(raw_val)
        unit = r.get("unit")
        unit_s = f" {unit}" if (unit is not None and not (isinstance(unit, float) and pd.isna(unit)) and str(unit)) else ""
        out.append(
            Event(
                subject_id=int(patient_id),
                visit_id=_opt_int(r.get("visit_id")),
                stay_id=None,
                event_time=event_time,
                time_resolution=resolution,
                time_imputed=imputed,
                role=role,
                source_table=str(r.get("omop_table")),
                code=code,
                label_text=code,
                value=f"{code}: {val_s}{unit_s}".rstrip(": ").strip() or code,
                seq=seq,
                value_num=value_num,
                extra=extra,
            )
        )
    return out


def build_ehrshot_stream(rows: pd.DataFrame, patient_id: int) -> list[Event]:
    """Return the ordered, role-tagged event stream for one EHRSHOT patient.

    Unlike the MIMIC builder there is no orphan re-link or label re-anchor:
    EHRSHOT events already carry real timestamps and visit ids, so causal order
    comes directly from `order_stream` (the role tie-break still places a recorded
    diagnosis after a same-timestamp measurement).
    """
    return order_stream(ehrshot_events(rows, patient_id))


def load_ehrshot_patient(
    csv_path: str, patient_id: int, chunksize: int = 500_000
) -> pd.DataFrame:
    """Return one patient's rows from the EHRSHOT flat CSV.

    The real `EHRSHOT_ASSETS/data/ehrshot.csv` is ~41M rows, so it is read in
    chunks and filtered by `patient_id` — the whole file is never held in memory.
    Expected columns: patient_id, start, end, code, value, unit, visit_id,
    omop_table. (EHRSHOT data is access-controlled; pass a licensed path.)
    """
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        hit = chunk[chunk["patient_id"] == patient_id]
        if len(hit):
            frames.append(hit)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _opt_int(v: object) -> int | None:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
