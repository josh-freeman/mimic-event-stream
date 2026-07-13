"""Per-source extractors: map each raw table -> a list of role-tagged Events.

A small registry keeps the table->role mapping auditable and lets the builder
stay agnostic to how many sources exist. Heterogeneous tables (chartevents,
notes) are deliberately routed naively in v1 (everything -> condition) so the
failure surfaces empirically rather than being theorised away.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable

import pandas as pd

from .chart_routing import route_chart_item
from .events import Event, Role, TimeResolution
from .loaders import DemoLoader

# Registry: source name -> extractor(loader, subject_id) -> list[Event]
Extractor = Callable[[DemoLoader, int], list[Event]]
_REGISTRY: dict[str, Extractor] = {}

# How long before dischtime admission-level labels are anchored.
_DISCHARGE_EPSILON = timedelta(minutes=1)


def register(name: str) -> Callable[[Extractor], Extractor]:
    def deco(fn: Extractor) -> Extractor:
        _REGISTRY[name] = fn
        return fn

    return deco


def registered() -> dict[str, Extractor]:
    return dict(_REGISTRY)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _to_minute(ts: pd.Timestamp) -> datetime:
    """Truncate a timestamp to minute precision (storage granularity)."""
    return ts.to_pydatetime().replace(second=0, microsecond=0)


def _anchor_noon(d: pd.Timestamp) -> datetime:
    """Anchor a date-only value at 12:00 (imputed time of day)."""
    return datetime(d.year, d.month, d.day, 12, 0)


def _ival(v: object) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _num_or_text(row: pd.Series) -> str:
    vn = row.get("valuenum")
    if pd.notna(vn):
        uom = row.get("valueuom")
        uom = f" {uom}" if pd.notna(uom) else ""
        return f"{vn}{uom}"
    v = row.get("value")
    return "" if pd.isna(v) else str(v)


def _value_num(row: pd.Series) -> float | None:
    """Numeric value (valuenum) for value-aware dedup; None if non-numeric (F-2/DEDUP-1)."""
    vn = row.get("valuenum")
    if pd.isna(vn):
        return None
    try:
        return float(vn)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# condition extractors
# --------------------------------------------------------------------------- #
@register("labevents")
def labevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    df = loader.labevents
    df = df[(df["subject_id"] == subject_id) & df["charttime"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        name = _lab_name(loader, r["itemid"])
        flag = r.get("flag")
        flag = f" [{flag}]" if pd.notna(flag) else ""
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=None,
                event_time=_to_minute(r["charttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=Role.CONDITION,
                source_table="labevents",
                code=str(r["itemid"]),
                label_text=name,
                value=f"{name}: {_num_or_text(r)}{flag}",
                seq=_ival(r.get("labevent_id")),
                value_num=_value_num(r),
            )
        )
    return out


@register("chartevents")
def chartevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    """ICU charted items, routed per-item (F-1).

    `chartevents` mixes measurements (condition), ventilator/alarm settings and
    interventions (action), and free-text documentation (excluded). Role is
    decided item-by-item via `chart_routing.route_chart_item` using d_items
    metadata; documentation items return None and are dropped from the stream.
    """
    df = loader.chartevents
    df = df[(df["subject_id"] == subject_id) & df["charttime"].notna()]
    items = loader.d_items
    out: list[Event] = []
    for _, r in df.iterrows():
        itemid = r["itemid"]
        meta = _item_meta(items, itemid)
        role = route_chart_item(meta["category"], meta["label"], meta["param_type"])
        if role is None:
            continue  # documentation / administrative — not a physical event
        name = meta["label"]
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=_opt_int(r.get("stay_id")),
                event_time=_to_minute(r["charttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=role,
                source_table="chartevents",
                code=str(itemid),
                label_text=name,
                value=f"{name}: {_num_or_text(r)}",
                seq=int(r.name),
                value_num=_value_num(r),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# action extractors
# --------------------------------------------------------------------------- #
@register("prescriptions")
def prescriptions(loader: DemoLoader, subject_id: int) -> list[Event]:
    df = loader.prescriptions
    df = df[(df["subject_id"] == subject_id) & df["starttime"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        drug = str(r.get("drug", "")).strip()
        dose = r.get("dose_val_rx")
        unit = r.get("dose_unit_rx")
        dose_s = f" {dose} {unit}" if pd.notna(dose) else ""
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=None,
                event_time=_to_minute(r["starttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=Role.ACTION,
                source_table="prescriptions",
                code=str(r.get("gsn", "")),
                label_text=drug,
                value=f"Rx {drug}{dose_s}",
                seq=int(r.name),
            )
        )
    return out


@register("inputevents")
def inputevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    """ICU inputs (fluids, vasopressors, meds) -> action events.

    Additive (cohort C2/C3): carries the infusion `rate`/`rateuom` and
    `patientweight` in `extra`, and the numeric `amount` in `value_num`, so a
    norepinephrine-equivalent dose (mcg/kg/min) is derivable downstream. The
    rendered `value` string is unchanged from v1 (no leakage/format change).
    """
    df = loader.inputevents
    df = df[(df["subject_id"] == subject_id) & df["starttime"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        name = _item_name(loader, r["itemid"])
        amt = r.get("amount")
        uom = r.get("amountuom")
        amt_s = f" {amt} {uom}" if pd.notna(amt) else ""
        rate = r.get("rate")
        extra: dict[str, object] = {}
        if pd.notna(rate):
            extra["rate"] = float(rate)
            ru = r.get("rateuom")
            if pd.notna(ru):
                extra["rateuom"] = str(ru)
        pw = r.get("patientweight")
        if pd.notna(pw):
            extra["patientweight"] = float(pw)
        oc = r.get("ordercategoryname")
        if pd.notna(oc):
            extra["ordercategoryname"] = str(oc)
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=_opt_int(r.get("stay_id")),
                event_time=_to_minute(r["starttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=Role.ACTION,
                source_table="inputevents",
                code=str(r["itemid"]),
                label_text=name,
                value=f"Input {name}{amt_s}",
                seq=int(r.name),
                extra=extra or None,
                value_num=float(amt) if pd.notna(amt) else None,
            )
        )
    return out


@register("outputevents")
def outputevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    """ICU outputs (urine output, drains) -> condition events (observed state).

    Additive (cohort C1): the KDIGO urine-output criterion needs timestamped UO
    volumes (`icu/outputevents`, itemids 226559 Foley, 226560 Void, ...). Urine
    output is an observation of the patient's state -> CONDITION role.
    """
    df = loader.outputevents
    df = df[(df["subject_id"] == subject_id) & df["charttime"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        name = _item_name(loader, r["itemid"])
        val = r.get("value")
        uom = r.get("valueuom")
        uom_s = f" {uom}" if pd.notna(uom) else ""
        vnum = None
        if pd.notna(val):
            try:
                vnum = float(val)
            except (TypeError, ValueError):
                vnum = None
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=_opt_int(r.get("stay_id")),
                event_time=_to_minute(r["charttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=Role.CONDITION,
                source_table="outputevents",
                code=str(r["itemid"]),
                label_text=name,
                value=f"{name}: {val}{uom_s}" if pd.notna(val) else name,
                seq=int(r.name),
                value_num=vnum,
            )
        )
    return out


@register("microbiologyevents")
def microbiologyevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    """Culture-sampling events -> action (a diagnostic culture was obtained).

    Additive (cohort C2/C3, Sepsis-3): Seymour 2016 operationalizes suspected
    infection as a culture order co-occurring with antibiotics. We emit ONE event
    per specimen at its sampling time (`charttime`, else date-only `chartdate` at
    noon), tagged ACTION. To avoid leakage we render only the specimen type — NOT
    the organism/susceptibility result, which resolves later (`storetime`).
    Rows are per antibiotic tested; we de-duplicate to one event per specimen.
    """
    df = loader.microbiologyevents
    df = df[df["subject_id"] == subject_id]
    if df.empty:
        return []
    seen: set[int] = set()
    out: list[Event] = []
    for _, r in df.iterrows():
        spec_id = r.get("micro_specimen_id")
        key = _ival(spec_id)
        if key in seen:
            continue
        seen.add(key)
        ct = r.get("charttime")
        if pd.notna(ct):
            when, res, imputed = _to_minute(ct), TimeResolution.MINUTE, False
        else:
            cd = r.get("chartdate")
            if pd.isna(cd):
                continue
            when, res, imputed = _anchor_noon(cd), TimeResolution.DAY, True
        spec = r.get("spec_type_desc")
        spec_s = str(spec) if pd.notna(spec) else "specimen"
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=None,
                event_time=when,
                time_resolution=res,
                time_imputed=imputed,
                role=Role.ACTION,
                source_table="microbiologyevents",
                code=str(_ival(r.get("spec_itemid"))),
                label_text=f"Culture: {spec_s}",
                value=f"Culture obtained ({spec_s})",
                seq=key,
            )
        )
    return out


@register("procedureevents")
def procedureevents(loader: DemoLoader, subject_id: int) -> list[Event]:
    df = loader.procedureevents
    df = df[(df["subject_id"] == subject_id) & df["starttime"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        name = _item_name(loader, r["itemid"])
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=_opt_int(r.get("stay_id")),
                event_time=_to_minute(r["starttime"]),
                time_resolution=TimeResolution.MINUTE,
                time_imputed=False,
                role=Role.ACTION,
                source_table="procedureevents",
                code=str(r["itemid"]),
                label_text=name,
                value=f"Procedure {name}",
                seq=int(r.name),
            )
        )
    return out


@register("procedures_icd")
def procedures_icd(loader: DemoLoader, subject_id: int) -> list[Event]:
    """ICD procedures: date-only (chartdate). Anchored at noon, day resolution."""
    df = loader.procedures_icd
    df = df[(df["subject_id"] == subject_id) & df["chartdate"].notna()]
    out: list[Event] = []
    for _, r in df.iterrows():
        title = _icd_proc_title(loader, r["icd_code"], r["icd_version"])
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(r.get("hadm_id")),
                stay_id=None,
                event_time=_anchor_noon(r["chartdate"]),
                time_resolution=TimeResolution.DAY,
                time_imputed=True,
                role=Role.ACTION,
                source_table="procedures_icd",
                code=str(r["icd_code"]),
                label_text=title,
                value=f"ICD-proc {r['icd_code']}: {title}",
                seq=_ival(r.get("seq_num")),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# label extractors (admission-level, untimestamped)
# --------------------------------------------------------------------------- #
@register("diagnoses_icd")
def diagnoses_icd(loader: DemoLoader, subject_id: int) -> list[Event]:
    """Discharge-coded diagnoses. v1: anchored at dischtime - epsilon,
    resolution=admission, ordered among themselves by seq_num (billing priority)."""
    df = loader.diagnoses_icd
    df = df[df["subject_id"] == subject_id]
    adm = loader.admissions.set_index("hadm_id")
    out: list[Event] = []
    for _, r in df.iterrows():
        hadm = r["hadm_id"]
        disch = adm["dischtime"].get(hadm) if hadm in adm.index else None
        if disch is None or pd.isna(disch):
            continue
        title = _icd_diag_title(loader, r["icd_code"], r["icd_version"])
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(hadm),
                stay_id=None,
                event_time=_to_minute(disch) - _DISCHARGE_EPSILON,
                time_resolution=TimeResolution.ADMISSION,
                time_imputed=True,
                role=Role.LABEL,
                source_table="diagnoses_icd",
                code=str(r["icd_code"]),
                label_text=title,
                value=f"Dx {r['icd_code']}: {title}",
                seq=_ival(r.get("seq_num")),
            )
        )
    return out


@register("drgcodes")
def drgcodes(loader: DemoLoader, subject_id: int) -> list[Event]:
    df = loader.drgcodes
    df = df[df["subject_id"] == subject_id]
    adm = loader.admissions.set_index("hadm_id")
    out: list[Event] = []
    for _, r in df.iterrows():
        hadm = r["hadm_id"]
        disch = adm["dischtime"].get(hadm) if hadm in adm.index else None
        if disch is None or pd.isna(disch):
            continue
        desc = str(r.get("description", "")).strip()
        out.append(
            Event(
                subject_id=subject_id,
                visit_id=_opt_int(hadm),
                stay_id=None,
                event_time=_to_minute(disch) - _DISCHARGE_EPSILON,
                time_resolution=TimeResolution.ADMISSION,
                time_imputed=True,
                role=Role.LABEL,
                source_table="drgcodes",
                code=str(r.get("drg_code", "")),
                label_text=desc,
                value=f"DRG {r.get('drg_code', '')}: {desc}",
                seq=int(r.name),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# name lookups (best-effort, never raise)
# --------------------------------------------------------------------------- #
def _opt_int(v: object) -> int | None:
    return None if pd.isna(v) else int(v)


def _lab_name(loader: DemoLoader, itemid: object) -> str:
    try:
        return str(loader.d_labitems.loc[int(itemid), "label"])
    except (KeyError, ValueError, TypeError):
        return f"item:{itemid}"


def _item_name(loader: DemoLoader, itemid: object) -> str:
    try:
        return str(loader.d_items.loc[int(itemid), "label"])
    except (KeyError, ValueError, TypeError):
        return f"item:{itemid}"


def _item_meta(items: pd.DataFrame, itemid: object) -> dict[str, object]:
    """label / category / param_type for an itemid, robust to missing rows."""
    try:
        row = items.loc[int(itemid)]
    except (KeyError, ValueError, TypeError):
        return {"label": f"item:{itemid}", "category": None, "param_type": None}
    return {
        "label": str(row.get("label", f"item:{itemid}")),
        "category": row.get("category"),
        "param_type": row.get("param_type"),
    }


def _icd_diag_title(loader: DemoLoader, code: object, version: object) -> str:
    try:
        return str(loader.d_icd_diag.loc[(str(code), int(version)), "long_title"])
    except (KeyError, ValueError, TypeError):
        return str(code)


def _icd_proc_title(loader: DemoLoader, code: object, version: object) -> str:
    try:
        return str(loader.d_icd_proc.loc[(str(code), int(version)), "long_title"])
    except (KeyError, ValueError, TypeError):
        return str(code)
