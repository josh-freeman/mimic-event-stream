"""EHRSHOT out-of-distribution generic test-recommendation track (Task 1 only).

EHRSHOT is OMOP-flat, outpatient-/longitudinal-heavy, and lacks ICU granularity —
so it runs ONLY the generic "which lab resolves next?" observed track (Task 1
spec: EHRSHOT is the OOD generalization set; do not attempt ICU cohorts on it).

The real `ehrshot.csv` is ~41M rows and access-controlled. We do ONE bounded pass,
keep the first `n_patients` distinct patients' measurement rows, cache them under
the gitignored `recommendation_qa/data/`, and build observed next-measurement items. LOINC codes
are mapped to the shared generic test vocabulary so options line up with MIMIC.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .task1_test_recommendation import build_test_reco_qa

logger = logging.getLogger(__name__)

# LOINC (EHRSHOT measurement codes look like "LOINC/2160-0") → generic test key.
# Keys must exist in test_vocab COHORT_TESTS["generic"] so options align with MIMIC.
_LOINC_TO_KEY: dict[str, str] = {
    "2160-0": "creatinine", "38483-4": "creatinine",
    "2823-3": "potassium", "6298-4": "potassium",
    "2524-7": "lactate", "32693-4": "lactate", "2532-0": "lactate",
    "3094-0": "bun", "6299-2": "bun",
    "4544-3": "hematocrit", "20570-8": "hematocrit",
    "2951-2": "sodium", "2947-0": "sodium",
    "2345-7": "glucose", "2339-0": "glucose",
    "718-7": "hemoglobin", "20509-6": "hemoglobin",
    "6690-2": "wbc", "26464-8": "wbc",
    "777-3": "platelet", "26515-7": "platelet",
    "2075-0": "chloride",
    "17861-6": "calcium", "49765-1": "calcium",
    "1920-8": "ast", "30239-8": "ast",
    "1742-6": "alt",
    "1975-2": "bilirubin", "1968-7": "bilirubin",
}


def _loinc_key(code: object) -> str | None:
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return None
    s = str(code)
    suffix = s.split("/", 1)[1] if "/" in s else s
    return _LOINC_TO_KEY.get(suffix)


def _load_or_build_cache(csv_path: str | None, cache_path: Path, n_patients: int) -> pd.DataFrame:
    """Return cached measurement rows, or do one bounded CSV pass and cache them."""
    if cache_path.exists():
        try:
            return pd.read_json(cache_path, lines=True)
        except ValueError:
            logger.warning("EHRSHOT cache unreadable; rebuilding")
    if not csv_path or not Path(csv_path).exists():
        return pd.DataFrame()
    logger.info("EHRSHOT: one bounded pass over %s (first %d patients)…", csv_path, n_patients)
    kept: list[pd.DataFrame] = []
    patients: set = set()
    for chunk in pd.read_csv(csv_path, chunksize=500_000, low_memory=False):
        meas = chunk[chunk.get("omop_table").astype(str) == "measurement"] if "omop_table" in chunk else chunk
        if meas.empty:
            continue
        for pid, grp in meas.groupby("patient_id"):
            if pid not in patients and len(patients) >= n_patients:
                continue
            patients.add(pid)
            kept.append(grp[["patient_id", "start", "code", "value", "unit"]])
        if len(patients) >= n_patients:
            break
    df = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
    if not df.empty:
        with cache_path.open("w") as f:
            for _, r in df.iterrows():
                f.write(json.dumps({k: (None if pd.isna(r[k]) else r[k]) for k in df.columns}) + "\n")
        logger.info("EHRSHOT: cached %d measurement rows for %d patients", len(df), len(patients))
    return df


def build_ehrshot_generic_items(
    csv_path: str | None, cache_path: Path, n_patients: int = 8
) -> list[dict]:
    """Observed generic next-measurement Task-1 items on EHRSHOT (dataset=ehrshot)."""
    df = _load_or_build_cache(csv_path, cache_path, n_patients)
    if df.empty:
        return []
    df = df.copy()
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df = df[df["start"].notna()]
    df["key"] = df["code"].map(_loinc_key)
    items: list[dict] = []
    seq = 0
    for pid, grp in df.groupby("patient_id"):
        grp = grp.sort_values("start")
        mapped = grp[grp["key"].notna()]
        if len(mapped) < 2:
            continue
        # t0 = time of the first mapped measurement; correct = the NEXT mapped one.
        t0 = mapped.iloc[0]["start"]
        nxt = mapped.iloc[1]
        seq += 1
        cid = f"ehr_{seq:04d}"
        hist = grp[grp["start"] <= t0].tail(12)
        lines = "\n".join(f"[C] {r['code']}: {r['value']}" for _, r in hist.iterrows())
        vig = (
            "Longitudinal outpatient/OMOP record (EHRSHOT, OOD). "
            "Which lab resolves next?\nTimeline (<= decision point):\n" + (lines or "(none)")
        )
        items.append(build_test_reco_qa(
            case_id=cid, cohort="generic", dataset="ehrshot", regime="observed",
            correct_key=str(nxt["key"]), vignette=vig,
            key_data_points=[f"next_code={nxt['code']}"], t0=t0.to_pydatetime(),
            source_event_ids=[str(nxt["code"])], observed_source="stream:next_event (EHRSHOT OOD)"))
    return items
