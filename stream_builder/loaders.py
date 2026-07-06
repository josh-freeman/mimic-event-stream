"""Thin, read-only loaders for the raw MIMIC-IV demo tables.

Only the columns each extractor needs are parsed. The demo is small (100
patients) so whole tables are loaded once and filtered per subject in memory.
All paths resolve through `wmbio.paths` — no hardcoded cluster paths.
"""
from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd


def _resolve_root(dataset: str, root: Path | str | None, profile: Any) -> Path:
    """Resolve the raw dataset root, standalone-friendly.

    Precedence: explicit `root` arg > env var WMB_MIMIC4_DEMO_DIR (points at the
    dataset dir directly) > wmbio profile (`wmbio.paths.dataset_raw`) if the
    monorepo is importable. Lets this package run inside the world-model-biomed
    repo OR fully standalone with just pandas.
    """
    if root is not None:
        return Path(root)
    env = os.environ.get("WMB_MIMIC4_DEMO_DIR")
    if env:
        return Path(env)
    from wmbio import paths as _paths  # imported lazily; optional dependency

    return Path(_paths.dataset_raw(dataset, profile))

# Per-table datetime columns to parse. Anything not listed stays a string.
_DATE_COLS: dict[str, list[str]] = {
    "hosp/admissions": ["admittime", "dischtime", "deathtime", "edregtime", "edouttime"],
    "hosp/labevents": ["charttime", "storetime"],
    "hosp/prescriptions": ["starttime", "stoptime"],
    "hosp/procedures_icd": ["chartdate"],
    "icu/chartevents": ["charttime", "storetime"],
    "icu/inputevents": ["starttime", "endtime", "storetime"],
    "icu/outputevents": ["charttime", "storetime"],
    "icu/procedureevents": ["starttime", "endtime", "storetime"],
    "icu/icustays": ["intime", "outtime"],
    "hosp/microbiologyevents": ["chartdate", "charttime", "storedate", "storetime"],
}


class DemoLoader:
    """Loads MIMIC-IV demo tables lazily and exposes per-subject slices."""

    def __init__(
        self,
        dataset: str = "mimic4_demo",
        profile: Any = None,
        root: Path | str | None = None,
    ):
        self.dataset = dataset
        self.root: Path = _resolve_root(dataset, root, profile)
        if not self.root.exists():
            raise FileNotFoundError(f"Raw dataset root not found: {self.root}")

    def _read(self, rel: str) -> pd.DataFrame:
        path = self.root / f"{rel}.csv"
        return pd.read_csv(
            path,
            parse_dates=_DATE_COLS.get(rel),
            low_memory=False,
        )

    # --- dimension tables (small, cached whole) ---
    @cached_property
    def d_labitems(self) -> pd.DataFrame:
        return self._read("hosp/d_labitems").set_index("itemid")

    @cached_property
    def d_items(self) -> pd.DataFrame:
        return self._read("icu/d_items").set_index("itemid")

    @cached_property
    def d_icd_diag(self) -> pd.DataFrame:
        return self._read("hosp/d_icd_diagnoses").set_index(["icd_code", "icd_version"])

    @cached_property
    def d_icd_proc(self) -> pd.DataFrame:
        return self._read("hosp/d_icd_procedures").set_index(["icd_code", "icd_version"])

    # --- fact tables (cached whole, filtered per subject by callers) ---
    @cached_property
    def admissions(self) -> pd.DataFrame:
        return self._read("hosp/admissions")

    @cached_property
    def icustays(self) -> pd.DataFrame:
        return self._read("icu/icustays")

    @cached_property
    def diagnoses_icd(self) -> pd.DataFrame:
        return self._read("hosp/diagnoses_icd")

    @cached_property
    def drgcodes(self) -> pd.DataFrame:
        return self._read("hosp/drgcodes")

    @cached_property
    def labevents(self) -> pd.DataFrame:
        return self._read("hosp/labevents")

    @cached_property
    def procedures_icd(self) -> pd.DataFrame:
        return self._read("hosp/procedures_icd")

    @cached_property
    def prescriptions(self) -> pd.DataFrame:
        return self._read("hosp/prescriptions")

    @cached_property
    def chartevents(self) -> pd.DataFrame:
        return self._read("icu/chartevents")

    @cached_property
    def inputevents(self) -> pd.DataFrame:
        return self._read("icu/inputevents")

    @cached_property
    def procedureevents(self) -> pd.DataFrame:
        return self._read("icu/procedureevents")

    @cached_property
    def outputevents(self) -> pd.DataFrame:
        """ICU outputs (urine output etc.) — C1 KDIGO urine-output criterion."""
        return self._read("icu/outputevents")

    @cached_property
    def microbiologyevents(self) -> pd.DataFrame:
        """Culture sampling/results — Sepsis-3 suspected-infection timing (C2/C3)."""
        return self._read("hosp/microbiologyevents")

    @cached_property
    def omr(self) -> pd.DataFrame:
        """Outpatient-measure table (Weight/BP/BMI/Height only in MIMIC-IV)."""
        return self._read("hosp/omr")

    # --- subject enumeration ---
    @cached_property
    def subject_ids(self) -> list[int]:
        return sorted(self.admissions["subject_id"].unique().tolist())

    def admissions_for(self, subject_id: int) -> pd.DataFrame:
        return self.admissions[self.admissions["subject_id"] == subject_id]
