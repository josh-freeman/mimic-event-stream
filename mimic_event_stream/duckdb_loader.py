"""Size-agnostic MIMIC-IV loader (full dataset) via subject-filtered DuckDB scans.

`mimic_event_stream.loaders.DemoLoader` reads whole CSVs into pandas — fine for the 100
-patient demo, fatal for full MIMIC-IV (`labevents` 18 GB, `chartevents` 40 GB).
This loader exposes the **same attribute surface** as `DemoLoader` (so every
extractor and `build_stream` work unchanged), but each big fact table is a single
DuckDB scan filtered to a bounded set of `subject_id`s, materialised only for those
subjects. Results are cached to Parquet (default under `$TTE_CACHE_DIR` or a repo
`.cache/`), so a re-run never rescans the CSV. See `tte/FINDINGS_TTE.md §2`.

Governance: the cached Parquet holds row-level licensed patient data → it must live
under a gitignored / pool location, never in git (CONVENTIONS §0).
"""
from __future__ import annotations

import hashlib
import logging
import os
from functools import cached_property
from pathlib import Path

import duckdb
import pandas as pd

from .loaders import _DATE_COLS

logger = logging.getLogger(__name__)

# Cap DuckDB's thread pool. By default DuckDB grabs every core on the node — rude on
# a shared compute node and a fork/thread-pressure risk. Overridable via env; matches
# the Slurm allocation (`--cpus-per-task`) in tte/qa/run_generate.sbatch.
_DUCKDB_THREADS = int(os.environ.get("TTE_DUCKDB_THREADS", "4"))


def _connect() -> "duckdb.DuckDBPyConnection":
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads TO {_DUCKDB_THREADS}")
    return con

# Fact tables keyed by the DemoLoader attribute name -> (relative csv path, the
# subject-scoped column to filter on). All MIMIC fact tables carry `subject_id`.
_FACT_TABLES: dict[str, str] = {
    "admissions": "hosp/admissions",
    "icustays": "icu/icustays",
    "diagnoses_icd": "hosp/diagnoses_icd",
    "drgcodes": "hosp/drgcodes",
    "labevents": "hosp/labevents",
    "procedures_icd": "hosp/procedures_icd",
    "prescriptions": "hosp/prescriptions",
    "chartevents": "icu/chartevents",
    "inputevents": "icu/inputevents",
    "procedureevents": "icu/procedureevents",
    "outputevents": "icu/outputevents",
    "microbiologyevents": "hosp/microbiologyevents",
    "omr": "hosp/omr",
}

# Small dimension tables — read whole (a few MB each), index like DemoLoader.
_DIM_TABLES: dict[str, str] = {
    "d_labitems": "hosp/d_labitems",
    "d_items": "icu/d_items",
    "d_icd_diag": "hosp/d_icd_diagnoses",
    "d_icd_proc": "hosp/d_icd_procedures",
}


def _subjects_tag(subject_ids: list[int]) -> str:
    """Stable 12-hex tag over the sorted subject set → reproducible cache names."""
    canon = ",".join(str(s) for s in sorted(subject_ids))
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


class DuckDBLoader:
    """DemoLoader-compatible loader over full MIMIC-IV, scoped to `subject_ids`.

    Only tables in `include` are scanned; any excluded fact table resolves to an
    empty (0-row) frame with the correct columns, so extractors that touch it just
    yield nothing (used to skip the 40 GB `chartevents` on full-scale action runs).
    """

    def __init__(
        self,
        root: Path | str,
        subject_ids: list[int],
        cache_dir: Path | str | None = None,
        include: set[str] | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"MIMIC-IV root not found: {self.root}")
        self._subjects = sorted(int(s) for s in subject_ids)
        self._tag = _subjects_tag(self._subjects)
        self.cache_dir = Path(cache_dir) if cache_dir else self.root / ".tte_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.include = set(_FACT_TABLES) if include is None else set(include)
        self._con = _connect()

    # ------------------------------------------------------------------ #
    def _subject_list_sql(self) -> str:
        return "(" + ",".join(str(s) for s in self._subjects) + ")"

    def _load_fact(self, attr: str) -> pd.DataFrame:
        rel = _FACT_TABLES[attr]
        csv = self.root / f"{rel}.csv"
        cache = self.cache_dir / f"{attr}__{self._tag}.parquet"
        if cache.exists():
            df = pd.read_parquet(cache)
        elif attr not in self.include:
            # excluded: read header only (0 rows) so column access still works.
            df = self._con.sql(
                f"SELECT * FROM read_csv_auto('{csv}', sample_size=1000) LIMIT 0"
            ).df()
        else:
            logger.info("DuckDB scan: %s (subjects=%d) …", rel, len(self._subjects))
            df = self._con.sql(
                f"SELECT * FROM read_csv_auto('{csv}', sample_size=200000) "
                f"WHERE subject_id IN {self._subject_list_sql()}"
            ).df()
            df = self._parse_dates(rel, df)
            df = self._stable_sort(df)  # deterministic row order (seq reproducibility)
            df.to_parquet(cache, index=False)
        return self._parse_dates(rel, df)

    # Stable sort keys tried in order; the filtered subset is small so this is cheap.
    _SORT_PREF = ("subject_id", "hadm_id", "stay_id", "charttime", "starttime",
                  "chartdate", "labevent_id", "micro_specimen_id", "itemid", "seq_num")

    @classmethod
    def _stable_sort(cls, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in cls._SORT_PREF if c in df.columns]
        if not cols:
            return df
        return df.sort_values(cols, kind="stable", na_position="last").reset_index(drop=True)

    @staticmethod
    def _parse_dates(rel: str, df: pd.DataFrame) -> pd.DataFrame:
        for col in _DATE_COLS.get(rel, []):
            if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def _load_dim(self, attr: str, index: list[str]) -> pd.DataFrame:
        rel = _DIM_TABLES[attr]
        csv = self.root / f"{rel}.csv"
        df = self._con.sql(f"SELECT * FROM read_csv_auto('{csv}', sample_size=200000)").df()
        return df.set_index(index if len(index) > 1 else index[0])

    # --- dimension tables (mirror DemoLoader) --- #
    @cached_property
    def d_labitems(self) -> pd.DataFrame:
        return self._load_dim("d_labitems", ["itemid"])

    @cached_property
    def d_items(self) -> pd.DataFrame:
        return self._load_dim("d_items", ["itemid"])

    @cached_property
    def d_icd_diag(self) -> pd.DataFrame:
        return self._load_dim("d_icd_diag", ["icd_code", "icd_version"])

    @cached_property
    def d_icd_proc(self) -> pd.DataFrame:
        return self._load_dim("d_icd_proc", ["icd_code", "icd_version"])

    # --- fact tables --- #
    @cached_property
    def admissions(self) -> pd.DataFrame:
        return self._load_fact("admissions")

    @cached_property
    def icustays(self) -> pd.DataFrame:
        return self._load_fact("icustays")

    @cached_property
    def diagnoses_icd(self) -> pd.DataFrame:
        return self._load_fact("diagnoses_icd")

    @cached_property
    def drgcodes(self) -> pd.DataFrame:
        return self._load_fact("drgcodes")

    @cached_property
    def labevents(self) -> pd.DataFrame:
        return self._load_fact("labevents")

    @cached_property
    def procedures_icd(self) -> pd.DataFrame:
        return self._load_fact("procedures_icd")

    @cached_property
    def prescriptions(self) -> pd.DataFrame:
        return self._load_fact("prescriptions")

    @cached_property
    def chartevents(self) -> pd.DataFrame:
        return self._load_fact("chartevents")

    @cached_property
    def inputevents(self) -> pd.DataFrame:
        return self._load_fact("inputevents")

    @cached_property
    def procedureevents(self) -> pd.DataFrame:
        return self._load_fact("procedureevents")

    @cached_property
    def outputevents(self) -> pd.DataFrame:
        return self._load_fact("outputevents")

    @cached_property
    def microbiologyevents(self) -> pd.DataFrame:
        return self._load_fact("microbiologyevents")

    @cached_property
    def omr(self) -> pd.DataFrame:
        return self._load_fact("omr")

    # --- subject enumeration (mirror DemoLoader) --- #
    @cached_property
    def subject_ids(self) -> list[int]:
        return list(self._subjects)

    def admissions_for(self, subject_id: int) -> pd.DataFrame:
        return self.admissions[self.admissions["subject_id"] == subject_id]


def sample_icu_subjects(root: Path | str, n: int) -> list[int]:
    """Deterministically pick the first `n` ICU subject_ids (sorted ascending).

    Sourced from `icu/icustays` (15 MB) so we never touch a big fact table just to
    choose a cohort. ICU stays concentrate the action events (inputevents,
    procedureevents) that the action task predicts.
    """
    con = _connect()
    csv = Path(root) / "icu/icustays.csv"
    df = con.sql(
        f"SELECT DISTINCT subject_id FROM read_csv_auto('{csv}') ORDER BY subject_id LIMIT {int(n)}"
    ).df()
    return [int(s) for s in df["subject_id"].tolist()]
