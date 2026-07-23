"""EHRSHOT source for the test-prediction OOD track (Session 2).

EHRSHOT is OMOP-flat and access-controlled (~41M rows). We do ONE bounded pass, keep
the first `n_patients` distinct patients' rows, cache them to Parquet (licensed →
under pool / gitignored), and build role-tagged streams with the existing
`mimic_event_stream.ehrshot.build_ehrshot_stream`. The same `TEST_SPEC` pipeline then
produces items tagged `dataset=ehrshot` — an out-of-distribution generalization set.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from mimic_event_stream.ehrshot import build_ehrshot_stream

logger = logging.getLogger(__name__)

_EHRSHOT_CSV = (
    "/orcd/data/omarabu/001/world_model_artifacts/data_raw/ehrshot/"
    "EHRSHOT_ASSETS/data/ehrshot.csv"
)
_COLS = ["patient_id", "start", "end", "code", "value", "unit", "visit_id", "omop_table"]


def load_ehrshot_rows(
    n_patients: int, csv_path: str | None = None, cache_path: Path | str | None = None
) -> pd.DataFrame:
    """First `n_patients` patients' rows (one bounded chunked pass), cached to Parquet."""
    csv_path = csv_path or _EHRSHOT_CSV
    cache = Path(cache_path) if cache_path else Path(csv_path).with_suffix(f".first{n_patients}.parquet")
    if cache.exists():
        return pd.read_parquet(cache)
    if not Path(csv_path).exists():
        logger.warning("EHRSHOT csv not found at %s — skipping OOD track", csv_path)
        return pd.DataFrame(columns=_COLS)
    logger.info("EHRSHOT: one bounded pass over %s (first %d patients)…", csv_path, n_patients)
    kept: list[pd.DataFrame] = []
    patients: set = set()
    for chunk in pd.read_csv(csv_path, chunksize=500_000, low_memory=False):
        use = [c for c in _COLS if c in chunk.columns]
        for pid, grp in chunk.groupby("patient_id"):
            if pid not in patients and len(patients) >= n_patients:
                continue
            patients.add(pid)
            kept.append(grp[use])
        if len(patients) >= n_patients:
            break
    df = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame(columns=_COLS)
    if not df.empty:
        df["start"] = pd.to_datetime(df["start"], errors="coerce")
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache, index=False)
            logger.info("EHRSHOT: cached %d rows for %d patients → %s", len(df), len(patients), cache)
        except OSError as exc:  # pool may be read-only in some contexts
            logger.warning("EHRSHOT cache write failed (%s); continuing uncached", exc)
    return df


def build_ehrshot_streams(rows: pd.DataFrame) -> dict[int, list]:
    """Ordered role-tagged stream per EHRSHOT patient."""
    if rows.empty:
        return {}
    streams: dict[int, list] = {}
    for pid in sorted(rows["patient_id"].unique().tolist()):
        stream = build_ehrshot_stream(rows, int(pid))
        if stream:
            streams[int(pid)] = stream
    return streams
