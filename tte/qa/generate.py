"""Generate bulk action / test QA parquets + aggregate manifests.

CLI:
  python -m tte.qa.generate --task action --dataset both
  python -m tte.qa.generate --task test   --dataset full --full-subjects 200

Writes (row-derived → gitignored `tte/data/`):
  {task}_qas_demo.parquet, {task}_qas_full.parquet
Writes (aggregate → commit-safe):
  {task}_qas_manifest.csv   (answer-class distribution + majority baseline / dataset)

Determinism: items sorted by qa_id; Parquet + manifest are byte-stable across runs.
The full-MIMIC path samples a bounded ICU cohort and scans each big table ONCE via
DuckDB (cached to Parquet). The 40 GB `chartevents` is skipped unless
`--with-chartevents` (see `tte/FINDINGS_TTE.md §2`).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mimic_event_stream.duckdb_loader import DuckDBLoader, _FACT_TABLES, sample_icu_subjects
from mimic_event_stream.loaders import DemoLoader

from . import io as _io
from .pipeline import ACTION_SPEC, TEST_SPEC, build_streams, generate_items

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
_DEMO_DIR = "/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo"
_FULL_DIR = str(Path.home() / "data" / "mimic4_full")
_POOL_CACHE = "/orcd/pool/007/joshinou/tte_cache"

SPECS = {"action": ACTION_SPEC, "test": TEST_SPEC}


def _demo_items(task: str, max_per_subject: int) -> list[dict]:
    loader = DemoLoader(root=_DEMO_DIR)
    streams = build_streams(loader)
    logger.info("demo: %d subjects with a non-empty stream", len(streams))
    return generate_items(
        streams, dataset="mimic4_demo", spec=SPECS[task], max_per_subject=max_per_subject
    )


def _full_items(
    task: str, n_subjects: int, with_chartevents: bool, max_per_subject: int,
    with_labevents: bool = True,
) -> list[dict]:
    subjects = sample_icu_subjects(_FULL_DIR, n_subjects)
    include = set(_FACT_TABLES)
    if not with_chartevents:
        include.discard("chartevents")
    if not with_labevents:
        include.discard("labevents")
    logger.info("full: %d ICU subjects, chartevents=%s labevents=%s",
                len(subjects), with_chartevents, with_labevents)
    loader = DuckDBLoader(_FULL_DIR, subjects, cache_dir=_POOL_CACHE, include=include)
    streams = build_streams(loader, subject_ids=subjects)
    logger.info("full: %d subjects with a non-empty stream", len(streams))
    return generate_items(
        streams, dataset="mimic4_full", spec=SPECS[task], max_per_subject=max_per_subject
    )


def _ehrshot_items(csv_path: str | None, n_patients: int, max_per_subject: int) -> list[dict]:
    from .ehrshot_source import build_ehrshot_streams, load_ehrshot_rows

    cache = Path(_POOL_CACHE) / f"ehrshot_first{n_patients}.parquet"
    rows = load_ehrshot_rows(n_patients, csv_path=csv_path, cache_path=cache)
    streams = build_ehrshot_streams(rows)
    if not streams:
        logger.warning("EHRSHOT OOD track: 0 patients — MIMIC tracks still complete")
        return []
    logger.info("ehrshot: %d patients with a non-empty stream", len(streams))
    return generate_items(
        streams, dataset="ehrshot", spec=TEST_SPEC, max_per_subject=max_per_subject
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=list(SPECS), default="action")
    ap.add_argument("--dataset", choices=["demo", "full", "both"], default="both")
    ap.add_argument("--full-subjects", type=int, default=200)
    ap.add_argument("--max-per-subject", type=int, default=40)
    ap.add_argument("--with-chartevents", action="store_true",
                    help="include the 40 GB chartevents in the full run (heavy I/O)")
    ap.add_argument("--no-labevents", action="store_true",
                    help="skip the 18 GB labevents scan (thinner condition context)")
    ap.add_argument("--ehrshot-csv", default=None,
                    help="EHRSHOT csv (test task only, OOD track); defaults to the known path")
    ap.add_argument("--ehrshot-patients", type=int, default=40)
    ap.add_argument("--out-dir", default=str(_REPO / "tte" / "data"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_items: list[dict] = []

    if args.dataset in {"demo", "both"}:
        demo = _demo_items(args.task, args.max_per_subject)
        _io.write_parquet(demo, out / f"{args.task}_qas_demo.parquet")
        logger.info("demo: %d items", len(demo))
        all_items += demo

    if args.dataset in {"full", "both"}:
        full = _full_items(
            args.task, args.full_subjects, args.with_chartevents, args.max_per_subject,
            with_labevents=not args.no_labevents,
        )
        # EHRSHOT OOD generalization set — test task only (Session 2), appended to full.
        if args.task == "test":
            full += _ehrshot_items(args.ehrshot_csv, args.ehrshot_patients, args.max_per_subject)
        _io.write_parquet(full, out / f"{args.task}_qas_full.parquet")
        logger.info("full: %d items", len(full))
        all_items += full

    _io.write_manifest(all_items, out / f"{args.task}_qas_manifest.csv")
    letter, acc, n = _io.majority_baseline(all_items)
    logger.info("TOTAL %d items; majority baseline %s = %.3f (n=%d)", len(all_items), letter, acc, n)


if __name__ == "__main__":
    main()
