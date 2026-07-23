"""Generate multi-turn action-chain QA parquets + aggregate manifest (Session 3).

CLI:
  python -m tte.qa.generate_multiturn --dataset both --max-len 5

Writes (row-derived → gitignored):
  multiturn_qas_demo.parquet, multiturn_qas_full.parquet
Writes (aggregate → commit-safe):
  multiturn_qas_manifest.csv  (chain-length dist + per-turn & whole-chain baselines)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mimic_event_stream.duckdb_loader import DuckDBLoader, _FACT_TABLES, sample_icu_subjects
from mimic_event_stream.loaders import DemoLoader

from . import io as _io
from .multiturn import generate_chains
from .pipeline import MULTITURN_SPEC, build_streams

logger = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[2]
_DEMO_DIR = "/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo"
_FULL_DIR = str(Path.home() / "data" / "mimic4_full")
_POOL_CACHE = "/orcd/pool/007/joshinou/tte_cache"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["demo", "full", "both"], default="both")
    ap.add_argument("--full-subjects", type=int, default=200)
    ap.add_argument("--min-len", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=5)
    ap.add_argument("--with-chartevents", action="store_true")
    ap.add_argument("--no-labevents", action="store_true")
    ap.add_argument("--out-dir", default=str(_REPO / "tte" / "data"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_items: list[dict] = []

    if args.dataset in {"demo", "both"}:
        loader = DemoLoader(root=_DEMO_DIR)
        streams = build_streams(loader)
        demo = generate_chains(
            streams, dataset="mimic4_demo", spec=MULTITURN_SPEC,
            min_len=args.min_len, max_len=args.max_len,
        )
        _io.write_parquet(demo, out / "multiturn_qas_demo.parquet")
        logger.info("demo: %d turn-items", len(demo))
        all_items += demo

    if args.dataset in {"full", "both"}:
        subjects = sample_icu_subjects(_FULL_DIR, args.full_subjects)
        include = set(_FACT_TABLES)
        if not args.with_chartevents:
            include.discard("chartevents")
        if args.no_labevents:
            include.discard("labevents")
        loader = DuckDBLoader(_FULL_DIR, subjects, cache_dir=_POOL_CACHE, include=include)
        streams = build_streams(loader, subject_ids=subjects)
        full = generate_chains(
            streams, dataset="mimic4_full", spec=MULTITURN_SPEC,
            min_len=args.min_len, max_len=args.max_len,
        )
        _io.write_parquet(full, out / "multiturn_qas_full.parquet")
        logger.info("full: %d turn-items", len(full))
        all_items += full

    _io.write_multiturn_manifest(all_items, out / "multiturn_qas_manifest.csv")
    logger.info("TOTAL %d turn-items across %d chains", len(all_items),
                len({it["metadata"]["chain_id"] for it in all_items}))


if __name__ == "__main__":
    main()
