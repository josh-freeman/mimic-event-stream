"""Generate the Task-1 / Task-2 QA JSONL + aggregate manifests from the demo.

CLI:
  python -m recommendation_qa.qa.generate_qa [--out-dir recommendation_qa/data] [--max-per 60]
                               [--ehrshot-csv PATH] [--ehrshot-patients 8]

Writes (row-derived → gitignored `recommendation_qa/data/`):
  task1_test_recommendation.jsonl, task2_action_recommendation.jsonl
Writes (aggregate → commit-safe):
  task1_manifest.csv, task2_manifest.csv

Determinism: items are sorted by qa_id and serialised compactly, so re-running
yields byte-identical JSONL. The MIMIC path is fast (~25 s); the optional EHRSHOT
OOD track does ONE bounded pass over the 41M-row CSV (access-controlled) and
caches the extracted per-patient measurement rows under `recommendation_qa/data/` so re-runs
are instant.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from mimic_event_stream.loaders import DemoLoader
from .demo_cohorts import generate_demo_items
from .ehrshot_generic import build_ehrshot_generic_items

logger = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[2]


def _write_jsonl(items: list[dict], path: Path) -> None:
    items = sorted(items, key=lambda it: it["qa_id"])
    with path.open("w") as f:
        for it in items:
            f.write(json.dumps(it, separators=(",", ":"), sort_keys=True) + "\n")


def _write_manifest(items: list[dict], path: Path) -> None:
    """Aggregate manifest: counts per cohort × dataset × ground_truth_type × answer."""
    counts: Counter = Counter(
        (it["cohort"], it["dataset"], it["ground_truth_type"], it["correct_answer"])
        for it in items
    )
    lines = ["cohort,dataset,ground_truth_type,answer_class,n"]
    for (cohort, ds, gt, ans), n in sorted(counts.items()):
        lines.append(f"{cohort},{ds},{gt},{ans},{n}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(_REPO / "tte" / "data"))
    ap.add_argument("--max-per", type=int, default=60, help="cap per cohort×regime")
    ap.add_argument("--ehrshot-csv", default=None, help="path to ehrshot.csv (OOD track)")
    ap.add_argument("--ehrshot-patients", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Loading MIMIC-IV demo …")
    loader = DemoLoader()
    bundle = generate_demo_items(loader, max_per_cohort_regime=args.max_per)
    t1, t2 = bundle.task1, bundle.task2
    logger.info("MIMIC demo: %d Task-1, %d Task-2 items", len(t1), len(t2))

    # EHRSHOT OOD generic track (Task 1 only; best-effort, cached).
    cache = out / "ehrshot_generic_cache.jsonl"
    ehr = build_ehrshot_generic_items(
        csv_path=args.ehrshot_csv, cache_path=cache, n_patients=args.ehrshot_patients
    )
    if ehr:
        logger.info("EHRSHOT OOD: %d Task-1 generic items", len(ehr))
        t1.extend(ehr)
    else:
        logger.warning("EHRSHOT OOD track: 0 items (no csv/cache) — MIMIC tracks still complete")

    _write_jsonl(t1, out / "task1_test_recommendation.jsonl")
    _write_jsonl(t2, out / "task2_action_recommendation.jsonl")
    _write_manifest(t1, out / "task1_manifest.csv")
    _write_manifest(t2, out / "task2_manifest.csv")
    logger.info("Wrote JSONL + manifests to %s", out)


if __name__ == "__main__":
    main()
