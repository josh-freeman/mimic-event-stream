"""Evaluate one Qwen3 model on the QA parquets (Session 4). Model = CLI arg.

  python -m tte.eval.run_eval --model Qwen/Qwen3-4B --modes think,nothink \
      --parquets tte/data/action_qas_demo.parquet tte/data/test_qas_demo.parquet

Writes per-item predictions (qa_id + scores → gitignored `tte/data/eval/`) and MERGES
aggregate accuracies into `tte/data/eval/scaling_summary.csv` (commit-safe: model ×
mode × dataset × task × scope → accuracy + majority baseline). Grading is logprob
argmax (`grade.py`); the model backend is vLLM (`vllm_backend.py`), temperature 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import pyarrow.parquet as pq

from . import grade

logger = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[2]
_SUMMARY_COLS = ["model", "mode", "dataset", "task_id", "scope", "accuracy",
                 "majority_baseline", "n"]


def _slug(model: str) -> str:
    return model.replace("/", "_")


def _load_items(path: Path, limit: int | None) -> list[dict]:
    rows = pq.read_table(path).to_pylist()
    items = [
        {
            "qa_id": r["qa_id"], "dataset": r["dataset"], "task_id": r["task_id"],
            "vignette": r["vignette"], "question": r["question"],
            "correct_answer": r["correct_answer"],
            "options": r["options_json"], "metadata": r["metadata_json"],
        }
        for r in rows
    ]
    return items[:limit] if limit else items


def _merge_summary(path: Path, new_rows: list[dict]) -> None:
    """Upsert rows keyed by (model,mode,dataset,task_id,scope); rewrite sorted."""
    existing: dict[tuple, dict] = {}
    if path.exists():
        with path.open() as f:
            for r in csv.DictReader(f):
                key = (r["model"], r["mode"], r["dataset"], r["task_id"], r["scope"])
                existing[key] = r
    for r in new_rows:
        key = (r["model"], r["mode"], r["dataset"], r["task_id"], r["scope"])
        existing[key] = {k: r[k] for k in _SUMMARY_COLS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_SUMMARY_COLS)
        w.writeheader()
        for key in sorted(existing):
            w.writerow(existing[key])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="HF model id, e.g. Qwen/Qwen3-4B")
    ap.add_argument("--modes", default="think,nothink")
    ap.add_argument("--parquets", nargs="+", required=True)
    ap.add_argument("--out-dir", default=str(_REPO / "tte" / "data" / "eval"))
    ap.add_argument("--limit", type=int, default=None, help="cap items per parquet (debug)")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from .vllm_backend import VLLMLetterScorer  # GPU import, only when actually running

    items: list[dict] = []
    for p in args.parquets:
        items += _load_items(Path(p), args.limit)
    logger.info("loaded %d items from %d parquet(s)", len(items), len(args.parquets))

    summary_rows: list[dict] = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        scorer = VLLMLetterScorer(
            args.model, enable_thinking=(mode == "think"),
            tensor_parallel_size=args.tensor_parallel_size,
        )
        records = [grade.grade_item(it, scorer) for it in items]
        preds_path = out / f"preds_{_slug(args.model)}_{mode}.jsonl"
        with preds_path.open("w") as f:
            for r in records:
                f.write(json.dumps({**r, "model": args.model, "mode": mode}) + "\n")
        summary_rows += grade.aggregate(records, model=args.model, mode=mode)
        logger.info("%s [%s]: wrote %d predictions", args.model, mode, len(records))
        del scorer  # free the GPU before the next mode

    _merge_summary(out / "scaling_summary.csv", summary_rows)
    logger.info("merged %d summary rows into scaling_summary.csv", len(summary_rows))


if __name__ == "__main__":
    main()
