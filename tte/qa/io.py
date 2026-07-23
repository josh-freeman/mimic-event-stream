"""Serialization: row-derived Parquet (gitignored) + aggregate manifest (commit-safe).

Parquet holds rendered patient vignettes → licensed, gitignored (CONVENTIONS §0).
The manifest is counts only (cohort × dataset × ground_truth_type × answer class) +
the majority-baseline floor → safe to commit.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# Flat parquet columns; nested fields are JSON strings so the schema is stable.
_COLUMNS = [
    "qa_id", "task_id", "cohort", "dataset", "ground_truth_type",
    "vignette", "question", "options_json", "correct_answer",
    "key_data_points_json", "difficulty", "metadata_json",
]


def _row(it: dict) -> dict:
    return {
        "qa_id": it["qa_id"],
        "task_id": it["task_id"],
        "cohort": it.get("cohort", "generic"),
        "dataset": it["dataset"],
        "ground_truth_type": it["ground_truth_type"],
        "vignette": it["vignette"],
        "question": it["question"],
        "options_json": json.dumps(it["options"], sort_keys=True),
        "correct_answer": it["correct_answer"],
        "key_data_points_json": json.dumps(it["key_data_points"]),
        "difficulty": it["difficulty"],
        "metadata_json": json.dumps(it["metadata"], sort_keys=True, default=str),
    }


def write_parquet(items: list[dict], path: Path) -> None:
    """Write items sorted by qa_id → byte-stable Parquet (row-derived, gitignored)."""
    rows = [_row(it) for it in sorted(items, key=lambda x: x["qa_id"])]
    table = pa.table({c: [r[c] for r in rows] for c in _COLUMNS})
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def majority_baseline(items: list[dict]) -> tuple[str, float, int]:
    """(majority answer letter, its accuracy, n) — the trivial-classifier floor."""
    if not items:
        return ("", 0.0, 0)
    counts = Counter(it["correct_answer"] for it in items)
    letter, top = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return (letter, top / len(items), len(items))


def write_manifest(items: list[dict], path: Path) -> None:
    """Aggregate, commit-safe manifest + a majority-baseline summary block."""
    counts: Counter = Counter(
        (it["cohort"], it["dataset"], it["ground_truth_type"], it["correct_answer"])
        for it in items
    )
    lines = ["cohort,dataset,ground_truth_type,answer_class,n"]
    for (cohort, ds, gt, ans), n in sorted(counts.items()):
        lines.append(f"{cohort},{ds},{gt},{ans},{n}")
    lines.append("")
    lines.append("# majority_baseline per dataset")
    lines.append("dataset,majority_class,majority_accuracy,n_items")
    by_ds: dict[str, list[dict]] = {}
    for it in items:
        by_ds.setdefault(it["dataset"], []).append(it)
    for ds in sorted(by_ds):
        letter, acc, n = majority_baseline(by_ds[ds])
        lines.append(f"{ds},{letter},{acc:.4f},{n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_multiturn_manifest(items: list[dict], path: Path) -> None:
    """Chain-length distribution + per-turn and whole-chain majority baselines.

    Whole-chain baseline = fraction of chains for which the single global majority
    letter is correct on EVERY turn (the trivial always-guess-majority chain score).
    """
    from collections import Counter

    by_chain: dict[str, list[dict]] = {}
    for it in items:
        by_chain.setdefault(it["metadata"]["chain_id"], []).append(it)
    for cid in by_chain:
        by_chain[cid].sort(key=lambda x: x["metadata"]["turn_index"])

    lines = ["# chain_length_distribution", "chain_len,n_chains"]
    len_counts = Counter(len(v) for v in by_chain.values())
    for L, n in sorted(len_counts.items()):
        lines.append(f"{L},{n}")

    lines += ["", "# per_turn_answer_distribution", "dataset,turn_index,answer_class,n"]
    turn_counts: Counter = Counter(
        (it["dataset"], it["metadata"]["turn_index"], it["correct_answer"]) for it in items
    )
    for (ds, ti, ans), n in sorted(turn_counts.items()):
        lines.append(f"{ds},{ti},{ans},{n}")

    maj_letter, per_turn_acc, n_turns = majority_baseline(items)
    whole_ok = sum(
        1 for v in by_chain.values() if all(t["correct_answer"] == maj_letter for t in v)
    )
    n_chains = len(by_chain) or 1
    lines += [
        "", "# majority_baseline",
        "scope,majority_class,accuracy,n",
        f"per_turn,{maj_letter},{per_turn_acc:.4f},{n_turns}",
        f"whole_chain,{maj_letter},{whole_ok / n_chains:.4f},{len(by_chain)}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
