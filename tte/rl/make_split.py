"""Subject-level train/eval split for the RL PoC (single-turn action prediction).

Partitions PATIENTS (not items) into disjoint train/eval by a hash of subject_id, so no
patient appears in both → no leakage. Each row is `{question, answer, ...}` where
`question` is byte-identical to the eval prompt (`tte.eval.grade.render_mcq_prompt`) and
`answer` is the correct option letter. Output JSONL is row-derived (licensed) → written
under pool, gitignored.

  python -m tte.rl.make_split --parquet tte/data/action_qas_full.parquet \
      --out-dir /orcd/pool/007/joshinou/tte_rl_data --eval-frac 0.15 \
      --max-train 12000 --max-eval 3000
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from tte.eval.grade import render_mcq_prompt

_REPO = Path(__file__).resolve().parents[2]


def _is_eval(subject_id: int, eval_frac: float, salt: str = "tte-rl-split-v1") -> bool:
    """Deterministic per-patient assignment: hash(subject_id) in the lowest eval_frac."""
    h = hashlib.sha1(f"{salt}:{subject_id}".encode()).hexdigest()
    return (int(h[:8], 16) / 0xFFFFFFFF) < eval_frac


def _row(it: dict) -> dict:
    meta = json.loads(it["metadata_json"])
    return {
        "question": render_mcq_prompt({
            "vignette": it["vignette"], "question": it["question"],
            "options": it["options_json"],
        }),
        "answer": it["correct_answer"],
        "subject_id": int(meta.get("subject_id", -1)),
        "qa_id": it["qa_id"],
        "correct_key": meta.get("grader", {}).get("correct_action_key", ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", default=str(_REPO / "tte" / "data" / "action_qas_full.parquet"))
    ap.add_argument("--out-dir", default="/orcd/pool/007/joshinou/tte_rl_data")
    ap.add_argument("--eval-frac", type=float, default=0.15)
    ap.add_argument("--max-train", type=int, default=12000)
    ap.add_argument("--max-eval", type=int, default=3000)
    args = ap.parse_args()

    rows = pq.read_table(args.parquet).to_pylist()
    train, ev = [], []
    for it in rows:
        r = _row(it)
        (ev if _is_eval(r["subject_id"], args.eval_frac) else train).append(r)
    # Deterministic order (by qa_id) then cap.
    train.sort(key=lambda r: r["qa_id"]); ev.sort(key=lambda r: r["qa_id"])
    train, ev = train[: args.max_train], ev[: args.max_eval]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("train", train), ("eval", ev)]:
        p = out / f"action_{name}.jsonl"
        with p.open("w") as f:
            for r in data:
                f.write(json.dumps(r) + "\n")
        subs = len({r["subject_id"] for r in data})
        print(f"{name}: {len(data)} items over {subs} patients -> {p}")

    tr_sub = {r["subject_id"] for r in train}
    ev_sub = {r["subject_id"] for r in ev}
    overlap = tr_sub & ev_sub
    print(f"patient overlap train∩eval: {len(overlap)} (must be 0)")
    assert not overlap, "subject leakage between train and eval!"


if __name__ == "__main__":
    main()
