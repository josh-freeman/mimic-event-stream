"""Direct label-SFT data (NO distillation): train the student to map question -> true label.

Uses the ground-truth answer for ALL train items (not a teacher's rejection-sampled guesses),
formatted as chat messages with the shared SYSTEM_PROMPT. This is the clean learnability probe:
if a model SFT'd on this can't beat the ~25% majority baseline on held-out eval, the task's
next action genuinely isn't determined by the timeline.

  python build_sft_direct.py  # -> tte_rl_data/sft_direct/train.parquet
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "environments" / "mimic_action"))
from mimic_action import SYSTEM_PROMPT   # shared format contract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/orcd/pool/007/joshinou/tte_rl_data/action_train.jsonl")
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--out-dir", default="/orcd/pool/007/joshinou/tte_rl_data/sft_direct")
    args = ap.parse_args()

    from datasets import Dataset
    rows = [json.loads(x) for x in open(args.train)]
    if args.n > 0: rows = rows[: args.n]
    sft = [{
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": r["question"]},
            {"role": "assistant", "content": f"Answer: {r['answer']}"},
        ],
        "qa_id": r["qa_id"],
    } for r in rows]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft).to_parquet(str(out / "train.parquet"))
    from collections import Counter
    dist = Counter(r["answer"] for r in rows)
    print(f"direct-SFT: {len(sft)} rows -> {out}/train.parquet")
    print(f"label balance: {dict(sorted(dist.items()))}")


if __name__ == "__main__":
    main()
