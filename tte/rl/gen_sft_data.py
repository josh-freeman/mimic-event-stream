"""Rejection-sampling SFT data: sample a teacher on train items, keep only the
trajectories that reach the CORRECT answer. STaR-style warmup so the 1.7B policy is
right often enough that GRPO has signal to amplify.

Governance: derived from full MIMIC (licensed) → written LOCALLY only (never the HF
Hub). prime-rl's SFT loads it via `load_dataset(<local_dir>, split="train")`.

  python -m tte.rl.gen_sft_data --model Qwen/Qwen3-8B --n 1500 --k 6 \
      --out-dir /orcd/pool/007/joshinou/tte_rl_data/sft
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_LETTER = re.compile(r"\b([A-E])\b")


def _answer(text: str) -> str:
    tail = text.split("</think>")[-1] if "</think>" in text else text
    m = _LETTER.findall(tail) or _LETTER.findall(text)
    return m[-1] if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default="/orcd/pool/007/joshinou/tte_rl_data/action_train.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=1500, help="train items to sample over")
    ap.add_argument("--k", type=int, default=6, help="samples per item")
    ap.add_argument("--keep-per-item", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out-dir", default="/orcd/pool/007/joshinou/tte_rl_data/sft")
    args = ap.parse_args()

    from datasets import Dataset
    from vllm import LLM, SamplingParams

    rows = [json.loads(x) for x in open(args.train)][: args.n]
    llm = LLM(model=args.model, dtype="bfloat16")
    tok = llm.get_tokenizer()
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": r["question"]}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=True)
        for r in rows
    ]
    outs = llm.generate(prompts, SamplingParams(
        n=args.k, temperature=0.9, top_p=0.95, max_tokens=args.max_tokens))

    sft = []
    n_items_covered = 0
    for r, o in zip(rows, outs):
        kept = 0
        for comp in o.outputs:
            if kept >= args.keep_per_item:
                break
            if _answer(comp.text) == r["answer"]:
                sft.append({"prompt": r["question"], "completion": comp.text.strip(),
                            "qa_id": r["qa_id"]})
                kept += 1
        n_items_covered += kept > 0

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft).to_parquet(str(out / "train.parquet"))
    print(f"SFT: {len(sft)} correct trajectories from {len(rows)} items "
          f"({n_items_covered} items covered = {100*n_items_covered/max(1,len(rows)):.1f}% solve@{args.k}) "
          f"-> {out}/train.parquet")


if __name__ == "__main__":
    main()
