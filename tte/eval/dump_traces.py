"""Capture a model's think-mode solving traces on a few OPEN-ACCESS demo items.

The scaling eval kept only logprob scores, not the generated reasoning. This runs a
model in thinking mode (temperature 0), captures the full `<think>…</think>` + answer,
parses the chosen letter, and saves records (vignette + reasoning + answer + correct) to
JSON for the artifact. Demo items only → safe to display.

  python -m tte.eval.dump_traces --model Qwen/Qwen3-8B --n 15 \
      --out tte/data/eval/traces.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from tte.eval.grade import option_items, render_mcq_prompt

_REPO = Path(__file__).resolve().parents[2]
_DEMO = _REPO / "tte" / "data"
_LETTER = re.compile(r"\b([A-E])\b")


def _sample(n: int) -> list[dict]:
    """Deterministic mixed sample across action/test/multi-turn demo items."""
    import random
    rng = random.Random(11)
    picks: list[dict] = []
    for name, k in [("action_qas_demo.parquet", n // 3 + n % 3),
                    ("test_qas_demo.parquet", n // 3),
                    ("multiturn_qas_demo.parquet", n // 3)]:
        rows = pq.read_table(_DEMO / name).to_pylist()
        rng.shuffle(rows)
        picks.extend(rows[:k])
    return picks


def _split_think(text: str) -> tuple[str, str]:
    """(reasoning, answer_tail) splitting on </think> if present."""
    if "</think>" in text:
        think, _, tail = text.partition("</think>")
        return think.replace("<think>", "").strip(), tail.strip()
    return "", text.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=str(_DEMO / "eval" / "traces.json"))
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    items = _sample(args.n)
    llm = LLM(model=args.model, dtype="bfloat16")
    tok = llm.get_tokenizer()
    prompts = []
    for it in items:
        body = render_mcq_prompt({
            "vignette": it["vignette"], "question": it["question"], "options": it["options_json"],
        })
        prompts.append(tok.apply_chat_template(
            [{"role": "user", "content": body}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))

    records = []
    for it, o in zip(items, outs):
        text = o.outputs[0].text
        reasoning, tail = _split_think(text)
        letters = _LETTER.findall(tail) or _LETTER.findall(text)
        pred = letters[-1] if letters else ""
        opts = json.loads(it["options_json"])
        records.append({
            "qa_id": it["qa_id"], "task_id": it["task_id"], "dataset": it["dataset"],
            "vignette": it["vignette"], "question": it["question"], "options": opts,
            "correct_answer": it["correct_answer"], "predicted": pred,
            "is_correct": bool(pred == it["correct_answer"]),
            "reasoning": reasoning, "answer_tail": tail[:400],
            "reasoning_tokens": len(tok.encode(reasoning)) if reasoning else 0,
        })
    Path(args.out).write_text(json.dumps({"model": args.model, "traces": records}, indent=1))
    n_ok = sum(r["is_correct"] for r in records)
    print(f"wrote {args.out}: {len(records)} traces, {n_ok} correct, model={args.model}")


if __name__ == "__main__":
    main()
