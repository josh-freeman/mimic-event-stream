"""One-off GPU diagnostic: where does Qwen3 actually emit the answer letter?

Dumps the top next-token candidates (decoded + logprob) at several candidate
scoring positions for a few QA items, so we can pick the correct scoring format
for run_eval_hf.py. Not part of the pipeline; safe to delete.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_REPO = Path(__file__).resolve().parents[2]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"


def load_items(n=3):
    items = []
    for p in sorted(glob.glob(str(_REPO / "recommendation_qa/data/task*_*.jsonl"))):
        for line in open(p):
            items.append(json.loads(line))
            if len(items) >= n:
                return items
    return items


def user_content(it):
    opts = "\n".join(f"{L}. {it['options'][L]}" for L in sorted(it["options"]))
    return f"{it['vignette']}\n\n{it['question']}\n{opts}\n\nRespond with the single letter of the best option."


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda").eval()
    items = load_items(3)
    for i, it in enumerate(items):
        base = tok.apply_chat_template(
            [{"role": "user", "content": user_content(it)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        variants = {
            "+Answer: **": base + "Answer: **",
            "+**": base + "**",
            "+Answer: (bold)": base + "Answer:  **",
        }
        print(f"\n===== item {i} correct={it['correct_answer']} letters={sorted(it['options'])} =====")
        print("TEMPLATE TAIL:", repr(base[-120:]))
        for name, prompt in variants.items():
            enc = tok(prompt, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(**enc).logits[0, -1, :]
            lp = torch.log_softmax(logits.float(), dim=-1)
            top = torch.topk(lp, 8)
            toks = [(repr(tok.decode([t])), round(float(v), 2)) for t, v in zip(top.indices.tolist(), top.values.tolist())]
            print(f"  [{name}] top8:", toks)


if __name__ == "__main__":
    main()
