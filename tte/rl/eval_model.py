"""Evaluate one model/checkpoint on the held-out MCQ vs the majority baseline."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "environments" / "mimic_action"))
from mimic_action import SYSTEM_PROMPT, extract_letter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval", default="/orcd/pool/007/joshinou/tte_rl_data/action_eval.jsonl")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--max-tokens", type=int, default=16)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    rows = [json.loads(x) for x in open(args.eval)][: args.n]
    maj = max(sum(r["answer"] == k for r in rows) for k in "ABCD") / len(rows)
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=3072, enforce_eager=True)
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["question"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))
    from collections import Counter
    n = len(rows); correct = parsed = chose_e = 0
    pred_dist = Counter(); samples = []
    for r, o in zip(rows, outs):
        raw = o.outputs[0].text
        p = extract_letter(raw)
        pred_dist[p or "?"] += 1
        parsed += len(p) == 1 and p in "ABCDE"; chose_e += p == "E"; correct += p == r["answer"]
        if len(samples) < 40:
            samples.append({"gt": r["answer"], "pred": p, "correct": p == r["answer"],
                            "raw": raw.strip()[:200], "qa_id": r.get("qa_id")})
    # dump rollouts + prediction distribution next to the checkpoint for inspection
    dump = str(Path(args.model).parent.parent / "eval_rollouts.jsonl")
    with open(dump, "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    print(f"[EVAL] model={args.model}")
    print(f"[EVAL] n={n} accuracy={correct/n:.4f} baseline={maj:.4f} format={parsed/n:.3f} chose_E={chose_e/n:.3f}")
    print(f"[EVAL] prediction distribution: {dict(sorted(pred_dist.items()))}")
    print(f"[EVAL] sample rollouts -> {dump}")
    print(f"[EVAL] VERDICT: {'ABOVE baseline (learnable)' if correct/n > maj + 0.02 else 'at/below baseline'}")


if __name__ == "__main__":
    main()
