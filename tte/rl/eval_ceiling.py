"""Measure the TASK CEILING: how well do off-the-shelf Qwen3 models (0.6B..14B, no training)
do on the MIMIC next-action MCQ, cleanly, vs the ~25% majority baseline?

Every model gets a SYSTEM prompt that states the exact output format ("end with 'Answer: X'")
and two worked few-shot examples (timelines abbreviated), so answers are reliably parseable.
Two conditions per model: no_think (direct) and think (best reasoned shot).

Answer parsing is robust and format-first: take the LAST 'Answer: X' line (the forced final
answer), then a declared-answer pattern, then the FIRST standalone A-E as fallback -- never the
last stray letter in the explanation. Writes a JSON summary for plotting.
"""
from __future__ import annotations
import argparse, json, re, gc
from pathlib import Path

# matches "Answer: C", "answer is E", "the answer is A", "answer = D" -- but NOT "option A"
_ANSWER = re.compile(r"answer\s*(?:is|:|=|-)?\s*\**\s*([A-E])\b", re.I)
_LETTER = re.compile(r"\b([A-E])\b")


def extract(text: str) -> str:
    zone = re.split(r"</think>", text)[-1] if "</think>" in text else text
    ms = _ANSWER.findall(zone)
    if ms:
        return ms[-1].upper()            # the forced final "Answer: X" (last, in case of restatement)
    hits = _LETTER.findall(zone)
    return hits[0].upper() if hits else ""   # fallback: FIRST standalone letter, not last


def abbrev(q: str) -> str:
    """Shorten a question for use as a few-shot exemplar: keep the intro + the options block,
    drop the bulk of the timeline (keeps the prompt within the context window)."""
    i = q.rfind("Given the role-tagged")
    head = q[:240].rsplit("\n", 1)[0]
    tail = q[i:] if i >= 0 else q[-500:]
    return f"{head}\n...[timeline abbreviated]...\n{tail}"


def build_system(train_rows) -> str:
    ex = train_rows[:2]
    parts = [
        "You are a clinical decision model. You receive a patient's role-tagged event timeline "
        "up to a decision point and five options (A-E); exactly one is the actual next recorded "
        "action. Reason briefly if useful, then end your reply with a line in EXACTLY this "
        "format:\nAnswer: X\nwhere X is one of A, B, C, D, or E. Output nothing after that line.",
    ]
    for k, r in enumerate(ex, 1):
        parts.append(f"\nExample {k}:\n{abbrev(r['question'])}\nAnswer: {r['answer']}")
    return "\n".join(parts)


def run(model_name, rows, system, tok, llm, SamplingParams, think, max_tokens):
    prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": r["question"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=think)
        for r in rows
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=max_tokens))
    n = len(rows)
    correct = parsed = chose_e = 0
    for r, o in zip(rows, outs):
        pred = extract(o.outputs[0].text)
        if len(pred) == 1 and pred in "ABCDE":
            parsed += 1
        if pred == "E":
            chose_e += 1
        if pred == r["answer"]:
            correct += 1
    return dict(model=model_name, condition="think" if think else "no_think", n=n,
                accuracy=round(correct / n, 4), format_rate=round(parsed / n, 4),
                chose_E_rate=round(chose_e / n, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/orcd/pool/007/joshinou/tte_rl_data/action_eval.jsonl")
    ap.add_argument("--train", default="/orcd/pool/007/joshinou/tte_rl_data/action_train.jsonl")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--out", default="/orcd/pool/007/joshinou/tte_rl_data/ceiling_eval.json")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    rows = [json.loads(x) for x in open(args.eval)][: args.n]
    train_rows = [json.loads(x) for x in open(args.train)][:2]   # few-shot exemplars (disjoint split)
    system = build_system(train_rows)
    maj = max(sum(r["answer"] == k for r in rows) for k in "ABCD") / len(rows)
    print(f"eval n={len(rows)} | majority baseline={maj:.3f} | random(4-way)=0.25", flush=True)
    print(f"system prompt ({len(system)} chars) includes format + 2 few-shot examples", flush=True)

    models = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"]
    results = []
    for mname in models:
        print(f"\n=== {mname} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(mname)
        llm = LLM(model=mname, dtype="bfloat16", gpu_memory_utilization=0.88,
                  max_model_len=8192, enforce_eager=False)
        for think, mt in [(False, 32), (True, 3072)]:
            res = run(mname, rows, system, tok, llm, SamplingParams, think, mt)
            res["majority_baseline"] = round(maj, 4)
            results.append(res)
            print(f"  {res['condition']:8s} acc={res['accuracy']:.3f} "
                  f"format={res['format_rate']:.3f} chose_E={res['chose_E_rate']:.3f}", flush=True)
        del llm, tok
        gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass

    Path(args.out).write_text(json.dumps(
        dict(baseline=round(maj, 4), n=len(rows), results=results), indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
