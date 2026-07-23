"""Task-ceiling via Prime Intellect inference API: run strong hosted models on the MIMIC
next-action MCQ to settle whether the task has learnable signal at all.

Answer parsing (robust): find the model's DECLARED answer via format regexes
("answer is X", "**X.**", "X. <option text>"), reading content or the reasoning field,
after stripping any <think>...</think>. Falls back to the first standalone A-E letter.
NOT last-letter (which grabs stray letters from the explanation).

  PRIME_API_KEY=... python pi_ceiling.py --n 150 \
      --models Qwen/Qwen3-235B-A22B-Instruct-2507 deepseek/deepseek-chat-v3.1 qwen/qwen3-8b
"""
from __future__ import annotations
import argparse, json, os, re
from concurrent.futures import ThreadPoolExecutor, as_completed

# declared-answer patterns, tried in order on the answer zone
_DECL = re.compile(r"(?:final answer|correct answer|answer|best option|option|choice)\b[^A-Za-z0-9\n]{0,12}\**\s*([A-E])\b", re.I)
_BOLD = re.compile(r"\*\*\s*([A-E])\s*[\.\)\*]")
_LEAD = re.compile(r"^\s*\**\s*([A-E])\b")          # answer at very start of the zone
_LETTER = re.compile(r"\b([A-E])\b")


def extract(content: str | None, reasoning: str | None = "") -> str:
    for raw in (content or "", reasoning or ""):
        if not raw.strip():
            continue
        zone = re.split(r"</think>", raw)[-1]        # answer sits after reasoning
        for rx in (_LEAD, _DECL, _BOLD):
            m = rx.search(zone)
            if m:
                return m.group(1).upper()
        letters = _LETTER.findall(zone)
        if letters:
            return letters[0]                         # FIRST standalone letter, not last
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/orcd/pool/007/joshinou/tte_rl_data/action_eval.jsonl")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default="/orcd/pool/007/joshinou/tte_rl_data/ceiling_pi.json")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(base_url="https://api.pinference.ai/api/v1",
                    api_key=os.environ["PRIME_API_KEY"])

    rows = [json.loads(x) for x in open(args.eval)][: args.n]
    maj = max(sum(r["answer"] == k for r in rows) for k in "ABCD") / len(rows)
    print(f"eval n={len(rows)} | majority baseline={maj:.3f} | random(4-way)=0.25", flush=True)

    def ask(model, r):
        try:
            resp = client.chat.completions.create(
                model=model, temperature=0.0, max_tokens=args.max_tokens,
                messages=[{"role": "user", "content": r["question"]}])
            m = resp.choices[0].message
            return extract(m.content, getattr(m, "reasoning", "")), r["answer"]
        except Exception as e:
            return f"ERR:{type(e).__name__}", r["answer"]

    results = []
    for model in args.models:
        print(f"\n=== {model} ===", flush=True)
        correct = parsed = chose_e = errs = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(ask, model, r) for r in rows]
            for i, f in enumerate(as_completed(futs), 1):
                pred, gt = f.result()
                if pred.startswith("ERR:"):
                    errs += 1
                    continue
                if len(pred) == 1 and pred in "ABCDE":
                    parsed += 1
                if pred == "E":
                    chose_e += 1
                if pred == gt:
                    correct += 1
                if i % 50 == 0:
                    print(f"  {i}/{len(rows)}  acc={correct/i:.3f}", flush=True)
        n = len(rows)
        res = dict(model=model, n=n, accuracy=round(correct / n, 4),
                   format_rate=round(parsed / n, 4), chose_E_rate=round(chose_e / n, 4),
                   errors=errs, majority_baseline=round(maj, 4))
        results.append(res)
        print(f"  => acc={res['accuracy']:.3f}  parsed={res['format_rate']:.3f}  "
              f"chose_E={res['chose_E_rate']:.3f}  errors={errs}", flush=True)

    json.dump(dict(baseline=round(maj, 4), n=len(rows), results=results),
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
