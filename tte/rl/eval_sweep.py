"""Sweep every SFT checkpoint x {normal, timeline-ablated} held-out accuracy.
If ablated (options-only) accuracy rises across checkpoints, the model is learning a
construction shortcut rather than reading the timeline."""
from __future__ import annotations
import argparse, glob, json, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "environments" / "mimic_action"))
from mimic_action import SYSTEM_PROMPT, extract_letter


def acc_on(llm, tok, SamplingParams, rows):
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["question"]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16))
    c = sum(extract_letter(o.outputs[0].text) == r["answer"] for r, o in zip(rows, outs))
    return round(c / len(rows), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--normal", default="/orcd/pool/007/joshinou/tte_rl_data/action_eval.jsonl")
    ap.add_argument("--ablated", default="/orcd/pool/007/joshinou/tte_rl_data/action_eval_ablated.jsonl")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="/orcd/pool/007/joshinou/tte_rl_data/sweep_real.json")
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    normal = [json.loads(x) for x in open(args.normal)][: args.n]
    ablated = [json.loads(x) for x in open(args.ablated)][: args.n]
    maj = max(sum(r["answer"] == k for r in normal) for k in "ABCD") / len(normal)
    ckpts = sorted(glob.glob(f"{args.weights_dir}/step_*"), key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))
    print(f"baseline={maj:.3f} | {len(ckpts)} checkpoints")
    res = []
    for c in ckpts:
        step = int(re.search(r"step_(\d+)", c).group(1))
        tok = AutoTokenizer.from_pretrained(c)
        llm = LLM(model=c, dtype="bfloat16", gpu_memory_utilization=0.88, max_model_len=3072, enforce_eager=True)
        na, aa = acc_on(llm, tok, SamplingParams, normal), acc_on(llm, tok, SamplingParams, ablated)
        res.append({"step": step, "normal_acc": na, "ablated_acc": aa, "gap": round(na - aa, 4)})
        print(f"[SWEEP] step={step} normal={na:.3f} ablated(options-only)={aa:.3f} gap={na-aa:+.3f}", flush=True)
        del llm, tok
        import gc; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception:
            pass
    json.dump({"baseline": round(maj, 4), "results": res}, open(args.out, "w"), indent=2)
    print(f"[SWEEP] wrote {args.out}")
    print("[SWEEP] READ: ablated ~= baseline => uses timeline (good). ablated rising toward normal => option shortcut.")


if __name__ == "__main__":
    main()
