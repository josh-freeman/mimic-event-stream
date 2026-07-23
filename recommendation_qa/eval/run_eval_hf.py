"""Transformers-backend fallback for the recommendation-QA eval (no vLLM / no llguidance).

Same grading contract as run_eval.py (option log-probability, thinking +
non-thinking, temp-0 greedy), but scores directly from HF `transformers` logits
so it needs no vLLM (whose `llguidance` Rust build was fragile on this cluster).
Reuses the pure helpers + grading from run_eval.py / grade.py so behaviour and
output schema are identical (predictions_<mode>.jsonl + summary.csv).

CLI mirrors run_eval.py:
  python -m recommendation_qa.eval.run_eval_hf --qa-glob 'recommendation_qa/data/task*_*.jsonl' \
      --model Qwen/Qwen3-8B --mode nonthinking --out-dir recommendation_qa/data/eval [--limit N]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Sequence

# Allow ``python recommendation_qa/eval/run_eval_hf.py`` (script mode) to resolve ``tte``.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from recommendation_qa.eval import grade  # noqa: E402
from recommendation_qa.eval.run_eval import (  # noqa: E402
    apply_template,
    build_summary,
    build_user_content,
    extract_slices,
    load_items,
    parse_trace_letter,
    write_predictions,
)

logger = logging.getLogger(__name__)
SEED = 0
MAX_MODEL_LEN = 8192


def _letter_token_ids(tokenizer, letters: Sequence[str]) -> Dict[str, list]:
    """Map each option letter to the candidate token ids it may surface as.

    After ``"Answer:"`` the model emits the SPACE-PREFIXED token (" A"), not the
    bare letter — scoring only "A" reads a near-zero-probability token and yields
    noise. We therefore collect candidate ids for both the space-prefixed and the
    bare variant (first token of each encoding) and later score the MAX logprob
    across them.
    """
    out: Dict[str, list] = {}
    for letter in letters:
        cands: list[int] = []
        for variant in (" " + letter, letter):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if ids and ids[0] not in cands:
                cands.append(ids[0])
        out[letter] = cands
    return out


def evaluate_hf(items: List[dict], model: str, mode: str, max_thinking_tokens: int) -> List[dict]:
    """Score items with a transformers model (greedy, temp 0)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    thinking = mode == "thinking"
    logger.info("loading %s via transformers (mode=%s) ...", model, mode)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model)
    # Load then move to GPU explicitly with .to() — avoids the `accelerate`
    # dependency that `device_map=` pulls in (single-GPU needs no sharding).
    hf_model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hf_model = hf_model.to(device)
    hf_model.eval()

    records: List[dict] = []
    for i, item in enumerate(items):
        letters = sorted(item.get("options", {}))
        base_prompt = apply_template(tokenizer, build_user_content(item), thinking)
        trace = ""
        if thinking:
            enc = tokenizer(base_prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = hf_model.generate(
                    **enc, max_new_tokens=max_thinking_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tokenizer.eos_token_id,
                )
            trace = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            trace = trace.split("</think>")[0]
            score_prompt = f"{base_prompt}{trace}</think>\n\nAnswer: **"
        else:
            # Qwen3 answers in markdown bold ("Answer: **A**"); the letter is the
            # token right AFTER "**" (confirmed by recommendation_qa/eval/_diag_prompt.py).
            score_prompt = f"{base_prompt}Answer: **"

        enc = tokenizer(score_prompt, return_tensors="pt", truncation=True,
                        max_length=MAX_MODEL_LEN).to(device)
        with torch.no_grad():
            logits = hf_model(**enc).logits[0, -1, :]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        lt = _letter_token_ids(tokenizer, letters)
        per_option = {
            L: (max(float(logprobs[tid]) for tid in cands) if cands else float("-inf"))
            for L, cands in lt.items()
        }
        for L in letters:
            per_option.setdefault(L, float("-inf"))
        predicted = grade.logprobs_to_letter(per_option)
        gold = str(item.get("correct_answer", ""))
        slices = extract_slices(item)
        rec = {
            "qa_id": item.get("qa_id"),
            "cohort": slices["cohort"], "ground_truth_type": slices["ground_truth_type"],
            "dataset": slices["dataset"], "mode": mode,
            "per_option_logprob": {k: (None if v == float("-inf") else v) for k, v in per_option.items()},
            "predicted": predicted, "correct": gold,
            "is_correct": grade.is_correct(predicted, gold),
        }
        if thinking:
            tl = parse_trace_letter(trace, letters)
            rec["format_agrees"] = (tl == predicted) if tl else False
        records.append(rec)
        if (i + 1) % 25 == 0:
            logger.info("  scored %d/%d (mode=%s)", i + 1, len(items), mode)
    logger.info("evaluated %d items (mode=%s)", len(records), mode)
    return records


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qa-glob", default="recommendation_qa/data/task*_*.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--mode", choices=["thinking", "nonthinking"], required=True)
    ap.add_argument("--out-dir", default="recommendation_qa/data/eval")
    ap.add_argument("--max-thinking-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    items = load_items(args.qa_glob, limit=args.limit)
    if not items:
        logger.error("no items matched %s", args.qa_glob)
        return 1
    logger.info("loaded %d items", len(items))
    records = evaluate_hf(items, args.model, args.mode, args.max_thinking_tokens)
    out_dir = Path(args.out_dir)
    write_predictions(records, out_dir, args.mode)
    summary = build_summary(out_dir)
    logger.info("wrote summary -> %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
