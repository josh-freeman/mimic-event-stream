"""Build answer-conditioned synthetic-CoT SFT data from the balanced panel split.

An offline teacher sees the original question *and* its gold answer, then writes a
short post-hoc rationale ending in ``Answer: X``.  The gold-answer instruction is
never stored in the student prompt.  Only strictly valid completions are retained,
and a panel is kept only when all four A-D members are valid; this preserves the
25% options-only invariant of the panel dataset.

The intended workflow is sequential and fits the two-GPU user quota comfortably:

1. one H200 runs an 8B vLLM teacher and writes local synthetic traces;
2. after generation completes, one H200 SFTs a 1.7B student on those traces.

Example::

  python tte/rl/build_sft_cot.py \
      --train /orcd/pool/007/joshinou/tte_rl_data/panel_v1/action_train.jsonl \
      --model Qwen/Qwen3-8B \
      --out-dir /orcd/pool/007/joshinou/tte_rl_data/panel_v1/sft_cot_8b

The output is MIMIC-derived and must remain local.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from collections import Counter, defaultdict
from pathlib import Path


TEACHER_SYSTEM_PROMPT = """\
You create concise synthetic reasoning traces for a clinical next-action prediction task.
The user supplies a patient timeline, four candidate actions, and the known correct answer.
Write a direct analysis of how the visible timeline can support that answer, without inventing
facts absent from the timeline. If the evidence is weak,
describe cautious workflow or recording-pattern evidence rather than fabricating a clinical
indication. Do not mention that an answer, label, or solution was supplied to you. End with
exactly one final line in the form `Answer: X`, with nothing after it.
"""

_FINAL_ANSWER = re.compile(r"(?:^|\n)Answer:\s*([A-D])\s*$", re.I)
_ANY_ANSWER = re.compile(r"\bAnswer:\s*([A-D])\b", re.I)
_DISCLOSURE = re.compile(
    r"\b(?:the\s+)?(?:given|provided|supplied|known|gold|target|correct)\s+(?:the\s+)?(?:answer|label|solution)\b"
    r"|\b(?:answer|label|solution)\s+(?:was|is)\s+(?:given|provided|supplied)\b",
    re.I,
)
_REFUSAL = re.compile(r"\b(?:I cannot|I can't|unable to|cannot determine|insufficient information)\b", re.I)


def split_completion(text: str) -> tuple[str, str]:
    """Split a Qwen completion into its visible rationale and terminal answer.

    With thinking enabled, the generation prompt already contains ``<think>`` and
    vLLM returns ``internal work</think>visible response``.  The internal work is
    teacher scratch space, not the rationale we want to distill, so retain only
    the text after the final closing tag.
    """
    completion = text.strip()
    final = _FINAL_ANSWER.search(completion)
    if final is None:  # This helper is deliberately strict even when called directly.
        raise ValueError("completion has no terminal answer")
    reasoning = completion[:final.start()].strip()
    if re.search(r"</think>", reasoning, re.I):
        reasoning = re.split(r"</think>", reasoning, flags=re.I)[-1]
    reasoning = re.sub(r"^\s*<think>\s*", "", reasoning, flags=re.I)
    return reasoning.strip(), final.group(1).upper()


def teacher_messages(row: dict) -> list[dict[str, str]]:
    """Teacher-only chat messages containing the gold answer condition."""
    answer = str(row["answer"]).upper()
    if answer not in "ABCD" or len(answer) != 1:
        raise ValueError(f"{row.get('qa_id')}: invalid answer {answer!r}")
    options = row.get("options")
    if not isinstance(options, dict) or answer not in options:
        raise ValueError(f"{row.get('qa_id')}: missing structured options")
    instruction = (
        f"\n\nSynthetic-trace instruction (not part of the student input):\n"
        f"The known correct answer is {answer}: {options[answer]}\n"
        "Write 2-6 concise sentences (at most 120 words) grounded in the visible timeline, then end with "
        f"the exact line `Answer: {answer}`."
    )
    return [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": row["question"] + instruction},
    ]


def validate_completion(
    text: str,
    answer: str,
    *,
    min_reasoning_words: int = 12,
    max_reasoning_words: int = 220,
) -> tuple[bool, str]:
    """Validate answer, format, disclosure, and a bounded non-empty rationale."""
    completion = text.strip()
    final = _FINAL_ANSWER.search(completion)
    if final is None:
        return False, "missing_final_answer"
    if final.group(1).upper() != answer.upper():
        return False, "wrong_answer"
    reasoning, _ = split_completion(completion)
    if re.search(r"</?think>", reasoning, re.I):
        return False, "malformed_thinking_tags"
    visible_completion = f"{reasoning}\nAnswer: {final.group(1).upper()}"
    if len(_ANY_ANSWER.findall(visible_completion)) != 1:
        return False, "multiple_answers"
    if _DISCLOSURE.search(reasoning):
        return False, "discloses_answer_conditioning"
    if _REFUSAL.search(reasoning):
        return False, "refusal_or_no_evidence"
    n_words = len(re.findall(r"\b\w+\b", reasoning))
    if n_words < min_reasoning_words:
        return False, "reasoning_too_short"
    if n_words > max_reasoning_words:
        return False, "reasoning_too_long"
    return True, "ok"


def complete_panel_records(
    rows: list[dict],
    accepted: dict[str, str],
    *,
    student_system_prompt: str,
    teacher_model: str,
) -> tuple[list[dict], dict[str, int]]:
    """Keep only all-valid four-row panels and build student chat records."""
    panels: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        panels[row["candidate_set_id"]].append(row)

    output: list[dict] = []
    dropped: Counter[str] = Counter()
    for panel_id, members in sorted(panels.items()):
        if len(members) != 4 or {m["answer"] for m in members} != set("ABCD"):
            dropped["malformed_source_panel"] += 1
            continue
        if any(m["qa_id"] not in accepted for m in members):
            dropped["incomplete_teacher_panel"] += 1
            continue
        for row in sorted(members, key=lambda r: r["answer"]):
            reasoning, answer = split_completion(accepted[row["qa_id"]])
            output.append({
                "messages": [
                    {"role": "system", "content": student_system_prompt},
                    {"role": "user", "content": row["question"]},
                    {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": f"Answer: {answer}",
                    },
                ],
                "chat_template_kwargs": {"enable_thinking": True},
                "qa_id": row["qa_id"],
                "candidate_set_id": panel_id,
                "teacher_model": teacher_model,
                "synthetic_cot": True,
            })
    return output, dict(dropped)


def _load_rows(path: Path, n: int) -> list[dict]:
    rows = [json.loads(line) for line in path.open()]
    if n > 0:
        if n % 4:
            raise ValueError("--n must be a multiple of 4 so panels remain complete")
        rows = rows[:n]
    panel_counts = Counter(row.get("candidate_set_id") for row in rows)
    if not panel_counts or any(panel_id is None or count != 4 for panel_id, count in panel_counts.items()):
        raise ValueError("input must contain complete contiguous four-row panels")
    return rows


def _load_accepted(path: Path) -> dict[str, str]:
    accepted: dict[str, str] = {}
    if not path.exists():
        return accepted
    for line in path.open():
        record = json.loads(line)
        accepted[record["qa_id"]] = record["completion"]
    return accepted


def _student_contract() -> str:
    env_dir = Path(__file__).parent / "environments" / "mimic_action"
    sys.path.insert(0, str(env_dir))
    from mimic_action import SYSTEM_PROMPT

    return SYSTEM_PROMPT


def rendered_token_stats(tokenizer, records: list[dict], seq_len: int) -> dict[str, int | float]:
    """Audit the actual Qwen chat rendering before SFT can truncate examples."""
    lengths = []
    for record in records:
        rendered = tokenizer.apply_chat_template(
            record["messages"],
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
        )
        # vLLM's tokenizer wrapper may return a BatchEncoding-like mapping,
        # whereas transformers normally returns the input-id list directly.
        if isinstance(rendered, Mapping):
            rendered = rendered["input_ids"]
        if rendered and isinstance(rendered[0], list):
            if len(rendered) != 1:
                raise ValueError("expected one rendered sequence per SFT record")
            rendered = rendered[0]
        lengths.append(len(rendered))
    lengths.sort()
    if not lengths:
        return {"count": 0, "over_seq_len": 0}

    def percentile(q: float) -> int:
        return lengths[round((len(lengths) - 1) * q)]

    return {
        "count": len(lengths),
        "min": lengths[0],
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": lengths[-1],
        "seq_len": seq_len,
        "over_seq_len": sum(length > seq_len for length in lengths),
        "over_seq_len_rate": round(sum(length > seq_len for length in lengths) / len(lengths), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--train",
        default="/orcd/pool/007/joshinou/tte_rl_data/panel_v1/action_train.jsonl",
    )
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--samples-per-item", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--min-panel-coverage", type=float, default=0.95)
    ap.add_argument("--student-seq-len", type=int, default=3072)
    ap.add_argument(
        "--out-dir",
        default="/orcd/pool/007/joshinou/tte_rl_data/panel_v1/sft_cot_8b",
    )
    args = ap.parse_args()

    from datasets import Dataset
    from vllm import LLM, SamplingParams

    rows = _load_rows(Path(args.train), args.n)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    generations_path = out / "generations.jsonl"
    rejections_path = out / "rejections.jsonl"
    loaded = _load_accepted(generations_path)
    answers = {row["qa_id"]: row["answer"] for row in rows}
    invalid_resumed: Counter[str] = Counter()
    accepted: dict[str, str] = {}
    for qa_id, completion in loaded.items():
        if qa_id not in answers:
            continue
        valid, reason = validate_completion(completion, answers[qa_id])
        if valid:
            accepted[qa_id] = completion
        else:
            invalid_resumed[reason] += 1
    pending = [row for row in rows if row["qa_id"] not in accepted]

    print(
        f"teacher={args.model} rows={len(rows)} resumed={len(accepted)} "
        f"pending={len(pending)} samples/item={args.samples_per_item}"
    )
    rejection_counts: Counter[str] = Counter()
    if pending:
        llm = LLM(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=0.90,
            max_model_len=4096,
            enforce_eager=True,
        )
        tokenizer = llm.get_tokenizer()
        sampling = SamplingParams(
            n=args.samples_per_item,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    teacher_messages(row),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                for row in batch
            ]
            outputs = llm.generate(prompts, sampling)
            newly_accepted: list[dict] = []
            new_rejections: list[dict] = []
            for row, output in zip(batch, outputs):
                chosen = None
                reasons: list[str] = []
                for sample_index, candidate in enumerate(output.outputs):
                    if candidate.finish_reason == "length":
                        reason = "truncated"
                        reasons.append(reason)
                        new_rejections.append({
                            "qa_id": row["qa_id"],
                            "sample_index": sample_index,
                            "reason": reason,
                            "finish_reason": candidate.finish_reason,
                            "completion": candidate.text,
                        })
                        continue
                    valid, reason = validate_completion(candidate.text, row["answer"])
                    reasons.append(reason)
                    if valid:
                        chosen = candidate.text.strip()
                        break
                    new_rejections.append({
                        "qa_id": row["qa_id"],
                        "sample_index": sample_index,
                        "reason": reason,
                        "finish_reason": candidate.finish_reason,
                        "completion": candidate.text,
                    })
                if chosen is None:
                    rejection_counts.update(reasons or ["no_completion"])
                    continue
                accepted[row["qa_id"]] = chosen
                newly_accepted.append({
                    "qa_id": row["qa_id"],
                    "candidate_set_id": row["candidate_set_id"],
                    "answer": row["answer"],
                    "completion": chosen,
                    "teacher_model": args.model,
                })
            with generations_path.open("a") as f:
                for record in newly_accepted:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            with rejections_path.open("a") as f:
                for record in new_rejections:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done = min(start + len(batch), len(pending))
            print(
                f"generated {done}/{len(pending)} pending rows; "
                f"accepted_total={len(accepted)}/{len(rows)}",
                flush=True,
            )

    sft, dropped_panels = complete_panel_records(
        rows,
        accepted,
        student_system_prompt=_student_contract(),
        teacher_model=args.model,
    )
    total_panels = len(rows) // 4
    kept_panels = len(sft) // 4
    coverage = kept_panels / max(1, total_panels)
    label_balance = Counter(
        next(m["content"] for m in record["messages"] if m["role"] == "assistant")[-1]
        for record in sft
    )
    if "tokenizer" not in locals():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
    token_stats = rendered_token_stats(tokenizer, sft, args.student_seq_len)
    manifest = {
        "teacher_model": args.model,
        "source": str(Path(args.train)),
        "requested_rows": len(rows),
        "valid_teacher_rows": len(accepted),
        "kept_panels": kept_panels,
        "total_panels": total_panels,
        "panel_coverage": coverage,
        "kept_rows": len(sft),
        "label_balance": dict(sorted(label_balance.items())),
        "dropped_panels": dropped_panels,
        "rejection_counts_last_run": dict(rejection_counts),
        "invalid_resumed_records": dict(invalid_resumed),
        "answer_conditioned": True,
        "rationale_type": "synthetic_post_hoc",
        "rendered_token_stats": token_stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if coverage < args.min_panel_coverage:
        raise SystemExit(
            f"panel coverage {coverage:.1%} is below required {args.min_panel_coverage:.1%}; "
            "rerun to retry rejected rows"
        )
    if token_stats["over_seq_len"]:
        raise SystemExit(
            f"{token_stats['over_seq_len']} examples exceed student seq_len "
            f"{args.student_seq_len}; increase --student-seq-len/config before training"
        )
    Dataset.from_list(sft).to_parquet(str(out / "train.parquet"))
    print(json.dumps(manifest, indent=2))
    print(f"synthetic-CoT SFT data -> {out / 'train.parquet'}")


if __name__ == "__main__":
    main()
