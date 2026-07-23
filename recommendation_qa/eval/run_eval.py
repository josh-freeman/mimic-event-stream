"""Qwen3 evaluation runner for the recommendation QA benchmark (Task 3).

Scores Qwen3-8B on the deterministic Task-1/2 QA JSONL by **option
log-probability** (no output-format parsing), in either thinking or
non-thinking mode, and writes per-item predictions plus a commit-safe
``summary.csv`` sliced by ``cohort`` / ``ground_truth_type`` / ``dataset`` /
``mode``.

Design (see ``recommendation_qa/prompts/task3_qwen3_eval.md`` §"Serving & grading design"):
  * vLLM **offline** ``LLM`` API, loaded once; greedy (temperature 0) decoding.
  * Prompt = ``vignette + question + options`` rendered through the Qwen3 chat
    template with ``enable_thinking`` toggled per mode.
  * Non-thinking: append ``"Answer:"``, decode one token with ``logprobs``, read
    each option letter's log-prob from the top-k, argmax via
    :func:`recommendation_qa.eval.grade.logprobs_to_letter`.
  * Thinking: first decode a bounded reasoning trace (stop at ``</think>``),
    append it + ``"</think>\n\nAnswer:"``, then score the same single-token
    option log-probs. Also records whether a letter parsed from the trace text
    agrees with the log-prob argmax (``format_agrees`` diagnostic).

vLLM/torch are imported **lazily** inside the functions that need a GPU, so
``python run_eval.py --help`` and ``--dry-render`` work on CPU without vLLM.
"""
from __future__ import annotations

import argparse
import csv
import glob as globmod
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Allow ``python recommendation_qa/eval/run_eval.py`` (script mode) to resolve the ``tte``
# package by putting the repo root on sys.path before importing it.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from recommendation_qa.eval import grade  # noqa: E402  (after sys.path bootstrap)

logger = logging.getLogger("recommendation_qa.eval.run_eval")

DEFAULT_QA_GLOB = "recommendation_qa/data/task*_*.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_OUT_DIR = "recommendation_qa/data/eval"
DEFAULT_MAX_THINKING_TOKENS = 2048
MAX_MODEL_LEN = 8192
TOPK_LOGPROBS = 20
SEED = 0

SLICE_KEYS = ["cohort", "ground_truth_type", "dataset"]
# Regex for a final answer letter near the end of a thinking trace.
_LETTER_RE = re.compile(r"\b([A-E])\b")


# --------------------------------------------------------------------------- #
# Item loading & slice extraction                                             #
# --------------------------------------------------------------------------- #
def load_items(qa_glob: str, limit: Optional[int] = None) -> List[dict]:
    """Load QA items from all JSONL files matching ``qa_glob``.

    Args:
        qa_glob: Glob pattern (relative to CWD or absolute) for QA JSONL files.
        limit: Optional cap on the number of items (for dry runs).

    Returns:
        A list of parsed QA item dicts, in stable (sorted-path, file-order).

    Raises:
        FileNotFoundError: If the glob matches no files.
    """
    paths = sorted(globmod.glob(qa_glob))
    if not paths:
        raise FileNotFoundError(f"no QA JSONL files matched glob: {qa_glob!r}")
    items: List[dict] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                items.append(json.loads(line))
                if limit is not None and len(items) >= limit:
                    logger.info("reached --limit=%d; stopping load", limit)
                    return items
    logger.info("loaded %d QA items from %d file(s)", len(items), len(paths))
    return items


def extract_slices(item: dict) -> Dict[str, str]:
    """Extract slice values (cohort / ground_truth_type / dataset) robustly.

    Top-level keys are preferred; when absent (older QA shape) values are
    inferred from ``qa_id`` / ``metadata`` so slicing never silently collapses.

    Args:
        item: A QA item dict.

    Returns:
        Mapping with keys ``cohort``, ``ground_truth_type``, ``dataset``.
    """
    qa_id = str(item.get("qa_id", ""))

    dataset = item.get("dataset")
    if not dataset:
        if qa_id.startswith("ehrshot"):
            dataset = "ehrshot"
        elif qa_id.startswith("mimic4"):
            dataset = "mimic4"
        else:
            dataset = "unknown"

    cohort = item.get("cohort")
    if not cohort:
        tid = str(item.get("task_id", ""))
        if "c1" in tid or "aki" in tid:
            cohort = "c1_aki_rrt"
        elif "c2" in tid or "vaso" in tid:
            cohort = "c2_vasopressor"
        elif "c3" in tid or "sepsis" in tid:
            cohort = "c3_sepsis_fluid"
        else:
            cohort = "generic"

    gtt = item.get("ground_truth_type")
    if not gtt:
        meta = item.get("metadata") or {}
        grader = meta.get("grader") or {}
        gtt = grader.get("regime") or "unknown"

    return {"cohort": str(cohort), "ground_truth_type": str(gtt), "dataset": str(dataset)}


# --------------------------------------------------------------------------- #
# Prompt rendering                                                            #
# --------------------------------------------------------------------------- #
def render_options(options: Dict[str, str]) -> str:
    """Render an options dict as ``A. ...`` lines, sorted by letter."""
    return "\n".join(f"{letter}. {options[letter]}" for letter in sorted(options))


def build_user_content(item: dict) -> str:
    """Assemble the user-message content for a QA item."""
    vignette = str(item.get("vignette", "")).strip()
    question = str(item.get("question", "")).strip()
    rendered = render_options(item.get("options", {}))
    return (
        f"{vignette}\n\n{question}\n{rendered}\n\n"
        "Respond with the single letter of the best option."
    )


def apply_template(tokenizer, content: str, thinking: bool) -> str:
    """Render the Qwen3 chat template, tolerating older tokenizers.

    Newer Qwen3 tokenizers accept ``enable_thinking``. If a tokenizer rejects
    that kwarg we fall back to templating without it and, for non-thinking,
    append the ``/no_think`` soft switch to the user content.

    Args:
        tokenizer: The HF tokenizer from ``llm.get_tokenizer()``.
        content: User-message content.
        thinking: Whether to enable the reasoning trace.

    Returns:
        The rendered prompt string (with generation prompt appended).
    """
    messages = [{"role": "user", "content": content}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
    except (TypeError, ValueError):
        logger.warning(
            "tokenizer rejected enable_thinking=%s; using /no_think fallback",
            thinking,
        )
        if not thinking:
            messages = [{"role": "user", "content": content + " /no_think"}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


# --------------------------------------------------------------------------- #
# Log-prob scoring (pure over vLLM output structures)                         #
# --------------------------------------------------------------------------- #
def score_letters(logprob_entry, letters: Sequence[str], tokenizer=None) -> Dict[str, float]:
    """Read per-letter log-probs from a single vLLM logprob position.

    Args:
        logprob_entry: ``out.outputs[0].logprobs[0]`` — a mapping
            ``{token_id: Logprob(logprob=..., decoded_token=...)}``.
        letters: Option letters to score.
        tokenizer: optional HF tokenizer. Used as a robust fallback to decode a
            token id when the vLLM ``Logprob`` object lacks ``decoded_token``
            (the attribute name has varied across vLLM versions). Without this
            fallback a name mismatch would silently return all ``-inf`` and the
            argmax would always pick the lexicographically smallest letter.

    Returns:
        Mapping letter -> log-prob; letters absent from the top-k are ``-inf``.
    """
    result: Dict[str, float] = {letter: float("-inf") for letter in letters}
    if not logprob_entry:
        return result
    for token_id, logprob_obj in logprob_entry.items():
        token = getattr(logprob_obj, "decoded_token", None)
        if token is None and tokenizer is not None:
            try:
                token = tokenizer.decode([int(token_id)])
            except Exception:  # noqa: BLE001 - decode is best-effort
                token = None
        if token is None:
            continue
        stripped = token.strip()
        if stripped in result:
            lp = float(logprob_obj.logprob)
            if lp > result[stripped]:
                result[stripped] = lp
    return result


def parse_trace_letter(text: str, letters: Sequence[str]) -> Optional[str]:
    """Parse the last standalone option letter mentioned in a trace, if any."""
    valid = set(letters)
    found = [m.group(1) for m in _LETTER_RE.finditer(text) if m.group(1) in valid]
    return found[-1] if found else None


# --------------------------------------------------------------------------- #
# Evaluation core (needs a GPU / vLLM)                                        #
# --------------------------------------------------------------------------- #
def evaluate(items: List[dict], model: str, mode: str, max_thinking_tokens: int) -> List[dict]:
    """Run the log-prob evaluation over ``items`` for one decoding ``mode``.

    Imports vLLM lazily so this module stays importable on CPU-only hosts.

    Args:
        items: QA item dicts.
        model: HF model id / path.
        mode: ``"thinking"`` or ``"nonthinking"``.
        max_thinking_tokens: Cap on reasoning-trace tokens (thinking mode only).

    Returns:
        Per-item prediction record dicts (see :func:`main` for the schema).
    """
    from vllm import LLM, SamplingParams  # lazy: keeps --help/--dry-render GPU-free

    thinking = mode == "thinking"
    logger.info("loading model=%s (mode=%s) ...", model, mode)
    llm = LLM(
        model=model,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        max_model_len=MAX_MODEL_LEN,
        seed=SEED,
        # enforce_eager disables the torch.compile/inductor + CUDA-graph pipeline,
        # which at runtime JIT-compiles a cuda_utils.c needing Python.h — absent for
        # the uv-managed standalone Python on the compute node. Eager mode avoids
        # that gcc step; negligible perf cost for a few-hundred-item eval.
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()

    base_prompts = [apply_template(tokenizer, build_user_content(it), thinking) for it in items]

    # Thinking mode: batch-decode reasoning traces first, then append them.
    traces: List[str] = [""] * len(items)
    if thinking:
        think_params = SamplingParams(
            temperature=0.0,
            max_tokens=max_thinking_tokens,
            stop=["</think>"],
            seed=SEED,
        )
        logger.info("decoding %d reasoning traces ...", len(items))
        trace_outs = llm.generate(base_prompts, think_params)
        traces = [o.outputs[0].text for o in trace_outs]
        score_prompts = [
            f"{base_prompts[i]}{traces[i]}</think>\n\nAnswer: **" for i in range(len(items))
        ]
    else:
        score_prompts = [f"{p}Answer: **" for p in base_prompts]

    score_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=TOPK_LOGPROBS,
        seed=SEED,
    )
    logger.info("scoring %d option-logprob positions ...", len(items))
    score_outs = llm.generate(score_prompts, score_params)

    records: List[dict] = []
    for idx, item in enumerate(items):
        letters = sorted(item.get("options", {}))
        logprob_positions = score_outs[idx].outputs[0].logprobs
        entry = logprob_positions[0] if logprob_positions else {}
        per_option = score_letters(entry, letters, tokenizer=tokenizer)
        predicted = grade.logprobs_to_letter(per_option)
        gold = str(item.get("correct_answer", ""))
        slices = extract_slices(item)
        record = {
            "qa_id": item.get("qa_id"),
            "cohort": slices["cohort"],
            "ground_truth_type": slices["ground_truth_type"],
            "dataset": slices["dataset"],
            "mode": mode,
            "per_option_logprob": {k: (None if v == float("-inf") else v) for k, v in per_option.items()},
            "predicted": predicted,
            "correct": gold,
            "is_correct": grade.is_correct(predicted, gold),
        }
        if thinking:
            trace_letter = parse_trace_letter(traces[idx], letters)
            record["format_agrees"] = (trace_letter == predicted) if trace_letter else False
        records.append(record)
    logger.info("evaluated %d items (mode=%s)", len(records), mode)
    return records


# --------------------------------------------------------------------------- #
# Output writing                                                              #
# --------------------------------------------------------------------------- #
def write_predictions(records: List[dict], out_dir: Path, mode: str) -> Path:
    """Write per-item predictions to ``predictions_<mode>.jsonl`` (gitignored)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"predictions_{mode}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
    logger.info("wrote %d predictions -> %s", len(records), path)
    return path


def build_summary(out_dir: Path) -> Path:
    """Aggregate all ``predictions_*.jsonl`` into commit-safe ``summary.csv``.

    Reads whatever mode prediction files exist so the summary is always
    consistent with the predictions on disk (re-runnable).

    Args:
        out_dir: Directory holding ``predictions_<mode>.jsonl``.

    Returns:
        Path to the written ``summary.csv``.
    """
    all_records: List[dict] = []
    for path in sorted(out_dir.glob("predictions_*.jsonl")):
        with open(path, "r", encoding="utf-8") as fh:
            all_records.extend(json.loads(line) for line in fh if line.strip())

    modes = sorted({str(r.get("mode", "unknown")) for r in all_records})
    rows: List[dict] = []
    for mode in modes:
        mode_recs = [r for r in all_records if r.get("mode") == mode]
        rows.extend(grade.summary_rows(mode_recs, by=SLICE_KEYS, mode=mode))

    summary_path = out_dir / "summary.csv"
    with open(summary_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["slice_type", "slice_value", "mode", "n", "accuracy"]
        )
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote summary (%d rows, modes=%s) -> %s", len(rows), modes, summary_path)
    return summary_path


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Qwen3 option-logprob evaluation for the recommendation QA benchmark.",
    )
    parser.add_argument("--qa-glob", default=DEFAULT_QA_GLOB, help="QA JSONL glob.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF model id/path.")
    parser.add_argument(
        "--mode", choices=["thinking", "nonthinking"], default="nonthinking",
        help="Decoding mode (run once per mode).",
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument(
        "--max-thinking-tokens", type=int, default=DEFAULT_MAX_THINKING_TOKENS,
        help="Reasoning-trace token cap (thinking mode).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap #items (dry runs).")
    parser.add_argument(
        "--dry-render", action="store_true",
        help="Render prompts on CPU (no vLLM), print item 0, and exit.",
    )
    return parser.parse_args(argv)


def dry_render(items: List[dict], mode: str) -> None:
    """Render prompts without a tokenizer/GPU and print item 0 for inspection."""
    thinking = mode == "thinking"
    logger.info("dry-render: %d items, mode=%s (no vLLM, no chat template)", len(items), mode)
    if not items:
        logger.warning("dry-render: no items to render")
        return
    content = build_user_content(items[0])
    slices = extract_slices(items[0])
    suffix = "<think>...trace...</think>\n\nAnswer:" if thinking else "Answer:"
    print("=" * 70)
    print(f"[dry-render] qa_id={items[0].get('qa_id')}  slices={slices}")
    print(f"[dry-render] correct_answer={items[0].get('correct_answer')}")
    print("-" * 70)
    print("USER CONTENT (pre chat-template):\n")
    print(content)
    print("-" * 70)
    print(f"scoring suffix appended after chat template ({mode}): {suffix!r}")
    print("=" * 70)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    items = load_items(args.qa_glob, args.limit)

    if args.dry_render:
        dry_render(items, args.mode)
        return 0

    out_dir = Path(args.out_dir)
    records = evaluate(items, args.model, args.mode, args.max_thinking_tokens)
    write_predictions(records, out_dir, args.mode)
    build_summary(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
