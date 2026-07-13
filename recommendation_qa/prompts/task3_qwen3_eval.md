# Task 3 — Qwen3-8B evaluation harness on the MIT ORCD/engaging cluster

> Read `CONVENTIONS.md` first. This builds the infra to **score** the Task-1/2 QAs;
> it does not generate them.

## Goal
Stand up a reproducible evaluation of **Qwen3-8B** on the deterministic QA JSONL
(Task 1 + Task 2), in **both thinking and non-thinking modes**, graded by
**option log-probability** (no output-format parsing), reporting accuracy sliced by
`cohort`, `ground_truth_type`, and `dataset`.

## Inputs
- QA JSONL: `recommendation_qa/data/task1_*.jsonl`, `recommendation_qa/data/task2_*.jsonl` (schema in §5 of
  CONVENTIONS). Each line has `options` and a graded `correct_answer` letter.
- Model: `Qwen/Qwen3-8B` (HF). Cache to a scratch/pool dir, not home
  (`HF_HOME=/orcd/pool/007/joshinou/hf_cache`).

## Cluster / environment (MIT ORCD/engaging — verified profile)
- Slurm partition **`mit_normal_gpu`**, account **`mit_general`**, GPU **L40S (48 GB)**
  — one GPU fits Qwen3-8B in bf16 comfortably.
- **`uv`** for the env (no conda). `uv venv && uv pip install vllm transformers`.
- Everything runs via a **`sbatch` script**, re-runnable end to end. No interactive
  GPU assumptions.

## Serving & grading design
- **Server:** vLLM (`vllm serve Qwen/Qwen3-8B`), OpenAI-compatible endpoint, or the
  offline `LLM` API. Greedy / temperature 0 for determinism.
- **Prompt:** render `vignette + question + options` via the Qwen3 chat template.
  Toggle reasoning with the template's `enable_thinking` flag (True = thinking,
  False = non-thinking) — run the full eval **twice**, once per mode.
- **Grading = option log-probability (uniform across modes):**
  - **Non-thinking:** score `logprob(letter | prompt + "Answer:")` for each option
    letter; prediction = argmax. Single constrained-decoding step (`max_tokens=1`,
    `logprobs` over the letter tokens). No parsing, no format failures.
  - **Thinking:** generate the reasoning trace at temp 0 (bounded `max_tokens`,
    e.g. 2048, stop at `</think>` + short answer), **append it**, then score the
    same option-letter logprobs at the answer position. Keeps the decision
    deterministic and comparable to non-thinking; also log whether a parsed final
    letter agrees with the logprob argmax (format-following diagnostic).
- **Correctness:** `predicted_letter == correct_answer`. Nothing about the model's
  free text is graded — only the letter it most favours.

## Metrics & outputs
- Accuracy **overall** and split by: `cohort` (C1/C2/C3/generic), `ground_truth_type`
  (rule vs observed), `dataset` (mimic4 vs ehrshot → **ID vs OOD**), and **mode**
  (thinking vs non-thinking). The rule/observed and ID/OOD splits are first-class —
  they are the scientifically interesting axes.
- Per-item predictions JSONL (`qa_id`, per-option logprobs, predicted, correct,
  is_correct, mode) under `recommendation_qa/data/eval/` (gitignored — contains vignettes).
- A commit-safe **aggregate summary** `recommendation_qa/data/eval/summary.csv` +
  a short `RESULTS.md` (aggregate accuracies only — no per-patient rows).

## Deliverables
- `recommendation_qa/eval/run_eval.py` — loads JSONL, serves/loads Qwen3-8B, scores option
  logprobs, writes predictions + summary. Mode and model are CLI args.
- `recommendation_qa/eval/grade.py` — pure grading helpers (logprob→letter, accuracy slices);
  **oracle-unit-tested** on synthetic logprob dicts (no GPU needed in tests).
- `recommendation_qa/eval/run_eval.sbatch` — the Slurm job (partition/account/uv/env above),
  runs both modes, emits the summary.
- `recommendation_qa/eval/README.md` — how to launch, expected runtime, how to add a model.

## Acceptance
- `grade.py` oracle tests pass on CPU (argmax, tie-handling, per-slice accuracy).
- A **dry run on the demo-built QAs** (tiny JSONL) completes on one L40S and
  produces `summary.csv` with the four slice breakdowns for both modes.
- Re-running with the same seed/model yields identical predictions (temp 0).
- Runtime + GPU-hours noted in the README; no home-quota writes (cache on pool).

## Scaling hook (optional, per the design)
Keep `model` a CLI arg so a later scaling sweep (Qwen3-4B/8B/14B/32B; 32B needs
2×L40S or AWQ) reuses the identical harness — only the sbatch array changes.
