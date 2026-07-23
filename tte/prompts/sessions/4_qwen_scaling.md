# Session 4 — Qwen scaling laws

Prerequisite: Sessions 1–3 (the QA parquets to evaluate on). Repo
`~/mimic-event-stream`, branch.

**Task.** Evaluate a **sweep of Qwen3 sizes** on the generated QA parquets and plot a
scaling curve (accuracy vs model size), so we can see how performance scales.

**Models.** Qwen3 **0.6B, 1.7B, 4B, 8B, 14B** (HF ids `Qwen/Qwen3-<size>`). 14B is
the ceiling for this run. All fit one L40S (48 GB) in bf16 except possibly 14B —
use AWQ/quantization or 2×L40S if needed.

**Cluster / env (MIT ORCD/engaging).** Slurm partition `mit_normal_gpu`, account
`mit_general`, GPU **L40S**. Use **`uv`** (no conda). Cache the models to **pool**,
not home: `HF_HOME=/orcd/pool/007/joshinou/hf_cache`. Everything runs via `sbatch`,
re-runnable; a job array over model sizes.

**Serving & grading.** vLLM, temperature 0. Evaluate **both** reasoning modes
(thinking / non-thinking, via the chat template's `enable_thinking`). Grade by
**option log-probability** (score each option letter, argmax = prediction) — no
output parsing. Correct = `predicted == correct_answer`.

**Metrics.** Accuracy vs model size, split by: reasoning mode, dataset
(mimic4 vs ehrshot = ID vs OOD), and task (action / test / multi-turn). Always
report the **majority baseline** on each slice as the floor. For multi-turn, report
per-turn and whole-chain accuracy.

**Deliverables.**
1. `tte/eval/run_scaling.sbatch` + `tte/eval/run_eval.py` (model = CLI arg;
   grading helpers oracle-unit-tested on CPU).
2. `tte/data/eval/scaling_summary.csv` (aggregate accuracies — commit-safe) and a
   scaling-curve figure.
3. Per-item predictions under `tte/data/eval/` (contains vignettes → gitignored).

Follow `tte/prompts/CONVENTIONS.md`. (This supersedes the single-model
`task3_qwen3_eval.md` with a size sweep.)
