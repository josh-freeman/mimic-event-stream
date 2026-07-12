# RL-on-QA PoC (prime-rl) — design

## Goal

Show that GRPO RL (via [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)) lifts
**Qwen3-1.7B** above the majority baseline on **single-turn action prediction**
(non-thinking) — the setting where the scaling sweep shows it stuck at/below the floor
(~0.18 nothink vs ~0.28 baseline on `action_prediction`/`mimic4_full`).

Success criterion: after RL, Qwen3-1.7B on a **held-out patient set** clearly clears the
majority baseline (and beats its own pre-RL accuracy) under our existing logprob eval.

## Non-goals (YAGNI for the PoC)

Multi-task (test / multi-turn), larger bases, thinking-mode RL, reward shaping beyond
correctness+format, multi-node training. Revisit only if the PoC works.

## Data — subject-level holdout

`tte/rl/make_split.py` reads the full-MIMIC action parquet and partitions **patients**
(not items) into disjoint train/eval by `sha1(subject_id) % k`, so no patient appears in
both → no leakage of patient-specific patterns.

- `eval.jsonl` — a fixed held-out patient set (~2–4k items).
- `train.jsonl` — prompts sampled from the disjoint remaining patients (~8–15k).
- Each row: `{prompt, answer_letter, options, correct_key, subject_id, qa_id}`.
- The `prompt` is byte-identical to `tte/eval/grade.render_mcq_prompt` (no role glossary)
  so the pre/post comparison is on the same prompt the scaling curve used.

## RL task — a `verifiers` environment

`tte/rl/mimic_action_env.py` defines a single-turn environment consumed by prime-rl:

- **Dataset**: the train split (prompt + answer letter in `info`).
- **Rollout**: the model generates a short answer to the MCQ prompt.
- **Reward** (rubric): `1.0` if the parsed answer letter == correct, else `0.0`, plus a
  small **format bonus** (e.g. `+0.1`) for emitting exactly one valid option letter.
  Parsing: extract the last standalone `[A-E]` in the generation (deterministic).
- RL uses *generated* rollouts (so it parses a letter), unlike the eval's logprob
  grading. We therefore report BOTH generation-parse accuracy (the training signal) and
  logprob accuracy (comparable to the scaling curve).

## prime-rl setup (isolated from the repo)

prime-rl needs Python 3.12 + FlashAttention + vLLM and its own lockfile — kept fully
separate from this repo's 3.11 `.venv`.

- Install under `/orcd/pool/007/joshinou/prime-rl` (pool, not home; heavy) in its own uv
  env, on a GPU node (FlashAttention compiles) via `sbatch`.
- Register our verifiers environment; write a GRPO **TOML config** (Qwen3-1.7B, vLLM
  rollouts, FSDP2) under `tte/rl/configs/`.
- **Compute**: 1 H100 node (`--gres=gpu:h100:4`), colocate trainer + rollouts. A tiny
  smoke run (few steps) validates the loop before the few-hour real run.

## Eval / reporting

Run `tte/eval/run_eval` (logprob) on `eval.jsonl` for **base vs RL'd** Qwen3-1.7B →
before/after accuracy + majority baseline + the RL reward curve. Write `tte/FINDINGS_RL.md`.

## Risks / unknowns (validate early)

1. **prime-rl local-custom-environment interface** — the exact way to register a
   NOT-on-the-Hub verifiers env and point a config at it. Spike against their
   docs/examples *before* the full run; adjust the env/config to match.
2. **Install friction** on the cluster (FlashAttention build, CUDA arch for H100 = 9.0).
3. **Reward-parse vs logprob-eval mismatch** — documented; we report both.

## Deliverables

`tte/rl/{make_split.py, mimic_action_env.py, configs/*.toml, install.sbatch, train.sbatch}`,
before/after comparison, `tte/FINDINGS_RL.md`. All heavy steps run via Slurm (compute
policy); artifacts land at stable paths so the work survives session deaths.
