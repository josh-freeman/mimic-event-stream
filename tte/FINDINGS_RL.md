# FINDINGS — RL PoC (GRPO on action-QA via prime-rl)

Goal: can GRPO lift **Qwen3-1.7B** above the majority-baseline floor on single-turn
action prediction — the setting where the Qwen3 scaling sweep (0.6B→14B) shows every
model stuck at/below chance? See `docs/superpowers/specs/2026-07-12-rl-on-qa-prime-rl-design.md`.

## What was built (all committed, Slurm-driven)

- `tte/rl/make_split.py` — subject-level holdout (disjoint patients, no leakage).
- `tte/rl/environments/mimic_action/` — standalone `verifiers` `SingleTurnEnv`; reward =
  `1.0·correct + 0.1·has-letter`. Env-id reuse gives the held-out eval split.
- `tte/rl/configs/grpo_1.7b.toml` — GRPO (group_size 8), vLLM rollouts, held-out eval env.
- `tte/rl/{prep,install,train}.sbatch` — CPU split prep; H200 install; 2×H200 GRPO.

## Environment friction (this cluster, older glibc) — all fixed

1. `mooncake-transfer-engine` (disaggregated-inference dep, unused single-node) had no
   glibc-2.28 wheel → uv override to 0.3.8.post1.
2. Per-user GPU QoS cap is **2** → train on `gpu:h200:2` (H100 node is drained).
3. vLLM/Triton JIT needs `Python.h`; the venv had been built on system `/usr/bin/python3.12`
   (no dev headers) → force `UV_PYTHON_PREFERENCE=only-managed` + export `CPATH`.
4. prime-rl **hangs in teardown** after training finishes (holds GPUs) → extract results
   from the log at the final step and `scancel`.

## Result: the loop works; a short GRPO run does not lift the model

GRPO trained **end-to-end with 0% errors**. Two runs:

| run | completions | truncation | reward (first-8 → last-8) | held-out eval |
|---|---|---|---|---|
| v1 | 512 tok | **100%** (cut before the answer) | flat ~0.13–0.16 | 0.178 (step 1) |
| v2 (fair) | 2048 tok | ~20–50% | **0.185 → 0.195** (flat) | 0.166 (step 1) |

- v1 was **truncation-limited** — the model's reasoning runs ~1400 tokens (see the
  Qwen3-8B traces), so a 512-token budget cut every rollout off before its answer → no
  correctness signal. Inconclusive.
- v2 fixed that (completions mostly finish), and the reward is **noisy with no upward
  trend** — first-8-step mean 0.185 vs last-8 0.195. Many steps sit at 0.10 = format bonus
  only (wrong answer). So **30 steps of GRPO do not push Qwen3-1.7B above the floor.**

## Interpretation

Consistent with the scaling result (0.6B→14B all at/below the majority baseline): these
observed-next-action tasks are hard in a way neither pretraining scale nor a short RL run
cracks. The **correct-answer reward is sparse** (the base model is rarely right), so the
GRPO group-relative advantage is dominated by noise — there's little gradient to climb.

## Next levers (not run)

Longer training (hundreds of steps); a **denser/shaped reward** (partial credit, or
curriculum from easier decision points); SFT warmup on correct trajectories before RL; a
larger base; or reducing the answer space. The infrastructure is in place to try any of
these — change the config and resubmit `tte/rl/train.sbatch`.
