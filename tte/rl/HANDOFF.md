# TTE action-prediction: handoff

**Status as of 2026-07-18.** Branch `claude/package-flit`, head `442b3e9`.

---

## 1. What we're doing

The `tte/` line trains Qwen3 models on a MIMIC-derived task: given a patient's role-tagged
clinical event timeline up to a decision point, pick which of 5 options (A–E) is the **actual
next recorded action**. Original plan: rejection-sample an 8B teacher → SFT a 1.7B → GRPO RL.

**That plan is on hold.** We spent this session establishing whether the task is even valid,
and found it is **substantially broken by a construction leak**. Read §3 before running anything.

---

## 2. The headline findings

1. **Zero-shot models fail and get *worse* with scale.** Untrained Qwen3 on 1500 held-out items
   (majority baseline **0.256**): 0.6B 0.168 → 1.7B 0.137 → 4B 0.117 → 8B 0.103 → 14B 0.085.
   They over-pick option `E` ("no action"), which is **never the correct label** (0/12000 train,
   0/3000 eval) — a dead distractor by construction.

2. **After direct label-SFT the task looks solved: ~0.84.** But **a 0.6B matches a 4B**
   (0.838 vs 0.838), i.e. no reasoning capacity is required.

3. **~90% of that is a shortcut.** With the **entire patient timeline deleted** (options only),
   accuracy is still **~0.79**. The timeline contributes only a **2–6 point margin**:

   | size | full prompt | options-only | margin |
   |------|------------|--------------|--------|
   | 0.6B | 0.838 | 0.796 | 0.042 |
   | 1.7B | 0.842 | 0.786 | 0.056 |
   | 4B   | 0.838 | 0.792 | 0.046 |

4. **The learning is real, not an artifact.** Shuffled-label control (train on permuted labels,
   validate on real held-out) collapses to **always predicting "D" = 0.250** (chance), and its
   val loss plateaus at 0.155 vs 0.046 for real labels.

5. **Mechanism of the leak (partially identified):** distractors are drawn from a *different
   distribution* than the positive. The correct answer is systematically **rarer** than its
   distractors (mean corpus freq 183 vs 287; correct is the rarest of the 4 in **47%** of items).
   "Pick the rarest option" alone scores **~0.47**. That explains ~47 of the 79 points — there is
   **residual surface signal not yet identified** (likely phrasing/specificity).

---

## 3. Recommended next step: fix the negative sampling

Rebuild the MCQ distractors so no marginal property identifies the answer:

- sample distractors from **actual next-actions of other patients in comparable states**
  (same generative process as the positive), not a generic common-action pool;
- **frequency-match** distractors to the true answer (kills the rarity tell);
- **match action type / phrasing granularity**;
- drop or repair the dead `E` option.

**Acceptance test (harness already exists):** rebuild, then re-run the options-only ablation.
- options-only ≈ **0.25** → leak closed; remaining full-prompt accuracy is real timeline signal.
- options-only ≫ 0.25 → still leaking.

Optional first: a deeper mechanism analysis (option length / specificity / token-overlap between
correct and distractors) to find the residual ~32 points.

**Do not run RL until the leak is fixed** — the reward is answer-match, so RL would just optimize
the shortcut.

---

## 4. Paths

### Code (repo: `~/mimic-event-stream`, branch `claude/package-flit`)
| Path | Purpose |
|---|---|
| `tte/rl/environments/mimic_action/mimic_action.py` | **RL env + single source of truth** for `extract_letter` (the `Answer: X` parser) and `SYSTEM_PROMPT` (format contract). Installed *editable* into the prime-rl venv — editing it takes effect immediately. |
| `tte/rl/build_sft_direct.py` | Builds direct label-SFT data (question → `Answer: X`, true labels, no teacher). `--n` limits rows. |
| `tte/rl/gen_sft_data.py` | Old **distillation** SFT data (8B teacher rejection sampling). Imports parser+prompt from `mimic_action`. Currently unused. |
| `tte/rl/eval_model.py` | Eval one checkpoint: accuracy vs baseline, format rate, prediction distribution, dumps `eval_rollouts.jsonl`. |
| `tte/rl/eval_sweep.py` | **The shortcut audit.** Evals every checkpoint on normal vs timeline-ablated. |
| `tte/rl/sft_direct.sbatch` | 1.7B direct-SFT (2 epochs, checkpoints every 300) + sweep. |
| `tte/rl/sft_shuffled.sbatch` | Shuffled-label control. |
| `tte/rl/sft_size.sbatch` | **Generic size runner.** Env: `CFG`, `OUT`, `SWEEPOUT`, `NPROC`. Launches via `torchrun --nproc-per-node $NPROC`. |
| `tte/rl/run_sweep.sbatch` | Standalone eval-only sweep over saved checkpoints. |
| `tte/rl/configs/sft_direct_{0.6b,1.7b,4b,8b,14b}.toml` | Per-size SFT configs. 14B has `optim_cpu_offload=true`, `max_steps=300`. |
| `tte/rl/configs/sft_shuffled_1.7b.toml` | Shuffled control config. |
| `tte/rl/configs/{sft,grpo}_1.7b.toml` | Old distillation-SFT / RL(GRPO) configs. |
| `tte/rl/train.sbatch` | RL (GRPO). **Needs 2 GPUs** (trainer + colocated vLLM). Not currently used. |
| `tte/rl/figures/` | `summary_findings.{png,pdf}`, `shortcut_ablation.png`, `direct_sft_real_vs_shuffled.png`, `qwen1p7b_sft_rl_ablation.png`. |

### Data + outputs (pool, NOT in git)
| Path | Contents |
|---|---|
| `/orcd/pool/007/joshinou/tte_rl_data/action_{train,eval}.jsonl` | 12000 train / 3000 eval items (`question`, `answer`, `qa_id`). |
| `.../action_eval_ablated.jsonl` | **Timeline-stripped** eval (options only) — the leak probe. |
| `.../sft_direct/train.parquet` | Direct label-SFT data (12k, chat `messages` format). |
| `.../sft_direct_val/train.parquet` | 500 held-out val rows. |
| `.../sft_direct_shuffled/train.parquet` | Shuffled-label control data. |
| `.../sweep_real.json`, `.../sweep_{0.6b,4b,8b,14b}.json` | Ablation sweep results. |
| `.../ceiling_eval.json` | Zero-shot ceiling (all 5 sizes, think + no_think). |
| `/orcd/pool/007/joshinou/prime-rl/` | prime-rl checkout + `.venv` (all python runs from here). |
| `.../prime-rl/outputs_sft_*` | SFT checkpoints (`weights/step_N`). |
| `.../prime-rl/{sftd,sfts,sftsz,sweep,train,sft}_<jobid>.log` | Slurm logs. |

### Credentials (never commit)
- W&B: `~/.netrc` (entity `hallu-probes-ethz`, projects `tte-sft-direct`, `tte-rl`).
- Prime Intellect: `/orcd/pool/007/joshinou/prime.env` (`PRIME_API_KEY`), untracked. **Rotate — it was pasted in chat.**

---

## 5. Cluster gotchas (learned the hard way)

- **Per-user caps on `mit_normal_gpu`: 2 GPUs (`gres/gpu=2`) and 515 GB RAM.** Jobs serialize on
  these; 14B (400 GB for offloaded optimizer) can't run beside anything big.
- **SFT jobs should request 1 GPU** — a 1.7B peaks at ~33 GB. RL needs 2.
- **`uv run sft` runs single-process** → 8B/14B OOM on one H200. Use
  `uv run torchrun --nproc-per-node N src/prime_rl/trainer/sft/train.py @ cfg` (as `sft_size.sbatch` does).
- **`node3100` has a leaked GPU process** (~12/140 GB free) that kills vLLM startup. All sbatch
  scripts `--exclude=node3100`.
- **vLLM needs `enforce_eager=True`** in eval scripts — otherwise it wants `nvcc`/`CUDA_HOME`, which
  isn't on the compute nodes, and the eval crashes after training succeeds.
- Login node is tiny — never run training/eval there; `sbatch` only.

---

## 6. Bugs already fixed (don't reintroduce)

1. **Reward scooped the last `A–E` letter in the whole completion**, including the chain-of-thought,
   so a truncated ramble that merely mentioned an option last scored "correct" (70% of credited
   samples were spurious). Now: `Answer: X` format contract + parse the declared answer.
2. **`"" in "ABCDE"` is `True` in Python** — empty predictions counted as valid format. Fixed by
   `len(x)==1 and x in "ABCDE"`.
3. **Teacher `--max-tokens 2048`** truncated the 8B mid-reasoning → 66% malformed `<think>` in SFT
   data. Raised to 4096.
4. **SFT/RL prompt mismatch** — SFT now stores chat `messages` including `SYSTEM_PROMPT`.
5. Distillation from a near-chance teacher was replaced by **direct label-SFT** for learnability tests.

---

## 7. In flight

| Job | What | State |
|---|---|---|
| `18267378` | 8B direct-SFT + sweep | RUNNING (~ETA 16:30) |
| `18268622` | 14B direct-SFT + sweep (300 steps, offload) | PENDING on the 515 GB cap |

When both land: regenerate `tte/rl/figures/summary_findings.png` (script pattern in git history)
with all 5 sizes to confirm whether the margin stays flat at the top end.

**Open question the size sweep answers:** does the timeline margin (currently 4–6 pts, flat from
0.6B→4B) grow with scale? If it stays flat at 8B/14B, the residual clinical signal doesn't scale
and the task needs rebuilding before any RL is worth running.
