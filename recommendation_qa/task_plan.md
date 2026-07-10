# Task Plan: TTE QA generation (Task 1/2) + Qwen3-8B eval (Task 3)

## Goal
By morning: deterministic QA JSONL + manifests (Task 1 test-reco, Task 2 action-reco),
a working Qwen3-8B eval harness with REAL results (thinking + non-thinking), and
publication-style plots. All row-derived data under gitignored `tte/data/`.

## Hard constraints (verified this session)
- Full MIMIC-IV is **permission-locked** → substrate = MIMIC-IV **demo** (100 pts) + EHRSHOT.
- Graded triple (question/options/correct_answer) = rules/observed events, **never an LLM**.
- `qa_id` = content hash (no timestamps) → byte-identical re-runs.
- Row-derived JSONL → `tte/data/` (gitignored). Manifests (aggregate) → commit-safe.
- HPC: cache HF to `/orcd/pool/007/joshinou/hf_cache`; eval venv on pool (not HOME).
- Slurm: partition `mit_normal_gpu`, account `mit_general`, GPU `l40s`, 6h limit.

## Phases
- [x] P0: Setup — plan, data dir, background eval-venv build (vllm) on pool [venv at /orcd/pool/007/joshinou/tte_eval_venv2, building v3]
- [x] P1: Stream wiring (additive, test-first): outputevents(condition), inputevents rate/weight/ordercat, microbiologyevents(action). 110 pass, new events emit. Demo: 43 VP subj, 7 RRT.
- [x] P2: Task 1 — test_vocab + task1 builder + tests + JSONL (220: 215 mimic + 5 EHRSHOT OOD) + manifest. Nearest-rank distractors.
- [x] P3: Task 2 — c2/c3 elig + task2 builder + tests + JSONL (184) + manifest. Determinism verified byte-identical.
  Balance note: rule tracks single-answer-per-cohort (deterministic guideline); some observed slices ~60% majority (clinically real) → report per-slice acc + majority baseline in RESULTS.
- [x] P4: Task 3 — grade.py (16 oracle tests) + run_eval.py (hardened logprob fallback) + sbatch + README (subagent + my review)
- [~] P5: Submit eval job — BLOCKED on venv install (vllm 0.24.0; NFS lock retry in progress). figures ready.
- [~] P6: Plots — benchmark figure DONE (fig_tte_benchmark). eval figure code DONE+tested on synthetic (deleted). RESULTS.md TODO.
- [ ] P7: Verify (full pytest 155 pass), commit code (not data), closeout

## Eval env note
POOL uv install DEADLOCKED (NFS cache-lock, D-state hangs). PIVOTED venv to HOME:
  $HOME/tte_eval_venv (py3.12, vllm 0.24.0, --no-cache). HF_HOME still on pool.
  sbatch + README updated to $HOME/tte_eval_venv (TTE_EVAL_VENV override).
Home install downloading (progressing well). Waiter b7kopbm67 notifies on IMPORT_OK.
Plan once ready: submit LIMIT=20 smoke (de-risk vllm 0.24 LLM() API on GPU) → then full both-modes.

## Key decisions
- Substrate demo-only (full MIMIC locked). QAs = rule cases (oracle) + observed-from-demo-stream.
- Wire primitives into stream_builder registry (the stream is the substrate) — run full suite after.
- Eval venv pre-built on login node (has internet) → compute node just activates it.

## Errors Encountered
- (log here)

## Status
**P0** — setting up.
