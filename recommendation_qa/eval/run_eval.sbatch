#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -J qwen3_tte_eval
#SBATCH -o recommendation_qa/data/eval/slurm_%j.out
#
# Qwen3-8B evaluation on the recommendation QA benchmark (Task 3), both decoding modes.
# Re-runnable end to end. Submit from the repo root:
#
#     sbatch recommendation_qa/eval/run_eval.sbatch
#
# Optional env overrides (handy for a small dry run before the full JSONL exists):
#     QA_GLOB=/path/to/tiny_qa.jsonl LIMIT=8 sbatch recommendation_qa/eval/run_eval.sbatch
#     MODEL=Qwen/Qwen3-8B  (scaling hook: 4B/8B/14B; 32B needs 2x L40S or AWQ)
#
set -euo pipefail

# --- Environment ----------------------------------------------------------- #
# HF cache MUST live on pool, never the home quota.
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export TOKENIZERS_PARALLELISM=false

# Eval venv lives in HOME (reliable NFS; pool had uv cache-lock stalls). HF model
# cache still goes to pool (large weights) — that download does not use uv locks.
VENV="${TTE_EVAL_VENV:-$HOME/tte_eval_venv}"
PY="${VENV}/bin/python"

# NOTE: this venv's python is the system /usr/bin/python3.12, which has NO dev
# headers (no Python.h) anywhere on the node. vLLM's inductor/torch.compile path
# JIT-compiles a cuda_utils.c that needs Python.h, so run_eval.py sets
# enforce_eager=True to skip that compile entirely. BACKEND=hf (transformers) is
# the compile-free fallback if any vLLM JIT step still trips on missing headers.

# Resolve repo root. In a Slurm batch job the script is a STAGED COPY in a spool
# dir, so ${BASH_SOURCE[0]} is NOT the repo path — use $SLURM_SUBMIT_DIR (the dir
# sbatch was invoked from). Fall back to BASH_SOURCE for a direct `bash` run.
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_ROOT="${SLURM_SUBMIT_DIR}"
else
  REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "${REPO_ROOT}" || { echo "cannot cd to REPO_ROOT=${REPO_ROOT}"; exit 1; }

# --- Overridable parameters ------------------------------------------------ #
QA_GLOB="${QA_GLOB:-recommendation_qa/data/task*_*.jsonl}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT_DIR="${OUT_DIR:-recommendation_qa/data/eval}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-2048}"
# BACKEND=vllm (default, run_eval.py) or hf (run_eval_hf.py — transformers only,
# no vLLM/llguidance; slower but dependency-light).
BACKEND="${BACKEND:-vllm}"
if [[ "${BACKEND}" == "hf" ]]; then RUNNER="recommendation_qa/eval/run_eval_hf.py"; else RUNNER="recommendation_qa/eval/run_eval.py"; fi

EXTRA_ARGS=()
if [[ -n "${LIMIT:-}" ]]; then
  EXTRA_ARGS+=(--limit "${LIMIT}")
fi

mkdir -p "${OUT_DIR}"

echo "[run_eval.sbatch] host=$(hostname) job=${SLURM_JOB_ID:-none}"
echo "[run_eval.sbatch] repo=${REPO_ROOT}"
echo "[run_eval.sbatch] model=${MODEL} qa_glob=${QA_GLOB} out_dir=${OUT_DIR}"
echo "[run_eval.sbatch] HF_HOME=${HF_HOME}"
nvidia-smi -L || true

# --- Run both modes (temp 0, deterministic) -------------------------------- #
for MODE in nonthinking thinking; do
  echo "[run_eval.sbatch] === mode=${MODE} backend=${BACKEND} ==="
  "${PY}" "${RUNNER}" \
    --qa-glob "${QA_GLOB}" \
    --model "${MODEL}" \
    --mode "${MODE}" \
    --out-dir "${OUT_DIR}" \
    --max-thinking-tokens "${MAX_THINKING_TOKENS}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
done

# build_summary() runs after each mode, so summary.csv now covers both modes:
# overall + by cohort + by ground_truth_type + by dataset, per mode.
echo "[run_eval.sbatch] eval DONE. Aggregate summary -> ${OUT_DIR}/summary.csv"

# --- Render aggregate figure + RESULTS.md on-node (self-contained pipeline) ---
# Uses the repo CPU venv (has matplotlib/pandas), reading predictions from disk,
# so results are produced even if the interactive session has since died.
REPO_VENV="${REPO_ROOT}/.venv/bin/python"
if [[ -x "${REPO_VENV}" ]]; then
  echo "[run_eval.sbatch] rendering figure + RESULTS.md ..."
  "${REPO_VENV}" -m recommendation_qa.eval.figure_results --eval-dir "${OUT_DIR}" || echo "  (figure step failed, non-fatal)"
  "${REPO_VENV}" -m recommendation_qa.eval.write_results_md --eval-dir "${OUT_DIR}" || echo "  (RESULTS.md step failed, non-fatal)"
fi
echo "[run_eval.sbatch] DONE."
echo "  summary   -> ${OUT_DIR}/summary.csv"
echo "  RESULTS   -> ${OUT_DIR}/RESULTS.md"
echo "  figure    -> figures/fig_reco_eval.png"
echo "  predictions (gitignored) -> ${OUT_DIR}/predictions_{nonthinking,thinking}.jsonl"

# --- Auto-commit the AGGREGATE results (self-healing if the session died) ------ #
# Force-adds the commit-safe aggregates only (summary.csv + RESULTS.md are under
# the gitignored recommendation_qa/data/); NEVER the row-level predictions_*.jsonl. Local commit
# only — no push (outward action left to a human). No-op if nothing changed.
if [[ "${AUTO_COMMIT:-1}" == "1" ]]; then
  echo "[run_eval.sbatch] auto-committing aggregate results ..."
  git -C "${REPO_ROOT}" add -f "${OUT_DIR}/summary.csv" "${OUT_DIR}/RESULTS.md" 2>/dev/null || true
  git -C "${REPO_ROOT}" add figures/fig_reco_eval.png figures/fig_reco_eval.pdf 2>/dev/null || true
  if ! git -C "${REPO_ROOT}" diff --cached --quiet 2>/dev/null; then
    git -C "${REPO_ROOT}" commit -q -m "results(reco): Qwen3-8B eval on recommendation QA benchmark (${MODEL##*/}, both modes)

Aggregate accuracies (summary.csv + RESULTS.md) + fig_reco_eval.png from the
option-logprob eval (backend=${BACKEND}). Row-level predictions stay gitignored.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>" \
      && echo "  committed results ($(git -C "${REPO_ROOT}" rev-parse --short HEAD))" \
      || echo "  (git commit skipped/failed, non-fatal — artifacts are on disk)"
  else
    echo "  (no result changes to commit)"
  fi
fi
