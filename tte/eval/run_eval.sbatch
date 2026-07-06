#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH -A mit_general
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -J qwen3_tte_eval
#SBATCH -o tte/data/eval/slurm_%j.out
#
# Qwen3-8B evaluation on the TTE QA benchmark (Task 3), both decoding modes.
# Re-runnable end to end. Submit from the repo root:
#
#     sbatch tte/eval/run_eval.sbatch
#
# Optional env overrides (handy for a small dry run before the full JSONL exists):
#     QA_GLOB=/path/to/tiny_qa.jsonl LIMIT=8 sbatch tte/eval/run_eval.sbatch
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

# Resolve repo root from this script's location, then run everything from it so
# the default --qa-glob (tte/data/task*_*.jsonl) and -o path resolve correctly.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# --- Overridable parameters ------------------------------------------------ #
QA_GLOB="${QA_GLOB:-tte/data/task*_*.jsonl}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT_DIR="${OUT_DIR:-tte/data/eval}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-2048}"
# BACKEND=vllm (default, run_eval.py) or hf (run_eval_hf.py — transformers only,
# no vLLM/llguidance; slower but dependency-light).
BACKEND="${BACKEND:-vllm}"
if [[ "${BACKEND}" == "hf" ]]; then RUNNER="tte/eval/run_eval_hf.py"; else RUNNER="tte/eval/run_eval.py"; fi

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
echo "[run_eval.sbatch] DONE. Aggregate summary -> ${OUT_DIR}/summary.csv"
echo "[run_eval.sbatch] Per-item predictions -> ${OUT_DIR}/predictions_{nonthinking,thinking}.jsonl (gitignored)"
