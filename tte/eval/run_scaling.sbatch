#!/bin/bash
#SBATCH --job-name=tte-qwen-scaling
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-4
#SBATCH --output=tte/data/eval/slurm_%A_%a.log
#
# Qwen3 scaling sweep (Session 4). One array task per model size; each evaluates
# BOTH reasoning modes on all QA parquets and merges aggregates into
# scaling_summary.csv. Re-runnable: rerun a single size with --array=<idx>.
#
#   sbatch tte/eval/run_scaling.sbatch
#
# 14B in bf16 (~28 GB weights) fits one L40S (48 GB); if KV-cache-bound, submit the
# 14B index with `--gres=gpu:l40s:2 --export=ALL,TP=2`.
set -euo pipefail

# Cache models to POOL, never home (home is quota-tight). See CLAUDE.md / cluster memory.
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
mkdir -p "$HF_HOME" tte/data/eval

# FlashInfer JIT-compiles its sampling kernel at warmup, which fails to build on these
# nodes and crashes engine startup. We grade greedily (temp 0, logprobs) and never
# sample, so disable the FlashInfer sampler → vLLM uses the native PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0

# Ensure the GPU eval deps (vLLM) are present — ADDITIVE install, not `uv sync`, which
# would prune dev deps (pytest) from the shared /home venv.
uv pip install -e '.[eval]'
# torchcodec (a vLLM video dep) dlopen's FFmpeg libs that aren't on the GPU nodes and
# raises OSError — which slips past vLLM's `except ImportError` guard and kills the
# whole import. We do text-only eval, so remove it: the import then becomes a caught
# ImportError and vLLM falls back to a placeholder. (Re-run of uv sync re-adds it, so
# this uninstall must follow the sync in every job.)
uv pip uninstall torchcodec 2>/dev/null || true

MODELS=(Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
TP=${TP:-1}

PARQUETS=(
  tte/data/action_qas_full.parquet
  tte/data/action_qas_demo.parquet
  tte/data/test_qas_full.parquet
  tte/data/test_qas_demo.parquet
  tte/data/multiturn_qas_full.parquet
  tte/data/multiturn_qas_demo.parquet
)
# Keep only parquets that exist (a session may not have produced all of them yet).
EXISTING=()
for p in "${PARQUETS[@]}"; do [[ -f "$p" ]] && EXISTING+=("$p"); done

echo "[$(date -Is)] array=$SLURM_ARRAY_TASK_ID model=$MODEL tp=$TP parquets=${EXISTING[*]}"

# Sample cap per parquet: the full splits are ~370k/287k items — evaluating all of
# them x5 sizes x2 modes is GPU-days. A few thousand/parquet is plenty for a scaling
# curve. Override with LIMIT=... (empty LIMIT = no cap, i.e. full eval).
LIMIT_ARG=""; [[ -n "${LIMIT-2000}" ]] && LIMIT_ARG="--limit ${LIMIT:-2000}"

uv run python -m tte.eval.run_eval \
  --model "$MODEL" \
  --modes think,nothink \
  --tensor-parallel-size "$TP" \
  $LIMIT_ARG \
  --parquets "${EXISTING[@]}"

echo "[$(date -Is)] done $MODEL"
