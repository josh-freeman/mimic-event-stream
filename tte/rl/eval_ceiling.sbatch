#!/bin/bash
#SBATCH --job-name=tte-ceiling
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=/orcd/pool/007/joshinou/tte_rl_data/ceiling_%j.log
#
# Task-ceiling measurement: untrained Qwen3 0.6B/1.7B/4B/8B/14B on the eval MCQ, no_think vs
# think, with a format+few-shot system prompt and robust "Answer: X" parsing, vs the 25%
# baseline. Answers whether the task has learnable signal at all.
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
PYBIN=/orcd/pool/007/joshinou/prime-rl/.venv/bin/python
PYINC=$($PYBIN -c 'import sysconfig; print(sysconfig.get_path("include"))')
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
echo "[$(date -Is)] ceiling eval on $(hostname)"
$PYBIN "$HOME/mimic-event-stream/tte/rl/eval_ceiling.py" --n 1500
echo "CEILING_OK $(date -Is)" > /orcd/pool/007/joshinou/tte_rl_data/CEILING_STATUS
