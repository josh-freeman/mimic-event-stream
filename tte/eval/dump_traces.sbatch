#!/bin/bash
#SBATCH --job-name=tte-traces
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=tte/data/eval/traces_%j.log
#
# Capture a model's think-mode solving traces on demo items (for the artifact).
#   MODEL=Qwen/Qwen3-8B N=15 sbatch tte/eval/dump_traces.sbatch
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
cd "${SLURM_SUBMIT_DIR:-$HOME/mimic-event-stream}"
uv pip install -e '.[eval]' >/dev/null 2>&1
uv pip uninstall torchcodec >/dev/null 2>&1 || true   # OSError on import; unused for text
.venv/bin/python -m tte.eval.dump_traces \
  --model "${MODEL:-Qwen/Qwen3-8B}" --n "${N:-15}" --out tte/data/eval/traces.json
echo "TRACES_OK $(date -Is)"
