#!/bin/bash
#SBATCH --job-name=tte-sweep
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sweep_%j.log
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
PRL=/orcd/pool/007/joshinou/prime-rl; cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
echo "[$(date -Is)] sweep on $(hostname)"
uv run python "$HOME/mimic-event-stream/tte/rl/eval_sweep.py" \
  --weights-dir "$PRL/outputs_sft_direct/weights" --n 500 \
  --out /orcd/pool/007/joshinou/tte_rl_data/sweep_real.json
echo "=== shuffled control endpoint accuracy on REAL held-out ==="
uv run python "$HOME/mimic-event-stream/tte/rl/eval_model.py" \
  --model "$PRL/outputs_sft_shuffled/weights/step_750" --n 1000
echo "SWEEP_OK $(date -Is)" > "$PRL/SWEEP_STATUS"
