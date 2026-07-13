#!/bin/bash
#SBATCH --job-name=tte-sft
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sft_%j.log
#
# SFT warmup: fine-tune Qwen3-1.7B on the rejection-sampled correct trajectories.
# Checkpoint lands in $SFT_OUT/weights/step_120 → the base for RL-from-SFT.
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export WANDB_MODE=offline
PRL=/orcd/pool/007/joshinou/prime-rl
SFT_OUT=/orcd/pool/007/joshinou/prime-rl/outputs_sft
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
[[ -f /orcd/pool/007/joshinou/tte_rl_data/SFTGEN_STATUS ]] || { echo "ERROR: SFT data not generated"; exit 1; }
echo "[$(date -Is)] sft on $(hostname)"
uv run sft @ "$HOME/mimic-event-stream/tte/rl/configs/sft_1.7b.toml" --output-dir "$SFT_OUT"
echo "SFT_OK $(date -Is)" > "$PRL/SFT_STATUS"
echo "checkpoint: $SFT_OUT/weights/"; ls -1 "$SFT_OUT/weights/" 2>/dev/null
