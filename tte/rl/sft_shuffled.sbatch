#!/bin/bash
#SBATCH --job-name=tte-sft-shuf
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sfts_%j.log
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export WANDB_MODE=online
PRL=/orcd/pool/007/joshinou/prime-rl
OUT=/orcd/pool/007/joshinou/prime-rl/outputs_sft_shuffled
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
rm -rf "$OUT"
echo "[$(date -Is)] shuffled-control SFT on $(hostname)"
uv run sft @ "$HOME/mimic-event-stream/tte/rl/configs/sft_shuffled_1.7b.toml" --output-dir "$OUT"
echo "[$(date -Is)] SFT done; eval on REAL held-out (expect ~chance)"
uv run python "$HOME/mimic-event-stream/tte/rl/eval_model.py" --model "$OUT/weights/step_750" --n 1000
echo "SFTSHUF_OK $(date -Is)" > "$PRL/SFTSHUF_STATUS"
