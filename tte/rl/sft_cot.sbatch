#!/bin/bash
#SBATCH --job-name=tte-cot-sft
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/cot_sft_%j.log
set -euo pipefail
: "${REPO:?Set REPO to the experiment checkout}"

export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export WANDB_MODE=${WANDB_MODE:-online}
PRL=/orcd/pool/007/joshinou/prime-rl
CFG=${CFG:-tte/rl/configs/sft_cot_panel_1.7b.toml}
OUT=${OUT:-$PRL/outputs_sft_panel_cot_1.7b_v1}
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}"
export C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"

case "$OUT" in
  /orcd/pool/007/joshinou/prime-rl/outputs_sft_panel_cot_*) ;;
  *) echo "Refusing unexpected OUT path: $OUT" >&2; exit 2 ;;
esac
if [[ -e "$OUT" ]]; then
  echo "Refusing to overwrite existing output: $OUT" >&2
  exit 2
fi
echo "[$(date -Is)] synthetic-CoT SFT cfg=$CFG on $(hostname)"
uv run torchrun --nproc-per-node 1 --local-ranks-filter 0 \
  src/prime_rl/trainer/sft/train.py @ "$REPO/$CFG" --output-dir "$OUT"
echo "COT_SFT_OK $(date -Is)" > "$OUT/STATUS"
