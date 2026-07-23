#!/bin/bash
#SBATCH --job-name=tte-sftsz
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sftsz_%j.log
set -euo pipefail
: "${REPO:?}"; : "${CFG:?}"; : "${OUT:?}"; : "${NORMAL:?}"; : "${ABLATED:?}"; : "${SWEEPOUT:?}"
export HF_HOME=/orcd/pool/007/joshinou/hf_cache WANDB_MODE=online VLLM_USE_FLASHINFER_SAMPLER=0
PRL=/orcd/pool/007/joshinou/prime-rl; cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
echo "[$(date -Is)] size-SFT cfg=$CFG on $(hostname)"
case "$OUT" in
  /orcd/pool/007/joshinou/prime-rl/outputs_sft_panel_*) ;;
  *) echo "Refusing unexpected OUT path: $OUT" >&2; exit 2 ;;
esac
if [[ -e "$OUT" ]]; then
  echo "Refusing to overwrite existing output: $OUT" >&2
  exit 2
fi
uv run torchrun --nproc-per-node "${NPROC:-1}" --local-ranks-filter 0 \
  src/prime_rl/trainer/sft/train.py @ "$REPO/$CFG" --output-dir "$OUT"
echo "[$(date -Is)] SFT done; normal vs options-only sweep"
uv run python "$REPO/tte/rl/eval_sweep.py" \
  --weights-dir "$OUT/weights" \
  --normal "$NORMAL" --ablated "$ABLATED" \
  --n 500 --out "$SWEEPOUT"
