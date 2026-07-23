#!/bin/bash
#SBATCH --job-name=tte-cot-gen
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/cot_gen_%j.log
set -euo pipefail
: "${REPO:?Set REPO to the experiment checkout}"

export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
PRL=/orcd/pool/007/joshinou/prime-rl
DATA=${DATA:-/orcd/pool/007/joshinou/tte_rl_data/panel_v1}
OUT_ROOT=${OUT_ROOT:-$DATA}
MODEL=${MODEL:-Qwen/Qwen3-8B}
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}"
export C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
extra_args=()
if [[ -n "${N:-}" ]]; then
  extra_args+=(--n "$N")
fi

echo "[$(date -Is)] answer-conditioned CoT teacher=$MODEL on $(hostname)"
uv run python "$REPO/tte/rl/build_sft_cot.py" \
  --train "$DATA/action_train.jsonl" \
  --model "$MODEL" \
  --out-dir "$OUT_ROOT/sft_cot_8b_train" \
  --samples-per-item "${SAMPLES_PER_ITEM:-2}" \
  --max-tokens "${MAX_TOKENS:-768}" \
  --student-seq-len 3072 \
  "${extra_args[@]}"
uv run python "$REPO/tte/rl/build_sft_cot.py" \
  --train "$DATA/action_val.jsonl" \
  --model "$MODEL" \
  --out-dir "$OUT_ROOT/sft_cot_8b_val" \
  --samples-per-item "${SAMPLES_PER_ITEM:-2}" \
  --max-tokens "${MAX_TOKENS:-768}" \
  --student-seq-len 3072 \
  "${extra_args[@]}"
echo "COT_GENERATION_OK $(date -Is)" > "$OUT_ROOT/COT_GENERATION_STATUS"
