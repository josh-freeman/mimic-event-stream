#!/bin/bash
#SBATCH --job-name=tte-sft-gen
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/orcd/pool/007/joshinou/tte_rl_data/sft_gen_%j.log
#
# Rejection-sampling SFT data: Qwen3-8B samples train items, keep correct trajectories.
# Runs in prime-rl's venv (has vllm + datasets + managed Python headers).
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export VLLM_USE_FLASHINFER_SAMPLER=0
PYBIN=/orcd/pool/007/joshinou/prime-rl/.venv/bin/python
PYINC=$($PYBIN -c 'import sysconfig; print(sysconfig.get_path("include"))')
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
echo "[$(date -Is)] sft-gen on $(hostname)"
$PYBIN "$HOME/mimic-event-stream/tte/rl/gen_sft_data.py" \
  --model Qwen/Qwen3-8B --n 1500 --k 6 --keep-per-item 2 \
  --max-tokens 4096 \
  --out-dir /orcd/pool/007/joshinou/tte_rl_data/sft
echo "SFTGEN_OK $(date -Is)" > /orcd/pool/007/joshinou/tte_rl_data/SFTGEN_STATUS
