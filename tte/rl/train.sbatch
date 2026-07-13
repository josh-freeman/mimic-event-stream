#!/bin/bash
#SBATCH --job-name=tte-rl-train
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/train_%j.log
#
# GRPO RL on Qwen3-1.7B (single-turn action prediction). Colocates the FSDP2 trainer +
# vLLM inference on one 4×H100 node via prime-rl's single-node `rl` launcher. Requires
# install.sbatch (INSTALL_STATUS=OK) and prep.sbatch (PREP_STATUS=OK) to have run.
#   SMOKE=1 sbatch tte/rl/train.sbatch     # tiny run to validate the loop
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
PRL=/orcd/pool/007/joshinou/prime-rl
CFG=$HOME/mimic-event-stream/tte/rl/configs/grpo_1.7b.toml
cd "$PRL"
echo "[$(date -Is)] rl train on $(hostname); smoke=${SMOKE:-0}"

# vLLM/Triton JIT-compiles CUDA helpers at startup and needs Python.h; uv's standalone
# Python keeps headers under its own include dir, not on the default compiler path →
# "fatal error: Python.h: No such file or directory" and the inference server dies.
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}"
export C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export WANDB_MODE=offline    # no wandb account wired up; avoid the duplicate-run 409 churn
echo "CPATH=$CPATH"

[[ -f "$PRL/INSTALL_STATUS" ]] || { echo "ERROR: prime-rl not installed (run install.sbatch)"; exit 1; }
[[ -f /orcd/pool/007/joshinou/tte_rl_data/PREP_STATUS ]] || { echo "ERROR: split not prepped (run prep.sbatch)"; exit 1; }

EXTRA=""
if [[ "${SMOKE:-0}" == "1" ]]; then
  EXTRA="--max-steps 3 --orchestrator.batch-size 8 --orchestrator.group-size 4"
fi

uv run rl @ "$CFG" $EXTRA
echo "TRAIN_DONE $(date -Is)" > "$PRL/TRAIN_STATUS"
echo "[$(date -Is)] rl train done; checkpoints in $PRL/outputs/weights/"
