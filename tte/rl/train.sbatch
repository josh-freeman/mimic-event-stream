#!/bin/bash
#SBATCH --job-name=tte-rl-train
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:2
# node3100 has a persistent leaked GPU proc (~12/140 GiB free) that fails vLLM
# startup — killed jobs 18075899 and 18162828 identically. Exclude it.
#SBATCH --exclude=node3100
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
export WANDB_MODE=online     # wandb creds in ~/.netrc (wandb login); logs to project tte-rl
echo "CPATH=$CPATH"

[[ -f "$PRL/INSTALL_STATUS" ]] || { echo "ERROR: prime-rl not installed (run install.sbatch)"; exit 1; }
[[ -f /orcd/pool/007/joshinou/tte_rl_data/PREP_STATUS ]] || { echo "ERROR: split not prepped (run prep.sbatch)"; exit 1; }

# Slurm has twice placed this job on node3100 with a stale process holding ~128 GiB
# on the inference GPU. vLLM then fails ~3 minutes into launch. Detect that before
# initializing the trainer/orchestrator, record the full GPU table, and exit clearly.
# H200 vLLM needs 125.8 GiB at the configured 90% utilization; retain ~1 GiB headroom.
MIN_FREE_MIB=${MIN_FREE_MIB:-130000}
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] || {
  echo "ERROR: CUDA_VISIBLE_DEVICES is unset; cannot validate Slurm GPU allocation"
  exit 1
}
echo "[$(date -Is)] GPU preflight (minimum free memory: ${MIN_FREE_MIB} MiB)"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits || {
  echo "ERROR: nvidia-smi failed"
  exit 1
}
IFS=',' read -ra GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
for gpu_id in "${GPU_IDS[@]}"; do
  free_mib=$(nvidia-smi --id="$gpu_id" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
  [[ "$free_mib" =~ ^[0-9]+$ ]] || { echo "ERROR: could not read free memory for GPU $gpu_id"; exit 1; }
  if (( free_mib < MIN_FREE_MIB )); then
    echo "ERROR: GPU $gpu_id has only ${free_mib} MiB free; need >= ${MIN_FREE_MIB} MiB."
    echo "Refusing to start because vLLM would fail its 90% memory reservation. Resubmit for a clean node."
    nvidia-smi
    exit 1
  fi
done

# Per-run knobs. Each run gets its OWN output dir, so concurrent seeds never collide and
# a fresh run can't trip the "outputs/ already contains checkpoints" FileExistsError.
#   STEPS=400 sbatch tte/rl/train.sbatch            # longer run
#   SEED=2    sbatch tte/rl/train.sbatch            # seed replicate (seeds rollout sampling)
#   RUN=myname sbatch tte/rl/train.sbatch           # pin the output dir / W&B run name
STEPS=${STEPS:-150}
SEED=${SEED:-1}
RUN=${RUN:-rl_sft_s${SEED}_${SLURM_JOB_ID:-manual}}
OUT="$PRL/outputs/$RUN"

EXTRA=""
if [[ "${SMOKE:-0}" == "1" ]]; then
  STEPS=3
  EXTRA="--orchestrator.batch-size 8 --orchestrator.group-size 4"
fi

# Checkpointing / resume (config saves a full ckpt every 30 steps → $OUT/checkpoints/).
# Output dirs are unique per run, so a fresh run can't collide; these only apply when you
# re-target an existing run with RUN=<name>:
#   RUN=<name> RESUME=1 sbatch tte/rl/train.sbatch   # resume that run's latest checkpoint
#   RUN=<name> CLEAN=1  sbatch tte/rl/train.sbatch   # wipe that run's dir and start fresh
if [[ "${RESUME:-0}" == "1" ]]; then
  EXTRA="$EXTRA --ckpt.resume-step -1"
elif [[ "${CLEAN:-0}" == "1" ]]; then
  EXTRA="$EXTRA --clean-output-dir"
fi

echo "[$(date -Is)] run=$RUN steps=$STEPS seed=$SEED out=$OUT"
uv run rl @ "$CFG" \
  --output-dir "$OUT" \
  --max-steps "$STEPS" \
  --inference.seed "$SEED" \
  --wandb.name "$RUN" \
  --wandb.group rl-from-sft \
  $EXTRA
echo "TRAIN_DONE $(date -Is)" > "$OUT/TRAIN_STATUS"
echo "[$(date -Is)] rl train done; checkpoints in $OUT/weights/"
