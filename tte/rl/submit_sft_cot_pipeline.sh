#!/bin/bash
# Submit the true dependency chain: teacher data first, then one-GPU student SFT.
set -euo pipefail
REPO=${REPO:-/orcd/data/omarabu/001/world_model_artifacts/mimic-event-stream-panel-fix}

generation_job=$(sbatch --parsable --export=ALL,REPO="$REPO" "$REPO/tte/rl/gen_sft_cot.sbatch")
training_job=$(sbatch --parsable --dependency="afterok:$generation_job" --export=ALL,REPO="$REPO" "$REPO/tte/rl/sft_cot.sbatch")

echo "teacher generation job: $generation_job"
echo "student SFT job (afterok:$generation_job): $training_job"
