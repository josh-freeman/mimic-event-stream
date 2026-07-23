#!/bin/bash
#SBATCH --job-name=tte-rl-prep
#SBATCH --partition=mit_normal
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/orcd/pool/007/joshinou/tte_rl_data/prep_%j.log
#
# CPU prep: build the subject-holdout train/eval JSONL from the full-MIMIC action parquet
# (runs in THIS repo's venv; imports tte for the exact eval prompt).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mimic-event-stream}"
mkdir -p /orcd/pool/007/joshinou/tte_rl_data
.venv/bin/python -m tte.rl.make_split \
  --parquet tte/data/action_qas_full.parquet \
  --out-dir /orcd/pool/007/joshinou/tte_rl_data \
  --eval-frac 0.15 --max-train 12000 --max-eval 3000
echo "PREP_OK $(date -Is)" > /orcd/pool/007/joshinou/tte_rl_data/PREP_STATUS
