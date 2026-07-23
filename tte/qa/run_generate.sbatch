#!/bin/bash
#SBATCH --job-name=tte-qa-gen
#SBATCH --partition=mit_normal
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=tte/data/gen_%j.log
#
# CPU generation of the bulk QA parquets on a COMPUTE NODE (never the login node —
# its 10 GB slice OOMs and blocks login). One job builds all three tasks; action runs
# first so test + multi-turn reuse its cached subject scan (same deterministic sample).
#
#   SUBJECTS=10000 sbatch tte/qa/run_generate.sbatch
#
# 96 GB is ample for 10k subjects; bump --mem for the full 65k cohort.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$HOME/mimic-event-stream}"
N=${SUBJECTS:-10000}
PY=.venv/bin/python
echo "[$(date -Is)] tte-qa-gen on $(hostname): SUBJECTS=$N"

$PY -m tte.qa.generate           --task action --dataset both --full-subjects "$N"
$PY -m tte.qa.generate           --task test   --dataset both --full-subjects "$N" --ehrshot-patients 40
$PY -m tte.qa.generate_multiturn               --dataset both --full-subjects "$N" --max-len 5

echo "[$(date -Is)] done; manifests:"
tail -n +1 tte/data/action_qas_manifest.csv tte/data/test_qas_manifest.csv tte/data/multiturn_qas_manifest.csv
