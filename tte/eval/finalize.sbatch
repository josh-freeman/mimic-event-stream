#!/bin/bash
#SBATCH --job-name=tte-eval-finalize
#SBATCH --partition=mit_normal
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=tte/data/eval/finalize_%j.log
#
# Runs AFTER the Qwen3 sweep (submit with --dependency=afterany:<sweep_jobid>) so the
# analysis completes on the cluster even if no interactive session is alive:
#   1) scaling curve figure   2) rebuilt QA inspector HTML with the scaling panel filled
# Both land at stable paths + a DONE marker, so a later session (or the user) can just
# republish tte/data/eval/qa_inspector.html to the artifact URL.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/mimic-event-stream}"
PY=.venv/bin/python

echo "[$(date -Is)] finalize on $(hostname)"
if [[ ! -s tte/data/eval/scaling_summary.csv ]]; then
  echo "ERROR: scaling_summary.csv missing/empty — sweep produced no results" >&2
  echo "FINALIZE_FAILED no-summary" > tte/data/eval/FINALIZE_STATUS
  exit 1
fi

$PY -m tte.eval.plot_scaling --summary tte/data/eval/scaling_summary.csv \
    --out tte/data/eval/scaling_curve.png
$PY -m tte.qa.build_inspector --out tte/data/eval/qa_inspector.html

{ echo "FINALIZE_OK $(date -Is)"; echo "summary_rows=$(wc -l < tte/data/eval/scaling_summary.csv)"; } \
  > tte/data/eval/FINALIZE_STATUS
echo "[$(date -Is)] finalize done"
tail -n +1 tte/data/eval/scaling_summary.csv
