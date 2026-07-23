#!/usr/bin/env bash
# Detached driver: wait for the eval venv to be import-ready, pick a working
# backend (vllm preferred, else transformers), submit the eval sbatch ONCE.
# Survives tmux/session death (run via nohup). Idempotent via a marker file.
set -uo pipefail
REPO=/home/joshinou/mimic-event-stream
VENV=${TTE_EVAL_VENV:-$HOME/tte_eval_venv}
MARKER=$REPO/recommendation_qa/data/eval/.submitted
LOG=$REPO/recommendation_qa/data/eval/auto_submit.log
mkdir -p "$REPO/recommendation_qa/data/eval"
cd "$REPO"
exec >>"$LOG" 2>&1
echo "=== $(date) auto_submit start ==="
if [[ -f "$MARKER" ]]; then echo "already submitted ($(cat $MARKER)); exiting"; exit 0; fi

# Wait up to ~40 min for a usable backend.
BACKEND=""
for i in $(seq 1 240); do
  if "$VENV/bin/python" -c "import vllm" 2>/dev/null; then BACKEND=vllm; break; fi
  if "$VENV/bin/python" -c "import torch,transformers" 2>/dev/null; then BACKEND=hf; break; fi
  sleep 10
done
if [[ -z "$BACKEND" ]]; then echo "no usable backend after wait; aborting"; exit 1; fi
echo "backend=$BACKEND"

JID=$(BACKEND=$BACKEND sbatch --parsable recommendation_qa/eval/run_eval.sbatch 2>&1)
echo "sbatch -> $JID"
echo "$JID (backend=$BACKEND, $(date))" > "$MARKER"
echo "=== submitted; Slurm now owns the run ==="
