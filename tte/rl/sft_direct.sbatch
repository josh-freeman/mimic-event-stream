#!/bin/bash
#SBATCH --job-name=tte-sft-direct
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:1
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sftd_%j.log
#
# Direct label-SFT learnability test: SFT Qwen3-1.7B on question->"Answer: X" (true labels,
# NO distillation), then eval the checkpoint on held-out vs the 25.6% baseline.
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export WANDB_MODE=online
PRL=/orcd/pool/007/joshinou/prime-rl
OUT=/orcd/pool/007/joshinou/prime-rl/outputs_sft_direct
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"

# Gate: direct data must exist, be large, and be answer-formatted (not <think> distillation).
uv run python - <<'PY'
import pyarrow.parquet as pq, sys
rows = pq.read_table("/orcd/pool/007/joshinou/tte_rl_data/sft_direct/train.parquet").to_pylist()
def asst(r):
    for m in r.get("messages", []):
        if m.get("role") == "assistant": return m.get("content", "")
    return ""
ok = sum(asst(r).startswith("Answer:") for r in rows)
print(f"[gate] rows={len(rows)} answer_formatted={ok/max(1,len(rows)):.1%}")
if len(rows) < 1000 or ok/max(1,len(rows)) < 0.99:
    sys.exit("ABORT: direct-SFT data missing/misformatted")
PY

rm -rf "$OUT"
echo "[$(date -Is)] direct-SFT on $(hostname)"
uv run sft @ "$HOME/mimic-event-stream/tte/rl/configs/sft_direct_1.7b.toml" --output-dir "$OUT"
echo "[$(date -Is)] SFT done; sweeping every checkpoint x {normal, options-only}"
uv run python "$HOME/mimic-event-stream/tte/rl/eval_sweep.py" \
  --weights-dir "$OUT/weights" --n 500 \
  --out /orcd/pool/007/joshinou/tte_rl_data/sweep_real.json
echo "SFTDIRECT_OK $(date -Is)" > "$PRL/SFTDIRECT_STATUS"
