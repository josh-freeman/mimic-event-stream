#!/bin/bash
#SBATCH --job-name=tte-sft
#SBATCH --partition=mit_normal_gpu
#SBATCH --account=mit_general
#SBATCH --gres=gpu:h200:2
#SBATCH --exclude=node3100
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/pool/007/joshinou/prime-rl/sft_%j.log
#
# SFT warmup: fine-tune Qwen3-1.7B on the rejection-sampled correct trajectories.
# Checkpoint lands in $SFT_OUT/weights/step_120 → the base for RL-from-SFT.
set -euo pipefail
export HF_HOME=/orcd/pool/007/joshinou/hf_cache
export WANDB_MODE=offline
PRL=/orcd/pool/007/joshinou/prime-rl
SFT_OUT=/orcd/pool/007/joshinou/prime-rl/outputs_sft
cd "$PRL"
PYINC=$(uv run python -c 'import sysconfig; print(sysconfig.get_path("include"))' 2>/dev/null)
export CPATH="${PYINC}${CPATH:+:$CPATH}" C_INCLUDE_PATH="${PYINC}${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
[[ -f /orcd/pool/007/joshinou/tte_rl_data/SFTGEN_STATUS ]] || { echo "ERROR: SFT data not generated"; exit 1; }

# Data-quality gate: refuse to train on contaminated data. The regenerated set must be
# large enough and predominantly well-formed (single closed <think>), else abort.
uv run python - <<'PY'
import pyarrow.parquet as pq, sys
rows = pq.read_table("/orcd/pool/007/joshinou/tte_rl_data/sft/train.parquet").to_pylist()
def assistant(r):
    if "completion" in r and r["completion"] is not None:
        return r["completion"]
    for m in r.get("messages", []):
        if m.get("role") == "assistant":
            return m.get("content", "")
    return ""
mal = sum(assistant(r).count("<think>") != 1 or assistant(r).count("</think>") != 1 for r in rows)
frac = mal / max(1, len(rows))
print(f"[gate] SFT rows={len(rows)} malformed_think={frac:.1%}")
if len(rows) < 200 or frac > 0.10:
    sys.exit(f"ABORT: bad SFT data (rows={len(rows)}, malformed={frac:.1%}); need >=200 rows and <=10% malformed")
PY

rm -rf "$SFT_OUT"   # clean previous checkpoint so the sft trainer starts fresh
echo "[$(date -Is)] sft on $(hostname)"
uv run sft @ "$HOME/mimic-event-stream/tte/rl/configs/sft_1.7b.toml" --output-dir "$SFT_OUT"
echo "SFT_OK $(date -Is)" > "$PRL/SFT_STATUS"
echo "checkpoint: $SFT_OUT/weights/"; ls -1 "$SFT_OUT/weights/" 2>/dev/null
