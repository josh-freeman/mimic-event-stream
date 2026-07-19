#!/bin/bash
#SBATCH --job-name=tte-panel-prep
#SBATCH --partition=mit_normal
#SBATCH --account=mit_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/orcd/pool/007/joshinou/tte_rl_data/panel_prep_%j.log
set -euo pipefail

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$HOME/mimic-event-stream}}"
SOURCE_PARQUET="${SOURCE_PARQUET:-$HOME/mimic-event-stream/tte/data/action_qas_full.parquet}"
DATA_DIR="${DATA_DIR:-/orcd/pool/007/joshinou/tte_rl_data/panel_v1}"
QA_PYTHON="${QA_PYTHON:-$HOME/mimic-event-stream/.venv/bin/python}"
PRL="${PRL:-/orcd/pool/007/joshinou/prime-rl}"

test -f "$SOURCE_PARQUET"
test -x "$QA_PYTHON"
test -d "$PRL"
mkdir -p "$DATA_DIR"

cd "$REPO"
"$QA_PYTHON" -m tte.rl.make_split \
  --parquet "$SOURCE_PARQUET" \
  --out-dir "$DATA_DIR" \
  --eval-frac 0.15 --val-frac 0.05 \
  --max-train 12000 --max-val 500 --max-eval 3000

cd "$PRL"
uv run python "$REPO/tte/rl/build_sft_direct.py" \
  --train "$DATA_DIR/action_train.jsonl" \
  --out-dir "$DATA_DIR/sft_direct"
uv run python "$REPO/tte/rl/build_sft_direct.py" \
  --train "$DATA_DIR/action_val.jsonl" \
  --out-dir "$DATA_DIR/sft_direct_val"

uv run python - "$DATA_DIR" <<'PY'
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

root = Path(sys.argv[1])
for split, expected in (("train", 12000), ("val", 500), ("eval", 3000)):
    rows = [json.loads(line) for line in (root / f"action_{split}.jsonl").open()]
    assert len(rows) == expected
    panels = defaultdict(list)
    for row in rows:
        panels[row["candidate_set_id"]].append(row)
    assert all(len(panel) == 4 for panel in panels.values())
    assert all(Counter(r["answer"] for r in panel) == Counter("ABCD") for panel in panels.values())
    assert all(len({r["question"].split("\n\n")[-2] for r in panel}) == 1 for panel in panels.values())
print("[gate] panel sizes, balanced labels, and identical option blocks: PASS")
PY

echo "PANEL_PREP_OK $(date -Is)" > "$DATA_DIR/PREP_STATUS"
