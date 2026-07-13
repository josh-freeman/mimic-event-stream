# Task 3 — Qwen3 evaluation harness

Scores **Qwen3-8B** on the deterministic Task-1/2 QA JSONL by **option
log-probability** (no output-format parsing), in **both thinking and
non-thinking modes**, reporting accuracy sliced by `cohort`,
`ground_truth_type` (rule vs observed), `dataset` (mimic4 vs ehrshot = ID vs
OOD), and `mode`.

See `recommendation_qa/prompts/task3_qwen3_eval.md` for the design rationale and
`recommendation_qa/prompts/CONVENTIONS.md` §5 for the QA item schema.

## Files

| File | Role |
|---|---|
| `grade.py` | Pure grading helpers (logprob→letter, per-slice accuracy). **No GPU/vLLM.** |
| `test_grade.py` | Oracle unit tests on synthetic logprob dicts (CPU-only). |
| `run_eval.py` | The runner: loads JSONL, loads Qwen3 via vLLM offline API, scores option logprobs, writes predictions + summary. |
| `run_eval.sbatch` | Slurm job — runs both modes, emits `summary.csv`. |

## Launch

From the repo root:

```bash
sbatch recommendation_qa/eval/run_eval.sbatch
```

The job runs `run_eval.py` twice (`--mode nonthinking`, then `--mode thinking`)
and writes:

- `recommendation_qa/data/eval/predictions_<mode>.jsonl` — per-item predictions
  (**gitignored**: contains rendered vignettes / row-derived data).
- `recommendation_qa/data/eval/summary.csv` — commit-safe aggregate. Columns:
  `slice_type, slice_value, mode, n, accuracy`. Covers **overall + by cohort +
  by ground_truth_type + by dataset**, per mode.
- `recommendation_qa/data/eval/slurm_<jobid>.out` — Slurm log.

### Dry run (small JSONL, before the full benchmark exists)

`QA_GLOB` and `LIMIT` are env overrides:

```bash
QA_GLOB=/path/to/tiny_qa.jsonl LIMIT=8 sbatch recommendation_qa/eval/run_eval.sbatch
```

### CPU-only sanity checks (no GPU, no vLLM)

```bash
# Grading oracle tests
.venv/bin/python -m pytest recommendation_qa/eval/test_grade.py -q

# Prompt/render path (prints item 0's rendered prompt, then exits)
.venv/bin/python recommendation_qa/eval/run_eval.py --qa-glob recommendation_qa/data/task1_*.jsonl \
  --mode thinking --dry-render
```

## Grading design (why logprobs, not parsing)

- **Non-thinking:** append `"Answer:"` to the chat-templated prompt, decode a
  single token with `logprobs`, read each option letter's log-prob from the
  top-k (letters absent from the top-k → `-inf`), and take the argmax. No
  parsing, no format-failure mode.
- **Thinking:** first decode a bounded reasoning trace (temp 0, stop at
  `</think>`, `--max-thinking-tokens` default 2048), append it +
  `"</think>\n\nAnswer:"`, then score the **same** single-token option
  log-probs. A `format_agrees` flag records whether a letter parsed from the
  trace text matches the log-prob argmax (a format-following diagnostic — it is
  never graded).
- **Determinism:** temperature 0 everywhere and a fixed `seed=0`; re-runs on the
  same model/JSONL are byte-identical.

## Runtime & GPU-hours (estimate)

- **Model:** Qwen3-8B in bf16 fits one **L40S (48 GB)** comfortably
  (`gpu_memory_utilization=0.9`, `max_model_len=8192`).
- **Non-thinking** is a single-token decode per item — throughput-bound by
  prompt prefill; a few hundred items finish in **well under 10 minutes**
  (mostly the one-time model load ≈ 1–3 min).
- **Thinking** adds up to 2048 reasoning tokens per item. For a few hundred
  items on one L40S this is still comfortably **under ~30–40 minutes** with
  vLLM batching.
- **Both modes together:** well under an hour → **< ~1 GPU-hour** for a
  few-hundred-item benchmark. The sbatch reserves 5 h as a safe ceiling.

## Adding another model / scaling sweep

`--model` is a CLI arg, so the harness is model-agnostic:

```bash
MODEL=Qwen/Qwen3-4B  sbatch recommendation_qa/eval/run_eval.sbatch
MODEL=Qwen/Qwen3-14B sbatch recommendation_qa/eval/run_eval.sbatch
```

- **Qwen3-4B / 8B / 14B** fit one L40S in bf16 (14B is tight; lower
  `gpu_memory_utilization` or `max_model_len` if it OOMs).
- **Qwen3-32B** needs **2× L40S** (add `tensor_parallel_size=2` /
  `--gres=gpu:l40s:2`) or an **AWQ**-quantized checkpoint on one GPU.

A scaling sweep only changes the sbatch header/array — the Python harness is
unchanged.

## Notes

- **HF cache is on pool, not home:** the sbatch exports
  `HF_HOME=/orcd/pool/007/joshinou/hf_cache`. Never let the model cache hit the
  home quota.
- The eval venv (`$HOME/tte_eval_venv`, override with `TTE_EVAL_VENV`) provides
  `vllm`+`transformers`; the repo `.venv` (CPU) is only for `grade.py` tests and
  `--dry-render`. (The venv keeps its legacy `tte_eval_venv` name because renaming
  an installed venv breaks the absolute paths baked into its `bin/` scripts — it is
  just an environment dir, unrelated to the benchmark's naming.) It lives in HOME
  because the pool filesystem had `uv`
  cache-lock stalls; build it with `uv venv --python 3.12 $HOME/tte_eval_venv &&
  uv pip install --no-cache --python $HOME/tte_eval_venv/bin/python vllm transformers`.)
- `run_eval.py` imports vLLM **lazily**, so `--help` and `--dry-render` work on
  CPU hosts without vLLM installed.
