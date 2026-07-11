# TTE bulk QA — deliverables (Sessions 1–4)

All row-derived artifacts (`*.parquet`, per-item predictions) are **licensed and
gitignored**; only aggregate CSVs, figures, code, and docs are commit-safe. See
`tte/FINDINGS_TTE.md` for design and `tte/prompts/CONVENTIONS.md` for governance.

## Code map

| Area | Module |
|---|---|
| Size-agnostic full-MIMIC loader | `stream_builder/duckdb_loader.py` |
| Canonical action/test classes | `tte/qa/vocab.py` |
| Verbose `[Role]` vignette render | `tte/qa/render.py` |
| Decision points · distractors · item build | `tte/qa/items.py` |
| Per-dataset pipeline (`TaskSpec`) | `tte/qa/pipeline.py` |
| Parquet + aggregate manifests | `tte/qa/io.py` |
| Action / test CLI (S1 + S2) | `tte/qa/generate.py` |
| Multi-turn chains (S3) | `tte/qa/multiturn.py`, `tte/qa/generate_multiturn.py` |
| EHRSHOT OOD source (S2) | `tte/qa/ehrshot_source.py` |
| Logprob grading (CPU-pure) | `tte/eval/grade.py` |
| vLLM backend (GPU) | `tte/eval/vllm_backend.py` |
| Eval CLI + Slurm sweep + plot (S4) | `tte/eval/run_eval.py`, `run_scaling.sbatch`, `plot_scaling.py` |
| Tests | `tests/test_tte_action_qa.py`, `test_tte_multiturn.py`, `test_tte_eval.py` |

## How to reproduce

```bash
# Session 1 — action QAs (demo is fast; full scans labevents once, cached to pool)
python -m tte.qa.generate --task action --dataset both --full-subjects 200

# Session 2 — test QAs (+ EHRSHOT OOD; reuses the S1 subject cache)
python -m tte.qa.generate --task test --dataset both --full-subjects 200 --ehrshot-patients 40

# Session 3 — multi-turn action chains
python -m tte.qa.generate_multiturn --dataset both --full-subjects 200 --max-len 5

# Session 4 — Qwen3 size sweep (on the cluster)
sbatch tte/eval/run_scaling.sbatch
python -m tte.eval.plot_scaling
```

## Artifacts

Row-derived (gitignored, under `tte/data/`):
`action_qas_{demo,full}.parquet`, `test_qas_{demo,full}.parquet`,
`multiturn_qas_{demo,full}.parquet`, `data/eval/preds_*.jsonl`.

Commit-safe (aggregate): `action_qas_manifest.csv`, `test_qas_manifest.csv`,
`multiturn_qas_manifest.csv`, `data/eval/scaling_summary.csv`,
`data/eval/scaling_curve.png`.

## Results (answer-class distribution + majority baseline)

From the committed `*_manifest.csv` files (200-subject full sample, 40-patient
EHRSHOT). Answer classes are well balanced across A–D and the **null option is never
the correct answer** in the observed regime (by construction), so the majority
baseline sits near chance — a genuinely hard benchmark, not a label-skew artifact.

Full sample = **10,000 ICU subjects** (`SUBJECTS=10000 sbatch tte/qa/run_generate.sbatch`,
one `mit_normal` node, ~2h20m wall).

| Task | Dataset | n items | Majority class | Majority baseline |
|---|---|---|---|---|
| action (S1) | mimic4_demo | 3845 | C | 0.265 |
| action (S1) | mimic4_full | 370355 | D | 0.251 |
| test (S2) | mimic4_demo | 3985 | C | 0.260 |
| test (S2) | mimic4_full | 286945 | B | 0.251 |
| test (S2) | ehrshot (OOD) | 937 | A | 0.280 |
| multiturn (S3) | mimic4_demo + full | 50445 turns / 10094 chains | A | 0.253 per-turn |

Multi-turn: 10,078 chains of length 5 (a few shorter); the **whole-chain** majority
baseline is **0.0007** — guessing the majority letter essentially never gets all 5
turns right, so the chain metric strongly separates a coherent model from a guesser.

> Performance note: `build_stream`'s per-subject access masks the whole in-memory
> table each call, which is ~quadratic in the subject count — 10k took ~2h20m on one
> node. For the full 65k cohort, index each table by `subject_id` in `DuckDBLoader`
> first (O(1) per-subject slice) or the wall time blows up.

## Session 4 (Qwen3 scaling) — status

Code + Slurm sweep are complete and the grading logic is unit-tested on CPU; the
full loading → grading → aggregation → summary → curve pipeline was smoke-tested on
the real demo parquets with a stub scorer. The actual GPU sweep is launched with
`sbatch tte/eval/run_scaling.sbatch` (5 Qwen3 sizes × 2 reasoning modes on L40S,
under `mit_general`) — it is a multi-GPU-hour job, so it is left as an explicit
launch step rather than run autonomously. `scaling_summary.csv` + `scaling_curve.png`
are produced by that run.

## Key design decisions

1. **Observed ground truth** — the answer is the event actually recorded next; the
   graded triple is pure data, never an LLM.
2. **Null never correct** (observed regime) — a decision point exists only because a
   target event occurred next; the null option is a pure distractor. Documented in
   every manifest (answer-class distribution excludes the null).
3. **chartevents (40 GB) skipped by default** on full runs — the biggest I/O sink;
   actions come from the intervention tables regardless. `labevents` (18 GB) is
   scanned once and cached to pool; the S2 test run reuses that cache.
4. **Determinism** — content-hashed `qa_id` (no run timestamps), option placement
   seeded from `case_id`, qa_id-sorted Parquet. Demo is byte-reproducible from raw;
   full is byte-reproducible via the subject cache.
