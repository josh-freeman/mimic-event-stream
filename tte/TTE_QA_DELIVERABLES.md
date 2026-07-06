# TTE QA benchmark — deliverables (Task 1 / 2 / 3)

Built to the specs in `tte/prompts/` (CONVENTIONS + task1/2/3). Everything here is
deterministic and re-runnable; the graded triple (question / options /
correct_answer) is computed by **sourced rules or observed stream events, never an
LLM**. Row-derived JSONL lives under the gitignored `tte/data/`; manifests, plots,
and `RESULTS.md` are aggregate-only and commit-safe.

## Data substrate (important)
Full MIMIC-IV is **permission-locked** (see `FINDINGS_TTE.md §1`), so the benchmark
is built on the **MIMIC-IV demo (100 patients)** + **EHRSHOT** (OOD). The same code
runs unchanged on full MIMIC once read access is granted (one `WMB_MIMIC4_DEMO_DIR`
swap). Counts are demo-scale by necessity and reported honestly in the manifests.

## Task 1 — diagnostic-test recommendation  (`task1_test_recommendation`)
"Which diagnostic test would you order next?" — MCQ, null option ("No test
indicated now") always last.
- `tte/qa/test_vocab.py` — sourced per-cohort test vocabularies (itemid→option).
- `tte/qa/task1_test_recommendation.py` — builder; nearest-frequency distractors
  (deterministic, position-unbiased); qa_id = content hash (no timestamps).
- `tte/qa/ehrshot_generic.py` — EHRSHOT OOD generic next-measurement track
  (LOINC→vocab), one bounded CSV pass, cached.
- Rule ground truth: KDIGO→recheck creatinine; lactate>2→repeat lactate.
- Output: `tte/data/task1_test_recommendation.jsonl` + `task1_manifest.csv`.

## Task 2 — action / treatment recommendation  (`task2_action_recommendation`)
"What is your management recommendation?" — MCQ, null last. MIMIC-only (needs ICU
primitives).
- `tte/eligibility/c2_vasopressor.py` — Sepsis-3 / SSC-2021 (NE first-line,
  vasopressin-add band), NE-equivalent dose, Seymour-2016 suspected infection.
- `tte/eligibility/c3_sepsis_fluid.py` — null cohort, SSC 30 mL/kg floor.
- `tte/qa/task2_action_recommendation.py` — builder; C1 delegates to the reused
  `recommend_rrt`.
- Output: `tte/data/task2_action_recommendation.jsonl` + `task2_manifest.csv`.

### Prerequisite stream wiring (additive, test-first — 110 pre-existing tests still pass)
- `outputevents` → condition (urine output, C1 KDIGO UO axis).
- `inputevents` extended to carry `rate`/`rateuom`/`patientweight`/`ordercategoryname`
  + numeric `amount` (C2/C3 NE-equivalent dose, cumulative fluid).
- `microbiologyevents` → action (culture-sampling time only, no organism → leakage-safe).

## Task 3 — Qwen3-8B evaluation harness
Scores the JSONL by **option log-probability** (no format parsing), both **thinking**
and **non-thinking** modes, sliced by cohort / ground_truth_type / dataset / mode.
- `tte/eval/grade.py` (+ `test_grade.py`, 16 oracle tests, CPU).
- `tte/eval/run_eval.py` — vLLM offline API; single-token logprob scoring with a
  tokenizer-decode fallback (robust across vLLM versions).
- `tte/eval/run_eval.sbatch` — Slurm (`mit_normal_gpu` / `mit_general` / `l40s`),
  runs both modes, HF cache on pool.
- `tte/eval/figure_results.py`, `tte/eval/write_results_md.py` — aggregate plots +
  `RESULTS.md`.

## Reproduce
```bash
export WMB_MIMIC4_DEMO_DIR=/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo
# QAs + manifests (byte-identical re-runs):
python -m tte.qa.generate_qa \
  --ehrshot-csv /orcd/.../ehrshot/EHRSHOT_ASSETS/data/ehrshot.csv --ehrshot-patients 10
# Benchmark composition figure:
python -m tte.qa.figure_benchmark
# Tests:
pytest tests/test_task1.py tests/test_task2.py tte/eval/test_grade.py -q
# Eval (GPU): from repo root
sbatch tte/eval/run_eval.sbatch
python -m tte.eval.figure_results && python -m tte.eval.write_results_md
```

## Balance / honesty notes
- Rule tracks are single-answer-per-cohort by construction (the guideline is
  deterministic) — that is the point, not a leak. Letters differ per cohort
  because a test/action sorts to a different slot in each cohort's option set.
- A few observed slices are majority-heavy (esp. **C3-fluid observed ≈ 89% "more
  fluid"** — the null cohort's genuine signal). We therefore report **per-slice
  accuracy against the always-guess majority baseline**, which is the correct lens;
  see `fig_tte_benchmark.png` panel C and `RESULTS.md`.

## Figures
- `figures/fig_tte_benchmark.{png,pdf}` — benchmark composition + balance.
- `figures/fig_tte_eval.{png,pdf}` — Qwen3-8B accuracy by the four axes (after eval).
- `figures/fig_tte_c1_reco.{png,pdf}` — pre-existing C1 recommendation-logic figure.
