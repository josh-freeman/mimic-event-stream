# TTE build — per-session prompts (run in order)

Each block below is a **self-contained prompt for one fresh session**. Run 1 → 5 in
order. Every session works in `~/mimic-event-stream` on branch
`claude/tte-phenotype-inventory`, commits its work, and does **not** open a PR.
The depth lives in the spec files each prompt points to — keep the prompts as-is.

> Dependency notes: S2 is a prerequisite for S4 (Task 2). S1 (scalable loader) is
> only required to generate at **full-MIMIC scale**; S3/S4 can be *developed and
> tested on the demo* first. S5 needs S3+S4 output to exist. Linear order is safe.

---

## Session 1 — Scalable MIMIC loader
```
You are in ~/mimic-event-stream (branch claude/tte-phenotype-inventory). Full
MIMIC-IV is at ~/data/mimic4_full (~91 GB). stream_builder/loaders.py DemoLoader
reads whole CSVs into pandas — fine for the demo, fatal for labevents (18 GB) /
chartevents. Build a size-agnostic loader (DuckDB over the CSVs with subject_id
predicate pushdown) behind the SAME API the extractors use (.labevents,
.chartevents, .admissions_for(subject_id), the dimension tables, subject_ids),
selected by env so the demo path (WMB_MIMIC4_DEMO_DIR) is unchanged. Read
tte/FINDINGS_TTE.md §2 for the chosen design. Add tests; keep all 71 existing
tests green on the demo. Commit; no PR.
```

## Session 2 — Wire the missing TTE primitives (extractors)
```
You are in ~/mimic-event-stream (branch claude/tte-phenotype-inventory). Add, test-
first and additively behind the existing extractor registry, the primitives the
current extractors drop (see tte/PHENOTYPE_INVENTORY.md for itemids): (1) icu/
outputevents loader + extractor (urine output -> condition); (2) extend the
inputevents extractor to carry rate, rateuom, patientweight (enables the
norepinephrine-equivalent dose) via Event.extra + value_num; (3) hosp/
microbiologyevents loader (culture timing for Sepsis-3 suspected infection);
(4) hosp/omr loader (outpatient weight/BP). Keep the demo path and every existing
test green; add oracle unit tests for each. Commit; no PR.
```

## Session 3 — Task 1: diagnostic-test recommendation QAs
```
You are in ~/mimic-event-stream (branch claude/tte-phenotype-inventory). Build
Task 1. Read tte/prompts/CONVENTIONS.md, then tte/prompts/task1_test_recommendation.md,
and implement it exactly: the builder, per-cohort test vocabulary, oracle unit
tests, gitignored JSONL under tte/data/, and the aggregate manifest. Develop and
test on the demo (WMB_MIMIC4_DEMO_DIR=/orcd/data/omarabu/001/world_model_artifacts/
data_raw/mimic4_demo). Enforce the determinism, t0/leakage, and hybrid ground-truth
rules from CONVENTIONS. Commit; no PR.
```

## Session 4 — Task 2: action/treatment recommendation QAs
```
You are in ~/mimic-event-stream (branch claude/tte-phenotype-inventory). Build
Task 2 (requires Sessions 1-2). Read tte/prompts/CONVENTIONS.md, then
tte/prompts/task2_action_recommendation.md, and implement it exactly for the three
ICU cohorts; C1 reuses tte/eligibility/c1_aki_rrt.py + recommendation_qa.recommend_rrt,
and you add c2_vasopressor.py / c3_sepsis_fluid.py in the same pure-function style.
Oracle tests per cohort, gitignored JSONL + manifest under tte/data/. Develop on
the demo. Commit; no PR.
```

## Session 5 — Task 3: Qwen3-8B eval harness
```
You are in ~/mimic-event-stream (branch claude/tte-phenotype-inventory). Build and
dry-run Task 3 (requires Task 1/2 JSONL to exist under tte/data/). Read
tte/prompts/CONVENTIONS.md, then tte/prompts/task3_qwen3_eval.md, and implement it
exactly: grade.py (pure, CPU oracle-tested), run_eval.py (vLLM, Qwen3-8B, thinking
and non-thinking modes, option-logprob grading), and run_eval.sbatch for the MIT
ORCD/engaging cluster (partition mit_normal_gpu, account mit_general, one L40S, uv
env, HF_HOME on pool not home). Dry-run on the demo-built QAs and emit the sliced
summary (cohort x ground_truth_type x dataset x mode). Commit; no PR.
```
