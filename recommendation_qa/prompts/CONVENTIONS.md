# Recommendation QA-generation conventions (shared by Task 1 / 2 / 3)

These conventions bind all three task prompts in this folder. They exist so the
three benchmarks are one coherent, byte-reproducible, leakage-safe artifact rather
than three ad-hoc scripts. Read this before executing any `taskN_*.md` prompt.

## 0. Non-negotiables (data governance)
- **Code, aggregate stats, and small synthetic examples only — never commit,
  print to a shared doc, or write to a tracked file any row-level patient data,
  identifiers, dates, or free text.** Generated QA JSONL contains rendered patient
  vignettes → it is **row-derived** and MUST be treated as licensed data: write it
  under a gitignored data dir (`recommendation_qa/data/`, already gitignored), never into git.
- Work on a branch. Keep the demo path working. Cite every clinical threshold
  (KDIGO 2012, Sepsis-3 / Singer 2016, Surviving Sepsis Campaign 2021, the named
  RCTs) — do not invent clinical definitions.

## 1. Data paths (verified this session)
| Dataset | Path | Notes |
|---|---|---|
| MIMIC-IV (full) | `/orcd/pool/007/joshinou/data/mimic4_full` (= `~/data/mimic4_full`) | `hosp/` + `icu/`, decompressed CSV, ~91 GB, perms 700 |
| MIMIC-IV (demo) | `/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo` | 100 patients — use for tests/dev |
| EHRSHOT | `/orcd/data/omarabu/001/world_model_artifacts/data_raw/ehrshot/EHRSHOT_ASSETS/data/ehrshot.csv` | OMOP flat, ~41 M rows, + `splits/person_id_map.csv` |

Point the loader with `WMB_MIMIC4_DEMO_DIR=<dir>` (works for full or demo).
⚠ `stream_builder.loaders.DemoLoader` reads whole CSVs into pandas — fine for the
demo, **fatal for full `labevents` (18 GB) / `chartevents`**. Before any full-scale
run, build the size-agnostic loader (DuckDB/Parquet, `recommendation_qa/FINDINGS_RECOMMENDATION.md §2`).

## 2. The stream is the substrate
Every QA is built on the role-tagged, causally-ordered event stream from
`stream_builder` (`build_stream` for MIMIC, `build_ehrshot_stream` for EHRSHOT).
Each `Event` is `condition` (measurement) | `action` (intervention) | `label`
(clinician inference), with an honest `time_resolution` and the admission-scoped
leakage guard already enforced.

## 3. Time-zero (t₀) and the leakage guard — THE core rule
Each cohort/item defines a **time-zero** (the clinical decision point). Then:
- **Vignette / history** = role-tagged events with `event_time ≤ t₀` only.
- **Answer** (observed regime) = the first cohort-relevant event with
  `event_time > t₀`.
- A `label` may never enter the graded history of a same-admission `condition`
  (the stream already guarantees this; do not defeat it by re-timing events).
- Record `t0` and the source event ids in `metadata` (not in the vignette prose).

## 4. Determinism & the (optional, small) LLM
- The **graded triple** — `question`, `options`, `correct_answer` — is computed by
  sourced **rules or observed stream events**, NEVER by an LLM.
- `qa_id` = a content hash over the item's canonical inputs (sorted-key JSON), no
  timestamps inside → re-running yields byte-identical items.
- An **optional** paraphraser (a *small* model, e.g. the same Qwen3-8B at
  temperature 0, or none) may reword **only the vignette prose**. It can never see
  or alter a graded field. Default = no model (`IdentityParaphraser`). This mirrors
  the existing `recommendation_qa/qa/recommendation_qa.py`.

## 5. Item schema (extends the repo's `QAPair` shape)
```jsonc
{
  "qa_id": "<dataset>_<task_id>_<cohort>_<case_id>_<hash>",
  "task_id": "task1_test_recommendation" | "task2_action_recommendation",
  "cohort": "c1_aki_rrt" | "c2_vasopressor" | "c3_sepsis_fluid" | "generic",
  "dataset": "mimic4" | "ehrshot",
  "ground_truth_type": "rule" | "observed",   // the hybrid tag
  "vignette": "<deterministic patient metrics + timeline ≤ t0>",
  "question": "<fixed per task>",
  "options": {"A": "...", "B": "...", "...": "...", "E": "no test now" | "no action / continue current management"},
  "correct_answer": "A",
  "key_data_points": ["creatinine=2.4", "kdigo_stage=2", "..."],
  "difficulty": "deterministic",
  "metadata": {
    "t0": "<iso>", "source_event_ids": [...],
    "grader": {"regime": "rule"|"observed", "source": "KDIGO 2012 ..." | "stream:next_event"},
    "generator": {"model": "deterministic-template"|"...", "temperature": 0.0, "rationale": "..."}
  }
}
```
Every item carries exactly one `ground_truth_type`. Keep the option letter space
per-item (2–5 options); the null option is ALWAYS the last letter.

## 6. Distractors (deterministic, seeded)
Wrong options are drawn from the **same cohort's option vocabulary** — real
tests/actions plausible at t₀ but not the correct one — selected deterministically
(rank by cohort frequency, tie-break by code), plus the null option. No random
seed that varies run-to-run; if sampling, seed from the `case_id` so it is stable.

## 7. Balance, splits, provenance
- Report the **answer-class distribution** per cohort (avoid a benchmark where "no
  action" is 80 %). Down-sample the majority class to a documented ratio if needed.
- Emit an aggregate manifest (counts per cohort × dataset × ground_truth_type ×
  answer class) as `recommendation_qa/data/<task>_manifest.csv` — **aggregate only, commit-safe**.
- Tests: oracle unit tests on hand-built streams (literal expected items), plus a
  demo-data smoke that builds a handful of items end-to-end. No network in tests.
