# FINDINGS — bulk next-event QAs (Sessions 1–4)

Design + engineering notes for the `tte/` bulk QA benchmarks. Companion to
`tte/prompts/CONVENTIONS.md` (symlinked from `recommendation_qa/prompts/CONVENTIONS.md`)
and the four `tte/prompts/sessions/*.md` specs. Governance: code, aggregate stats,
and hand-built synthetic examples only — **row-derived QA parquets are licensed and
gitignored** (`*.parquet`, `*.csv` are globally ignored; commit-safe aggregates are
force-added).

## 1. What these tasks are

Deterministic MCQs testing `p(next_event | history_{≤t0})` over the role-tagged
`stream_builder` stream. Unlike `recommendation_qa` (3 rule-graded clinical cohorts),
these treat **every decision point in every stream** as a prediction target, so the
three cohorts are just some points among many.

| Session | Task | Answer (observed) | Datasets |
|---|---|---|---|
| 1 | `action_prediction` | next ACTION-role event after t0 | MIMIC full + demo |
| 2 | `test_prediction` | next CONDITION-role (lab/measurement) after t0 | MIMIC full + demo + EHRSHOT |
| 3 | `multiturn_action` | action chain t0<t1<… within one patient | MIMIC full + demo |
| 4 | eval | Qwen3 size sweep, logprob-graded | (evaluates 1–3) |

Ground truth is **observed** (the event actually recorded next), never an LLM.
`qa_id` is a content hash over the canonical item (no run timestamps) → byte-identical
re-runs. The optional paraphraser (default off) may reword only the vignette prose.

## 2. The size-agnostic loader (`stream_builder/duckdb_loader.py`)

`DemoLoader` reads whole CSVs — fine for the 100-patient demo, **fatal** for full
MIMIC-IV: `hosp/labevents.csv` is **18 GB** and `icu/chartevents.csv` is **40 GB**.

`DuckDBLoader(root, subject_ids, cache_dir, include)` exposes the *same attribute
surface* as `DemoLoader`, so every extractor and `build_stream` run unchanged, but:

- each big fact table is a **single DuckDB scan filtered to a bounded subject set**
  (`WHERE subject_id IN (...)`), materialising only those rows;
- results are **cached to Parquet** under `cache_dir` (default `--out` uses
  `/orcd/pool/007/joshinou/tte_cache`, i.e. pool, never home/git) so a re-run never
  rescans the CSV;
- a table not in `include` resolves to a 0-row frame with the right columns, so it is
  cleanly skipped. **`chartevents` (40 GB) is skipped by default** on full runs
  (`--with-chartevents` to include it) — the single biggest I/O sink, and actions come
  from the intervention tables regardless.

Cohort selection (`sample_icu_subjects`) reads only `icu/icustays.csv` (15 MB) and
takes the first N subject_ids sorted ascending (deterministic). ICU stays concentrate
the intervention events the action task predicts.

**HPC etiquette (shared filesystem).** A full run still scans `labevents` (18 GB) once
per subject cohort; that cost is irreducible for any full-MIMIC extraction and is paid
**once** then cached. Keep `--full-subjects` modest and reuse the pool cache.

## 3. From stream to MCQ (`tte/qa/`)

- `vocab.py` — canonical, dose-free **classes**: an action/test event → `(class_key,
  option_display)`. The specific value stays in the vignette, never in an option, so it
  cannot hint the answer. Answer space: ACTION-role intervention tables (S1) /
  CONDITION-role measurement tables (S2).
- `render.py` — verbose vignette; roles spelled `[Action]`/`[Condition]`/`[Label]`,
  each line `[Role] time (resolution) — metric: value unit`; newest 40 events kept.
- `items.py` — decision points (one per distinct decision timestamp; history strictly
  `< t_answer` so the answer never leaks), deterministic distractors (patient-context
  classes ranked by global frequency, then global top-up), option assembly (order seeded
  from `case_id`, **null always the last letter**), item builder (schema §5), and the
  corpus-wide `global_frequency` table.
- `pipeline.py` — `TaskSpec` (ACTION_SPEC / TEST_SPEC) + `build_streams` +
  `generate_items` (caps decision points per subject so long stays don't dominate).
- `io.py` — `write_parquet` (row-derived, gitignored), `write_manifest` +
  `majority_baseline` (aggregate, commit-safe).

**Property — null is never the correct answer in the observed regime.** A decision
point exists only because a target event *did* occur next, so the null option is a pure
distractor testing whether the model over-predicts action/testing. This is intentional
and documented in the manifest (answer-class distribution never includes the null).

## 4. Determinism guarantees

- `qa_id` = sha256 over sorted-key JSON of {task, dataset, case_id, t0, correct_key,
  options, vignette, sorted kdp}; `case_id` = sha over {subject_id, t0, task,
  correct_key}. No wall-clock timestamps enter the hash.
- Option letter placement is seeded from `case_id` only (independent of the option set),
  so the correct answer is not positionally biased yet is reproducible.
- Parquet rows are sorted by `qa_id`; the manifest is sorted counts. Re-runs are
  byte-identical.

## 5. Tests

`tests/test_tte_action_qa.py` — oracle items on hand-built streams (observed-next answer,
leakage guard, null-last, determinism, action vs test role) + a demo smoke (skipped if
the demo dir is absent). No network.
