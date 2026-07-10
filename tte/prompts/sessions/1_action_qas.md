# Session 1 — Bulk action-prediction QAs (observed)

Repo: `~/mimic-event-stream` (work on a branch). Read `stream_builder/` (the
role-tagged event stream: `condition`/`action`/`label`, `build_stream` for MIMIC,
`build_ehrshot_stream` for EHRSHOT) and `tte/qa/recommendation_qa.py` (the existing
generator to match in style). This scales that generator up — it is **not** TTE
cohort work; treat the three cohorts as just some decision points among many.

**Task.** Generate a large set of deterministic MCQs testing whether a model
predicts the right next **action** at a decision point:
`p(action | history_{≤t₀})`. For each item: pick a decision point t₀ in a patient's
stream, render the history (events ≤ t₀) as the vignette, and ask which action
comes next.

**Ground truth = observed:** the correct answer is the **action actually recorded
next** after t₀. Distractors = other actions plausible in context but not taken
(deterministic, seeded from the item id). The null option `No action now / continue
current management` is **always the last letter**.

**Format fixes (important):** in the rendered vignette, spell roles out —
`[Action]`, `[Condition]`, `[Label]` — never bare `[A, C, L]`. Be verbose: include
the metric name, value+unit, and time for each event. Graded triple computed from
data, never an LLM (an optional small model may reword prose only). Content-hash the
`qa_id` (no timestamps inside) so re-runs are byte-identical.

**Datasets & paths.** MIMIC-IV full: `~/data/mimic4_full`. Demo:
`/orcd/data/omarabu/001/world_model_artifacts/data_raw/mimic4_demo`. EHRSHOT (if
feasible): `/orcd/data/omarabu/001/world_model_artifacts/data_raw/ehrshot/EHRSHOT_ASSETS/data/ehrshot.csv`.
⚠ `DemoLoader` reads whole CSVs — fine for demo; for full MIMIC's `labevents`/
`chartevents` (10–18 GB) build a DuckDB/Parquet reader first (see `tte/FINDINGS_TTE.md §2`).

**Deliverables.**
1. `tte/data/action_qas_full.parquet` — questions over full MIMIC-IV (licensed →
   gitignored).
2. `tte/data/action_qas_demo.parquet` — same on the demo (open-access →
   **shareable**, e.g. with Yacine).
3. Report the **answer-class distribution** + **majority-baseline accuracy** per
   dataset (a commit-safe aggregate CSV).
4. Oracle unit tests on hand-built streams + a demo smoke.

Follow `tte/prompts/CONVENTIONS.md` for schema, leakage guard, and determinism.
