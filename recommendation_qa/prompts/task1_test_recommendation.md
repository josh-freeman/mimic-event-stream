# Task 1 — Diagnostic-test recommendation QAs (MIMIC-IV + EHRSHOT-OOD)

> Read `CONVENTIONS.md` first. This prompt is the task spec; it is self-contained
> but inherits every shared rule (governance, t₀/leakage, determinism, schema).

## Goal
Generate deterministic multiple-choice QAs that test whether a model recommends the
**right next diagnostic test** for a patient, given that patient's metrics and
role-tagged timeline up to a decision point. This is a **diagnostic-workup** probe,
distinct from Task 2 (treatment/action).

## Item shape
```
Given [patient metrics + role-tagged timeline ≤ t₀], which diagnostic test would
you recommend ordering next?
  A) <test>
  B) <test>
  C) <test>
  D) <test>
  E) No test indicated now
```
Number of options is cohort-dependent (2–5); **E (no test now) is always last**.
The graded triple is computed from rules/observed events — never an LLM (§4).

## Cohorts & the tests in play
Generate items around the three cohorts' decision points (t₀ per Task 2 / the
phenotype inventory), because that is where "what to check next" is clinically
loaded. The candidate test vocabulary per cohort (verified itemids in
`recommendation_qa/PHENOTYPE_INVENTORY.md`):

| Cohort | t₀ | Candidate tests (itemid) |
|---|---|---|
| C1 AKI-RRT | evolving AKI | serum creatinine **50912**, potassium **50971/50822**, ABG pH **50820** / bicarb **50882**, BUN **51006**, lactate **50813**, urine studies |
| C2 vasopressor | septic-shock onset | lactate **50813**, ABG, central venous O₂, cortisol, mixed-venous, blood cultures (`microbiologyevents`) |
| C3 sepsis fluid | sepsis hypotension | lactate **50813** (clearance), ABG, creatinine |

Plus a **generic** track: any evolving abnormal condition in the stream, "what lab
resolves next?" — this is the track that also runs on EHRSHOT.

## Ground truth (HYBRID — tag every item)
- **`observed`** (default): correct answer = the **next lab/measurement actually
  resulted** in the patient's timeline after t₀, mapped to its option. This is the
  world-model target and is fully deterministic from the stream.
- **`rule`**: where a guideline mandates test cadence, the correct answer is the
  guideline's, tagged with the source:
  - KDIGO 2012: in evolving AKI, **recheck serum creatinine** (and monitor UO) —
    creatinine is the indicated next test.
  - Sepsis-3 / SSC 2021: if **lactate > 2 mmol/L**, **repeat lactate** to guide
    resuscitation (remeasure within 2–4 h).
  Only encode rules that are crisp and sourced; everything else is `observed`.
- If a rule and the observed next test disagree, keep BOTH as separate items
  (different `ground_truth_type`) — the disagreement is itself signal; never
  silently pick one.

## Datasets
- **MIMIC-IV** (`~/data/mimic4_full`): all cohorts + generic track. `dataset=mimic4`.
- **EHRSHOT** (path in CONVENTIONS): **generic observed-next-test track only**, over
  overlapping labs/diagnoses (LOINC/SNOMED measurement + condition_occurrence).
  Tag `dataset=ehrshot` — these are the **out-of-distribution generalization** set.
  Do NOT attempt the ICU cohorts on EHRSHOT (no ICU granularity).

## Distractors
Other cohort-relevant tests not resulted at t₀, ranked deterministically by cohort
frequency (tie-break by itemid), + the null "no test now". Seed any sampling from
`case_id` so items are stable (§6).

## Deliverables
- `recommendation_qa/qa/task1_test_recommendation.py` — builder: `build_test_reco_qa(stream, t0,
  cohort, dataset, regime)` returning the schema dict (§5). Pure; imports the
  eligibility/vocab helpers, no LLM in the graded path.
- `recommendation_qa/qa/test_vocab.py` — the per-cohort test itemid→option-label maps (sourced).
- `tests/test_task1.py` — oracle units: rule boundaries (KDIGO→creatinine,
  lactate>2→repeat lactate), observed-next picks the right event, leakage (no
  post-t₀ event leaks into the vignette), qa_id determinism, null-option-last.
- Output JSONL under `recommendation_qa/data/task1_*.jsonl` (**gitignored**) + aggregate
  `recommendation_qa/data/task1_manifest.csv` (commit-safe).

## Acceptance
- All oracle tests pass; demo smoke builds ≥1 item per cohort + ≥1 EHRSHOT item.
- Manifest shows the answer-class + regime + dataset distribution; no class >~60 %
  without a documented down-sample.
- Re-running the builder yields byte-identical JSONL (determinism check in CI).
