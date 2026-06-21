# Role-tagged clinical event stream — approach & open questions

A concise design note for the **Abugoot biomedical world model**. Goal: convert
per-table clinical records into **one causally-ordered, role-tagged event stream**
per patient, designed empirically (try → inspect → find failures → test →
redesign), not from theory. Two data sources are supported under one
representation: **MIMIC-IV** (developed on the open-access demo, 100 patients) and
**EHRSHOT** (OMOP flat timelines).

> Data note: this repo contains **code, aggregate stats, and small open-access
> demo examples only**. No raw patient rows. EHRSHOT-derived artifacts are
> aggregate concept tables (codes + public names + counts).

## The frame

A patient's history = one time-ordered list of events. Every event carries a role:

| Role | Meaning | Examples |
|------|---------|----------|
| **condition** | a measurement of biological state | labs, vitals |
| **action** | an intervention applied to the patient | meds, fluids, procedures, ventilator settings |
| **label** | a clinician's *inference*, not a physical event | ICD/SNOMED diagnoses, DRG codes |

The world model is `p(condition_{t+Δ} | history_{≤t}, action_{t..t+Δ})`. For this
to be valid the stream must be **causally ordered**: a `label` must never sit in
the history used to predict a `condition` it depends on. Protecting that ordering
is the whole point. **Model scope is longitudinal** (the full patient timeline);
the leakage guard is therefore *admission-scoped* — it blocks same-admission
label→condition leakage while allowing a prior diagnosis to inform later
conditions (legitimate carryover).

## Algorithmic choices (current spec — see `stream_builder/decision_rules.md`)

1. **One storage granularity, honest precision.** Every event is stored at a
   minute-precision datetime (so the stream sorts), but the *true* precision lives
   in a separate `time_resolution` ∈ {minute, hour, day, admission, none} +
   `time_imputed` flag. Date-only events are anchored at **12:00** and flagged
   imputed. (Sub-minute order is intentionally discarded — see decision_rules §1.)
2. **Role assignment is domain-driven.** MIMIC: labs→condition,
   meds/inputs/procedures→action, diagnoses/DRG→label; ICU `chartevents` is
   heterogeneous and routed **per item** via an auditable router
   (`chart_routing.py`) over `d_items` (category, label, param_type) —
   measurements→condition, ventilator/alarm **settings**→action, documentation→
   excluded. EHRSHOT: by OMOP `omop_table` domain (`ehrshot.py`); the `observation`
   domain is heterogeneous and routed concept-by-concept (its own F-1).
3. **Admission is the MIMIC causal unit.** `visit_id = hadm_id`; ICU `stay_id` is a
   separate field (F-6). EHRSHOT keys on its OMOP `visit_id` (often outpatient).
4. **Diagnosis timing (the hard one).** MIMIC `diagnoses_icd` has **no timestamp
   and no present-on-admission flag** — discharge-coded, ordered only by `seq_num`.
   We place all diagnoses as `label`s at the **end of the admission**, anchored at
   `max(dischtime−ε, last_real_event_of_admission + 1 min)` so they are always
   strictly after every condition/action of that admission — even though real
   labs/meds can be charted *after* nominal discharge (F-4/F-5). Re-anchoring
   applies to **every** label regardless of resolution (LEAK-2). EHRSHOT diagnoses
   carry real timestamps, so no re-anchor is needed there.
5. **Deterministic total order.** Sort key =
   `(event_time, resolution_rank, role_rank, source_table_rank, seq)` with
   `role_rank: condition < action < label` so on a tie a measurement precedes an
   intervention precedes an inference.
6. **Value-aware, not string-aware.** Dedup and routing compare the parsed numeric
   value (`Event.value_num`), never a digit scraped from a name (DEDUP-1).

## Failure modes found so far (empirically)

Full detail + demo example timelines in `stream_builder/FINDINGS.md`. (F-3 is not a
gap in the work — the F-numbers are discovery order and intentionally
non-contiguous; the diagnosis-timing sub-problem became the F-4/F-5/F-6 cluster.)

| # | Failure | Status |
|---|---------|--------|
| **F-1** | `chartevents` tagged all-condition — but it mixes measurements, ventilator/alarm **settings** (actions), and documentation. | **Fixed** — item-level router. Real demo split: 49% condition / 32% action / 19% excluded. |
| **F-2** | `chartevents` "Labs" echoes `labevents` (same value, same minute) → double-counted condition. | **Fixed** — labevents authoritative, value-aware dedup; chart-only items kept. |
| **F-4** | The intuitive invariant *"no event after discharge"* is **false**: 339 demo events occur after `dischtime`. | **Rejected that invariant** — don't clamp/drop. |
| **F-5** | A discharge diagnosis anchored at `dischtime−ε` landed **before** a post-discharge lab → **leak** (199 cases). | **Fixed** — re-anchor labels after the admission's last real event. 0 same-admission leaks. |
| **F-6** | `visit_id` mixed `hadm_id` (hosp) and `stay_id` (ICU) → "same visit" grouping silently failed. | **Fixed** — `visit_id = hadm_id`, separate `stay_id`. |
| **F-7** | In-window labs with `visit_id=None` escaped the admission-scoped guard (272 demo). | **Fixed** — re-link in-window orphans; overlap → flagged ambiguous (F7-1). |

**Hardening (self-audit + verification pass), all fixed test-first:** DEDUP-1
(value-blind dedup key), DEDUP-2 (over-merged qualifiers), ROLE-1/ROLE-2 (vent
settings incl. NIV/limit/neb mis-routed; bare high/low over-matched), LEAK-2
(re-anchor resolution gate), LEAK-3 (admission-scoped guard documented for the
longitudinal model), DOCS-SCOPE (counts stated for the actual 20-subject suite),
and tautological tests replaced with oracle unit tests.

**EHRSHOT** reuses the same `Event` model + roles + sort key. Its `observation`
domain (the F-1 analogue) was vetted across all 803 concepts: 5 condition /
6 action / 35 label / 212 exclude / **545 context**; routed by value-presence with
curated overrides (`ehrshot_observation_classified.csv`).

## To discuss with clinicians / Hao (we did **not** guess these)

- **Add a 4th `context` role? (strong evidence).** EHRSHOT vetting surfaced **545
  concepts / ~1.26M rows** of durable patient *background* — social/family history,
  "history of …", functional status — that are neither condition/action/label and
  are currently excluded, though a longitudinal model wants them early. This also
  absorbs the MIMIC status/care-directive codes (DNR, O₂-dependence, HIV-status).
- **Q1 — chronic / present-on-admission timing.** MIMIC has no POA flag, so chronic
  diagnoses only enter at visit end. Accept, or impute earlier onset?
- **Q4 — provisional chartevents / score routes.** APACHE excluded but
  RASS/Braden/GCS → condition: one uniform policy for clinician-derived scores?
- **F-2b — chart↔lab synonym dedup.** Exact-name dedup misses synonyms
  (HCO3=Bicarbonate, BUN=Urea Nitrogen, …); ~41 candidate pairs enumerated
  (`chart_lab_synonyms_candidates.csv`) for clinician vetting.
- **Vocabulary harmonization.** Build a MIMIC↔OMOP crosswalk (itemid→LOINC, …) for
  one model over both datasets — decided to build; not yet started.

## Repo layout

```
stream_builder/
  events.py         Event model, Role/TimeResolution, sort key, source ranks
  loaders.py        read-only MIMIC-IV demo readers (standalone or via wmbio)
  chart_routing.py  item-level chartevents role router (F-1, ROLE-1/2)
  extractors.py     per-MIMIC-table -> Event registry (+ value_num)
  dedup.py          value-aware chart<->lab echo dedup (F-2, DEDUP-1/2)
  builder.py        MIMIC assemble: relink (F-7) -> dedup -> reanchor (F-5) -> order
  ehrshot.py        EHRSHOT/OMOP -> stream (route_omop_event, build_ehrshot_stream)
  render.py         human-readable timeline renderer (both sources)
  synonym_candidates.py        F-2b enumeration tool
  decision_rules.md / FINDINGS.md   the spec + the empirical log
  *_candidates.csv / *_classified.csv   aggregate vetting tables
tests/
  test_stream_invariants.py   data-backed invariants (first 20 demo subjects)
  test_dedup.py / test_dedup_unit.py / test_chart_routing.py /
  test_builder_passes.py / test_ehrshot.py   oracle unit tests
```

For the full from-scratch orientation + glossary see [`ORIENTATION.md`](ORIENTATION.md).

## Run

```bash
pip install pandas pyarrow pytest
export WMB_MIMIC4_DEMO_DIR=/path/to/mimic-iv-clinical-database-demo   # the dataset dir
python -m stream_builder --n 10 --max-events 40      # render demo timelines
WMB_REQUIRE_DEMO=1 pytest tests/ -q                  # full suite (strict): 71 passed / 1 skipped
# EHRSHOT (licensed): WMB_EHRSHOT_CSV=/path/ehrshot.csv WMB_EHRSHOT_PID=<id> pytest -q
```
