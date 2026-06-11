# Role-tagged clinical event stream — approach & open questions

A concise design note for the **Abugoot biomedical world model**. Goal: convert
MIMIC's per-table records into **one causally-ordered, role-tagged event stream**
per patient, designed empirically (try → inspect → find failures → test →
redesign) on the open-access **MIMIC-IV demo** (100 patients), not from theory.

> Data note: this repo contains **code, aggregate stats, and small open-access
> demo examples only**. No credentialed patient data.

## The frame

A patient's history = one time-ordered list of events. Every event carries a role:

| Role | Meaning | Examples |
|------|---------|----------|
| **condition** | a measurement of biological state | labs, vitals |
| **action** | an intervention applied to the patient | meds, fluids, procedures, ventilator settings |
| **label** | a clinician's *inference*, not a physical event | ICD diagnoses, DRG codes |

The world model is `p(condition_{t+Δ} | history_{≤t}, action_{t..t+Δ})`. For this
to be valid the stream must be **causally ordered**: a `label` must never sit in
the history used to predict a `condition` it depends on. Protecting that ordering
is the whole point.

## Algorithmic choices (current spec — see `stream_builder/decision_rules.md`)

1. **One storage granularity, honest precision.** Every event is stored at a
   minute-precision datetime (so the stream sorts), but the *true* precision lives
   in a separate `time_resolution` ∈ {minute, hour, day, admission, none} +
   `time_imputed` flag. Date-only events (e.g. ICD procedures) are anchored at
   **12:00** and flagged imputed, so two date-only events on the same day are never
   ordered by fake sub-day precision.
2. **Role assignment is mostly table-level, but `chartevents` is item-level.**
   labs→condition, meds/inputs/procedures→action, diagnoses/DRG→label. ICU
   `chartevents` is heterogeneous and routed **per item** via a small auditable
   router (`chart_routing.py`) using `d_items` (category, label, param_type):
   measurements→condition, ventilator/alarm **settings**→action, free-text
   documentation→**excluded** from the physical stream.
3. **Admission is the causal unit.** `visit_id = hadm_id`; ICU `stay_id` is a
   separate field. (Mixing the two namespaces silently broke "same-visit" grouping
   — see F-6.)
4. **Diagnosis timing (the hard one).** MIMIC `diagnoses_icd` has **no timestamp
   and no present-on-admission flag** — it's discharge-coded and ordered only by
   `seq_num` (billing priority). We place all diagnoses as `label`s at the **end of
   the admission**, anchored at `max(dischtime−ε, last_real_event_of_admission +
   1 min)` so they are always strictly after every condition/action of that
   admission. This preserves the leakage guard even though real labs/meds can be
   charted *after* the nominal discharge time.
5. **Deterministic total order.** Sort key =
   `(event_time, resolution_rank, role_rank, source_table_rank, seq)` with
   `role_rank: condition < action < label` so on a tie a measurement precedes an
   intervention precedes an inference.

## Failure modes found so far (empirically, on demo patients)

Full detail + demo example timelines in `stream_builder/FINDINGS.md`.

| # | Failure | Status |
|---|---------|--------|
| **F-1** | `chartevents` tagged all-condition — but it mixes measurements, ventilator/alarm **settings** (actions), and documentation. "set" in the name doesn't separate them. | **Fixed** — item-level router. Real demo split: 49% condition / 32% action / 19% excluded (was 100% condition). |
| **F-4** | The intuitive invariant *"no event after discharge"* is **false**: 339 demo events (take-home meds, final labs) occur after `dischtime`. | **Rejected that invariant** — don't clamp/drop. |
| **F-5** | A discharge diagnosis anchored at `dischtime−ε` landed **before** a post-discharge lab → **leak** (199 cases). | **Fixed** — re-anchor labels after the admission's last real event. 0 leaks across all 100 demo patients. |
| **F-6** | `visit_id` mixed `hadm_id` (hosp) and `stay_id` (ICU) → "same visit" grouping silently failed. | **Fixed** — `visit_id = hadm_id`, separate `stay_id`. |
| **F-2** | `chartevents` echoes `labevents` (same value, same minute) → double-counted condition. | Open (deferred until after F-1). |

## To discuss with clinicians (we did **not** guess these)

- **Q1 — chronic / present-on-admission diagnoses.** Current policy: keep all
  diagnoses at discharge. Consequence: chronic conditions (cirrhosis, HIV) only
  enter the stream at visit end, though true before admission. There's no POA flag
  to do better automatically. Accept, or build a chronicity heuristic?
- **Q2 — status / care-directive ICD codes.** DNR, supplemental-oxygen dependence,
  HIV-status (ICD V/Z-codes) are currently `label` but aren't diagnostic
  inferences (DNR is a *care directive*; the rest are *status*). Do we add a 4th
  `context` role, re-route DNR→action, or leave as-is?
- **Q3 — chart/lab dedup.** When the same measurement appears in both tables,
  prefer `labevents` and drop the chart echo, or keep both with provenance?
- **Q4 — provisional chartevents routes to sanity-check.** e.g.
  `Restraint/Support Systems`→action, `Cardiovascular (Pacer Data)`→condition,
  `Scores - APACHE*`→excluded (a clinician-derived severity score — arguably a
  label).

## Repo layout

```
stream_builder/
  events.py         Event model, Role/TimeResolution, deterministic sort key
  loaders.py        read-only MIMIC-IV demo readers (standalone or via wmbio)
  chart_routing.py  item-level chartevents role router (F-1)
  extractors.py     per-table -> Event registry
  builder.py        assemble + re-anchor labels + order (F-5)
  render.py         human-readable timeline renderer
  decision_rules.md the current rule spec (survives the tests)
  FINDINGS.md       each failure mode + demo example + fix / open question
tests/
  test_stream_invariants.py  the tag-enforcement suite (17 tests)
```

## Run

```bash
pip install pandas pyarrow pytest
export WMB_MIMIC4_DEMO_DIR=/path/to/mimic-iv-clinical-database-demo   # the dataset dir
python -m stream_builder --n 10 --max-events 40      # render demo timelines
pytest tests/ -q                                     # invariant suite
```
