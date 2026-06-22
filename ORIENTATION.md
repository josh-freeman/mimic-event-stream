# Task One — Orientation & Glossary (personal brief)

A from-scratch orientation to the role-tagged clinical event-stream work: what it
is, what problem it solves, every term defined, every choice we made and why, what
is still undecided, and how we know it works. Covers **two data sources** —
MIMIC-IV and EHRSHOT — under one representation. Written for Josh as a study /
reference sheet; complements the team-facing `APPROACH.md`, the rule spec
`stream_builder/decision_rules.md`, and the empirical log `stream_builder/FINDINGS.md`.

> Data note: everything here is code, aggregate statistics, or small **open-access
> MIMIC-IV demo** examples. No credentialed patient data. EHRSHOT is access-
> controlled; only its schema and synthetic examples appear here.

---

## 1. The one-sentence version

We take a hospital's records for a patient — scattered across many tables (MIMIC)
or shipped as one flat OMOP timeline (EHRSHOT) — and turn them into **one
time-ordered list of events**, each tagged with a **role** (condition / action /
label) and an **honest timestamp precision**, ordered so that a clinician's
after-the-fact inference can never leak backward into the data a model would use to
predict the patient's biology.

---

## 2. The problem we're solving

The Abugoot **biomedical world model** learns

```
p( condition_{t+Δ}  |  history_{≤t} ,  action_{t..t+Δ} )
```

in words: *given everything up to time t and the interventions applied next,
predict the patient's future biological state.* Same autoregressive idea as a
language model, but over a patient timeline. For that signal to be valid the
timeline must respect causality, and two things fight us:

1. **Records aren't a timeline.** In MIMIC, labs / meds / vitals / diagnoses each
   live in their own table with their own time columns and granularity. There is
   no single "what happened to this patient" stream — we build it. (EHRSHOT is
   already a flat event stream, which is why it slots in so cleanly — see §7.)

2. **Some records are inferences, not physical events.** A discharge diagnosis is a
   conclusion written *after* seeing the whole stay. If it lands in the timeline at
   face value, the model can "see the answer" while predicting the very
   measurements that justify it. That is **leakage** — it inflates apparent
   performance and teaches nothing causal.

So this is a **data-engineering** problem: define rules that turn records → one
causally-ordered, role-tagged stream, and *prove empirically* (on real demo data)
that they don't leak and don't double-count.

---

## 3. What this accomplishes (the deliverable)

- A **stream builder** (`stream_builder/`) that emits one deterministic,
  causally-ordered, role-tagged `Event` list per patient — for **MIMIC-IV**
  (`build_stream`) and **EHRSHOT/OMOP** (`build_ehrshot_stream`), sharing the same
  `Event` model, role taxonomy, sort key, and leakage semantics.
- A **leakage guard**: within an admission, a label is structurally guaranteed to
  follow every condition/action — **0 same-admission violations** over the first
  20 demo subjects.
- A **test suite** (currently **71 passed / 1 skipped**): **oracle unit tests**
  (hand-built inputs, literal expected outputs — they can't be fooled by the
  production code's own bugs) plus **data-backed invariants** over the first 20
  demo subjects, with a strict mode (`WMB_REQUIRE_DEMO=1`) that hard-fails instead
  of skipping when data is absent. (The 1 skip is an opt-in real-EHRSHOT smoke.)
- Two living docs: the **rule spec** (`decision_rules.md`) and the **findings log**
  (`FINDINGS.md`, every failure → demo example → fix or open question).

The point isn't "we wrote a converter." The rules were **forged by an empirical
loop** — try → inspect → find the break → write a failing test → redesign — and
then **hardened by a self-audit** (41 confirmed findings) whose real bugs were
fixed test-first, and a **verification pass** that caught two regressions the
hardening itself introduced. Each rule is backed by a concrete failure it
prevents, not by intuition.

---

## 4. Glossary (every term)

**World model** — predicts a system's next state from its history and the actions
taken; here the system is one patient.

**Event stream** — one patient's whole record flattened into a single chronological
list of `Event`s; the unit fed to the model.

**Event** — one point on the timeline. Fields: `subject_id`, `visit_id` (the
admission/visit), `stay_id` (ICU stay or none), `event_time` (minute-precision
storage datetime), `time_resolution`, `time_imputed`, `role`, `source_table`,
`code`, `label_text`, `value`, `value_num` (parsed numeric value), `seq`
(tie-break), `extra` (provenance dict).

**Role** — the causal category, ordered `condition < action < label`:
- **condition** — a *measurement of biological state* to predict (labs, vitals).
- **action** — an *intervention* to condition on (meds, fluids, procedures,
  ventilator settings).
- **label** — a *clinician inference*, not a physical event (ICD/SNOMED diagnoses,
  DRG). The leakage hazard.

**Leakage** — information unavailable at prediction time leaking into training
history. Our specific hazard: a discharge **label** at/before a **condition** it was
inferred from.

**Leakage guard** — the guarantee that prevents it: role-ordering (label last on
ties) + admission grouping + re-anchoring labels to the end of their admission +
re-linking in-window orphans. **Admission-scoped** (see LEAK-3 in §9).

**MIMIC-IV** — de-identified ICU/hospital DB. The **demo** (100 patients) is
open-access and what we develop/test on; full MIMIC is **credentialed**.

**EHRSHOT** — a Stanford longitudinal EHR benchmark (~6,700 patients), shipped as
one flat **OMOP** event table per patient. Access-controlled.

**OMOP** — a standard clinical data model + vocabularies. EHRSHOT codes are
`VOCAB/concept_id` strings (`LOINC/...` labs, `SNOMED/...`/`ICD10CM/...` diagnoses,
`RxNorm/...` drugs). The `omop_table` field (the *domain*: `measurement`,
`drug_exposure`, `condition_occurrence`, ...) is a ready-made role axis.

**hadm_id / `visit_id`** — the hospital **admission** id; in MIMIC we use it as the
**causal grouping unit** (`visit_id = hadm_id`). In EHRSHOT, `visit_id` is the OMOP
visit (often *outpatient*).

**stay_id** — the ICU-stay id (MIMIC); kept separate so it's never confused with the
admission (bug F-6).

**time_resolution** — the *honest* precision: `minute < hour < day < admission <
none`. **time_imputed** — did we invent part of the timestamp (e.g. anchor a
date-only event to noon)?

**Anchor / re-anchor** — assign a sortable time to something without one (a label),
or move a label later so it stays after real events (F-5).

**Echo / dedup** — the same measurement in two tables at the same minute (sodium in
both chartevents and labevents); dedup drops the duplicate (F-2).

**value_num** — the parsed numeric value, used as the dedup key so matching is by
*value*, not by a digit that happens to sit in the analyte *name* (DEDUP-1).

**Orphan / re-link** — a record with no admission id but a time inside an admission
window; re-linking attaches it so it can't escape the guard (F-7). An orphan inside
*two overlapping* admissions is **ambiguous** → left unlinked + flagged
`hadm_ambiguous` (F7-1).

**Item-level / domain routing** — deciding role from the specific item (MIMIC
`chartevents` via `d_items`) or OMOP domain (EHRSHOT `omop_table`), not from a bare
table name.

---

## 5. The choices we made (and why)

### Design choices (architecture)
1. **One storage granularity, honest precision separate.** Every event stored at a
   minute datetime so the stream sorts; the *real* precision lives in
   `time_resolution` + `time_imputed`. Date-only events anchored at **12:00**,
   flagged imputed.
2. **Admission (`hadm_id`) is the MIMIC causal unit;** ICU `stay_id` separate (F-6).
3. **Role is domain-driven.** MIMIC: labs→condition, meds/inputs/procedures→action,
   diagnoses/DRG→label, `chartevents` routed per item. EHRSHOT: by `omop_table`
   (§7). The trichotomy is dataset-agnostic; only the router changes.
4. **Deterministic total order.** Sort key =
   `(event_time, resolution_rank, role_rank, source_table_rank, seq)`, with
   `role_rank: condition < action < label`.
5. **Labels at end of admission, never clamped.** MIMIC diagnoses anchored at
   `max(dischtime−1min, last_real_event+1min)`; re-anchor applies to **every** label
   of the admission, not only ADMISSION-resolution ones (LEAK-2).

### The empirical fixes (each = a decision backed by a real failure)

| # | Naive rule | What broke on real data | Decision |
|---|---|---|---|
| **F-1** | All `chartevents` = condition | Mixes measurements, vent/alarm **settings** (actions), documentation | Item-level router → ~49% cond / 32% action / 19% excluded |
| **F-4** | "No event after discharge" | **False** — 339 demo events (take-home meds, final labs) post-`dischtime` | Reject that invariant; never clamp/drop |
| **F-5** | Anchor labels at `dischtime−ε` | Labels landed before post-discharge conditions → leak (199) | Re-anchor after admission's last real event → 0 same-admission leaks |
| **F-6** | Use any visit id a table gives | Hosp=`hadm_id`, ICU=`stay_id` → grouping silently failed | `visit_id = hadm_id` always; `stay_id` separate |
| **F-2** | Each chart row is its own datum | ICU "Labs" re-charts labevents: ~3,132 same-minute/value collisions | labevents authoritative; drop the chart echo → 0 survive |
| **F-7** | Leave a lab unlinked if no `hadm_id` | 272 demo labs inside an admission window but `visit_id=None`, escaping the guard | Re-link in-window orphans → 0 in-window orphans |

### The hardening (self-audit + verification, all fixed test-first)

| # | Bug | Fix |
|---|---|---|
| **DEDUP-1** (was critical) | dedup key parsed a digit in the analyte *name* (`'pO2: 95'`→`2.0`) — value-blind; distinct readings collided, real data could drop | key on `Event.value_num` (parsed from `valuenum`), not the rendered string |
| **DEDUP-2** | `analyte_token` stripped specimen words by substring (`'Calcium'`→`'ium'`) and merged drug Peak/Trough levels | word-boundary specimen strip; **preserve** peak/trough/random |
| **ROLE-1** (was critical) | `Respiratory` category unmapped → vent settings fell through to condition (re-introducing F-1) | add `Respiratory` (default condition) + a vent-setting regex (`peep\|psv\|pinsp\|pressure support\|fio2\|inspired o2\|epap\|ipap\|bipap\|cpap`), an alarm/`\blimit\b` regex, and a nebulizer/MDI regex → action |
| **ROLE-2** | alarm regex matched bare `high`/`low`/`set` → fall-risk labels routed to action | split into alarm-anchored + explicit-`(Set)` regexes; drop bare high/low |
| **LEAK-2** | re-anchor only moved ADMISSION-resolution labels → a future timed label would bypass the guard | re-anchor on `role is LABEL` alone |
| **F7-1** | orphan re-link assumed admissions never overlap (the demo has 1 overlapping subject!) → silent misattribution | overlap → ambiguous, left unlinked + `hadm_ambiguous`, not guessed |
| **DOCS-SCOPE** | docs claimed "0 violations across 100 patients" but the suite runs 20 | corrected to "first 20 demo subjects" everywhere |
| **TEST-TAUTOLOGY** | the echo/orphan tests re-implemented production logic, so they couldn't catch a wrong key | added oracle unit tests with literal expected outputs; vacuous-pass guards |

Pipeline order inside `build_stream` (MIMIC): **extract → re-link orphans
(F-7/F7-1) → dedup echoes (F-2/DEDUP-1/2) → re-anchor labels (F-5/LEAK-2) → sort.**

---

## 6. How we know it works (validation)
- **The empirical loop is the method**: every MIMIC rule exists because we ran the
  builder on real demo patients and found the break.
- **Oracle unit tests** (`tests/test_dedup.py`, `test_dedup_unit.py`,
  `test_chart_routing.py`, `test_builder_passes.py`, `test_ehrshot.py`) assert
  literal expected outputs on hand-built inputs — they can catch a wrong
  key/boundary that a test mirroring the production logic cannot.
- **Data-backed invariants** (`tests/test_stream_invariants.py`) over the first 20
  demo subjects: the leakage guard reports **0 same-admission violations**; honesty
  checks (rejected F-4 invariant, noon-anchoring, deterministic order, label
  survival) are themselves tested; `WMB_REQUIRE_DEMO=1` makes a missing dataset a
  hard failure, not a silent skip.
- Suite status: **71 passed / 1 skipped** (skip = real-EHRSHOT smoke, runs only when
  `WMB_EHRSHOT_CSV` is set).

---

## 7. EHRSHOT — how it fits (the second dataset)

EHRSHOT validated the design: it is *already* a flat event stream
(`patient_id, start, code='VOCAB/concept_id', value, unit, visit_id, omop_table`),
so it reuses the **same** `Event` model, roles, and sort key. Integration lives in
`stream_builder/ehrshot.py`:

| Our concept | EHRSHOT mechanism |
|---|---|
| role routing | `omop_table` is a ready-made role axis: `measurement`→condition, `drug_exposure`/`procedure_occurrence`/`device_exposure`→action, **`condition_occurrence`→label** (a recorded diagnosis is a clinician inference — exactly MIMIC `diagnoses_icd`); visits/person/notes/death excluded. `observation` is heterogeneous (the F-1 analogue) so it's routed by **value-presence** (`_route_observation`): numeric→condition (flagged `obs_provisional`), valueless→excluded — empirically only 6 of 803 observation concepts are numeric. |
| honest precision | OMOP diagnoses/procedures are often date-only (midnight) → `DAY` resolution anchored at noon, imputed; non-midnight → `MINUTE` |
| leakage | OMOP diagnoses carry **real timestamps**, so we do **not** re-anchor to an admission (EHRSHOT visits are often outpatient with no discharge anchor). Causal order comes from the recorded times + the role tie-break (a same-time diagnosis still sorts after its measurement) + the benchmark's own `prediction_time` cutoff at train/eval |
| loading | `load_ehrshot_patient` chunk-reads the ~41M-row CSV filtered to one patient (never fully in memory) |

**What does *not* transfer:** the admission-centric machinery (F-5/F-6/F-7 are
MIMIC-inpatient); and **vocabulary** — MIMIC uses integer itemids/ICD, EHRSHOT uses
OMOP `SNOMED/LOINC/RxNorm`. A *single model over both* needs a MIMIC→OMOP crosswalk
(real ETL; OHDSI's exists) — **intentionally out of scope** here.

**The convergence to flag to Hao:** EHRSHOT is inherently **longitudinal /
cross-visit**, exactly where our admission-scoped guard is weakest (see LEAK-3).
Adding EHRSHOT forces the modeling decision *"is the world model admission-scoped or
longitudinal?"* — the same question the self-audit raised.

---

## 8. Descriptive statistics (MIMIC-IV vs EHRSHOT)

Aggregate profile computed through the real builders
(`stream_builder/descriptive_stats.py` + `plot_stats.py`; full numbers, named top
labels, and caveats in `stream_builder/STATS.md`; figures in `figures/`). MIMIC =
full 100-patient demo; EHRSHOT = a 1,349-patient `patient_id % 5` sample (~7.6M
events) of the 41M-row table (directional, not exact-cohort).

| Metric | MIMIC-IV demo (100 pts) | EHRSHOT (1,349-pt sample) |
|---|---|---|
| total events | 692,603 | 7,593,024 |
| events / patient (median) | 3,081 | 2,191 |
| **visits / patient (median)** | **1** (mean 2.8) | **37** (mean 97) |
| events / visit | 2,519 | 58 |
| single-visit patients | 52% | 5% |
| events from multi-visit pts | 70% | 100% |
| roles cond / action / label | 62.6 / 36.7 / **0.7%** | 86.1 / 10.6 / **3.4%** |
| labels / patient (median) | 25 | 63 |
| **timeline span / patient (median)** | **64 days** | **~2,260 days (≈6.2 yr)** |
| label vocab | ICD-9 2,193 / ICD-10 2,313; DRG 454 | SNOMED 249,564; LOINC 6,791 |
| a "visit" *is* | a hospital admission | an OMOP (often *outpatient*) encounter |

**Figures** (`figures/`, PDF + 300-dpi PNG): `fig_visits_ecdf` (visits/patient ECDF,
log x), `fig_span_ecdf` (timeline-span ECDF), `fig_role_mix` (role composition).

**Top EHRSHOT labels** (names resolved from SNOMED CT / LOINC): Date last dose ·
Essential hypertension · Hyperlipidemia · **Transplanted lung present** · Type 2
diabetes · **Transplanted kidney present** · End-stage renal disease · Atrial
fibrillation · Chronic pain · breast cancer — a transplant/oncology/cardiometabolic
referral-center signature, unlike MIMIC's ICU mix.

Takeaways: **(1)** EHRSHOT is **longitudinal** (~6.2-yr median timeline, 37
visits/pt) vs MIMIC **episodic** (~2 months, 1 admission) — which is why cross-visit
history matters far more for EHRSHOT (the "does visit 3 see visits 1–2?" question).
**(2)** "Visit" isn't comparable — a MIMIC visit ≈ 2,500 events (dense ICU
admission), an EHRSHOT visit ≈ 58 (sparse encounter); compare **per patient**.
**(3)** Role mix tracks the setting — MIMIC intervention-heavy + label-sparse;
EHRSHOT measurement-heavy with ~5× the label fraction. **(4)** Vocabularies differ
(ICD vs SNOMED/LOINC) → a single model needs the MIMIC↔OMOP crosswalk. **(5)** 95%
of EHRSHOT patients are multi-visit vs MIMIC's ~even split — longitudinal capacity
is essential for EHRSHOT.

---

## 9. Decisions & open questions

### Decided
- **Model scope = LONGITUDINAL (cross-admission).** The model conditions on the
  full patient timeline, so a prior admission's discharge diagnosis legitimately
  belongs in the history of a *later* condition (~3,590 such cases over 20
  subjects). This is exactly what the current **admission-scoped guard** provides:
  it blocks *same-admission* label→condition leakage (must be 0) while *allowing*
  cross-admission carryover (desired — real knowledge the clinician already had).
  **LEAK-3 resolved**; no code change needed — the guard already serves the
  longitudinal choice.
- **Unified vocabulary across datasets (to build).** We want one code space that
  works for everything — a MIMIC→OMOP crosswalk (lab `itemid`→LOINC, ICD→OMOP/
  SNOMED, drug→RxNorm) so a single model spans MIMIC + EHRSHOT + future sources.
  Substantial ETL; first tractable slice = the demo's lab itemids → LOINC. Not yet
  built.
- **EHRSHOT `observation` routing — DONE + fully vetted.** Two stages: (1) a
  full-data scan found only **6 of 803** observation concepts carry a numeric value,
  so `_route_observation` routes by **value-presence** (the F-1 analogue of
  `param_type`): numeric → condition, valueless → excluded. (2) A multi-agent pass
  then resolved names and classified all **803/803** concepts (double-verifying the
  6 numeric), yielding **5 condition · 6 action · 35 label · 212 exclude · 545
  context** (`ehrshot_observation_classified.csv`). That corrected two blind spots
  of the blunt rule, now in `_OBSERVATION_OVERRIDES`: numeric **smoking history**
  (`8663-7`/`67741-9`) is *not* a measurement → excluded (was wrongly condition);
  valueless **inferences** (postop diagnosis `29742-4`, adverse drug reaction
  `62014003`) → label (were wrongly dropped). The 1.13M-row mystery concept resolved
  to **SpO2**; `8327-9` to **body temperature** — both correctly condition.

### Still open for Hao + clinicians
- **NEW — add a `context` role? (strong evidence, was Q2).** Vetting EHRSHOT's
  `observation` domain surfaced **545 concepts / ~1.26M rows** that are durable
  patient **background** — social history (tobacco, alcohol), family history,
  "history of …", functional status. These are neither measured biology
  (condition), intervention (action), nor inference (label); the 3-role schema
  can't hold them, so they are **currently excluded** — yet a *longitudinal* model
  wants exactly these as early covariates. Recommendation: add a 4th `context`
  role. This also absorbs the MIMIC Q2 codes (DNR, O₂-dependence, HIV-status). The
  classified CSV (`ehrshot_observation_classified.csv`) is the ready vetting input.
- **Q1 — chronic / present-on-admission (POA) timing.** *POA = "was this diagnosis
  already true when the patient walked in, or did it develop during the stay?"*
  MIMIC `diagnoses_icd` has **no POA flag and no timestamp**, so we place every
  diagnosis at discharge. Consequence: a **chronic** condition the patient has had
  for years (e.g. cirrhosis, HIV) only *enters the stream at the end of the
  admission*, even though it was true on arrival — so during that admission the
  model can't "see" it. Options: accept the limitation, or impute an earlier onset
  from another signal (prior-admission codes, problem lists, meds). A clinical call.
  (EHRSHOT's timestamped conditions partly sidestep this.)
- **Q4 / scores.** APACHE excluded but RASS/Braden/GCS routed to condition — one
  uniform policy for clinician-derived scores? Confirm provisional chart routes.
- **F-2b — chart↔lab synonym dedup.** Exact-name dedup misses synonyms
  (HCO3=Bicarbonate, BUN=Urea Nitrogen, …). **~41 candidate pairs** enumerated
  (`synonym_candidates.py` → `chart_lab_synonyms_candidates.csv`); a wrong merge
  silently deletes data, so a clinician must vet which pairs to merge.

---

## 10. Scope & limitations (deliberately not done yet)
- **Free-text notes** (rule-outs / impressions) not ingested in either dataset — the
  hardest leakage source; needs segment-level routing.
- **OMR** (MIMIC outpatient measurements) reserved but not extracted.
- **No shared code space** across MIMIC and EHRSHOT yet (vocabularies kept native).
- Validation is demo-scale (MIMIC: 100 patients; EHRSHOT integration tested on
  synthetic rows + an opt-in real-data smoke).
- A few audit lows remain as a tracked backlog (sub-minute ordering tie-break,
  `sort_key` injectivity, `observation`/score routing refinements).

---

## 11. Files & how to run

```
stream_builder/
  events.py         Event model, Role/TimeResolution, sort key, source ranks (incl. OMOP)
  loaders.py        read-only MIMIC-IV demo readers
  chart_routing.py  item-level chartevents role router (F-1, ROLE-1/2)
  extractors.py     per-MIMIC-table -> Event registry (+ value_num)
  dedup.py          value-aware chart<->lab echo dedup (F-2, DEDUP-1/2)
  builder.py        MIMIC assemble: relink (F-7/F7-1) -> dedup -> reanchor (F-5/LEAK-2) -> order
  ehrshot.py        EHRSHOT/OMOP -> stream: route_omop_event, build_ehrshot_stream, loader
  render.py         human-readable timeline renderer (works for both sources)
  synonym_candidates.py   tool that enumerated the F-2b candidates
  decision_rules.md / FINDINGS.md   the spec + the empirical log
tests/
  test_stream_invariants.py   data-backed invariants (first 20 demo subjects)
  test_dedup.py / test_dedup_unit.py / test_chart_routing.py / test_builder_passes.py / test_ehrshot.py   oracle units
```

```bash
export WMB_MIMIC4_DEMO_DIR=/path/to/mimic-iv-clinical-database-demo
python -m stream_builder --n 10 --max-events 40      # render MIMIC demo timelines
WMB_REQUIRE_DEMO=1 pytest tests/ -q                  # full suite (strict)
# EHRSHOT (licensed data): WMB_EHRSHOT_CSV=/path/ehrshot.csv WMB_EHRSHOT_PID=<id> pytest -q
```

---

## 12. The one-paragraph version (for talking about it)

> Clinical records are either scattered across per-table sources with inconsistent
> time precision (MIMIC) or shipped as a flat OMOP timeline (EHRSHOT), and both
> contain entries — discharge diagnoses — that are after-the-fact clinician
> inferences. To train a biomedical world model `p(condition | history, action)` we
> flatten each patient into one causally-ordered event stream and tag every event as
> a **condition** (biology to predict), an **action** (intervention to condition
> on), or a **label** (clinician inference). The core guarantee is a **leakage
> guard** — within an admission a label can never precede a condition it explains —
> enforced by role-ordering, admission grouping, and re-anchoring labels to the end
> of their admission. We designed the rules empirically (try → inspect → fail → fix),
> hardened them with a 41-finding self-audit fixed test-first (a value-blind dedup
> key, a vent-setting mis-route, an overlapping-admission misattribution), and ran a
> verification pass that caught two regressions the hardening itself introduced. The
> same representation already absorbs EHRSHOT — its `omop_table` domain is a
> ready-made role axis and `condition_occurrence` maps to our **label** — which both
> validates the design and forces the one open modeling question: is the world model
> admission-scoped or longitudinal?
