# FINDINGS — role-tagged event stream (empirical loop)

Each entry: failure mode → demo example → rule change that fixed it (or OPEN).
Clinical-policy calls are flagged **NEEDS HUMAN JUDGMENT** — not guessed.

Dataset: `mimic4_demo` (open-access, 100 patients). All examples are demo
patients, safe to quote. Invariants enforced by `tests/test_stream_invariants.py`
+ oracle unit tests in `tests/test_dedup_unit.py` (33 collected, green). The
data-backed invariants run over the **first 20** demo subjects (`N_SUBJECTS=20`);
the leakage guard was additionally verified over **all 100** (see F-5).

---

## RESOLVED

### F-1 — `chartevents` is heterogeneous (was tagged all-condition)
v1 tagged every ICU charted item `condition`. Empirically `chartevents` mixes
measurements, ventilator/alarm **settings** (actions), and free-text
documentation. The word "set" does not separate them:
```
Respiratory  Respiratory Rate            -> condition (measured)
Respiratory  O2 saturation pulseoxymetry -> condition (measured)
Respiratory  Tidal Volume (observed)     -> condition (measured)
Respiratory  Inspired O2 Fraction        -> ACTION (vent setting)
Respiratory  PEEP set                    -> ACTION (vent setting)
Respiratory  Ventilator Type             -> ACTION (vent setting)
Alarms       Heart Rate Alarm - High     -> ACTION (alarm limit)
Care Plans   *                           -> EXCLUDE (documentation)
```
**Fix:** `stream_builder/chart_routing.py` — item-level router over
(`d_items.category`, `label`, `param_type`). Result over actual demo chart rows:
**49.0% condition, 31.9% action, 19.1% excluded** (was 100% condition).
Test: `test_chartevents_never_label`, `test_route_chart_item`.

> **ROLE-1/ROLE-2 hardening (audit).** The original closed setting allowlist let
> ventilator settings outside it (PSV Level, Pinsp, BiPap modes) regress to
> condition via the Numeric fallback — the exact F-1 failure. Added a
> high-precision vent-setting token rule
> (`peep|psv|pinsp|fio2|epap|ipap|bipap|cpap`) plus a neb/MDI intervention rule
> → action (**21,024** Respiratory rows now route to action). Also tightened the
> alarm/limit rule: bare `high`/`low`/`set` were dropped because they flipped real
> items (e.g. "High risk (>51) Interventions", a fall-risk assessment) to action.
> Residual 'Respiratory' curation (measured Total/Auto-PEEP vs set PEEP;
> trach/circuit care items) remains a documented provisional (Q4).

### F-4 — proposed invariant "no event_time > dischtime" is FALSE on real data
The brief proposed asserting no event lands after discharge. Empirically **339
events** in the demo do. Example (subject 10000032, adm 22595853, discharge
2180-05-07 17:15):
```
2180-05-08 08:00  ACTION  prescriptions  Rx Furosemide 40 mg   <- the day AFTER discharge
```
These are legitimate: take-home / discharge meds and final labs charted after the
recorded `dischtime`. **Rule change:** that invariant is *rejected*; replaced by
the leakage-guard invariant (F-5). We do **not** clamp or drop post-discharge
events — they are real.

### F-5 — discharge diagnosis leaked before a post-discharge lab
Because real labs/meds occur after `dischtime` (F-4), anchoring labels at
`dischtime − ε` placed them **before** later same-admission conditions →
leakage. 199 such conditions across the demo. Example (subject 10007818, adm
22987108): label anchored 2146-07-11 23:59, but `INR(PT): 1.9` charted
2146-07-12 03:10 (post-discharge) sat *after* the diagnosis.
**Fix:** `builder._reanchor_admission_labels` — each admission-level label is
re-anchored to `max(dischtime−ε, last_non_label_event_of_admission + 1 min)`, so
labels are always strictly last within their admission. Same-admission leakage
violations across **all 100 demo patients (259 admissions with both a label and a
condition): 0** — verified by a full-demo run; the default suite
(`test_no_label_before_same_admission_condition`) exercises the first 20 subjects.
(This refines Q1 "keep at discharge" without splitting chronic/acute.) **Scope:**
this is the *same-admission* surface. Orphan post-discharge conditions
(`visit_id=None`, after `dischtime`) and *cross-admission* chronic carryover are
separate surfaces — see F-7 and the OPEN "leakage surfaces" note below.

### F-6 — `visit_id` namespace collision (hadm_id vs stay_id)
ICU events were keyed by `stay_id`, hosp events + diagnoses by `hadm_id`, so
"same visit" grouping silently failed and the leakage check couldn't see ICU
conditions against hosp diagnoses. **Fix:** `visit_id` is now always `hadm_id`
(the admission = causal unit); ICU granularity moved to a separate `stay_id`
field on `Event`.

---

### F-2 — `chartevents` Labs-category echoes `labevents` (RESOLVED for exact-name)
The same measurement is counted twice at the same minute — both `condition`. The
ICU `chartevents` 'Labs' category re-charts values that also resolve in
`labevents`. Empirically: **161** Labs-category chart itemids, **25,954** chart
rows; **3,132** same-minute analyte+value collisions across the first 20 demo
subjects. Example (subject 10000032, 2180-07-23 21:45):
```
CHART Sodium (serum): 132.0   ||  LAB Sodium: 132.0     <- same value, same minute
CHART Potassium (serum): 4.7  ||  LAB Potassium: 4.7
CHART Creatinine (serum): 0.5 ||  LAB Creatinine: 0.5
```
**Fix:** `stream_builder/dedup.py::dedup_chart_lab_echoes` — `labevents` is
authoritative; a Labs-category chartevents condition is dropped iff a labevents
condition exists at the same `(subject_id, minute)` with the same analyte token
and the same **true numeric value**. Chart-only point-of-care items (no
same-minute lab) are kept. Result over the first 20 demo subjects: **3,139
echoes dropped, 0 surviving** (of 6,018 chart Labs-category conditions; 2,879
kept).
Test: `test_no_chart_lab_echo_survives` (population) + `test_dedup_unit.py`
(independent oracle).

> **DEDUP-1/DEDUP-2 hardening (audit).** The value match now compares
> `Event.value_num` (parsed from the source `valuenum`), not a digit scraped from
> the rendered string — the old `first_float("HCO3: 21")` returned **3** (the
> digit in the analyte *name*), so distinct values of any digit-named analyte
> collided. `analyte_token` now strips sample qualifiers as whole words (so
> "Calcium" is not mangled to "ium") and **preserves Peak/Trough/Random**, so a
> drug-level trough is never merged with a generic same-named lab.
> Scope: resolved for exact-name analytes; **synonyms** remain open (F-2b).

### F-7 — in-hospital labs left unlinked (`visit_id=None`) escape the leakage guard
Some `labevents` rows carry no `hadm_id` even though their `charttime` falls
inside a known admission window. Left as `visit_id=None`, they sit outside the
admission group, so the admission-scoped leakage guard (F-5) never compares them
against that admission's discharge label — a latent leak. Example (subject
10000032, adm 22595853 [2180-05-06 22:23 .. 2180-05-07 17:15]):
```
2180-05-06 22:25  labevents  Basophils: 0.8 %    <- inside the window, but hadm_id=None
```
Across the first 20 demo subjects: **272** orphan-inside-window events (5
subjects), all `labevents`. **Fix:** `builder._relink_orphan_events` runs first
(before dedup and label re-anchor) and links each `visit_id=None` event whose
`event_time` lies in an admission's `[admittime, dischtime]` to that admission,
flagged `extra={"hadm_imputed": True}`. Events outside every window stay
outpatient (`visit_id=None`). Result: 272 re-linked, **0** residual
unlinked-inside-window; leakage guard still **0** violations. Test:
`test_no_orphan_lab_inside_admission_window`.

---

## OPEN (needs a decision)

### F-2b — synonym echoes survive the exact-name dedup (found by inspection)
After F-2, eyeballing the cleaned 21:45 window of subject 10000032 showed four
Labs-category chart items still duplicating a labevents value because they are
**lab synonyms** the analyte-token matcher cannot equate:
```
CHART HCO3 (serum): 21.0       ==  LAB Bicarbonate: 21.0      (HCO3 = bicarbonate)
CHART BUN: 33.0                ==  LAB Urea Nitrogen: 33.0    (BUN = urea nitrogen)
CHART Phosphorous: 2.4         ==  LAB Phosphate: 2.4         (phosphorous ~ phosphate)
CHART Calcium non-ionized: 9.3 ==  LAB Calcium, Total: 9.3    (UNCERTAIN — same analyte?)
```
A curated chart↔lab synonym crosswalk would catch these, but a wrong merge
**silently drops real data**, so this is flagged rather than guessed. See the
NEEDS-HUMAN-JUDGMENT question below.

---

## NEEDS HUMAN JUDGMENT (do NOT guess — for joshinou + clinicians)

- **F-2b (chart↔lab synonym map).** Build a curated synonym crosswalk so HCO3=
  Bicarbonate, BUN=Urea Nitrogen, Phosphorous=Phosphate (etc.) dedup too? The
  standard synonyms are safe; ambiguous ones (e.g. Calcium non-ionized vs Total,
  ionized vs total calcium, "Glucose finger stick" vs serum glucose) need a
  clinician to confirm they are the same measurement before merging. Decision
  pending: curated map (I propose the safe set, clinicians vet the rest) vs stay
  conservative + accept residual synonym double-counting.

- **Q2 (status / care-directive codes).** DNR (`V4986`), supplemental-oxygen
  dependence (`V462`), HIV-status (`V08`) are currently `label` but are not
  diagnostic inferences — DNR is a care directive, the V/Z-codes are status. You
  chose *decide with clinicians*; left as `label`, **flagged**, no re-route, no
  4th role added yet.
- **Q1 chronic availability (accepted limitation).** You chose keep all diagnoses
  at discharge. Consequence: chronic conditions (cirrhosis, HIV, HCV) only enter
  the stream at visit end, even though true before admission. Accepted for now;
  noted here so it is a conscious modeling choice, not an oversight.
- **Q4 provisional category routes to confirm.** Some chartevents categories were
  routed on judgment and should be sanity-checked: `Restraint/Support Systems` →
  action (large volume), `Cardiovascular (Pacer Data)` → condition,
  `Scores - APACHE*` → excluded (clinician-derived severity score — arguably a
  label). `Pain/Sedation` goals (`Goal Richmond-RAS Scale`) → excluded.

---

## NOT A FAILURE (clarification)
`diagnoses_icd` in MIMIC-IV are **confirmed billed discharge codes**, not
rule-outs. "Rule-out / r/o" language lives in free-text notes (not wired yet), so
the "rule-out treated as confirmed" failure cannot arise until notes are ingested.
