# FINDINGS — role-tagged event stream (empirical loop)

Each entry: failure mode → demo example → rule change that fixed it (or OPEN).
Clinical-policy calls are flagged **NEEDS HUMAN JUDGMENT** — not guessed.

Dataset: `mimic4_demo` (open-access, 100 patients). All examples are demo
patients, safe to quote. Invariants enforced by `tests/test_stream_invariants.py`
(oracle unit tests + data-backed invariants, green over the first 20 demo subjects).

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
(`d_items.category`, `label`, `param_type`). Result over actual demo events:
**48.6% condition, 32.3% action, 19.1% excluded** (was 100% condition).
Test: `test_chartevents_never_label`, `test_route_chart_item`.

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
violations over the first 20 demo subjects: **0**. Test:
`test_no_label_before_same_admission_condition`. (This refines Q1 "keep at
discharge" without splitting chronic/acute.) Scope is admission-level by design;
cross-admission carryover is intentional — see LEAK-1/LEAK-3 below.

### F-6 — `visit_id` namespace collision (hadm_id vs stay_id)
ICU events were keyed by `stay_id`, hosp events + diagnoses by `hadm_id`, so
"same visit" grouping silently failed and the leakage check couldn't see ICU
conditions against hosp diagnoses. **Fix:** `visit_id` is now always `hadm_id`
(the admission = causal unit); ICU granularity moved to a separate `stay_id`
field on `Event`.

---

### F-2 — `chartevents` Labs-category echoes `labevents` (RESOLVED — value-aware)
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
and numeric value. The match is on `Event.value_num` (parsed from `valuenum` at
extraction), **not** a digit scraped from the rendered string — the original key
`first_float('pO2: 95')` returned `2.0` from the *name* and was value-blind, so
distinct readings collided and real data could be dropped (DEDUP-1). The analyte
token also preserves distinguishing qualifiers (peak/trough/random) so a drug
trough never merges with a generic level (DEDUP-2). Chart-only point-of-care
items (no same-minute lab) are kept. ~3,132 same-minute name+value collisions
were found originally; **0 echoes survive** the value-aware dedup over the first
20 demo subjects. Tests: `tests/test_dedup.py` (oracle) +
`test_no_chart_lab_echo_survives` (data-backed).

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

### LEAK-2 — re-anchor was gated on ADMISSION resolution (FIXED)
`_reanchor_admission_labels` only moved ADMISSION-resolution labels, so a future
timed (note-derived) label would never move and could precede same-admission
conditions. Now re-anchors on `role is LABEL` alone. No change on the current demo
(diagnoses/drg are ADMISSION). Test:
`tests/test_builder_passes.py::test_non_admission_resolution_label_is_still_reanchored`.

### F7-1 — overlapping admissions made orphan re-link ambiguous (FIXED)
F-7 assumed admissions never overlap and took the first containing window. MIMIC-IV
admissions CAN overlap (1 such subject in the first 20 demo). An orphan inside
more than one window is now left unlinked and flagged `hadm_ambiguous` rather than
silently misattributed. Test:
`test_orphan_in_overlapping_windows_is_not_silently_misattributed`.

### LEAK-1 / LEAK-3 — guard is admission-scoped; cross-admission carryover is intentional (CLARIFIED)
A self-audit flagged that conditions with `visit_id=None` occurring after a
same-subject discharge label "escape" the guard (~3,590 over the first 20
subjects). Almost all are **outpatient labs after a _prior_ admission** — the
discharge diagnosis was genuinely known by then, so its presence in their history
is **legitimate longitudinal context, not leakage**. The dangerous case — a
condition _inside_ an admission window ordered after that admission's label — is
closed by F-7 (in-window orphans get a `visit_id`, so the per-admission guard
covers them). **Decision recorded: the model is LONGITUDINAL** — the guard is
**same-admission**, and cross-admission carryover is an intended feature, not a
bug. The only residual
unguarded sliver is ambiguous overlapping-window orphans, which are flagged (F7-1).

### EHRSHOT-1 — OMOP `observation` is heterogeneous (the F-1 analogue) — RESOLVED
EHRSHOT's `observation` domain is the OMOP catch-all: it mixes measured values with
coded social-history / status findings. A **full-data scan (~2.97M observation
rows)** found only **6 of 803** distinct observation concepts carry a numeric value;
the other **797** are valueless coded findings — tobacco/alcohol social history
(SNOMED 229819007, 228490006, 110483000), "history of …" (SNOMED 417662000), LOINC
tobacco-status (72166-2), etc. Tagging those as the patient's biological
`condition` is exactly the F-1 trap. **Fix:** `ehrshot._route_observation` routes by
**value-presence** (the analogue of chartevents `param_type`): numeric value →
condition (flagged `obs_provisional`); valueless → excluded. A curated
`_OBSERVATION_OVERRIDES` map can promote specific concepts. Concept summary:
`stream_builder/ehrshot_observation_candidates.csv` (803 rows; aggregate codes +
counts + numeric% only). Tests: `tests/test_ehrshot.py` (numeric→condition,
valueless→excluded, override wins).

**EHRSHOT-1b — full concept vetting (803/803) + vetted overrides.** A multi-agent
pass resolved names and classified every observation concept (double-verified the
6 numeric ones). Roles: **5 condition, 6 action, 35 label, 212 exclude, 545
context** (full named table: `ehrshot_observation_classified.csv`). It corrected
two blind spots of the pure value-presence rule, now encoded in
`_OBSERVATION_OVERRIDES`:
- **numeric ≠ measurement:** `LOINC/8663-7` (cigarettes/day) and `LOINC/67741-9`
  (smoking duration) carry numbers but are **social history**, not biology — the
  rule wrongly routed them to condition; now **excluded** (recover under a
  `context` role). Also `SNOMED/249194006` (functional status).
- **valueless ≠ worthless:** `LOINC/29742-4` (postoperative diagnosis) and
  `SNOMED/62014003` (adverse drug reaction) are clinician **inferences** the rule
  wrongly excluded; now **label**.
The 1.13M-row mystery concept resolved to **SpO2** (`LOINC/LP21258-6`), and
`8327-9` to **body temperature** — both genuine vitals, correctly condition.
⚠ **The big finding: 545 concepts (~1.26M rows) are `context`** (social/family/
"history of"/functional status) — a longitudinal model wants these EARLY, but the
3-role schema can't express them so they are currently excluded. This is the
concrete case for adding a **`context` role** (ties to Q2); the classified CSV is
the vetting input.

---

## OPEN (needs a decision)

### F-2b — synonym echoes survive the exact-name dedup
After F-2, four synonym echoes were first spotted by eyeballing the cleaned 21:45
window of subject 10000032 — Labs-category chart items still duplicating a
labevents value because they are **lab synonyms** the analyte-token matcher
cannot equate:
```
CHART HCO3 (serum): 21.0       ==  LAB Bicarbonate: 21.0      (HCO3 = bicarbonate)
CHART BUN: 33.0                ==  LAB Urea Nitrogen: 33.0    (BUN = urea nitrogen)
CHART Phosphorous: 2.4         ==  LAB Phosphate: 2.4         (phosphorous ~ phosphate)
CHART Calcium non-ionized: 9.3 ==  LAB Calcium, Total: 9.3    (UNCERTAIN — same analyte?)
```
`stream_builder/synonym_candidates.py` then enumerated these empirically by
co-occurrence + value-agreement: **~41 high-confidence candidate pairs** (e.g.
WBC/White Blood Cells, pO2, PT, Lactate, AST/ALT/LDH) are listed in
`stream_builder/chart_lab_synonyms_candidates.csv` (itemids + labels + counts
only; data-safe). The four above are not the whole story — see the decision below.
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
- **Q4b — other clinician-derived scores (ROLE-4).** APACHE is excluded but
  RASS / Riker-SAS / Braden / GCS currently route to **condition**, with no
  distinguishing principle. Note the router structurally **cannot emit `label`**
  (it returns condition/action/exclude), so any chartevents-resident clinician
  inference is forced into one of those. Decide one uniform policy for named
  severity/assessment scores (observed condition vs excluded vs a future label
  path).

---

## BACKLOG (lower-severity audit items — documented, non-blocking)
These came from the self-audit + verification pass and are recorded so the trail
is complete. None block the presentation.

- **TS-1 (within-minute order).** Minute truncation discards true sub-minute order;
  2,886 (subject, minute) buckets over the first 20 subjects hold both an action
  and a condition, so within-minute order is role-decided, not time-decided. Design
  choice (see decision_rules §1); preserving second-level order for
  `resolution=minute` events is an option for Hao.
- **TS-2 (sort-key injectivity).** The 5-tuple key is not provably injective
  (`seq_num` is admission-scoped), but on the demo there are **0** collisions and
  ordering is invariant to input permutation
  (`test_order_is_invariant_to_input_permutation`); genuine ties fall back to
  deterministic stable input order. Documented in decision_rules §4.
- **ROLE-3 / param fallback.** The unmapped-category fallback still references the
  MIMIC-III value `"Numeric with tag"` and defaults unknown itemids to condition;
  a future cleanup should drop the dead value and flag unknown-itemid fallbacks
  rather than silently defaulting.
- **`omr` reserved/unwired.** `omr` has a `SOURCE_TABLE_RANK` slot but no extractor
  or loader yet (decision_rules §4) — the main inter-admission outpatient-measure
  source, deferred.

---

## NOT A FAILURE (clarification)
`diagnoses_icd` in MIMIC-IV are **confirmed billed discharge codes**, not
rule-outs. "Rule-out / r/o" language lives in free-text notes (not wired yet), so
the "rule-out treated as confirmed" failure cannot arise until notes are ingested.
