# FINDINGS — role-tagged event stream (empirical loop)

Each entry: failure mode → demo example → rule change that fixed it (or OPEN).
Clinical-policy calls are flagged **NEEDS HUMAN JUDGMENT** — not guessed.

Dataset: `mimic4_demo` (open-access, 100 patients). All examples are demo
patients, safe to quote. Invariants enforced by `tests/test_stream_invariants.py`
(17 tests green over the first 20 demo subjects + pure unit tests).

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
labels are always strictly last within their admission. Leakage violations across
all 100 demo patients: **0**. Test: `test_no_label_before_same_admission_condition`.
(This refines Q1 "keep at discharge" without splitting chronic/acute.)

### F-6 — `visit_id` namespace collision (hadm_id vs stay_id)
ICU events were keyed by `stay_id`, hosp events + diagnoses by `hadm_id`, so
"same visit" grouping silently failed and the leakage check couldn't see ICU
conditions against hosp diagnoses. **Fix:** `visit_id` is now always `hadm_id`
(the admission = causal unit); ICU granularity moved to a separate `stay_id`
field on `Event`.

---

## OPEN (engineering — no clinician needed)

### F-2 — `chartevents` echoes `labevents` (deferred per Q3)
Same measurement twice at the same minute, e.g. whole-blood potassium appears in
both tables. Per your call, revisit dedup after F-1; many echoes now route
differently. Still double-counts residual Labs-category chart items. No fix yet.

---

## NEEDS HUMAN JUDGMENT (do NOT guess — for joshinou + clinicians)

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
