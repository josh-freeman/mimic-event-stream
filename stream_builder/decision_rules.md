# Role-tagged event stream — decision rules (the spec that survived testing)

Status: **v2.1** (survived the invariant + oracle suite, 33 tests, over MIMIC-IV
demo; data-backed invariants run the first 20 subjects, leakage guard verified
over all 100). Rules marked ⚠ are still suspect / under active test.
Clinical-policy calls awaiting human decision are in `FINDINGS.md` under "Needs
human judgment".

## 0. Event model
Every event carries: `subject_id`, `visit_id` (**= hadm_id, the admission — the
causal grouping unit**), `stay_id` (ICU stay id or none), `event_time`
(minute-precision datetime, storage only), `time_resolution`
∈ {minute, hour, day, admission, none}, `time_imputed` (bool), `role`
∈ {condition, action, label}, `source_table`, `code`, `label_text`, `value`, `seq`.
`visit_id` is always `hadm_id` so hosp and ICU events of one admission group
together (F-6).

Storage granularity is always minute datetime so the stream sorts. **True
precision lives in `time_resolution`, never in the timestamp.**

## 1. Timestamp normalization
- Minute-precise source time (`charttime`, `starttime`) → `event_time` truncated
  to the minute, `resolution=minute`, `imputed=false`.
- Date-only source (`chartdate`, e.g. `procedures_icd`) → anchored at **12:00**,
  `resolution=day`, `imputed=true`.
- Admission-level (no time at all, e.g. `diagnoses_icd`, `drgcodes`) →
  `resolution=admission`, `imputed=true`, anchored at `dischtime − 1 min` (§3).

## 2. Role assignment (table → role)
| Source | Role | Confidence |
|--------|------|-----------|
| `labevents` | condition | high |
| `chartevents` | **item-level** | resolved per item via `chart_routing.py` (condition / action / EXCLUDE). Settings & alarm limits → action; documentation → excluded (F-1) |
| `prescriptions` | action | high |
| `inputevents` | action | high |
| `procedureevents` | action | high |
| `procedures_icd` | action | medium (date-only) |
| `diagnoses_icd` | label | ⚠ timing suspect (§3) |
| `drgcodes` | label | high (role); ⚠ timing (§3) |

`chartevents` and free-text notes need **item-level / segment-level** routing,
not a table-level tag. v1 deliberately tags all chartevents `condition` to make
the failure surface empirically.

## 3. Diagnosis timing (Task 3 — the hard one)
Rule (policy Q1 = keep all at discharge, hardened by F-5):
- every `diagnoses_icd` / `drgcodes` row → `role=label`, `resolution=admission`,
  `imputed=true`, ordered among themselves by `seq_num` (billing priority).
- **Anchor = `max(dischtime − ε, last_non_label_event_of_admission + 1 min)`.**
  Anchoring naively at `dischtime − ε` leaked, because real labs/meds occur after
  `dischtime` (F-4); re-anchoring after the admission's last real event keeps
  labels strictly last → leakage guard holds (F-5).

Accepted limitation (Q1): chronic / present-on-admission diagnoses still appear
only at visit end; MIMIC-IV `diagnoses_icd` has no POA flag and no timestamp, so
true onset is unknowable from the table. Status / care-directive V-codes remain
`label` pending clinician decision (Q2). See FINDINGS.

## 4. Deterministic sort key
`(event_time, resolution_rank, role_rank, source_table_rank, seq)`
- resolution_rank: minute < hour < day < admission < none (finer/more-trusted first)
- role_rank: **condition < action < label**
- source_table_rank: explicit map in `events.SOURCE_TABLE_RANK`
- seq: seq_num (admission-level) or source row id

## 5. Leakage guard (the whole point)
A `label` must never enter `history_{≤t}` used to predict a same-or-earlier
`condition`. Enforced by three mechanisms: role_rank (label last on ties) +
admission grouping by `hadm_id` (F-6) + re-anchoring admission labels after the
last real event of the admission (§3, F-5). Verified by
`test_no_label_before_same_admission_condition`: **0 same-admission violations**
across all 100 demo patients (259 admissions with both roles; the default suite
runs the first 20). ⚠ This guards the *same-admission* surface only; orphan
post-discharge conditions (F-7) and cross-admission chronic carryover are
tracked separately in FINDINGS.

## 6. Rejected invariant
"No event_time > dischtime" — **rejected**: 339 demo events legitimately occur
after `dischtime` (discharge meds, final labs). We do not clamp or drop them.

## 7. Chart↔lab echo dedup (F-2)
`labevents` is the authoritative lab source. A `chartevents` Labs-category
**condition** is dropped iff a `labevents` condition exists at the same
`(subject_id, event_time minute)` with the same analyte token and the same
**true numeric value** — `Event.value_num`, parsed from the source `valuenum`,
NOT scraped from the rendered display string (DEDUP-1) (`stream_builder/dedup.py`).
The analyte token strips sample qualifiers as whole words and preserves
Peak/Trough/Random modifiers, so distinct drug-level measurements are never
merged (DEDUP-2). Chart-only point-of-care items with no same-minute lab are
kept. Applied **before** label re-anchoring (§3) so anchors reflect the deduped
event set. ⚠ Catches exact-name echoes only; **synonym** echoes
(HCO3/Bicarbonate, BUN/Urea Nitrogen, Phosphorous/Phosphate) still survive —
pending a curated synonym-map decision (F-2b, see FINDINGS).

## 8. Orphan event re-linking (F-7)
A `visit_id=None` (unlinked) event whose `event_time` falls inside an admission's
`[admittime, dischtime]` is re-linked to that admission (`visit_id = hadm_id`,
flagged `extra.hadm_imputed=true`). Unlinked in-hospital labs would otherwise sit
outside the admission group and **escape the leakage guard** (§5). Runs **first**
— before dedup (§7) and label re-anchoring (§3) — so the re-linked conditions are
in scope when labels are pushed last within the admission. Events outside every
admission window stay truly outpatient (`visit_id=None`). Verified by
`test_no_orphan_lab_inside_admission_window`: 272 re-linked, **0** residual
unlinked-inside-window over the first 20 demo subjects (leakage guard still 0).
