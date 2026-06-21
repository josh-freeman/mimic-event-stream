# Role-tagged event stream — decision rules (the spec that survived testing)

Status: **v3** (survived the invariant suite — oracle unit tests + data-backed
invariants over the first 20 MIMIC-IV demo subjects). Rules marked ⚠
are still suspect / under active test. Clinical-policy calls awaiting human
decision are in `FINDINGS.md` under "Needs human judgment".

## 0. Event model
Every event carries: `subject_id`, `visit_id` (**= hadm_id, the admission — the
causal grouping unit**), `stay_id` (ICU stay id or none), `event_time`
(minute-precision datetime, storage only), `time_resolution`
∈ {minute, hour, day, admission, none}, `time_imputed` (bool), `role`
∈ {condition, action, label}, `source_table`, `code`, `label_text`, `value`, `seq`,
`value_num` (parsed numeric value, for value-aware dedup — §7/DEDUP-1), and
`extra` (provenance dict: e.g. `hadm_imputed`, `hadm_ambiguous` — §8/F-7/F7-1).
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
- `hour` / `none` resolutions are **reserved but not yet emitted** (no current
  source produces them); they exist for future hour-precise / untimed sources
  (notes, ED). Demo streams only ever carry {minute, day, admission}.
- ⚠ **Sub-minute order is intentionally discarded (TS-1).** Minute-precise sources
  are truncated to the minute, so within a single minute the order is decided by
  `role_rank` (§4), not by true seconds. On the first 20 demo subjects **2,886
  (subject, minute) buckets hold both an action and a condition**, so a same-minute
  action that causally preceded a condition is ordered *after* it. This is a
  conscious choice (honest precision over fake sub-minute order); preserving real
  second-level order for `resolution=minute` events is an option to confirm with
  Hao if within-minute action→condition causality matters for the model.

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
  labels strictly last → leakage guard holds (F-5). Re-anchoring applies to
  **every** label of the admission regardless of its `time_resolution`, so a
  future timed (note-derived) label cannot bypass the guard (LEAK-2).

Accepted limitation (Q1): chronic / present-on-admission diagnoses still appear
only at visit end; MIMIC-IV `diagnoses_icd` has no POA flag and no timestamp, so
true onset is unknowable from the table. Status / care-directive V-codes remain
`label` pending clinician decision (Q2). See FINDINGS.

## 4. Deterministic sort key
`(event_time, resolution_rank, role_rank, source_table_rank, seq)`
- resolution_rank: minute < hour < day < admission < none (finer/more-trusted first)
- role_rank: **condition < action < label**
- source_table_rank: explicit map in `events.SOURCE_TABLE_RANK` (MIMIC tables 0–9;
  EHRSHOT/OMOP domains 10–16; `omr` is ranked but **reserved/unwired** — no
  extractor yet)
- seq: per-table tie-break — `labevent_id` (global) for labs, the pandas row index
  for ICU tables, or admission-scoped `seq_num` for diagnoses (TS-2: `seq_num` is
  not globally unique, so the 5-tuple is not provably injective)
- In practice the key **is** a total order on the demo: 0 identical-key collisions
  over the first 20 subjects, and re-sorting a reversed input reproduces the
  canonical order (`test_order_is_invariant_to_input_permutation`). Genuine ties
  fall back to stable input order, which is itself deterministic (fixed extractor
  iteration).

## 5. Leakage guard (the whole point)
A `label` must never enter `history_{≤t}` used to predict a **same-admission**
`condition`. Enforced by: role_rank (label last on ties) + admission grouping by
`hadm_id` (F-6) + re-anchoring every label of an admission after its last real
event (§3, F-5, LEAK-2) + re-linking in-window orphan conditions so they are in
scope (§8, F-7). Verified by `test_no_label_before_same_admission_condition`:
**0 same-admission violations** over the first 20 demo subjects.

**Scope (LEAK-3): the guard is admission-scoped.** Cross-admission carryover — a
prior admission's discharge label appearing in the history of a LATER admission's
(or outpatient) condition — is **intentional and legitimate**: that diagnosis was
genuinely known by then, so it is valid history, not leakage. A single
longitudinal world model over the full patient timeline treats such carryover as
a feature. **Decided: the model IS longitudinal**, so this carryover is the
intended behavior, not merely permitted; only same-admission label→condition
ordering is a leak. (FINDINGS
LEAK-1/3.)

## 6. Rejected invariant
"No event_time > dischtime" — **rejected**: 339 demo events legitimately occur
after `dischtime` (discharge meds, final labs). We do not clamp or drop them.

## 7. Chart↔lab echo dedup (F-2)
`labevents` is the authoritative lab source. A `chartevents` Labs-category
**condition** is dropped iff a `labevents` condition exists at the same
`(subject_id, event_time minute)` with the same analyte token and the same
numeric value — compared via `Event.value_num` (parsed from `valuenum` at
extraction), **not** a digit scraped from the rendered string / analyte name
(DEDUP-1). The analyte token strips specimen source (serum/plasma/blood) at word
boundaries but **preserves** distinguishing qualifiers (peak/trough/random) so a
drug trough never merges with a generic level (DEDUP-2). Chart-only
point-of-care items with no same-minute lab are kept. Applied **before** label
re-anchoring (§3) so anchors reflect the deduped event set. ⚠ Catches exact-name
echoes only; **synonym** echoes (HCO3/Bicarbonate, BUN/Urea Nitrogen,
Phosphorous/Phosphate) still survive — pending a curated synonym-map decision
(F-2b, ~41 candidates enumerated; see FINDINGS).

## 8. Orphan event re-linking (F-7)
A `visit_id=None` (unlinked) event whose `event_time` falls inside an admission's
`[admittime, dischtime]` is re-linked to that admission (`visit_id = hadm_id`,
flagged `extra.hadm_imputed=true`). Unlinked in-hospital labs would otherwise sit
outside the admission group and **escape the leakage guard** (§5). Runs **first**
— before dedup (§7) and label re-anchoring (§3) — so the re-linked conditions are
in scope when labels are pushed last within the admission. Events outside every
admission window stay truly outpatient (`visit_id=None`). An orphan inside **more
than one** overlapping admission window is ambiguous: we do **not** guess — it is
left unlinked and flagged `extra.hadm_ambiguous=true` (F7-1; real on full
MIMIC-IV and present in the demo). Verified by
`test_no_orphan_lab_inside_admission_window`: every single-window orphan
re-linked, **0** residual unlinked-inside-window (ambiguous excepted) over the
first 20 demo subjects (leakage guard still 0).
