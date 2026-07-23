# Task 2 — Action / treatment recommendation QAs (MIMIC-IV, 3 ICU cohorts)

> Read `CONVENTIONS.md` first. Inherits all shared rules.

## Goal
Generate deterministic MCQs that test whether a model recommends the right
**clinical action / treatment** at a decision point, given the patient's metrics
and role-tagged timeline. In the stream's terms this is prediction over the
**`action`** role — the core world-model target `p(action | history_{≤t₀})`.

## Item shape
```
Given [patient metrics + role-tagged timeline ≤ t₀], what is your management
recommendation?
  A) <action>
  ...
  E) No action now / continue current management
```
Options are cohort-dependent; **the null option is always last**. Graded triple
from rules/observed events, never an LLM (§4).

## Cohorts, t₀, and options
| Cohort | t₀ (decision point) | Action options |
|---|---|---|
| **C1 AKI-RRT** | first KDIGO stage-2/3 AKI onset (creatinine 50912 + UO from `outputevents` 226559/…) | initiate RRT now / defer (medical mgmt) / not a candidate (ESRD or sub-threshold). **Reuse the built `recommendation_qa/eligibility/c1_aki_rrt.py` + `recommendation_qa.recommend_rrt`.** RRT event = procedureevents 225802/225803/225809/225955/225805/225441 |
| **C2 vasopressor** | septic-shock onset (Sepsis-3: suspected infection via `microbiologyevents`+abx, + vasopressor need + lactate 50813 >2) | first-line **norepinephrine** (221906) / **dopamine** (221662) / add **vasopressin** (222315) / other (epi 221289, phenylephrine 221749) / no vasopressor yet. Dose via inputevents `rate`/`rateuom` (mcg/kg/min) + `patientweight` |
| **C3 sepsis fluid** | sepsis-induced hypotension (MAP 220052/220181 <65) | further crystalloid bolus (NaCl 225158 / LR 225828) / start early vasopressor / no additional fluid. Cumulative volume from inputevents `amount`+`ordercategoryname` |

## Ground truth (HYBRID — tag every item)
- **`rule`** where a guideline exists, sourced:
  - C1: KDIGO 2012 + STARRT-AKI (NEJM 2020) — urgent RRT indication (refractory
    hyperkalaemia K⁺≥6.0, severe acidaemia pH≤7.20, severe uraemia BUN>112,
    refractory volume overload) → **initiate now**; eligible AKI without one →
    **defer**; ESRD/sub-threshold → **not a candidate**. (Already coded.)
  - C2: Surviving Sepsis Campaign 2021 — **norepinephrine is first-line** in septic
    shock; add vasopressin when NE dose rising. (Note the observed data disagrees on
    dopamine frequency — see the C2 power caveat in the inventory; keep dopamine
    items as `observed` exploratory.)
  - C3: **null cohort by design** (CLOVERS/CLASSIC were ~neutral) — prefer `observed`
    here; a faithful emulation should NOT show a strong rule-driven answer.
- **`observed`** otherwise: correct = the **next action actually taken** after t₀
  (first relevant `action` event), mapped to its option.
- Rule-vs-observed disagreement → two separate items, never silently reconciled.

## Dataset
**MIMIC-IV only** (`~/data/mimic4_full`). These cohorts need ICU primitives (rate,
UO, MAP) absent from EHRSHOT. `dataset=mimic4`. (EHRSHOT stays in Task 1.)

## Prerequisite wiring (from the phenotype inventory — additive, test-first)
Task 2 depends on primitives the current extractor drops. Wire these behind the
existing API before generating C2/C3 (C1 already has its eligibility logic):
1. `outputevents` loader + extractor (urine output → condition) — C1 UO axis.
2. `inputevents` extractor to carry `rate`/`rateuom`/`patientweight` (→ NE-equivalent
   dose) — C2/C3.
3. `microbiologyevents` loader (culture timing) — Sepsis-3 suspected infection.

## Deliverables
- `recommendation_qa/qa/task2_action_recommendation.py` — `build_action_reco_qa(stream, t0,
  cohort, regime)`; C1 delegates to the existing `recommend_rrt`.
- `recommendation_qa/eligibility/c2_vasopressor.py`, `c3_sepsis_fluid.py` — sourced eligibility +
  t₀ + option logic (mirror `c1_aki_rrt.py`'s pure-function style).
- `tests/test_task2.py` — oracle units per cohort: rule boundaries, observed-next,
  leakage, determinism, null-last; C1 reuses the 26 existing C1 tests.
- Output `recommendation_qa/data/task2_*.jsonl` (gitignored) + `recommendation_qa/data/task2_manifest.csv`.

## Acceptance
- Oracle tests pass; demo smoke builds ≥1 item per cohort.
- Manifest reports answer-class balance per cohort × regime; flag any cohort whose
  usable N is small (esp. C2 dopamine — expected, per the inventory).
- Byte-identical re-generation.
