# TTE Phenotype Inventory & Cohort Sizing (C1 / C2 / C3)

Status: **v1 — data-grounded on MIMIC-IV demo (100 patients) + real EHRSHOT.**
This is the artifact that lets the team lock the three cohort specs. Every
clinical threshold is sourced (KDIGO 2012, Sepsis-3 / Singer 2016, Seymour 2016,
the named RCTs). Every itemid was **verified to exist** in MIMIC-IV `d_items` /
`d_labitems` and, where noted, **verified to emit** in the demo. Aggregate counts
only — no row-level data.

> ⚠ **DATA BLOCKER (read first) — PERMISSIONS, not missing data.** The brief
> assumed access to **full MIMIC-IV**. `…/data_raw/mimic4_full/` **is staged** but
> is locked to its owner `hao_zhu` at mode `0700` (`group::---`), so this account
> (in the owning group `orcd_rg_hstor005_pi_omarabu`, but group has no read)
> **cannot read it**. The **demo (100 patients)** and **real EHRSHOT** (3.4 GB) are
> readable and used here. Unblock = owner grants group/ACL read
> (`chmod -R g+rX mimic4_full`). See [FINDINGS_TTE.md](FINDINGS_TTE.md §1).
> Consequences while access is pending:
> - **Phenotype inventory (this doc, Step 1)** is a schema/derivability question
>   and is answered with confidence: every primitive's source table + itemid is
>   verified on the demo, which mirrors the full-MIMIC schema exactly.
> - **Cohort sizing (Step 2)** *empirically* needs full MIMIC. The funnel below is
>   run on the demo (validates the logic, 140 ICU stays) and the **power verdict is
>   a literature-anchored extrapolation**, clearly flagged. Empirical full-MIMIC
>   funnels are **deferred until full MIMIC-IV is staged** (one-line env change).

---

## 0. Substrate recap (what the stream already emits)

`stream_builder/` emits role-tagged events from: `labevents`→condition,
`chartevents`→item-routed, `prescriptions`/`inputevents`/`procedureevents`/
`procedures_icd`→action, `diagnoses_icd`/`drgcodes`→label. Three things the TTE
primitives need are **not currently wired**, all additive (see §4):

| Not yet emitted | Needed by | Source table (present in demo) |
|---|---|---|
| Urine output | C1 (KDIGO urine criterion) | `icu/outputevents` (itemids 226559/226560/…) |
| Vasopressor **rate / weight** (NE-equivalent dose) | C2, C3 | `icu/inputevents.rate,rateuom,patientweight` (extractor drops them) |
| Culture / antibiotic timing (suspected infection) | C2, C3 (Sepsis-3) | `hosp/microbiologyevents` + `inputevents.ordercategoryname` |
| Outpatient weight / BP | C2 (dosing), C3 | `hosp/omr` (no extractor) |

Status legend: **(a)** already emitted as an event · **(b)** derivable from
MIMIC-IV + named source · **(c)** not recoverable → spec must change.

---

## C1 — AKI RRT initiation timing  (anchors: STARRT-AKI, AKIKI)

Trial question: among critically-ill AKI patients, does **early** vs
**delayed/standard-indication** RRT initiation change outcome (STARRT-AKI 2020,
NEJM; AKIKI 2016, NEJM).

| Primitive | Status | Source table / itemid | Notes & risk (sourced) |
|---|---|---|---|
| **Serum creatinine trajectory** | **(a/b)** | `labevents` itemid **50912** (Creatinine, Chemistry, Blood); 52546 (whole-blood backup). Emitted today as condition. | KDIGO 2012 SCr criterion: ≥1.5× baseline within 7 d, **or** ≥0.3 mg/dL rise within 48 h. Demo: 140/140 ICU stays have ≥1 creatinine. ✅ |
| **Baseline creatinine estimate** | **(b, RISK)** | `labevents` 50912 (lowest pre-/early-admission SCr); `omr` has **no** outpatient creatinine (verified: omr = Weight/BP/BMI/Height only). | KDIGO baseline is the hard part. No pre-admission outpatient SCr in MIMIC → must use **lowest inpatient SCr** or **MDRD back-estimate from eGFR=75** (KDIGO-endorsed surrogate). Document choice; this is the main C1 measurement risk. |
| **Urine output (KDIGO UO criterion)** | **(b, not wired)** | `icu/outputevents` itemids **226559** (Foley), 226560 (Void), 226561 (Condom), 226567 (Straight Cath), 226566/227489 (GU irrigant-adjusted), 226627/226631 (OR/PACU). | KDIGO UO: <0.5 mL/kg/h ×6–12 h (stage 1–2), <0.3 ×24 h or anuria ×12 h (stage 3). Needs weight (omr/chartevents). `outputevents` **not loaded** today → add loader+extractor (§4). |
| **RRT initiation event + timing** | **(a/b)** | `icu/procedureevents` itemids **225802** CRRT, 225803 CVVHD, 225809 CVVHDF, 225955 SCUF, 225805 PD, **225441** Hemodialysis. Timestamped (`starttime`). | **This is the time-zero / treatment anchor.** Demo emits these as actions today (verified rows: 225802=13, 225441=7). Use **first acute RRT start** per stay. Do **not** use `procedures_icd`/`diagnoses_icd` dialysis codes (3995/5498) for *timing* — discharge-coded, no timestamp. Exclude chronic ESRD (see below). |
| **Exclude chronic dialysis / ESRD** | **(b)** | `diagnoses_icd` N18.6/Z99.2 (ICD-10), 585.6/V45.11 (ICD-9); chart 225126 "Dialysis patient", 225128 "Last dialysis". | ESRD patients are not AKI-RRT candidates — standard STARRT-AKI exclusion. |
| **"Conventional/standard indication" threshold** | **(b)** | Derived: K⁺ (labevents 50971/50822) ≥6.0 mmol/L; pH (50820) <7.20 / HCO₃ (50882) severe; refractory volume overload; BUN (51006) >112 mg/dL / severe uremia. | STARRT-AKI "accelerated vs standard": the **delayed** arm initiates only on a conventional indication. Each component is a lab/condition already emitted; the *rule* is a derived predicate, not a stored field. |

**C1 verdict: buildable as-specified after additive wiring** (outputevents + RRT
already present). The one genuine **(b)-risk** is baseline creatinine — flag in
the spec which surrogate (lowest-inpatient vs eGFR-75 back-estimate) is canonical.

---

## C2 — First-line vasopressor: norepinephrine vs dopamine in septic shock  (SOAP II, VASST)

Trial question: in septic shock, does first-line **norepinephrine** vs
**dopamine** change mortality/arrhythmia (SOAP II / De Backer 2010 NEJM;
VASST / Russell 2008 NEJM is NE±vasopressin).

| Primitive | Status | Source table / itemid | Notes & risk (sourced) |
|---|---|---|---|
| **Suspected infection (Sepsis-3)** | **(b, not wired)** | `hosp/microbiologyevents` (culture sampling time) + `inputevents.ordercategoryname` "08-Antibiotics (IV)" / prescriptions. | Seymour 2016 operationalization: culture **and** antibiotic within a co-occurrence window (abx within 72 h of culture, or culture within 24 h of abx). Demo: 2,899 micro rows / 97 subjects; antibiotic order-category present. Needs `microbiologyevents` loader (§4). |
| **SOFA score (organ dysfunction ≥2)** | **(b)** | Resp PaO₂ 50821 / FiO₂ chart 223835; Coag platelets 51265; Liver bilirubin 50885; CV MAP 220052/220181 + vasopressor rate; CNS GCS 220739/223900-223901; Renal creatinine 50912 + UO. | Sepsis-3 (Singer 2016): infection + **ΔSOFA ≥2**. Every component verified present. CV sub-score itself needs the **vasopressor rate** (below). |
| **Septic shock** | **(b)** | vasopressor requirement (below) + lactate `labevents` **50813** >2 mmol/L despite resuscitation. | Sepsis-3 shock: vasopressor to keep MAP ≥65 **and** lactate >2. Demo lactate present. |
| **Vasopressor agents** | **(a, partial)** | `inputevents` itemids **221906** norepinephrine, **221662** dopamine, 221289 epinephrine, 221749 phenylephrine, 222315 vasopressin, 221653 dobutamine/221986 milrinone (inotropes, exclude). | Emitted as actions today — but **rate is dropped**. Demo rows: NE 947, phenylephrine 625, vasopressin 55, dobutamine 44, epi 36, **dopamine 28**. |
| **Norepinephrine-equivalent dose** | **(b, not wired)** | `inputevents.rate` + `rateuom` (**mcg/kg/min** verified) + `patientweight` (**100 % non-null** verified). | Standard NE-equiv formula (Goradia 2021): NE + epi ×1 + dopamine/100 + phenylephrine/10 + vasopressin ×2.5(/unit·min). Computable **once rate is emitted** (§4). Current stream cannot express dose → C2 blocked on this wiring. |
| **First-line agent** | **(b)** | earliest `starttime` vasopressor per ICU stay (rate>0). | SOAP II assigns by *first* drug. **RISK (power):** see funnel — dopamine is nearly extinct as first-line in modern MIMIC. |

**C2 verdict: buildable after wiring rate/weight + microbiology, BUT the dopamine
arm is the power threat** (not a phenotype gap). Demo first-line among septic-shock
stays: phenylephrine 25, **NE 23, dopamine 2**, epi 2. See power section.

---

## C3 — Sepsis fluid strategy  (NULL / specificity cohort; anchors CLOVERS, CLASSIC)

Trial question: in early sepsis-induced hypotension, **liberal/early-fluid** vs
**restrictive/early-vasopressor** (CLOVERS 2023 NEJM; CLASSIC 2022 NEJM). Designed
as the **null cohort** — both trials were ~neutral, so a faithful emulation should
reproduce *no large effect* (specificity check on the benchmark).

| Primitive | Status | Source table / itemid | Notes & risk (sourced) |
|---|---|---|---|
| **Early sepsis-induced hypotension** | **(b)** | MAP `chartevents` 220052 (arterial) / 220181 (NIBP mean) <65 mmHg, or SBP 220050/220179 <90; within sepsis onset window. | CLOVERS entry: sepsis + refractory hypotension after ≥1 L fluid. Vitals abundant in ICU. |
| **Cumulative IV fluid volume in windows** | **(b, partial wiring)** | `inputevents` itemids **225158** NaCl 0.9% (2,870 demo rows), **225828** LR (275), 225825 D5NS, 226364 OR-crystalloid, 220862/220864 albumin; `amount`/`amountuom='ml'`; `ordercategoryname` "02-Fluids (Crystalloids)"/"03-IV Fluid Bolus"/"04-Colloids". | Cumulative volume by time window is directly summable. Demo: 121/140 stays have a computable 6 h volume; 45 ≥2 L. Crystalloid amounts already emitted as actions (volume in the value string), but **summable numeric `amount` is not stored on the Event** → minor wiring to expose `value_num` for fluids, or compute from raw. |
| **Early- vs delayed-vasopressor timing** | **(b)** | first vasopressor `starttime` (C2 itemids) relative to hypotension onset / fluid. | CLASSIC/CLOVERS contrast = vasopressor-before-fluid-target vs fluid-first. Reuses C2 vasopressor timing. |
| **Fluid responsiveness / resuscitation target** | **(b)** | lactate clearance (50813 serial), MAP recovery, UO. | Secondary; all components present. |

**C3 verdict: buildable as-specified.** As the null cohort its job is specificity,
and the primitives (fluids, vitals, vasopressor timing) are the best-populated of
the three. Lowest phenotype risk.

---

## Cohort sizing / power

### Demo funnel (100 patients / 140 ICU stays) — **validates logic, not power**
Full machine-readable funnel in [`cohort_sizing_demo.csv`](cohort_sizing_demo.csv).
Re-run: `WMB_MIMIC4_DEMO_DIR=… python tte/sizing/funnel.py`.

| Cohort | Key eligibility steps (demo N) |
|---|---|
| **C1** | ICU stays 140 → meet AKI KDIGO≥1 (proxy baseline) **25** → acute RRT initiation **7** → AKI **with** RRT **3** |
| **C2** | 140 → suspected infection 133 → on vasopressor 52 → septic-shock proxy **52** → first-line **NE 23 / dopamine 2** (phenylephrine 25, epi 2) |
| **C3** | 140 → sepsis stays 52 → IV crystalloid 131 → computable 6 h volume **121** → 6 h ≥2 L **45** |

### Literature-anchored full-MIMIC estimate (the actual power answer)
MIMIC-IV v3.1 ≈ **94k ICU stays / 65k unique ICU patients / 364k hospitalized
patients** (Johnson 2023, *Sci Data*). Scaling the demo rates (with published
cohort priors, not naive linear scaling):

| Cohort | Expected eligible N (full MIMIC) | Power verdict (bootstrap CI, p<0.05) |
|---|---|---|
| **C1 AKI-RRT** | AKI in ICU ~30–50 % → ~30–45k AKI stays; **acute RRT ~3–5k** (≈3–6 % of ICU; cf. Johnson sepsis/RRT cohorts). After ESRD exclusion + assignable timing window: **~2–4k**. | **Adequately powered.** Even split into early/delayed arms (~1–2k each) supports binary-outcome detection with bootstrap CIs. ✅ |
| **C2 NE vs dopamine** | Septic shock on vasopressor ~12–18k; first-line **NE ~10–15k**, **dopamine ~150–500** (2/52 demo ≈ 4 %, and dopamine use has fallen further over MIMIC-IV's 2008–2022 span). | **Dopamine arm likely UNDERPOWERED / heavily confounded.** Modern practice abandoned dopamine first-line post-SOAP II; the few dopamine-first patients are a selected subgroup (era, arrhythmia, center). ⚠ **Spec risk.** |
| **C3 sepsis fluids** | Sepsis with early hypotension ~20–35k; with computable early-fluid + vasopressor timing **~15–25k**. | **Strongly powered** (it's the null cohort — large N also tightens the "no-effect" CI, which is exactly what a specificity check wants). ✅ |

### Power call-outs
1. **C2 is the at-risk cohort.** Not a phenotype gap — a *secular-trend* gap: the
   comparator (dopamine first-line) is nearly extinct. Options for the spec:
   (i) keep but **widen the era / accept a confounded, low-N dopamine arm and report
   it as exploratory**; (ii) **re-anchor C2 to the better-powered modern contrast**
   — *norepinephrine ± early vasopressin* (VASST/VANISH) or *NE vs epinephrine* —
   which preserves the "first-line vasopressor choice" question with thousands per
   arm; (iii) keep dopamine only as a **negative/secular-confounding probe**.
   **Recommendation: (ii)** as the primary C2, dopamine retained as a labeled
   exploratory arm.
2. **C1 and C3 are adequately-to-strongly powered** on the expected full-MIMIC N.
3. All N above are **estimates**; the empirical funnel is one `WMB_MIMIC4_DEMO_DIR`
   → full-MIMIC path swap away once the data is staged (§4 loader is size-agnostic).

---

## EHRSHOT note (real data, present)
EHRSHOT (3.4 GB, ~41 M rows, OMOP flat timeline) is available and the builder
smoke-tests against it. It is **outpatient-/longitudinal-heavy** and lacks ICU
granularity (no vasopressor infusion rate, no urine-output flowsheet, no
minute-level MAP). → **EHRSHOT cannot serve C1/C2/C3** (all ICU-physiology
cohorts). It remains valuable for longitudinal label tasks but is **out of scope
for these three TTE cohorts**; do not count it toward their power.

---

## Bottom line per cohort
- **C1 AKI-RRT** — *buildable as-specified* after additive `outputevents` wiring;
  flag baseline-creatinine surrogate in spec. **Powered.**
- **C2 NE vs dopamine** — *needs spec change*: wire vasopressor rate/weight +
  microbiology (mechanical), and **re-anchor the comparator** (dopamine arm
  underpowered/confounded). **At-risk.**
- **C3 sepsis fluids** — *buildable as-specified*; lowest risk, strongly powered;
  good null cohort.

Next concrete actions in [FINDINGS_TTE.md](FINDINGS_TTE.md §4).
