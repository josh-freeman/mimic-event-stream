# Analysis report — time-to-first-diagnosis Cox feasibility on the event stream

## Question
Can the role-tagged event stream support per-disease **time-to-onset** survival
modelling? Specifically: (1) how many distinct diseases exist in MIMIC vs EHRSHOT,
and how many are **dated**; (2) for common EHRSHOT diseases, does a Cox PH model
(age at entry + sex) **converge**, and what **concordance (C-index)** does it reach?

## Data
- **MIMIC-IV demo** (100 patients): 1472 distinct ICD diagnosis codes (740 ICD-9
  + 734 ICD-10). **0 are dated** — `diagnoses_icd` has no time column — so per-disease
  time-to-onset Cox is **not possible** from MIMIC diagnoses.
- **EHRSHOT** (1/10 sample, `patient_id % 10`, **674 patients**, M
  353/F 321):
  **4375 distinct condition codes, all dated**;
  **262** have ≥25 incident events (modelable).

## Method (EHRSHOT)
Entry t0 = patient's first non-`person` event. Disease event = first
`condition_occurrence` of that code **after** t0 (prevalent cases excluded);
censored at last event otherwise. Covariates: standardized age at entry + sex
(female). CoxPHFitter; convergence = fit with no warnings and finite params;
C-index reported in-sample and via 5-fold CV.

## Key findings
- **Convergence: 40/40 top diseases converged (100%).**
- **Discrimination: CV C-index median 0.582** (IQR
  0.532–0.637); in-sample median
  0.589 ≈ CV → negligible optimism with 2 covariates.
- **Best discriminated by age+sex alone:** Atrial fibrillation (C≈0.73), Hyperlipidemia
  (0.69), Congestive heart failure (0.69), Essential hypertension (0.67) — see figure.
- **Clinically coherent risk directions** (sanity check): age HR > 1 for every
  disease; sex HRs match epidemiology — UTI higher in women (HR≈1.8), atrial
  fibrillation lower in women (HR≈0.47).

## Interpretation / decision
The **dated** EHRSHOT stream supports survival modelling out of the box; MIMIC's
**untimestamped** diagnoses cannot without onset imputation. C≈0.58 with only
age+sex is a **floor**, not a ceiling — the natural next experiment is to add
stream-derived covariates (prior conditions, recent labs, medication exposure)
under the leakage guard and measure the lift. This is direct evidence for either
(a) prioritising EHRSHOT for time-to-event work, or (b) building a diagnosis-time
imputation for MIMIC.

## Caveats
- 1/10 EHRSHOT sample (674 patients); directional, not full-cohort.
- In-sample ≈ CV here, but there is no external/temporal hold-out.
- t0 = first recorded event is a proxy for true study entry; OMOP date-only
  timestamps (noon-anchored) coarsen short durations.
- SNOMED granularity overlaps (e.g. "Type 2 diabetes" vs "…without complication"
  appear as separate diseases); ancestor roll-up not applied.
- Covariate set is intentionally minimal (feasibility, not a risk model).
