# Descriptive statistics — MIMIC-IV vs EHRSHOT (role-tagged event stream)

Aggregate-only profile of the two data sources **as represented in our event
stream** (computed through `build_stream` / `build_ehrshot_stream`, so role/visit
counts match the pipeline exactly). No raw patient rows appear here.

Reproduce:
```bash
WMB_MIMIC4_DEMO_DIR=/path/to/mimic4_demo \
EHRSHOT_CSV=/path/to/EHRSHOT_ASSETS/data/ehrshot.csv EHRSHOT_SAMPLE_K=5 \
STATS_JSON=stats.json python -m stream_builder.descriptive_stats
python -m stream_builder.plot_stats stats.json figures   # -> figures/*.pdf,*.png
```

- **MIMIC-IV demo**: full open-access cohort (100 patients).
- **EHRSHOT**: a deterministic `patient_id % 5 == 0` sample (**1,349 patients**,
  ~7.6M events) drawn in one streaming pass over the 41M-row table (EHRSHOT is
  access-controlled). A 1/5 sample — directional, not the full 6.7k cohort.

## Side-by-side

| Metric | MIMIC-IV demo (100 pts) | EHRSHOT (1,349-pt sample) |
|---|---|---|
| total events | 692,603 | 7,593,024 |
| events / patient (median, mean) | 3,081 · 6,926 | 2,191 · 5,629 |
| events / patient (range) | 406 – 35,762 | 1 – 192,819 |
| **visits / patient (median, mean)** | **1 · 2.8** | **37 · 97.0** |
| visits / patient (max) | 20 | 1,437 |
| events / visit (overall) | 2,519 | 58 |
| **single-visit patients** | **52%** | **5%** |
| share of events from multi-visit patients | 70% | 100% |
| events / patient — single-visit | 3,966 | 229 |
| events / patient — multi-visit | 10,132 | 5,924 |
| role: **condition** | 62.6% | 86.1% |
| role: **action** | 36.7% | 10.6% |
| role: **label** | 0.7% | 3.4% |
| labels / patient (median, mean) | 25 · 49.6 | 63 · 190.2 |
| **timeline span / patient (median)** | **64 days** | **2,260 days (~6.2 yr)** |
| timeline span / patient (max) | 3,533 days | 13,964 days (~38 yr) |
| label vocab / source | `diagnoses_icd` 4,506 · `drgcodes` 454; ICD-9 2,193 / ICD-10 2,313 | SNOMED 249,564 · LOINC 6,791 · ICD-O3 169 |
| what a "visit" *is* | a hospital **admission** (`hadm_id`) | an OMOP **visit** (mostly *outpatient* encounter) |

## Figures (`figures/`, PDF + 300-dpi PNG)

- `fig_visits_ecdf` — visits/patient ECDF (log x), MIMIC vs EHRSHOT (dashed = medians).
- `fig_span_ecdf` — timeline-span/patient ECDF (log x, days).
- `fig_role_mix` — role composition (% of events), grouped bars.

## Top labels (most frequent, with resolved names)

**MIMIC-IV** (ICD discharge diagnoses): Unspecified essential hypertension ·
Hyperlipidemia, unspecified · Acute kidney failure, unspecified · Hypothyroidism ·
Obesity · Anemia · Long-term use of insulin · UTI · Personal history of nicotine
dependence.

**EHRSHOT** (OMOP `condition_occurrence` + `observation`→label; names resolved from
SNOMED CT / LOINC):

| code | name | n |
|---|---|---|
| LOINC/29742-4 | Date last dose | 6,791 |
| SNOMED/59621000 | Essential hypertension | 6,118 |
| SNOMED/55822004 | Hyperlipidemia | 3,709 |
| SNOMED/737296002 | Transplanted lung present | 3,081 |
| SNOMED/313436004 | Type 2 diabetes mellitus without complication | 2,714 |
| SNOMED/737295003 | Transplanted kidney present | 2,399 |
| SNOMED/46177005 | End-stage renal disease | 2,305 |
| SNOMED/49436004 | Atrial fibrillation | 2,050 |
| SNOMED/82423001 | Chronic pain | 1,751 |
| SNOMED/93796005 | Primary malignant neoplasm of female breast | 1,683 |

## What this says (MIMIC vs EHRSHOT)

1. **EHRSHOT is longitudinal; MIMIC is episodic.** Median patient timeline:
   ~6.2 years (EHRSHOT) vs ~2 months (MIMIC demo). EHRSHOT patients have a median
   of 37 visits; MIMIC patients a median of 1 admission. This is the defining
   difference — and it is exactly why "does visit 3 see visits 1–2?" matters far
   more for EHRSHOT: the cross-visit history *is* the signal there.

2. **"Visit" is not the same unit.** A MIMIC visit is a dense inpatient admission
   (~2,500 events); an EHRSHOT visit is a sparse encounter (~58 events). Compare
   the datasets **per patient**, not per visit. (EHRSHOT `visit_id` includes
   outpatient encounters, so "visit 3" there is typically an early clinic visit.)

3. **Role mix reflects the setting.** MIMIC is intervention-heavy (37% action —
   ICU drips, vent settings, procedures) and label-sparse (0.7%). EHRSHOT is
   measurement-heavy (86% condition) with ~5× the label fraction (3.4%): years of
   outpatient diagnoses accumulate, with far fewer dense interventions.

4. **Vocabularies differ — a shared model needs harmonization.** MIMIC labels are
   ICD-9/ICD-10 discharge codes (+ DRG), a near-even 9/10 split (the demo spans the
   2015 transition). EHRSHOT labels are SNOMED-coded conditions (+ LOINC-coded
   `observation` inferences). One model over both needs a MIMIC↔OMOP crosswalk.

5. **The EHRSHOT cohort signature is transplant + oncology + cardiometabolic.** The
   top labels include *Transplanted lung present*, *Transplanted kidney present*,
   *End-stage renal disease*, and *breast cancer* alongside hypertension /
   hyperlipidemia / T2DM / AFib — a referral-center longitudinal population, very
   different from MIMIC's ICU-admission mix. Note the #1 "label", LOINC *Date last
   dose*, is an `observation`-domain item (medication metadata) routed to label by
   value-presence — evidence for the open "context role" question, not a diagnosis.

6. **Multi-visit dominance.** 95% of EHRSHOT patients are multi-visit (100% of
   events) vs MIMIC's roughly even 52/48 split. Longitudinal capacity is essential
   for EHRSHOT; optional for the MIMIC demo.

> Caveats: EHRSHOT figures are a 1/5 sample (1,349 patients) — directionally
> robust, not exact-cohort. MIMIC numbers are the full 100-patient *demo*, which
> is ICU-enriched and not representative of full MIMIC-IV. Both are counts over
> the stream *after* routing/dedup (e.g. chart↔lab echoes already removed).
