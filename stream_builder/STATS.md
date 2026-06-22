# Descriptive statistics — MIMIC-IV vs EHRSHOT (role-tagged event stream)

Aggregate-only profile of the two data sources **as represented in our event
stream** (computed through `build_stream` / `build_ehrshot_stream`, so role/visit
counts match the pipeline exactly). No raw patient rows appear here.

Reproduce:
```bash
WMB_MIMIC4_DEMO_DIR=/path/to/mimic4_demo \
EHRSHOT_CSV=/path/to/EHRSHOT_ASSETS/data/ehrshot.csv EHRSHOT_SAMPLE_K=25 \
python -m stream_builder.descriptive_stats
```

- **MIMIC-IV demo**: full open-access cohort (100 patients).
- **EHRSHOT**: a deterministic `patient_id % 25 == 0` sample (**270 patients**)
  drawn in one streaming pass over the 41M-row table (EHRSHOT is access-controlled
  and too large to profile whole here). Sample, not the full 6.7k cohort.

## Side-by-side

| Metric | MIMIC-IV demo (100 pts) | EHRSHOT (270-pt sample) |
|---|---|---|
| total events | 692,603 | 1,540,432 |
| events / patient (median, mean) | 3,081 · 6,926 | 2,057 · 5,705 |
| events / patient (range) | 406 – 35,762 | 2 – 60,751 |
| **visits / patient (median, mean)** | **1 · 2.8** | **37 · 106.5** |
| visits / patient (max) | 20 | 1,437 |
| events / visit (overall) | 2,519 | 54 |
| **single-visit patients** | **52%** | **4%** |
| share of events from multi-visit patients | 70% | 100% |
| events / patient — single-visit | 3,966 | 304 |
| events / patient — multi-visit | 10,132 | 5,935 |
| role: **condition** | 62.6% | 85.5% |
| role: **action** | 36.7% | 10.8% |
| role: **label** | 0.7% | 3.7% |
| labels / patient (median, mean) | 25 · 49.6 | 61 · 209.8 |
| **timeline span / patient (median)** | **64 days** | **2,545 days (~7 yr)** |
| timeline span / patient (max) | 3,533 days | 13,903 days (~38 yr) |
| label vocab / source | `diagnoses_icd` 4,506 · `drgcodes` 454; ICD-9 2,193 / ICD-10 2,313 | SNOMED 54,844 · LOINC 1,749 · ICD-O3 41 |
| what a "visit" *is* | a hospital **admission** (`hadm_id`) | an OMOP **visit** (mostly *outpatient* encounter) |

## What this says (MIMIC vs EHRSHOT)

1. **EHRSHOT is longitudinal; MIMIC is episodic.** Median patient timeline:
   ~7 years (EHRSHOT) vs ~2 months (MIMIC demo). EHRSHOT patients have a median
   of 37 visits; MIMIC patients a median of 1 admission. This is the defining
   difference — and it is exactly why "does visit 3 see visits 1–2?" matters far
   more for EHRSHOT: the cross-visit history *is* the signal there.

2. **"Visit" is not the same unit.** A MIMIC visit is a dense inpatient admission
   (~2,500 events); an EHRSHOT visit is a sparse encounter (~54 events). Compare
   the datasets **per patient**, not per visit. (EHRSHOT `visit_id` includes
   outpatient encounters, so "visit 3" there is typically an early clinic visit,
   not an admission.)

3. **Role mix reflects the setting.** MIMIC is intervention-heavy (37% action —
   ICU drips, vent settings, procedures) and label-sparse (0.7%). EHRSHOT is
   measurement-heavy (85% condition) with ~5× the label fraction (3.7%): years of
   outpatient diagnoses accumulate, with far fewer dense interventions.

4. **Vocabularies differ — a shared model needs harmonization.** MIMIC labels are
   ICD-9/ICD-10 discharge codes (+ DRG), a near-even 9/10 split (the demo spans
   the 2015 transition). EHRSHOT labels are SNOMED-coded conditions (plus
   LOINC-coded `observation` inferences — e.g. cytology/pathology findings routed
   to label). One model over both datasets requires a MIMIC↔OMOP crosswalk
   (the open vocabulary-harmonization decision).

5. **Multi-visit dominance.** 96% of EHRSHOT patients are multi-visit (100% of
   events) vs MIMIC's roughly even 52/48 single/multi split. Longitudinal
   capacity is essential for EHRSHOT; optional for the MIMIC demo.

> Caveats: EHRSHOT figures are a 1/25 sample (270 patients) — directionally
> robust, not exact-cohort. MIMIC numbers are the full 100-patient *demo*, which
> is ICU-enriched and not representative of full MIMIC-IV. Both are counts over
> the stream *after* routing/dedup (e.g. chart↔lab echoes already removed).
