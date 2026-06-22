# Figure catalog

## fig_cox_cindex (.pdf/.png)
- **Purpose:** show that time-to-first-diagnosis Cox models on the dated EHRSHOT
  stream converge and achieve above-chance discrimination with only age+sex.
- **Data source:** EHRSHOT 1/10 sample (674 patients); 5-fold CV C-index per disease.
- **Plotted:** horizontal bars = CV C-index for the top-15 diseases (by CV C-index);
  dashed line = 0.5 (no-skill); event count in parentheses.
- **Key observation:** all bars exceed 0.5; atrial fibrillation ~0.73; the
  cardiometabolic cluster (hyperlipidemia, CHF, hypertension) leads.
- **Interpretation:** (1) the dated stream is modellable; (2) age+sex is a weak but
  real signal — a floor for richer stream-derived covariates; (3) MIMIC cannot
  produce this figure at all (no diagnosis dates).
- **Caveats:** 1/10 sample; minimal covariates; SNOMED granularity overlaps.
