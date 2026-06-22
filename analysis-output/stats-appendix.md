# Stats appendix — Cox feasibility

## Cohort
- EHRSHOT 1/10 sample: **674 patients**; gender codes {'Gender/M': 353, 'Gender/F': 321}.
- Diseases: 4375 distinct dated condition codes;
  262 with ≥25 incident events.
- Models attempted (top 40 by incident events); converged: 40.

## Estimator & protocol
- `lifelines.CoxPHFitter` (penalizer 0.0 for the reported fit; 0.1 inside the
  5-fold CV for numerical stability). Covariates: age at entry (z-scored) + sex
  (female=1). Convergence treats any lifelines convergence warning or non-finite
  coefficient as failure (`warnings.simplefilter("error")`).
- Time scale: years from t0. Event: first incident diagnosis; else right-censored
  at last event. Prevalent-at-entry patients excluded per disease.

## Summary
- CV C-index: median **0.582**, IQR
  [0.532, 0.637].
- In-sample C-index median: 0.589.

## Per-disease results (all 40 attempted, sorted by CV C-index)
| disease | code | n at risk | events | converged | C (in-sample) | C (5-fold CV) | HR age (+1 SD) | HR sex (F) |
|---|---|---|---|---|---|---|---|---|
| Atrial fibrillation | `SNOMED/49436004` | 667 | 98 | yes | 0.728 | 0.728 | 2.37 | 0.47 |
| Hyperlipidemia | `SNOMED/55822004` | 659 | 220 | yes | 0.691 | 0.691 | 2.0 | 0.82 |
| Congestive heart failure | `SNOMED/42343007` | 666 | 103 | yes | 0.679 | 0.69 | 2.08 | 0.64 |
| Essential hypertension | `SNOMED/59621000` | 651 | 274 | yes | 0.672 | 0.668 | 1.87 | 0.86 |
| Pleural effusion | `SNOMED/60046008` | 666 | 118 | yes | 0.663 | 0.661 | 1.77 | 0.65 |
| Abnormal ECG | `SNOMED/102594003` | 660 | 129 | yes | 0.66 | 0.656 | 1.77 | 0.88 |
| Acute renal failure syndrome | `SNOMED/14669001` | 666 | 110 | yes | 0.665 | 0.655 | 1.6 | 0.53 |
| Acute posthaemorrhagic anaemia | `SNOMED/267530009` | 668 | 82 | yes | 0.648 | 0.649 | 1.7 | 1.12 |
| Urinary tract infection | `SNOMED/68566005` | 666 | 79 | yes | 0.647 | 0.643 | 1.62 | 1.8 |
| Type 2 diabetes | `SNOMED/44054006` | 666 | 88 | yes | 0.644 | 0.642 | 1.55 | 1.0 |
| Hyponatraemia | `SNOMED/267447008` | 668 | 82 | yes | 0.645 | 0.635 | 1.74 | 1.04 |
| Obstructive sleep apnoea | `SNOMED/78275009` | 667 | 88 | yes | 0.627 | 0.629 | 1.2 | 0.53 |
| Atelectasis | `SNOMED/46621007` | 667 | 80 | yes | 0.622 | 0.626 | 1.23 | 0.48 |
| Type 2 diabetes mellitus without complication | `SNOMED/313436004` | 663 | 131 | yes | 0.629 | 0.623 | 1.49 | 0.85 |
| Malaise | `SNOMED/367391008` | 668 | 87 | yes | 0.636 | 0.623 | 1.58 | 0.89 |
| SNOMED/271737000 | `SNOMED/271737000` | 666 | 127 | yes | 0.617 | 0.607 | 1.47 | 0.96 |
| SNOMED/19829001 | `SNOMED/19829001` | 666 | 86 | yes | 0.613 | 0.605 | 1.45 | 0.7 |
| SNOMED/267036007 | `SNOMED/267036007` | 664 | 144 | yes | 0.609 | 0.6 | 1.46 | 0.79 |
| SNOMED/25064002 | `SNOMED/25064002` | 664 | 82 | yes | 0.587 | 0.589 | 0.88 | 1.8 |
| SNOMED/698247007 | `SNOMED/698247007` | 665 | 93 | yes | 0.591 | 0.588 | 1.36 | 0.81 |
| SNOMED/266435005 | `SNOMED/266435005` | 667 | 106 | yes | 0.601 | 0.576 | 1.31 | 1.52 |
| SNOMED/386661006 | `SNOMED/386661006` | 666 | 102 | yes | 0.577 | 0.572 | 1.06 | 0.73 |
| SNOMED/274710003 | `SNOMED/274710003` | 667 | 107 | yes | 0.584 | 0.569 | 1.31 | 0.75 |
| SNOMED/62315008 | `SNOMED/62315008` | 665 | 87 | yes | 0.583 | 0.554 | 1.23 | 0.81 |
| SNOMED/422587007 | `SNOMED/422587007` | 667 | 87 | yes | 0.548 | 0.552 | 1.13 | 1.35 |
| SNOMED/39104002 | `SNOMED/39104002` | 667 | 139 | yes | 0.547 | 0.545 | 0.89 | 1.42 |
| SNOMED/14760008 | `SNOMED/14760008` | 668 | 121 | yes | 0.55 | 0.54 | 1.2 | 0.9 |
| SNOMED/267038008 | `SNOMED/267038008` | 663 | 76 | yes | 0.577 | 0.538 | 1.27 | 0.78 |
| SNOMED/16932000 | `SNOMED/16932000` | 667 | 95 | yes | 0.547 | 0.533 | 0.86 | 1.12 |
| Chronic pain | `SNOMED/82423001` | 667 | 115 | yes | 0.573 | 0.533 | 1.23 | 0.99 |
| SNOMED/35489007 | `SNOMED/35489007` | 666 | 113 | yes | 0.533 | 0.532 | 1.06 | 1.32 |
| SNOMED/29857009 | `SNOMED/29857009` | 656 | 154 | yes | 0.545 | 0.53 | 1.16 | 1.17 |
| SNOMED/128926000 | `SNOMED/128926000` | 666 | 78 | yes | 0.536 | 0.527 | 1.09 | 0.92 |
| SNOMED/279039007 | `SNOMED/279039007` | 665 | 77 | yes | 0.567 | 0.516 | 1.26 | 1.09 |
| SNOMED/49727002 | `SNOMED/49727002` | 664 | 112 | yes | 0.538 | 0.514 | 1.04 | 0.8 |
| SNOMED/36923009 | `SNOMED/36923009` | 668 | 78 | yes | 0.529 | 0.498 | 0.92 | 1.57 |
| SNOMED/19585003 | `SNOMED/19585003` | 668 | 111 | yes | 0.527 | 0.484 | 0.92 | 0.89 |
| SNOMED/197480006 | `SNOMED/197480006` | 668 | 85 | yes | 0.544 | 0.478 | 1.03 | 1.44 |
| SNOMED/21522001 | `SNOMED/21522001` | 667 | 109 | yes | 0.538 | 0.454 | 1.06 | 1.36 |
| SNOMED/414916001 | `SNOMED/414916001` | 668 | 108 | yes | 0.492 | 0.443 | 0.99 | 1.02 |

## Blockers / limitations
- No temporal/external validation split; CV only.
- Sample = 1/10 of EHRSHOT; rare diseases (<25 events) not modelled.
- HRs are associational under a minimal model; not causal, not adjusted for confounders.
- MIMIC excluded from modelling by construction (0 dated diagnoses).
