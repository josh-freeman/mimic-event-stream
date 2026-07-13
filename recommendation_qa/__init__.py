"""Clinical-cohort eligibility layer for the recommendation-QA benchmark.

Defines guideline-grounded eligibility and time-zero (t0) logic for three ICU
decision cohorts. Cohort definitions borrow target-trial-style eligibility from
the named trials/guidelines below; the benchmark itself tests next-test /
next-action *recommendation*, not survival (time-to-event) or causal-effect
estimation.

Cohorts:
  C1 — AKI RRT initiation timing (KDIGO; anchors STARRT-AKI, AKIKI)
  C2 — first-line vasopressor NE vs dopamine in septic shock (SOAP II, VASST)
  C3 — sepsis fluid strategy, null/specificity cohort (CLOVERS, CLASSIC)

This package holds eligibility/time-zero logic as pure, sourced, unit-tested
functions that feed the recommendation QAs. See
recommendation_qa/PHENOTYPE_INVENTORY.md for the data grounding.
"""
