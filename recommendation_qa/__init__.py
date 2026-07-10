"""Target Trial Emulation (TTE) cohort layer on top of the event stream.

Cohorts:
  C1 — AKI RRT initiation timing (KDIGO; anchors STARRT-AKI, AKIKI)
  C2 — first-line vasopressor NE vs dopamine in septic shock (SOAP II, VASST)
  C3 — sepsis fluid strategy, null/specificity cohort (CLOVERS, CLASSIC)

This package holds eligibility/time-zero logic as pure, sourced, unit-tested
functions. See tte/PHENOTYPE_INVENTORY.md for the data grounding.
"""
