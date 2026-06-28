# TTE / Counterfactual Eval — concrete next steps

Working notes turning the **TTE / COUNTERFACTUAL EVAL** swimlane (the Gantt) into
actionable work. Grounds the plan's §4.1 sketch (cohorts C1–C3 + grading) in the
target-trial-emulation methodology (Hernán & Robins, *Am J Epidemiol* 2016) and in
the current state of this repo.

> **Where this repo sits.** `stream_builder/` produces the role-tagged, causally
> ordered event stream (`condition` / `action` / `label`) — the **substrate** the
> TTE eval runs on. There is **no TTE code yet**. The Gantt is a *new layer* on top
> of the stream. Most of the near-term work is **specification + alignment +
> scaffolding**, not cohort-building — exactly the plan's "Phase 0 is alignment, not
> execution."

The Gantt's shape matters: the milestone **"TTE SPECS LOCKED · harness API agreed ·
FT baseline"** gates everything. The three cohort bars cannot start until specs are
locked, and they then run **in parallel** (shared infra, three configs). So the work
is front-loaded onto alignment and the milestone.

---

## 0. Gating prerequisites (start immediately — these have lead time)

These are not on the Gantt but block every bar after the first.

- **Full MIMIC-IV access.** Everything here runs on the open-access **demo (100
  patients)** today. No TTE cohort is powered at that scale (the plan itself flags
  "sample sizes will be modest" even on full MIMIC). Confirm who holds credentialed
  PhysioNet access (CITI training + DUA); provision full MIMIC-IV. **This is the
  single biggest blocker and has multi-day-to-week lead time** — kick it off now.
- **Derived-phenotype inventory.** TTE needs clinical primitives the stream does not
  yet compute: KDIGO **AKI staging** (C1), **Sepsis-3** identification (C2/C3),
  **RRT initiation** events, **vasopressor dosing in norepinephrine-equivalents**
  (C2), **cumulative fluid volume** + timing (C3). Some are already `action`/
  `condition` events; some are derived phenotypes needing a new layer. Inventory
  what exists vs. what must be built, per cohort.

---

## 1. Clinical alignment — finalize C1–C3 specs + grading  *(the active bar)*

Deliverable: **one locked target-trial protocol per cohort** — the 7 Hernán-&-Robins
components — plus the grading rules. This is what gets signed off at the milestone.

For **each** of C1/C2/C3, fill the protocol table:

| Component | What to specify | Cohort-specific notes |
|---|---|---|
| **Eligibility** | Conditions true *at baseline only* (never post-baseline events — immortal-time bias) | C1: AKI stage 2/3 (KDIGO), ICU, no prior RRT. C2: septic shock (Sepsis-3 + vasopressor need). C3: early sepsis-induced hypotension. |
| **Treatment strategies** (2 arms) | The contrast, with explicit thresholds | C1: **early vs delayed** RRT (define "early" = within *N* h of a stage/threshold crossing; "delayed" = until conventional indication). C2: **norepinephrine-first vs dopamine-first**. C3: **restrictive-fluid + early-vasopressor vs liberal-fluid + delayed-vasopressor** (volumes/times matching CLOVERS/CLASSIC). |
| **Time zero** | When eligibility is *first* met = baseline, aligned with assignment | The crux for the "timing" cohorts. C1 time-zero = first qualification (e.g. reaches the conventional-indication threshold), not ICU admit. Misalignment → immortal-time bias. |
| **Grace period** | Window in which data is consistent with >1 strategy | C1 and C3 need one (can't start RRT / restrict fluids at the literal instant). Pick the length; adopt **clone-censor-weight** (H&R: clone the patient into both arms, censor when data diverges from the assigned strategy, IPW-correct). |
| **Assignment / confounding** | Baseline confounders to adjust for; time-varying confounders for per-protocol | **Where clinical input matters most.** Per-protocol over sustained strategies → g-methods / IPW (H&R). |
| **Outcome** | Primary endpoint matching the RCT | Mortality (28-/90-day per anchor). Prefer **death** (independently ascertained) to dodge differential ascertainment. |
| **Causal contrast + analysis** | Effect + estimator | Grace-period cloning ⇒ **per-protocol** effect (ITT not emulable, per H&R); IPW-adjusted survival; **bootstrap over patients** for CIs. |

**Grading rules to lock** (from plan §4.1):
- **C1/C2 (directional / sensitivity):** pass if the effect estimate matches the RCT
  direction at p<0.05 (bootstrap). Tiers: (1) direction, (2) point estimate within
  **±50%** of the RCT effect, (3) **CI overlap** with the RCT CI.
- **C3 (null / specificity):** pass if **no** significant effect in either direction;
  **fails if it confidently predicts a large effect** (sicker patients get more fluid
  → confounding makes restriction *look* beneficial; this tests hallucinated effects).
- Pin the exact mechanics: what statistic *is* "the model's effect estimate",
  `n_bootstrap`, resampling unit, significance threshold.

**Action:** draft the three protocol tables + grading spec → **clinical review
meeting** → revise → sign-off. The plan is explicit that cohorts/eligibility/grading
"should be reviewed and shaped by the clinical team before anything is finalized."

---

## 2. Milestone — TTE SPECS LOCKED · harness API agreed · FT baseline  *(gate)*

Three independent deliverables must all land:

1. **TTE specs locked** — the C1–C3 protocol tables + grading rules, signed off
   (output of bar 1).
2. **Harness API agreed** — resolve the plan's open question (§7): *does the harness
   expose one `get_patient_state(t, modalities=[...])` call, or per-modality
   endpoints?* Align with Sean / Srini / Aniruddh. For TTE the harness must support:
   (i) present `history≤t` to the model, (ii) **teacher-force a held-out
   intervention** (the counterfactual arm's actions), (iii) read out the predicted
   outcome / condition trajectory. Write the API contract (signatures + I/O schema) —
   this is the seam between *this repo's* event stream and the model harness, and
   what bar 6 calls.
3. **FT baseline** — the text-first fine-tuned model on MIMIC-IV (plan §5, "run the
   text-first baseline end-to-end"), runnable and roll-out-able over the stream. This
   is the model under test. *(Gantt label is truncated as "FT b…" — confirm this is
   "FT baseline" and not something else.)*

---

## 3–5. C1 / C2 / C3 cohort builds  *(~2–4 weeks each, run in parallel)*

They share infrastructure → **build the scaffolding once, instantiate three configs.**
Build the shared pieces at/just after the milestone, then per cohort:

1. **Phenotyping** over full MIMIC-IV — eligibility computation (AKI staging /
   Sepsis-3) reading `build_stream` output.
2. **Time-zero + grace-period clone-censor** machinery.
3. **Strategy classification** from the event stream (which arm each patient's data
   is consistent with).
4. **Confounder extraction** — baseline (+ time-varying for per-protocol).
5. **Emit the cohort dataset** — per patient `{eligible, arm, time_zero, baseline
   covariates, outcome, censoring}`. This is the ground truth the model is graded on.
6. **Validate the cohort against the RCT *before* the model touches it** — compute the
   *observational* TTE effect (IPW / g-formula) and confirm it roughly reproduces the
   RCT anchor. **If the emulation doesn't reproduce the RCT, the benchmark is broken
   regardless of the model.**
7. **Negative-control checks** (H&R) — negative-control outcomes/exposures + the
   "reversed strategies" sanity check to surface residual confounding. **Weight this
   heaviest for C3**, where the confounding direction is known and predictable.

---

## 6. Counterfactual rollout eval on C1–C3  *(final bar)*

Run the (locked) model through the (agreed) harness on each (locked) cohort:

1. **Rollout driver** — for each eligible patient, teacher-force the counterfactual
   arm's actions; read out the predicted outcome.
2. **Aggregate** to a model-derived effect estimate per cohort, mirroring the TTE
   analysis used on the ground truth.
3. **Apply grading** → per-cohort pass/fail, plus the 3 magnitude tiers for C1/C2 and
   the null-pass for C3.
4. **Benchmark report** — the sensitivity (C1/C2) + specificity (C3) table, with the
   known-limitations section (single-center, modest n, no-unmeasured-confounders;
   a *necessary floor*, not proof of causal validity).

---

## What is immediately actionable *in this repo*

Before full MIMIC-IV lands, the lockable/scaffoldable pieces:

1. **Cohort protocol specs** — the three protocol tables above as committed,
   reviewable docs (the artifacts the milestone locks).
2. **Harness API contract** — the function signatures + I/O schema (deliverable #2),
   independent of the model.
3. **Phenotyping + cohort-builder skeleton** — a `tte/` package that consumes
   `build_stream` output, with the shared time-zero / clone-censor / grading harness
   stubbed and unit-tested on the demo (oracle tests, same discipline as
   `stream_builder/`), ready to point at full MIMIC-IV.

## Critical-path summary

`full-MIMIC access` + `clinical sign-off on specs` → **milestone** → parallel cohort
builds (each self-validated against its RCT) → rollout eval + report. The two things
to start **today** are the **PhysioNet access request** and the **draft protocol
tables for the clinical review** — everything downstream waits on them.
