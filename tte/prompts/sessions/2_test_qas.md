# Session 2 — Bulk test-recommendation QAs (observed)

Prerequisite: Session 1 (the action-QA generator + parquet). This reuses its
machinery for the **diagnostic-test** version. Repo `~/mimic-event-stream`, branch.

**Task.** Same deterministic MCQ format as Session 1, but the decision is which
**diagnostic test / lab to order next**, not which action:
`Given [history ≤ t₀], which test would you order next?` Options are tests/labs;
the null option `No test indicated now` is **always last**.

**Ground truth = observed:** correct answer = the **next lab/measurement actually
resulted** after t₀ (in stream terms, the next `condition` event), mapped to its
option. Distractors = other plausible tests not ordered (deterministic, seeded).

**Same conventions as Session 1:** spell roles as `[Action]`/`[Condition]`/`[Label]`
in the vignette, be verbose (name, value+unit, time), graded triple from data (no
LLM), content-hashed `qa_id`.

**Datasets.** MIMIC-IV full (`~/data/mimic4_full`) + demo. **EHRSHOT included here**
(unlike Session 1's actions): test-ordering over overlapping labs/diagnoses works on
EHRSHOT's outpatient timelines — tag those items `dataset=ehrshot` as an
out-of-distribution generalization set.

**Deliverables.**
1. `tte/data/test_qas_full.parquet` (full MIMIC-IV + EHRSHOT; licensed → gitignored).
2. `tte/data/test_qas_demo.parquet` (demo; **shareable**).
3. Answer-class distribution + majority-baseline accuracy per dataset (aggregate CSV).
4. Oracle tests + demo smoke.

Follow `tte/prompts/CONVENTIONS.md`.
