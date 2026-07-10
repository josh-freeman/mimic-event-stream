# Session 3 — Multi-turn QAs

Prerequisite: Sessions 1–2 (single-turn action/test QA generators + parquet). Repo
`~/mimic-event-stream`, branch.

**Task.** Extend the single-turn MCQs to **multi-turn chains** within one patient.
Take a patient stream with several sequential action decision points
t₀ < t₁ < t₂ …; build a conversation where:
- Turn 1: given history ≤ t₀, ask for the next action (correct = observed action at t₀).
- Turn 2: **reveal** the turn-1 action, advance history to ≤ t₁, ask for the next
  action (correct = observed action at t₁).
- …and so on for the chain.

Each turn is a graded MCQ in the same format as Session 1 (`[Action]`/`[Condition]`/
`[Label]` labels, verbose, null option last, observed ground truth, deterministic).
The chain tests whether a model stays coherent as the timeline progresses.

**Design notes.**
- Grade each turn independently AND report whole-chain accuracy (all turns correct).
- Keep the leakage guard: at turn k, history is strictly ≤ tₖ; nothing from later
  turns leaks in.
- Content-hash the chain id; each turn keeps its own `qa_id` plus a `chain_id` +
  `turn_index`.
- Cap chain length (e.g. 2–5 turns) and record the distribution.

**Deliverables.**
1. `tte/data/multiturn_qas_full.parquet` (full MIMIC-IV; licensed → gitignored).
2. `tte/data/multiturn_qas_demo.parquet` (demo; **shareable**).
3. Chain-length distribution + per-turn and whole-chain majority baselines
   (aggregate CSV).
4. Oracle tests (a hand-built 3-action stream → a 2-turn chain with known answers)
   + demo smoke.

Follow `tte/prompts/CONVENTIONS.md`.
