# mimic-event-stream

Convert per-table clinical records into **one causally-ordered, role-tagged event
stream** per patient (`condition` / `action` / `label`) for the Abugoot
biomedical world model. Supports **MIMIC-IV** and **EHRSHOT** (OMOP) under one
`Event` model and leakage guard.

**Start here: [`APPROACH.md`](APPROACH.md)** — the design, algorithmic choices,
failure modes found, and the open questions. For a from-scratch orientation +
glossary, see [`ORIENTATION.md`](ORIENTATION.md).

- Rule spec: [`stream_builder/decision_rules.md`](stream_builder/decision_rules.md)
- Empirical findings + demo example timelines:
  [`stream_builder/FINDINGS.md`](stream_builder/FINDINGS.md)
- Tests: invariant suite + oracle units under [`tests/`](tests/)
  (currently **71 passed / 1 skipped**).

Designed empirically (try → inspect → find failures → test → redesign) on the
open-access **MIMIC-IV demo** (100 patients), then extended to EHRSHOT. This repo
contains **code, aggregate stats, and small open-access demo examples only — no
raw patient rows.**

## Quick start

```bash
pip install pandas pyarrow pytest
export WMB_MIMIC4_DEMO_DIR=/path/to/mimic-iv-clinical-database-demo
python -m stream_builder --n 10 --max-events 40
WMB_REQUIRE_DEMO=1 pytest tests/ -q
```
