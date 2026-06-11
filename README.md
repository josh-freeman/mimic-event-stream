# mimic-event-stream

Convert MIMIC per-table records into **one causally-ordered, role-tagged event
stream** per patient (`condition` / `action` / `label`) for the Abugoot
biomedical world model.

**Start here: [`APPROACH.md`](APPROACH.md)** — the design, algorithmic choices,
failure modes found, and the open questions for clinicians.

- Rule spec: [`stream_builder/decision_rules.md`](stream_builder/decision_rules.md)
- Empirical findings + demo example timelines:
  [`stream_builder/FINDINGS.md`](stream_builder/FINDINGS.md)
- Invariant / tag-enforcement tests: [`tests/test_stream_invariants.py`](tests/test_stream_invariants.py)

Designed empirically (try → inspect → find failures → test → redesign) on the
open-access **MIMIC-IV demo** (100 patients). This repo contains **code,
aggregate stats, and small open-access demo examples only — no credentialed
patient data.**

## Quick start

```bash
pip install pandas pyarrow pytest
export WMB_MIMIC4_DEMO_DIR=/path/to/mimic-iv-clinical-database-demo
python -m stream_builder --n 10 --max-events 40
pytest tests/ -q
```
