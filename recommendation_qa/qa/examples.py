"""Build a small set of deterministic C1 recommendation-QA examples.

Run: `python -m recommendation_qa.qa.examples`  ->  writes recommendation_qa/qa/examples_c1.jsonl
Hand-built synthetic cases (no patient data); covers every recommendation class.
Deterministic: re-running reproduces the file byte-for-byte.
"""
from __future__ import annotations

import json
from pathlib import Path

from .recommendation_qa import C1Case, build_c1_recommendation_qa

# (label, case) — one per recommendation class + the both-axes staging case.
EXAMPLE_CASES: list[tuple[str, C1Case]] = [
    ("eligible + urgent indication (hyperkalaemia) -> initiate",
     C1Case("ex_initiate_k", baseline_scr=1.0, peak_scr=2.4, max_rise_48h=1.4, potassium=6.6)),
    ("eligible + severe acidaemia -> initiate",
     C1Case("ex_initiate_ph", baseline_scr=1.1, peak_scr=2.6, max_rise_48h=1.5, ph=7.15)),
    ("eligible, no conventional indication -> defer",
     C1Case("ex_defer", baseline_scr=0.9, peak_scr=2.1, max_rise_48h=1.2)),
    ("urine-output-only AKI (anuria 12 h), creatinine flat -> defer (KDIGO 3 by UO)",
     C1Case("ex_uo", baseline_scr=1.0, peak_scr=1.1, max_rise_48h=0.1, hourly_uo_ml_kg_h=(0.0,) * 12)),
    ("chronic ESRD (excluded before indication check) -> not a candidate",
     C1Case("ex_esrd", baseline_scr=4.5, peak_scr=8.0, max_rise_48h=3.0, is_esrd=True, potassium=7.1)),
    ("sub-threshold AKI (1.6x = KDIGO 1) -> not a candidate",
     C1Case("ex_subthreshold", baseline_scr=1.0, peak_scr=1.6, max_rise_48h=0.6)),
]


def build_examples() -> list[dict]:
    return [build_c1_recommendation_qa(case) for _label, case in EXAMPLE_CASES]


def main() -> Path:
    out = Path(__file__).with_name("examples_c1.jsonl")
    with out.open("w") as f:
        for qa in build_examples():
            f.write(json.dumps(qa, separators=(",", ":")) + "\n")
    return out


if __name__ == "__main__":
    p = main()
    print(f"wrote {p} ({len(EXAMPLE_CASES)} items)")
