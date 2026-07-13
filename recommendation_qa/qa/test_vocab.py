"""Per-cohort diagnostic-test vocabularies for Task 1 (test-recommendation QAs).

Each cohort has an ordered vocabulary of candidate labs/tests that are clinically
"in play" at that cohort's decision point (Task 1 spec table). A test carries its
MIMIC lab itemids (verified in recommendation_qa/PHENOTYPE_INVENTORY.md), a stable option label,
a deterministic frequency rank (lower = more frequent → used for distractor
ordering, tie-break by itemid), and a `rule_source` when a guideline mandates it
as the indicated next test (else "").

Determinism: option ordering never depends on a run-varying seed. The null option
("No test indicated now") is emitted by the builder and is ALWAYS last.

Sources for the rule-indicated tests:
  * KDIGO 2012 — in evolving AKI, recheck serum creatinine (and monitor UO).
  * Sepsis-3 / SSC 2021 — if lactate >2 mmol/L, repeat lactate within 2-4 h to
    guide resuscitation.
"""
from __future__ import annotations

from dataclasses import dataclass

NULL_TEST_KEY = "no_test"
NULL_TEST_LABEL = "No test indicated now"


@dataclass(frozen=True)
class LabTest:
    """One candidate diagnostic test in a cohort's option vocabulary."""

    key: str                 # canonical, stable key (e.g. "creatinine")
    label: str               # option text (e.g. "Serum creatinine")
    itemids: tuple[int, ...]  # MIMIC lab itemids that realise this test
    freq_rank: int           # lower = more frequent → earlier distractor pick
    rule_source: str = ""    # citation if a guideline mandates it, else ""


# Canonical shared lab definitions (reused across cohorts so itemid→key is stable).
_CREATININE = LabTest("creatinine", "Serum creatinine", (50912,), 0,
                      "KDIGO 2012: recheck serum creatinine in evolving AKI")
_POTASSIUM = LabTest("potassium", "Serum potassium", (50971, 50822), 1)
_LACTATE = LabTest("lactate", "Lactate", (50813,), 2,
                   "Sepsis-3 / SSC 2021: repeat lactate if >2 mmol/L to guide resuscitation")
_ABG_PH = LabTest("abg_ph", "Arterial blood gas (pH)", (50820,), 3)
_BICARB = LabTest("bicarbonate", "Serum bicarbonate", (50882,), 4)
_BUN = LabTest("bun", "Blood urea nitrogen (BUN)", (51006,), 5)
_CBC = LabTest("hematocrit", "Complete blood count (hematocrit)", (51221,), 6)
_BLOOD_CX = LabTest("blood_culture", "Blood cultures", (), 7)  # microbiologyevents, no lab itemid
# Common metabolic / CBC panel (generic track only; MIMIC itemids verified in
# d_labitems; LOINC overlap with EHRSHOT in ehrshot_generic._LOINC_TO_KEY).
_SODIUM = LabTest("sodium", "Serum sodium", (50983,), 8)
_GLUCOSE = LabTest("glucose", "Serum glucose", (50931,), 9)
_HEMOGLOBIN = LabTest("hemoglobin", "Hemoglobin", (51222,), 10)
_WBC = LabTest("wbc", "White blood cell count", (51301, 51300), 11)
_PLATELET = LabTest("platelet", "Platelet count", (51265,), 12)
_CHLORIDE = LabTest("chloride", "Serum chloride", (50902,), 13)
_CALCIUM = LabTest("calcium", "Serum calcium", (50893,), 14)
_AST = LabTest("ast", "AST (aspartate aminotransferase)", (50878,), 15)
_ALT = LabTest("alt", "ALT (alanine aminotransferase)", (50861,), 16)
_BILIRUBIN = LabTest("bilirubin", "Total bilirubin", (50885,), 17)

# Per-cohort ordered vocabularies (Task 1 spec table). Order here is canonical:
# by freq_rank then itemid. Builder ranks distractors the same way.
COHORT_TESTS: dict[str, tuple[LabTest, ...]] = {
    "c1_aki_rrt": (_CREATININE, _POTASSIUM, _ABG_PH, _BICARB, _BUN, _LACTATE),
    "c2_vasopressor": (_LACTATE, _ABG_PH, _BLOOD_CX, _CREATININE, _POTASSIUM),
    "c3_sepsis_fluid": (_LACTATE, _ABG_PH, _CREATININE, _BICARB),
    # Generic track (also runs on EHRSHOT): common labs whose next-result is probed.
    "generic": (
        _CREATININE, _POTASSIUM, _LACTATE, _BUN, _CBC, _SODIUM, _GLUCOSE,
        _HEMOGLOBIN, _WBC, _PLATELET, _CHLORIDE, _CALCIUM, _AST, _ALT, _BILIRUBIN,
    ),
}


def cohort_vocab(cohort: str) -> tuple[LabTest, ...]:
    """Ordered candidate tests for a cohort (canonical order: freq_rank, itemid)."""
    tests = COHORT_TESTS.get(cohort, COHORT_TESTS["generic"])
    return tuple(sorted(tests, key=lambda t: (t.freq_rank, t.itemids or (10**9,))))


def itemid_to_test_key(cohort: str) -> dict[int, str]:
    """Reverse map: MIMIC lab itemid → canonical test key, for the observed regime."""
    out: dict[int, str] = {}
    for t in COHORT_TESTS.get(cohort, ()):  # exact cohort vocab
        for iid in t.itemids:
            out[iid] = t.key
    return out


def all_itemid_to_test_key() -> dict[int, str]:
    """Union itemid→key across every cohort (for stream-wide observed mapping)."""
    out: dict[int, str] = {}
    for tests in COHORT_TESTS.values():
        for t in tests:
            for iid in t.itemids:
                out[iid] = t.key
    return out


def test_by_key(cohort: str, key: str) -> LabTest | None:
    """Look up a LabTest by key within a cohort vocabulary."""
    for t in COHORT_TESTS.get(cohort, ()):
        if t.key == key:
            return t
    return None
