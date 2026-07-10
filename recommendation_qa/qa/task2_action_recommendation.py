"""Task 2 — deterministic action/treatment-recommendation QA builder (C1/C2/C3).

Graded triple is computed from sourced rules (C1 `recommend_rrt`, C2
`recommend_vasopressor`, C3 `recommend_fluid`) or the observed next action —
NEVER an LLM (CONVENTIONS §4). `qa_id` is a content hash (no timestamps) →
byte-identical re-runs. The optional paraphraser rewords ONLY the vignette.

Per-cohort action vocabularies are fixed, small, and fully shown (the whole cohort
option set is the distractor pool, CONVENTIONS §6); the null option ("No action
now / continue current management") is ALWAYS the last letter.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Iterable

from ..eligibility.c2_vasopressor import C2Case, VasoRecKey, recommend_vasopressor
from ..eligibility.c3_sepsis_fluid import C3Case, FluidRecKey, recommend_fluid
from .recommendation_qa import C1Case, IdentityParaphraser, Paraphraser, RecKey, recommend_rrt

TASK_ID = "task2_action_recommendation"
QUESTION = (
    "Given the patient's metrics and role-tagged timeline up to the decision "
    "point, what is your management recommendation?"
)

# Per-cohort action vocabularies: ordered (key, label); the LAST entry is the null.
ACTION_VOCAB: dict[str, tuple[tuple[str, str], ...]] = {
    "c1_aki_rrt": (
        ("initiate", "Initiate renal replacement therapy now"),
        ("defer", "Continue medical management; defer RRT (no conventional indication yet)"),
        ("not_candidate", "Patient is not an AKI-RRT candidate (chronic ESRD, or sub-threshold AKI)"),
        ("no_action", "No action now / continue current management"),
    ),
    "c2_vasopressor": (
        ("start_norepinephrine", "Start norepinephrine (first-line vasopressor)"),
        ("start_dopamine", "Start dopamine"),
        ("add_vasopressin", "Add vasopressin as a second agent"),
        ("other_pressor", "Start another vasopressor (epinephrine / phenylephrine)"),
        ("no_vasopressor", "No vasopressor yet / continue current management"),
    ),
    "c3_sepsis_fluid": (
        ("further_crystalloid", "Give a further crystalloid fluid bolus"),
        ("early_vasopressor", "Start early vasopressor instead of more fluid"),
        ("no_additional", "No additional fluid / continue current management"),
    ),
}

# Rule-key → cohort action-vocab key.
_C1_MAP = {RecKey.INITIATE: "initiate", RecKey.DEFER: "defer", RecKey.NOT_CANDIDATE: "not_candidate"}
_C2_MAP = {
    VasoRecKey.START_NOREPI: "start_norepinephrine",
    VasoRecKey.START_DOPAMINE: "start_dopamine",
    VasoRecKey.ADD_VASOPRESSIN: "add_vasopressin",
    VasoRecKey.OTHER_PRESSOR: "other_pressor",
    VasoRecKey.NONE_YET: "no_vasopressor",
}
_C3_MAP = {
    FluidRecKey.FURTHER_CRYSTALLOID: "further_crystalloid",
    FluidRecKey.EARLY_VASOPRESSOR: "early_vasopressor",
    FluidRecKey.NO_ADDITIONAL: "no_additional",
}


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def action_options(cohort: str) -> tuple[dict[str, str], dict[str, str]]:
    """(options letter→label, key→letter) for a cohort; null is the last letter."""
    vocab = ACTION_VOCAB[cohort]
    letters = [chr(ord("A") + i) for i in range(len(vocab))]
    options = {L: label for L, (_k, label) in zip(letters, vocab)}
    key_to_letter = {k: L for L, (k, _label) in zip(letters, vocab)}
    return options, key_to_letter


def _canonical_hash(case_id, cohort, dataset, regime, correct_key, options, vignette, kdp) -> str:
    payload = {
        "task": TASK_ID, "case_id": case_id, "cohort": cohort, "dataset": dataset,
        "regime": regime, "correct_key": correct_key, "options": options,
        "vignette": vignette, "kdp": sorted(kdp),
    }
    return _sha16(json.dumps(payload, sort_keys=True, default=str))


def build_action_reco_qa(
    *,
    case_id: str,
    cohort: str,
    dataset: str,
    regime: str,
    correct_key: str,
    vignette: str,
    key_data_points: Iterable[str],
    t0: datetime | None = None,
    source_event_ids: Iterable[object] = (),
    rule_source: str = "",
    observed_source: str = "",
    paraphraser: Paraphraser | None = None,
) -> dict:
    """Build one deterministic Task-2 action-recommendation QA item (schema §5)."""
    if regime not in {"rule", "observed"}:
        raise ValueError(f"regime must be 'rule' or 'observed', got {regime!r}")
    if cohort not in ACTION_VOCAB:
        raise ValueError(f"unknown cohort {cohort!r}")
    paraphraser = paraphraser or IdentityParaphraser()
    kdp = list(key_data_points)
    options, key_to_letter = action_options(cohort)
    if correct_key not in key_to_letter:
        raise ValueError(f"correct_key {correct_key!r} not in {cohort} vocab")
    correct_letter = key_to_letter[correct_key]
    vig = paraphraser(vignette)
    qa_hash = _canonical_hash(case_id, cohort, dataset, regime, correct_key, options, vignette, kdp)
    grader_source = rule_source if regime == "rule" else (observed_source or "stream:next_action")
    model_name = (
        "deterministic-template"
        if isinstance(paraphraser, IdentityParaphraser)
        else "deterministic-template+small-llm-paraphrase"
    )
    return {
        "qa_id": f"{dataset}_{TASK_ID}_{cohort}_{case_id}_{qa_hash}",
        "task_id": TASK_ID,
        "cohort": cohort,
        "dataset": dataset,
        "ground_truth_type": regime,
        "vignette": vig,
        "question": QUESTION,
        "options": options,
        "correct_answer": correct_letter,
        "key_data_points": kdp,
        "difficulty": "deterministic",
        "metadata": {
            "t0": t0.isoformat() if isinstance(t0, datetime) else None,
            "source_event_ids": list(source_event_ids),
            "grader": {"regime": regime, "source": grader_source, "correct_action_key": correct_key},
            "generator": {
                "model": model_name, "temperature": 0.0,
                "rationale": rule_source or observed_source or "observed next-action from stream",
            },
        },
    }


# --------------------- rule-regime convenience wrappers --------------------- #
def rule_key_c1(case: C1Case) -> tuple[str, str]:
    """(action key, rule source) for a C1 case via the reused recommend_rrt."""
    rec, why = recommend_rrt(case)
    return _C1_MAP[rec], f"KDIGO 2012 / STARRT-AKI: {why}"


def rule_key_c2(case: C2Case) -> tuple[str, str]:
    """(action key, rule source) for a C2 case via recommend_vasopressor."""
    rec, why = recommend_vasopressor(case)
    return _C2_MAP[rec], f"Sepsis-3 / SSC 2021: {why}"


def rule_key_c3(case: C3Case) -> tuple[str, str]:
    """(action key, rule source) for a C3 case via recommend_fluid."""
    rec, why = recommend_fluid(case)
    return _C3_MAP[rec], f"SSC 2021 / CLOVERS / CLASSIC: {why}"
