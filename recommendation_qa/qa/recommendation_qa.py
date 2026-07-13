"""Deterministic recommendation-test QA items for the C1 (AKI-RRT) cohort.

Design (per the directive: "deterministic QAs ... the LLM call doesn't have to be
the big agent, just a smaller model with a basic template"):

  * The graded triple — question / options / correct_answer — is computed by pure,
    sourced rules (`recommend_rrt`), NOT by an LLM. Reproducible to the byte.
  * `qa_id` is a content hash of the case, so re-running yields the same id and
    JSONL de-dupes naturally. No timestamps live inside the QA record.
  * Natural-language flavor is optional and pluggable via `Paraphraser`. The
    default `IdentityParaphraser` uses a fixed string template (no model at all).
    `TemplateParaphraser` wraps an injected `llm_fn` (a *small* model, run at
    temperature 0 by the caller) behind a basic template and rewrites ONLY the
    vignette prose — the question, options, and answer are passed through verbatim.

Output dict aligns field-for-field with `wmbio.qa.schema.QAPair` (qa_id, task_id,
task_name, context_version, domain, source, vignette, question, correct_answer,
options, difficulty, key_data_points, metadata.generator) so these items drop into
the same JSONL benchmark without a schema change. Kept dependency-free (no pydantic).

Recommendation rule sources: KDIGO 2012 (AKI staging); STARRT-AKI (Bagshaw/Wald,
NEJM 2020) "standard/conventional indications" for RRT — refractory hyperkalemia,
severe metabolic acidaemia, severe uraemia, refractory volume overload.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Callable, Protocol

from ..eligibility.c1_aki_rrt import AKIStage, c1_eligible, kdigo_stage

TASK_ID = "c1_aki_rrt_recommendation"
TASK_NAME = "AKI renal-replacement-therapy initiation recommendation"
DATASET = "mimic4"

# Conventional/standard RRT-indication thresholds (STARRT-AKI standard arm; KDIGO).
_K_HYPERKALEMIA = 6.0     # mmol/L, refractory hyperkalaemia
_PH_ACIDEMIA = 7.20       # severe metabolic acidaemia
_BUN_UREMIA = 112.0       # mg/dL, severe uraemia (≈ urea-nitrogen)


class RecKey(str, Enum):
    """Deterministic ground-truth recommendation classes."""

    INITIATE = "initiate_rrt_now"
    DEFER = "defer_rrt_medical_management"
    NOT_CANDIDATE = "not_a_candidate"


# Stable option text + the letter each RecKey maps to. Order is fixed so the
# correct letter is reproducible.
_OPTIONS: dict[str, str] = {
    "A": "Initiate renal replacement therapy now",
    "B": "Continue medical management; defer RRT (no conventional indication yet)",
    "C": "Patient is not an AKI-RRT candidate (chronic ESRD, or no AKI)",
    "D": "Order a nephrology consult but take no dialysis action",
}
_REC_TO_LETTER: dict[RecKey, str] = {
    RecKey.INITIATE: "A",
    RecKey.DEFER: "B",
    RecKey.NOT_CANDIDATE: "C",
}


@dataclass(frozen=True)
class C1Case:
    """One patient's deterministic inputs for the C1 recommendation item.

    `hourly_uo_ml_kg_h` is a tuple (hashable) of consecutive hourly urine-output
    rates. Lab values are None when unmeasured (treated as "indication absent").
    `case_id` is an opaque, de-identified source key (e.g. a surrogate stay id);
    it is hashed into `qa_id` and echoed in `source`, never rendered as prose.
    """

    case_id: str
    baseline_scr: float
    peak_scr: float
    max_rise_48h: float
    potassium: float | None = None
    ph: float | None = None
    bun: float | None = None
    refractory_volume_overload: bool = False
    is_esrd: bool = False
    hourly_uo_ml_kg_h: tuple[float, ...] = ()


def conventional_rrt_indication(case: C1Case) -> tuple[bool, list[str]]:
    """Whether a STARRT-AKI 'standard/conventional' urgent RRT indication is met.

    Returns (present, sorted reasons). Missing labs do not trigger an indication.
    """
    reasons: list[str] = []
    if case.potassium is not None and case.potassium >= _K_HYPERKALEMIA:
        reasons.append(f"refractory hyperkalaemia (K+ {case.potassium} >= {_K_HYPERKALEMIA})")
    if case.ph is not None and case.ph <= _PH_ACIDEMIA:
        reasons.append(f"severe acidaemia (pH {case.ph} <= {_PH_ACIDEMIA})")
    if case.bun is not None and case.bun > _BUN_UREMIA:
        reasons.append(f"severe uraemia (BUN {case.bun} > {_BUN_UREMIA})")
    if case.refractory_volume_overload:
        reasons.append("refractory volume overload")
    return (len(reasons) > 0, sorted(reasons))


def recommend_rrt(case: C1Case, min_stage: AKIStage = AKIStage.STAGE2) -> tuple[RecKey, str]:
    """Deterministic ground-truth RRT recommendation + rationale.

    Logic (sourced): chronic ESRD or sub-threshold AKI -> not a candidate; an
    eligible AKI patient WITH a conventional indication -> initiate now (both trial
    arms agree on urgent indications); eligible WITHOUT one -> defer (the delayed-arm
    standard of care). `min_stage` defaults to STARRT-AKI's KDIGO stage 2.
    """
    elig = c1_eligible(
        case.baseline_scr,
        case.peak_scr,
        case.max_rise_48h,
        procedure_events=[],            # recommendation is pre-treatment: no RRT yet
        hourly_uo_ml_kg_h=list(case.hourly_uo_ml_kg_h),
        is_esrd=case.is_esrd,
        min_stage=min_stage,
    )
    if case.is_esrd:
        return RecKey.NOT_CANDIDATE, "chronic ESRD — not an AKI-RRT-timing candidate"
    if not elig.eligible:
        return RecKey.NOT_CANDIDATE, f"AKI below trial threshold (KDIGO {int(elig.aki_stage)})"
    present, reasons = conventional_rrt_indication(case)
    if present:
        return RecKey.INITIATE, "conventional RRT indication present: " + "; ".join(reasons)
    return (
        RecKey.DEFER,
        f"KDIGO {int(elig.aki_stage)} AKI without a conventional indication — "
        "defer RRT per the standard/delayed strategy",
    )


# --------------------------- pluggable paraphrase --------------------------- #
class Paraphraser(Protocol):
    """Rewrites ONLY the vignette prose. Must be deterministic for reproducibility."""

    def __call__(self, vignette: str) -> str: ...


class IdentityParaphraser:
    """Default: no model. Returns the templated vignette unchanged (deterministic)."""

    def __call__(self, vignette: str) -> str:
        return vignette


@dataclass
class TemplateParaphraser:
    """Small-model paraphraser behind a basic template.

    `llm_fn` is an injected callable (a small model, called at temperature 0 by the
    caller so output is stable). `template` must contain a `{vignette}` slot. Only
    the vignette is sent and replaced; graded fields never pass through the model.
    No network/model dependency lives here — inject any callable (or a fake in tests).
    """

    llm_fn: Callable[[str], str]
    template: str = (
        "Rewrite the following ICU vignette in clear clinical prose. Do not add, "
        "drop, or change any number or fact.\n\n{vignette}"
    )

    def __call__(self, vignette: str) -> str:
        return self.llm_fn(self.template.format(vignette=vignette)).strip()


# ------------------------------- builders ----------------------------------- #
def _sha8(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _case_hash(case: C1Case) -> str:
    """Content hash over the case's canonical JSON (sorted keys) -> stable qa_id."""
    return _sha8(json.dumps(asdict(case), sort_keys=True, default=str))


def _vignette(case: C1Case) -> str:
    """Fixed-template, fully deterministic vignette (no model)."""
    ratio = case.peak_scr / case.baseline_scr if case.baseline_scr else float("nan")
    parts = [
        "An ICU patient with acute kidney injury.",
        f"Baseline serum creatinine {case.baseline_scr:.2f} mg/dL; "
        f"peak {case.peak_scr:.2f} mg/dL ({ratio:.1f}x baseline); "
        f"largest 48 h rise {case.max_rise_48h:.2f} mg/dL.",
    ]
    if case.hourly_uo_ml_kg_h:
        lo = min(case.hourly_uo_ml_kg_h)
        parts.append(
            f"Urine output recorded over {len(case.hourly_uo_ml_kg_h)} h "
            f"(minimum {lo:.2f} mL/kg/h)."
        )
    labs = []
    if case.potassium is not None:
        labs.append(f"K+ {case.potassium} mmol/L")
    if case.ph is not None:
        labs.append(f"pH {case.ph}")
    if case.bun is not None:
        labs.append(f"BUN {case.bun} mg/dL")
    if labs:
        parts.append("Latest: " + ", ".join(labs) + ".")
    if case.refractory_volume_overload:
        parts.append("Volume overload is refractory to diuretics.")
    if case.is_esrd:
        parts.append("History of chronic end-stage renal disease on dialysis.")
    return " ".join(parts)


def _key_data_points(case: C1Case) -> list[str]:
    kdp = [
        f"baseline_scr={case.baseline_scr}",
        f"peak_scr={case.peak_scr}",
        f"max_rise_48h={case.max_rise_48h}",
        f"kdigo_stage={int(kdigo_stage(case.baseline_scr, case.peak_scr, case.max_rise_48h, list(case.hourly_uo_ml_kg_h)))}",
    ]
    if case.is_esrd:
        kdp.append("esrd=True")
    present, reasons = conventional_rrt_indication(case)
    if present:
        kdp.extend(reasons)
    return kdp


def build_c1_recommendation_qa(
    case: C1Case,
    context_version: str = "curated",
    domain: str = "icu",
    paraphraser: Paraphraser | None = None,
    min_stage: AKIStage = AKIStage.STAGE2,
) -> dict:
    """Build one deterministic C1 recommendation QA item (QAPair-shaped dict).

    The returned dict is byte-stable for a given `case` (+ args) when the default
    `IdentityParaphraser` is used. A `paraphraser` may reword the vignette only;
    `question`, `options`, and `correct_answer` are always the deterministic values.
    """
    paraphraser = paraphraser or IdentityParaphraser()
    rec, rationale = recommend_rrt(case, min_stage=min_stage)
    correct_letter = _REC_TO_LETTER[rec]
    vignette = paraphraser(_vignette(case))
    model_name = (
        "deterministic-template"
        if isinstance(paraphraser, IdentityParaphraser)
        else "deterministic-template+small-llm-paraphrase"
    )
    return {
        "qa_id": f"{DATASET}_{TASK_ID}_{context_version}_{case.case_id}_{_case_hash(case)}",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "context_version": context_version,
        "domain": domain,
        "source": {"case_id": case.case_id},
        "vignette": vignette,
        "question": (
            "Per the KDIGO / STARRT-AKI framework, what is the recommended "
            "renal-replacement-therapy action for this patient right now?"
        ),
        "correct_answer": correct_letter,
        "options": dict(_OPTIONS),
        "difficulty": "deterministic",
        "key_data_points": _key_data_points(case),
        "metadata": {
            "generator": {
                "model": model_name,
                "temperature": 0.0,
                "rule": "recommendation_qa.qa.recommendation_qa.recommend_rrt",
                "rationale": rationale,
                "recommendation_key": rec.value,
            }
        },
    }
