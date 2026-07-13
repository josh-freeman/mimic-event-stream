"""Oracle tests for deterministic recommendation QA generation (C1).

No LLM, no MIMIC. Literal expected outputs; the key property is determinism:
same case -> byte-identical graded fields and a stable qa_id.
"""
from recommendation_qa.eligibility.c1_aki_rrt import AKIStage
from recommendation_qa.qa.recommendation_qa import (
    C1Case,
    IdentityParaphraser,
    RecKey,
    TemplateParaphraser,
    build_c1_recommendation_qa,
    conventional_rrt_indication,
    recommend_rrt,
)


# ---- the deterministic recommendation rule ----
def test_eligible_with_urgent_indication_initiates():
    case = C1Case("s1", baseline_scr=1.0, peak_scr=2.2, max_rise_48h=1.2, potassium=6.5)
    rec, why = recommend_rrt(case)
    assert rec is RecKey.INITIATE and "hyperkalaemia" in why


def test_eligible_without_indication_defers():
    case = C1Case("s2", baseline_scr=1.0, peak_scr=2.2, max_rise_48h=1.2)
    rec, _ = recommend_rrt(case)
    assert rec is RecKey.DEFER


def test_esrd_is_not_a_candidate():
    case = C1Case("s3", baseline_scr=4.0, peak_scr=9.0, max_rise_48h=5.0, is_esrd=True, potassium=7.0)
    rec, why = recommend_rrt(case)
    assert rec is RecKey.NOT_CANDIDATE and "ESRD" in why


def test_subthreshold_aki_is_not_a_candidate():
    # 1.6x baseline -> KDIGO stage 1 -> below default STARRT-AKI stage-2 gate
    case = C1Case("s4", baseline_scr=1.0, peak_scr=1.6, max_rise_48h=0.6)
    rec, _ = recommend_rrt(case)
    assert rec is RecKey.NOT_CANDIDATE


def test_uo_alone_can_make_eligible_then_defer():
    # creatinine normal, but anuria 12h -> KDIGO 3 -> eligible, no lab indication -> defer
    case = C1Case("s5", baseline_scr=1.0, peak_scr=1.0, max_rise_48h=0.0,
                  hourly_uo_ml_kg_h=(0.0,) * 12)
    rec, _ = recommend_rrt(case)
    assert rec is RecKey.DEFER


def test_akiki_stage3_gate_demotes_stage2_to_not_candidate():
    case = C1Case("s6", baseline_scr=1.0, peak_scr=2.0, max_rise_48h=1.0)
    assert recommend_rrt(case, min_stage=AKIStage.STAGE3)[0] is RecKey.NOT_CANDIDATE


# ---- conventional indication predicate boundaries ----
def test_conventional_indication_thresholds():
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, potassium=6.0))[0] is True
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, potassium=5.9))[0] is False
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, ph=7.20))[0] is True
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, bun=112.0))[0] is False  # strict >
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, bun=112.1))[0] is True
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1, refractory_volume_overload=True))[0] is True
    assert conventional_rrt_indication(C1Case("a", 1, 2, 1))[0] is False  # no labs -> no indication


# ---- the QA item ----
def test_qa_item_shape_and_correct_answer():
    case = C1Case("stay42", baseline_scr=1.0, peak_scr=2.2, max_rise_48h=1.2, potassium=6.5)
    qa = build_c1_recommendation_qa(case)
    assert qa["task_id"] == "c1_aki_rrt_recommendation"
    assert qa["correct_answer"] == "A"                 # INITIATE -> A
    assert set(qa["options"]) == {"A", "B", "C", "D"}
    assert qa["source"] == {"case_id": "stay42"}
    assert qa["metadata"]["generator"]["recommendation_key"] == "initiate_rrt_now"
    assert qa["metadata"]["generator"]["temperature"] == 0.0


def test_qa_letters_map_each_reckey():
    defer = build_c1_recommendation_qa(C1Case("d", 1.0, 2.2, 1.2))
    notc = build_c1_recommendation_qa(C1Case("n", 1.0, 1.6, 0.6))
    assert defer["correct_answer"] == "B"
    assert notc["correct_answer"] == "C"


def test_qa_is_deterministic_and_idempotent():
    case = C1Case("stay42", baseline_scr=1.0, peak_scr=2.2, max_rise_48h=1.2, potassium=6.5)
    a = build_c1_recommendation_qa(case)
    b = build_c1_recommendation_qa(case)
    assert a == b                                       # byte-identical
    # qa_id is a stable content hash (no timestamps inside the record)
    assert a["qa_id"] == "mimic4_c1_aki_rrt_recommendation_curated_stay42_" + a["qa_id"].split("_")[-1]
    assert len(a["qa_id"].split("_")[-1]) == 16


def test_different_cases_get_different_qa_ids():
    a = build_c1_recommendation_qa(C1Case("x", 1.0, 2.2, 1.2))
    b = build_c1_recommendation_qa(C1Case("x", 1.0, 3.5, 2.5))   # same id, different data
    assert a["qa_id"] != b["qa_id"]                     # content hash differs


# ---- paraphraser: optional, vignette-only, deterministic ----
def test_identity_paraphraser_leaves_vignette_templated():
    case = C1Case("p", 1.0, 2.2, 1.2, potassium=6.5)
    qa = build_c1_recommendation_qa(case, paraphraser=IdentityParaphraser())
    assert "Baseline serum creatinine 1.00 mg/dL" in qa["vignette"]


def test_small_llm_paraphraser_touches_only_vignette():
    case = C1Case("p", 1.0, 2.2, 1.2, potassium=6.5)
    base = build_c1_recommendation_qa(case)
    # a fake "small model" — deterministic, uppercases (stands in for a real call)
    fake_llm = lambda prompt: prompt.split("\n\n", 1)[-1].upper()
    para = build_c1_recommendation_qa(case, paraphraser=TemplateParaphraser(fake_llm))
    assert para["vignette"] == base["vignette"].upper()       # vignette rewritten
    for field in ("question", "options", "correct_answer", "key_data_points"):
        assert para[field] == base[field]                     # graded fields untouched
    assert para["metadata"]["generator"]["model"].endswith("small-llm-paraphrase")
