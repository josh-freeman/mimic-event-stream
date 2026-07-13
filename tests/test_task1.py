"""Oracle tests for Task 1 (diagnostic-test recommendation): rule boundaries,
observed pick, null-option-last, position-unbias, qa_id determinism. No LLM/MIMIC.
"""
from datetime import datetime

from recommendation_qa.qa.recommendation_qa import TemplateParaphraser
from recommendation_qa.qa.task1_test_recommendation import (
    QUESTION,
    build_test_reco_qa,
    select_test_options,
)
from recommendation_qa.qa.test_vocab import (
    NULL_TEST_LABEL,
    all_itemid_to_test_key,
    cohort_vocab,
    itemid_to_test_key,
)


# ---------------- vocabulary + option assembly ------------------------------ #
def test_cohort_vocab_is_frequency_ordered():
    keys = [t.key for t in cohort_vocab("c1_aki_rrt")]
    assert keys[0] == "creatinine"  # freq_rank 0
    assert "lactate" in keys


def test_itemid_reverse_map():
    assert itemid_to_test_key("c1_aki_rrt")[50912] == "creatinine"
    assert itemid_to_test_key("c2_vasopressor")[50813] == "lactate"
    assert all_itemid_to_test_key()[51006] == "bun"


def test_null_option_always_last():
    options, correct, null_letter = select_test_options("c1_aki_rrt", "creatinine")
    letters = sorted(options)
    assert letters[-1] == null_letter
    assert options[null_letter] == NULL_TEST_LABEL


def test_options_are_position_unbiased_by_frequency():
    # creatinine (freq 0) should letter to A; lactate (freq 2) later.
    opts_c, correct_c, _ = select_test_options("c1_aki_rrt", "creatinine")
    assert correct_c == "A"
    opts_l, correct_l, _ = select_test_options("c1_aki_rrt", "lactate")
    assert correct_l != "A"  # frequency-ranked, not slot 0
    # same underlying option set regardless of which is correct
    assert set(opts_c.values()) == set(opts_l.values())


def test_null_correct_key_answers_null():
    options, correct, null_letter = select_test_options("c3_sepsis_fluid", "no_test")
    assert correct == null_letter


# ---------------- rule regime: KDIGO -> creatinine, lactate>2 -> lactate ----- #
def test_rule_kdigo_recheck_creatinine():
    qa = build_test_reco_qa(
        case_id="s1", cohort="c1_aki_rrt", dataset="mimic4", regime="rule",
        correct_key="creatinine", vignette="Evolving AKI, creatinine rising.",
        key_data_points=["kdigo_stage=2"], t0=datetime(2150, 1, 1, 6, 0),
        rule_source="KDIGO 2012: recheck serum creatinine in evolving AKI",
    )
    assert qa["ground_truth_type"] == "rule"
    assert qa["options"][qa["correct_answer"]] == "Serum creatinine"
    assert "KDIGO" in qa["metadata"]["grader"]["source"]
    assert qa["question"] == QUESTION


def test_rule_repeat_lactate():
    qa = build_test_reco_qa(
        case_id="s2", cohort="c2_vasopressor", dataset="mimic4", regime="rule",
        correct_key="lactate", vignette="Septic shock, lactate 4.",
        key_data_points=["lactate=4.0"], rule_source="Sepsis-3 / SSC 2021: repeat lactate if >2",
    )
    assert qa["options"][qa["correct_answer"]] == "Lactate"


# ---------------- observed regime ------------------------------------------- #
def test_observed_next_test_maps_to_option():
    qa = build_test_reco_qa(
        case_id="s3", cohort="c1_aki_rrt", dataset="mimic4", regime="observed",
        correct_key="potassium", vignette="AKI; next result was a potassium.",
        key_data_points=["next_itemid=50971"], observed_source="stream:next_event",
    )
    assert qa["ground_truth_type"] == "observed"
    assert qa["options"][qa["correct_answer"]] == "Serum potassium"
    assert qa["metadata"]["grader"]["regime"] == "observed"


def test_generic_track_runs_on_ehrshot_dataset_tag():
    qa = build_test_reco_qa(
        case_id="p9", cohort="generic", dataset="ehrshot", regime="observed",
        correct_key="creatinine", vignette="Longitudinal labs; next was creatinine.",
        key_data_points=["next_code=LOINC/2160-0"], observed_source="stream:next_event",
    )
    assert qa["dataset"] == "ehrshot"
    assert qa["cohort"] == "generic"


# ---------------- determinism + leakage guard ------------------------------- #
def test_qa_id_is_deterministic_no_timestamp_inside():
    kwargs = dict(
        case_id="s1", cohort="c1_aki_rrt", dataset="mimic4", regime="rule",
        correct_key="creatinine", vignette="Evolving AKI.", key_data_points=["kdigo_stage=2"],
        rule_source="KDIGO 2012", t0=datetime(2150, 1, 1, 6, 0), source_event_ids=[7],
    )
    a = build_test_reco_qa(**kwargs)
    # different t0/source ids must NOT change qa_id (no timestamps in the hash)
    b = build_test_reco_qa(**{**kwargs, "t0": datetime(2160, 5, 5, 1, 0), "source_event_ids": [9]})
    assert a["qa_id"] == b["qa_id"]
    assert len(a["qa_id"].split("_")[-1]) == 16


def test_different_correct_key_changes_qa_id():
    base = dict(case_id="s", cohort="c1_aki_rrt", dataset="mimic4", regime="observed",
                vignette="v", key_data_points=[], observed_source="stream:next_event")
    a = build_test_reco_qa(correct_key="creatinine", **base)
    b = build_test_reco_qa(correct_key="potassium", **base)
    assert a["qa_id"] != b["qa_id"]


def test_paraphraser_touches_only_vignette():
    base = dict(case_id="s", cohort="c1_aki_rrt", dataset="mimic4", regime="rule",
                correct_key="creatinine", vignette="Evolving AKI.", key_data_points=["k=v"],
                rule_source="KDIGO 2012")
    plain = build_test_reco_qa(**base)
    para = build_test_reco_qa(**base, paraphraser=TemplateParaphraser(lambda p: p.split("\n\n", 1)[-1].upper()))
    assert para["vignette"] == plain["vignette"].upper()
    for f in ("question", "options", "correct_answer", "key_data_points"):
        assert para[f] == plain[f]
