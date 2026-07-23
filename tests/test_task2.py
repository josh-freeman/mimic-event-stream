"""Oracle tests for Task 2 (action recommendation): C2/C3 eligibility boundaries,
builder shape, null-option-last, determinism. C1 reuses the existing 26 C1 tests
(tests/test_reco_c1.py) + recommend_rrt tests (tests/test_reco_qa.py). No LLM/MIMIC.
"""
from datetime import datetime, timedelta

from recommendation_qa.eligibility.c2_vasopressor import (
    C2Case,
    VasoRecKey,
    VasoStart,
    first_line_agent,
    ne_equivalent_dose,
    recommend_vasopressor,
    septic_shock,
    suspected_infection,
)
from recommendation_qa.eligibility.c3_sepsis_fluid import (
    C3Case,
    FluidRecKey,
    ml_per_kg,
    recommend_fluid,
    sepsis_hypotension,
)
from recommendation_qa.qa.recommendation_qa import C1Case
from recommendation_qa.qa.task2_action_recommendation import (
    ACTION_VOCAB,
    action_options,
    build_action_reco_qa,
    rule_key_c1,
    rule_key_c2,
    rule_key_c3,
)


# ---------------- C2 vasopressor eligibility (Sepsis-3 / SSC 2021) ----------- #
def test_ne_equivalent_dose_weights():
    # NE 0.1 + epi 0.1 + phenylephrine 1.0/10 + dopamine 5/100 + vasopressin 0.04*2.5
    d = ne_equivalent_dose(
        {"norepinephrine": 0.1, "epinephrine": 0.1, "phenylephrine": 1.0,
         "dopamine": 5.0, "vasopressin": 0.04}
    )
    assert d == round(0.1 + 0.1 + 0.1 + 0.05 + 0.1, 4)


def test_ne_equivalent_ignores_zero_and_unknown():
    assert ne_equivalent_dose({"norepinephrine": 0.0, "dobutamine": 5.0}) == 0.0


def test_suspected_infection_windows():
    c = datetime(2150, 1, 1, 0, 0)
    # abx 72h after culture -> True; 73h -> False
    assert suspected_infection([c], [c + timedelta(hours=72)]) is True
    assert suspected_infection([c], [c + timedelta(hours=73)]) is False
    # culture 24h after abx -> True; 25h -> False
    assert suspected_infection([c + timedelta(hours=24)], [c]) is True
    assert suspected_infection([c + timedelta(hours=25)], [c]) is False
    assert suspected_infection([], [c]) is False


def test_septic_shock_requires_all_criteria():
    base = dict(case_id="x", suspected_infection=True, lactate=3.0, map_below_target=True)
    assert septic_shock(C2Case(**base)) is True
    assert septic_shock(C2Case(**{**base, "lactate": 2.0})) is False  # not >2
    assert septic_shock(C2Case(**{**base, "map_below_target": False})) is False
    assert septic_shock(C2Case(**{**base, "suspected_infection": False})) is False


def test_first_line_agent_earliest_by_time_then_name():
    t = datetime(2150, 6, 1, 0, 0)
    starts = [
        VasoStart("dopamine", t + timedelta(minutes=10)),
        VasoStart("norepinephrine", t),
        VasoStart("dobutamine", t - timedelta(hours=1)),  # inotrope, ignored
    ]
    assert first_line_agent(starts).agent == "norepinephrine"
    assert first_line_agent([]) is None


def test_c2_rule_norepi_first_line_when_no_pressor():
    case = C2Case("s", suspected_infection=True, lactate=4.0, map_below_target=True)
    rec, why = recommend_vasopressor(case)
    assert rec is VasoRecKey.START_NOREPI and "first-line" in why


def test_c2_rule_add_vasopressin_at_dose_band():
    case = C2Case("s", suspected_infection=True, lactate=4.0, map_below_target=True,
                  already_on_vasopressor=True, on_norepinephrine=True, current_ne_dose=0.3)
    assert recommend_vasopressor(case)[0] is VasoRecKey.ADD_VASOPRESSIN
    # below the band -> continue NE (first-line), not vasopressin
    case2 = C2Case("s", suspected_infection=True, lactate=4.0, map_below_target=True,
                   already_on_vasopressor=True, on_norepinephrine=True, current_ne_dose=0.1)
    assert recommend_vasopressor(case2)[0] is VasoRecKey.START_NOREPI


def test_c2_rule_no_pressor_when_not_shock():
    case = C2Case("s", suspected_infection=False, lactate=1.0, map_below_target=False)
    assert recommend_vasopressor(case)[0] is VasoRecKey.NONE_YET


# ---------------- C3 sepsis fluid eligibility (null cohort, SSC floor) -------- #
def test_c3_ml_per_kg_and_entry():
    case = C3Case("s", suspected_infection=True, map_below_target=True,
                  cumulative_fluid_ml=1500, weight_kg=75, hours_since_onset=1.0)
    assert ml_per_kg(case) == 20.0
    assert sepsis_hypotension(case) is True


def test_c3_rule_ssc_floor_further_crystalloid():
    # 20 mL/kg < 30 within 3h -> SSC floor -> further crystalloid
    case = C3Case("s", suspected_infection=True, map_below_target=True,
                  cumulative_fluid_ml=1500, weight_kg=75, hours_since_onset=1.0)
    assert recommend_fluid(case)[0] is FluidRecKey.FURTHER_CRYSTALLOID


def test_c3_rule_neutral_once_floor_met():
    # 32 mL/kg >= 30 -> null cohort neutral -> NO_ADDITIONAL
    case = C3Case("s", suspected_infection=True, map_below_target=True,
                  cumulative_fluid_ml=2400, weight_kg=75, hours_since_onset=1.0)
    assert recommend_fluid(case)[0] is FluidRecKey.NO_ADDITIONAL


def test_c3_rule_no_hypotension_is_no_additional():
    case = C3Case("s", suspected_infection=True, map_below_target=False,
                  cumulative_fluid_ml=0, weight_kg=75)
    assert recommend_fluid(case)[0] is FluidRecKey.NO_ADDITIONAL


# ---------------- builder: options, null-last, determinism ------------------- #
def test_null_option_is_always_last_letter():
    for cohort in ACTION_VOCAB:
        options, _ = action_options(cohort)
        last_letter = chr(ord("A") + len(options) - 1)
        null_key = ACTION_VOCAB[cohort][-1][0]
        _, key_to_letter = action_options(cohort)
        assert key_to_letter[null_key] == last_letter


def test_c1_wrapper_maps_recommend_rrt():
    key, src = rule_key_c1(C1Case("s", baseline_scr=1.0, peak_scr=2.2, max_rise_48h=1.2, potassium=6.5))
    assert key == "initiate" and "STARRT" in src


def test_build_action_item_shape_and_correct_letter():
    key, src = rule_key_c2(C2Case("stay7", suspected_infection=True, lactate=4.0, map_below_target=True))
    qa = build_action_reco_qa(
        case_id="stay7", cohort="c2_vasopressor", dataset="mimic4", regime="rule",
        correct_key=key, vignette="Septic shock, no pressor.", key_data_points=["lactate=4.0"],
        t0=datetime(2150, 1, 1, 3, 0), source_event_ids=[1, 2], rule_source=src,
    )
    assert qa["task_id"] == "task2_action_recommendation"
    assert qa["ground_truth_type"] == "rule"
    assert qa["options"][qa["correct_answer"]] == "Start norepinephrine (first-line vasopressor)"
    assert list(qa["options"])[-1] == chr(ord("A") + len(qa["options"]) - 1)  # null last
    assert qa["metadata"]["grader"]["correct_action_key"] == "start_norepinephrine"


def test_build_action_item_is_deterministic():
    kwargs = dict(
        case_id="c", cohort="c3_sepsis_fluid", dataset="mimic4", regime="observed",
        correct_key="further_crystalloid", vignette="v", key_data_points=["a", "b"],
        observed_source="stream:next_action",
    )
    assert build_action_reco_qa(**kwargs) == build_action_reco_qa(**kwargs)


def test_c3_wrapper_source_cites_trials():
    key, src = rule_key_c3(C3Case("s", suspected_infection=True, map_below_target=True,
                                  cumulative_fluid_ml=0, weight_kg=70, hours_since_onset=0.5))
    assert key == "further_crystalloid" and ("CLOVERS" in src or "SSC" in src)
