import functools
import json
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from cases.run import CASES
from guard.__main__ import compare, report
from guard.definitions import is_material, materially_changed, outcome, silence
from guard.impact import adds_up, combinations_to_run, measure_impact, show_complete
from guard.recorder import record
from guard.replay import replay
from tests.test_causes import caused, known
from tests.test_compare import compared, expected
from tests.test_replay import replayed


def test_every_combination_of_up_to_four_stages():
    assert combinations_to_run([1, 3]) == [(1,), (3,), (1, 3)]
    assert len(combinations_to_run([1, 2, 3, 4])) == 15


def test_more_than_four_stages_run_alone_all_except_one_and_all_together():
    assert combinations_to_run([1, 2, 3, 4, 5]) == [
        (1,), (2,), (3,), (4,), (5,),
        (1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 4, 5), (1, 3, 4, 5), (2, 3, 4, 5), (1, 2, 3, 4, 5)]


# --- PILOT.md: material, silent, outcome ---

def test_material_is_at_least_one_percent():
    assert is_material(3, 300) and not is_material(2, 300)
    assert not is_material(0, 300)


def effect(changed=None, error=None, total=300, problem=None):
    return {"predictions_changed": changed, "error": error, "total": total, "problem": problem}


@pytest.mark.parametrize("alone,switched_back,answer", [
    (effect(3), effect(0), True), (effect(0), effect(3), True), (effect(2), effect(2), False),
    (effect(error="ValueError"), effect(0), True), (effect(0), effect(error="ValueError"), True),
    (effect(), effect(0), None), (effect(), effect(3), True), (effect(problem="cannot load"), effect(problem="cannot load"), None),
    (effect(3, total=301), effect(0), False)])  # 3 of 301 rows is less than 1%
def test_materially_changed_stage(alone, switched_back, answer):
    assert materially_changed(alone, switched_back) is answer


WARNING = {"category": "FutureWarning", "message": "will change"}


def test_silent_or_warned():
    assert silence({"old": [], "new": []}) == "fully silent"
    assert silence({"old": [WARNING], "new": []}) == silence({"old": [], "new": [WARNING]}) == "warned"


def changed_stage(name, warned):
    return {"stage": name, "kind": "value change", "warnings": {"old": [WARNING] * warned, "new": []}}


def test_outcome():
    follows = {"stage": "b", "kind": None, "warnings": {"old": [WARNING], "new": []}}  # its warning is not about a change
    assert outcome([], effect(0), []) == ("SAME", None)
    assert outcome([changed_stage("a", False), follows], effect(2), []) == ("MINOR", "fully silent")
    assert outcome([changed_stage("a", True), follows], effect(3), ["a"]) == ("MATERIAL", "warned")
    # Only stages that explain the material change count: the warning of a harmless one is not about it.
    assert outcome([changed_stage("a", False), changed_stage("c", True)], effect(3), ["a"]) == ("MATERIAL", "fully silent")
    assert outcome([changed_stage("a", False)], effect(), []) == ("cannot be decided", "fully silent")
    assert outcome([changed_stage("a", False)], effect(problem="rows cannot be matched"), []) == ("TOOL", None)
    # Something differs, but the tool found no changed stage: it cannot say that nothing warned about it.
    assert outcome([follows], effect(3), []) == ("MATERIAL", None)


def test_adds_up():
    assert adds_up([3, -1], 2) == {"sum": 2, "adds_up": True}
    assert adds_up([3, 3], 5) == {"sum": 6, "adds_up": False}
    assert adds_up([3, None], 5) == {"sum": None, "adds_up": None}  # one stage failed when alone


@functools.lru_cache(maxsize=None)
def known_impact():
    return measure_impact(known()[0])


def by_stages(impact):
    return {tuple(c["stages"]): c for c in impact["combinations"]}


def test_effects_alone_and_combined():
    found = {k: (c["predictions_changed"], c["correct_change"]) for k, c in by_stages(known_impact()).items()}
    assert found == {
        ("numpy_only",): (1, 1), ("half_each",): (2, 2), ("pandas_only",): (2, 2),
        ("numpy_only", "half_each"): (2, 2), ("numpy_only", "pandas_only"): (2, 2),
        ("half_each", "pandas_only"): (3, 3), ("numpy_only", "half_each", "pandas_only"): (3, 3)}
    together = by_stages(known_impact())["numpy_only", "half_each", "pandas_only"]
    assert together["predictions_sum"] == {"sum": 5, "adds_up": False}


def test_complete_when_all_changed_stages_are_switched():
    assert known_impact()["complete"] and known_impact()["completeness"] == "passed"


def test_incomplete_when_a_changed_stage_is_missed():
    impact = measure_impact(known()[0], changed=[1, 2], save_as="missed.json")
    assert impact["complete"] is False and impact["completeness"] == "FAILED"
    assert any("predictions" in reason for reason in impact["incomplete_because"])


# --- Regression, with five changed stages ---

@functools.lru_cache(maxsize=None)
def regression():
    folder = Path(tempfile.mkdtemp())
    record("tests.regression_pipeline", folder)
    compare(folder)
    return replay(folder), measure_impact(folder)


def test_regression_counts_changes_above_one_percent_of_the_target_std():
    _, impact = regression()
    assert impact["task"] == {"task": "regression", "target_std": 100.0}
    assert {k[0]: c["predictions_changed"] for k, c in by_stages(impact).items() if len(k) == 1} == {
        "tiny": 0, "one_row": 1, "three_rows": 3, "left": 0, "right": 0}
    assert impact["upgrade"]["predictions_changed"] == 13
    assert impact["metric"] == "RMSE" and impact["metric_old"] == 0 and impact["metric_new"] > 0


def test_all_except_one_shows_what_switching_back_changes():
    replayed_stages, impact = regression()
    assert len(impact["combinations"]) == 11
    assert {s["stage"]: (s["alone"]["predictions_changed"], s["switched_back"]["predictions_changed"], s["material"])
            for s in impact["stages"]} == {
        "tiny": (0, 0, False), "one_row": (1, 1, False), "three_rows": (3, 3, True),
        "left": (0, 10, True), "right": (0, 10, True)}
    text = report("regression", replayed_stages, [], impact)
    assert "outcome: MATERIAL, fully silent" in text and "13 of 200" in text


# --- The cases ---

# Measured in Step 6, and judged here by the definitions in PILOT.md. For uint8_scaling: expected.
OUTCOMES = {
    "dates": ("MATERIAL", "fully silent", ["parse_dates"]), "kmeans": ("MATERIAL", "warned", ["cluster_features"]),
    "adaboost": ("MATERIAL", "fully silent", ["train_and_predict"]), "one_hot": ("MINOR", "fully silent", []),
    "logistic": ("MINOR", "fully silent", []), "knn": ("SAME", None, []),
    "kmeans_adaboost": ("MATERIAL", "warned", ["cluster_features", "train_and_predict"]),
    # Each stage alone, or switched back alone, stops with an error or changes 38% of the predictions.
    "dates_forest": ("MATERIAL", "fully silent", ["parse_dates", "train_and_predict"]),
    "uint8_scaling": ("MATERIAL", "warned", ["scale_pixels"]),
}


@pytest.mark.parametrize("case", CASES)
def test_outcome_of_each_case(case):
    impact = measured(case)
    material = [s["stage"] for s in impact["stages"] if s["material"]]
    code, silent = outcome(replayed(case)["stages"], impact["upgrade"], material)
    assert (code, silent, material) == OUTCOMES[case]


def test_overflow_is_reported_as_warned():
    [stage] = [s for s in replayed("uint8_scaling")["stages"] if s["kind"]]
    assert silence(stage["warnings"]) == expected("uint8_scaling", "EXPECTED_SILENCE")
    category, text = expected("uint8_scaling", "EXPECTED_WARNING")
    [warning] = stage["warnings"]["new"]
    assert stage["warnings"]["old"] == [] and warning["category"] == category and text in warning["message"]
    text = report("uint8", replayed("uint8_scaling"), list(caused("uint8_scaling").values()), measured("uint8_scaling"))
    assert "outcome: MATERIAL, warned" in text and "NumPy, alone or together" in text


def test_uint8_overflow_has_no_rule():
    rules = json.loads((PROJECT / "guard/rules.json").read_text(encoding="utf-8"))
    assert not any("numpy" in rule["target"] for rule in rules["settings"] + rules["solver_checks"])

@functools.lru_cache(maxsize=None)
def measured(case):
    replayed(case)
    return measure_impact(compared(case)[0])


@pytest.mark.parametrize("case", CASES)
def test_completeness_and_failures_match_the_expected_answers(case):
    impact = measured(case)
    assert impact["complete"] == expected(case, "EXPECTED_COMPLETE"), impact["incomplete_because"]
    assert [c["stages"] for c in impact["combinations"] if c["error"]] == expected(case, "EXPECTED_FAILING")


@pytest.mark.parametrize("case", CASES)
def test_completeness_is_not_informative_when_every_stage_was_switched(case):
    # These two cases have only two stages, and both changed.
    answer = "not informative" if case in ("one_hot", "dates_forest") else "passed"
    assert measured(case)["completeness"] == answer
    assert show_complete(measured(case)).startswith(f"completeness check: {answer}")


def test_failing_combination_reports_the_error():
    alone = by_stages(measured("dates_forest"))["parse_dates",]
    assert "train_and_predict in old" in alone["error"] and "ValueError" in alone["error"] and "NaN" in alone["error"]


def test_report_separates_own_change_from_effect():
    # The date change makes no predictions itself, but it changes 38% of the final ones.
    # The model's own change is only in its probabilities.
    text = report("dates", replayed("dates"), list(caused("dates").values()), measured("dates"))
    header, *rows = text.splitlines()[1:]
    own, effect = header.index("own change"), header.index("effect on final predictions")
    [dates] = [r for r in rows if "parse_dates" in r[:own]]
    [model] = [r for r in rows if "train_and_predict" in r[:own]]
    assert dates[own:effect].startswith("value change") and "%" in dates[effect:]
    assert model[own:effect].startswith("value change") and dates[effect:effect + 12] != model[effect:effect + 12]
    assert "restores the old result" in text and "correct" not in text
