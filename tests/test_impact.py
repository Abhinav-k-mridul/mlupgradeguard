import functools
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from cases.run import CASES
from guard.__main__ import report
from guard.impact import adds_up, combinations_to_run, measure_impact, show_complete
from tests.test_causes import caused, known
from tests.test_compare import compared, expected
from tests.test_replay import replayed


def test_every_combination_of_up_to_four_stages():
    assert combinations_to_run([1, 3]) == [(1,), (3,), (1, 3)]
    assert len(combinations_to_run([1, 2, 3, 4])) == 15


def test_more_than_four_stages_run_alone_and_all_together():
    assert combinations_to_run([1, 2, 3, 4, 5]) == [(1,), (2,), (3,), (4,), (5,), (1, 2, 3, 4, 5)]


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


# --- The cases ---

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
