import functools
import json
import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cases import run
from guard import environments as env
from tests.test_compare import expected
from tests.test_store import helper

# Each (environment, case) pair is run once and shared by the tests below.
run_once = functools.lru_cache(maxsize=None)(run.run_in)


def both(case):
    if not (env.python_path("old").exists() and env.python_path("new").exists()):
        pytest.skip("run python guard/environments.py first")
    return run_once("old", case), run_once("new", case)


@pytest.mark.parametrize("case", run.CASES)
def test_runs_in_old_and_new_on_the_same_input(case):
    old, new = both(case)
    assert len(old["predictions"]) == len(new["predictions"]) == 300
    # If the generated input differed, a later difference would prove nothing.
    assert old["input_digest"] == new["input_digest"]


@pytest.mark.parametrize("case", run.CASES)
def test_expected_answer_names_a_real_stage(case):
    old, _ = both(case)
    assert old["expected_stage"] is None or old["expected_stage"] in old["stages"]


@pytest.mark.parametrize("case", run.CASES)
def test_predictions_change_only_where_expected(case):
    old, new = both(case)
    changed = run.percent_changed(old["predictions"], new["predictions"]) > 0
    assert changed == old["expect_predictions_change"]


@pytest.mark.parametrize("case", run.CASES)
def test_old_and_new_are_repeatable(case):
    old, new = both(case)
    assert run.run_in("old", case)["predictions"] == old["predictions"]
    assert run.run_in("new", case)["predictions"] == new["predictions"]


def test_libraries_are_told_to_use_one_thread():
    # Several threads make KMeans vary by about 1e-15 between runs, which is
    # enough to flip a borderline prediction even with random_state set.
    settings = run.one_thread()
    assert settings["OMP_NUM_THREADS"] == settings["OPENBLAS_NUM_THREADS"] == "1"


def test_warnings_are_recorded_with_their_stage():
    def quiet(data):
        return data

    def noisy(data):
        for _ in range(3):  # repeats are recorded once
            warnings.warn("default will change", FutureWarning)
        return data + 1

    data, found = run.run_stages([quiet, noisy], 1)
    assert data == 2
    assert found == [{"stage": "noisy", "category": "FutureWarning", "message": "default will change"}]


def test_percent_changed():
    assert run.percent_changed([0, 1, 1, 0], [0, 1, 0, 0]) == 25.0


def test_kind_separates_silent_from_warned():
    warning = {"stage": "kmeans", "category": "FutureWarning", "message": "m"}
    assert run.kind(0.0, "kmeans", [warning]) == "same predictions"
    assert run.kind(5.0, "kmeans", []) == "fully silent"
    assert run.kind(5.0, "kmeans", [warning]) == "warned"
    # A warning from some other stage does not warn about this change.
    assert run.kind(5.0, "scale", [warning]) == "fully silent"


@pytest.mark.parametrize("environment", ["old", "all_but_numpy", "new"])
def test_uint8_divisor_is_as_expected(environment, tmp_path):
    helper(environment, "pipeline", "uint8_scaling", tmp_path)
    items = json.loads((tmp_path / "normal/scale_pixels/settings.json").read_text(encoding="utf-8"))
    [divisor] = [item["value"] for item in items if item["name"] == "divisor"]
    assert divisor == expected("uint8_scaling", "EXPECTED_DIVISOR")[environment]
