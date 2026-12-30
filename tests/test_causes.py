import functools
import json
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from cases.run import CASES
from guard.__main__ import compare
from guard.causes import ALL_BUT_NUMPY, NUMPY, PAIR, candidates, find_causes, show_causes, status
from guard.recorder import record
from guard.replay import replay
from guard.worker import run_module, run_stage
from tests.test_compare import compared, expected
from tests.test_replay import replayed
from tests.test_store import helper


# --- Finding the library calls and their defaults ---

@functools.lru_cache(maxsize=None)
def scanned(version):
    out = Path(tempfile.mkdtemp()) / "scan.json"
    run_module(version, "guard.static_scan", out, "cases.kmeans:cluster_features", "cases.dates:parse_dates",
               "cases.common:scale", "cases.knn:train_and_predict")
    return json.loads(out.read_text(encoding="utf-8"))


def test_scan_finds_calls_and_the_arguments_they_pass():
    calls = scanned("old")
    assert set(calls["cases.kmeans:cluster_features"]) == {"sklearn.cluster.KMeans"}
    assert calls["cases.kmeans:cluster_features"]["sklearn.cluster.KMeans"]["passed"] == ["n_clusters", "random_state"]
    assert "pandas.to_datetime" in calls["cases.dates:parse_dates"]  # called as pd.to_datetime
    assert "sklearn.preprocessing.StandardScaler" in calls["cases.common:scale"]  # imported inside the stage
    assert "sklearn.neighbors.KNeighborsClassifier" in calls["cases.knn:train_and_predict"]


def test_scan_marks_placeholders():
    old, new = (scanned(v)["cases.kmeans:cluster_features"]["sklearn.cluster.KMeans"]["defaults"] for v in ("old", "new"))
    assert old["n_init"] == {"placeholder": "'warn'"}
    assert new["n_init"] == {"value": "auto"}
    dates = scanned("new")["cases.dates:parse_dates"]["pandas.to_datetime"]["defaults"]
    assert dates["infer_datetime_format"] == {"placeholder": "<no_default>"}


# --- Candidate settings ---

def call(passed=(), **defaults):
    return {"T": {"defaults": defaults, "passed": list(passed)}}


def test_changed_default_is_a_candidate():
    [found] = candidates(call(a={"value": 1}, b={"value": 0}), call(a={"value": 2}, b={"value": 0}), [])
    assert (found["argument"], found["old"], found["new"], found["source"]) == ("a", {"value": 1}, {"value": 2}, "changed default")


def test_placeholder_without_a_rule_has_no_testable_value():
    [found] = candidates(call(a={"placeholder": "'warn'"}), call(a={"value": 2}), [])
    assert found["old"] is None and found["new"] == {"value": 2}


def test_rule_gives_the_real_value_of_a_placeholder():
    rule = {"target": "T", "argument": "a", "old": 10, "new": "auto", "source": "docs"}
    [found] = candidates(call(a={"placeholder": "'warn'"}), call(a={"value": "auto"}), [rule])
    assert found["old"] == {"value": 10} and found["source"] == "changed default, real value from rules: docs"


def test_rule_is_a_candidate_even_if_the_default_looks_the_same():
    rule = {"target": "T", "argument": "a", "old": None, "source": "docs"}  # None is a real value, not "unknown"
    [found] = candidates(call(a={"value": None}), call(a={"value": None}), [rule])
    assert found["old"] == {"value": None} and found["new"] is None and found["source"] == "rules: docs"
    assert candidates({}, {}, [rule]) == []  # the stage does not call it


def test_argument_the_stage_sets_itself_is_not_a_candidate():
    assert candidates(call(["a"], a={"value": 1}), call(["a"], a={"value": 2}), []) == []


# --- Changing one setting in a stage ---

@pytest.fixture(scope="module")
def scaled(tmp_path_factory):
    folder = tmp_path_factory.mktemp("scaled")
    helper("old", "pipeline", "kmeans", folder)
    return folder / "normal" / "scale"


def test_setting_is_changed_without_editing_the_stage(scaled, tmp_path):
    stage, override = "cases.kmeans:cluster_features", {"target": "sklearn.cluster.KMeans", "settings": {"n_init": 1}}
    plain = run_stage("old", stage, scaled, tmp_path / "plain")
    changed = run_stage("old", stage, scaled, tmp_path / "changed", override)
    assert plain["override"] is None and changed["override"]["used"]
    assert plain["warnings"] and not changed["warnings"]  # n_init is now given, so no warning
    assert (tmp_path / "plain/arrays.npz").read_bytes() != (tmp_path / "changed/arrays.npz").read_bytes()


def test_setting_the_stage_gives_itself_is_left_alone(scaled, tmp_path):
    override = {"target": "sklearn.cluster.KMeans", "settings": {"n_clusters": 2}}
    result = run_stage("old", "cases.kmeans:cluster_features", scaled, tmp_path, override)
    assert result["ok"] and not result["override"]["used"]


# --- Status ---

def tried(old_in_new=False, new_in_old=False):
    return {"old_in_new": {"works": old_in_new}, "new_in_old": {"works": new_in_old}}


@pytest.mark.parametrize("library,settings,answer", [
    ("pandas", [tried(old_in_new=True)], "confirmed"),
    ("pandas", [tried(), tried(new_in_old=True)], "confirmed"),
    ("pandas", [tried()], "library identified"),
    ("pandas", [], "library identified"),
    (None, [tried()], "unresolved"),
    (None, [], "unresolved"),
])
def test_status(library, settings, answer):
    assert status(library, settings) == answer


def test_status_of_a_library_pair():
    assert status(None, [tried()], pair=PAIR) == "library combination"
    assert status(None, [tried(old_in_new=True)], pair=PAIR) == "confirmed"


# --- A pipeline with known causes ---

@functools.lru_cache(maxsize=None)
def known():
    folder = Path(tempfile.mkdtemp())
    record("tests.cause_pipeline", folder)
    compare(folder)
    replay(folder)
    return folder, {stage["stage"]: stage for stage in find_causes(folder)}


def test_no_guess_when_no_tested_library_reproduces_the_change():
    # Needs pandas and scikit-learn together, a pair that is not tested. NumPy must not be blamed:
    # everything except NumPy already gives the new result.
    _, stages = known()
    half = stages["half_each"]
    assert (half["status"], half["library"], half["fix"]) == ("unresolved", None, None)
    assert {lib: r["result"] for lib, r in half["libraries"].items()} == {
        "pandas": "differs from both", "scikit-learn": "differs from both", "SciPy": "same as old",
        PAIR: "differs from both", ALL_BUT_NUMPY: "same as new"}


def test_numpy_is_identified_when_everything_else_gives_the_old_result():
    # Until 2026-12-30 this stage was "unresolved", because no environment could show NumPy's part.
    _, stages = known()
    stage = stages["numpy_only"]
    assert (stage["status"], stage["library"], stage["fix"]) == ("library identified", NUMPY, None)
    assert {lib: r["result"] for lib, r in stage["libraries"].items()} == {
        "pandas": "same as old", "scikit-learn": "same as old", "SciPy": "same as old", PAIR: "same as old",
        ALL_BUT_NUMPY: "same as old"}


def test_numpy_together_with_another_library_is_identified_too(tmp_path):
    record("tests.cause_pipeline", tmp_path, "TOGETHER")
    compare(tmp_path)
    replay(tmp_path)
    [stage] = find_causes(tmp_path)
    assert (stage["stage"], stage["status"], stage["library"]) == ("needs_numpy_and_pandas", "library identified", NUMPY)
    assert "alone or together" in show_causes([stage])


def test_library_is_identified():
    _, stages = known()
    assert (stages["pandas_only"]["status"], stages["pandas_only"]["library"]) == ("library identified", "pandas")
    assert set(stages) == {"numpy_only", "half_each", "pandas_only"}


def test_pair_is_not_run_when_a_single_library_is_enough():
    folder, stages = known()
    assert PAIR not in stages["pandas_only"]["libraries"]
    assert ALL_BUT_NUMPY not in stages["pandas_only"]["libraries"]
    assert not list(folder.glob("causes/*_pandas_only/sklearn_scipy*"))
    assert not list(folder.glob("causes/*_pandas_only/all_but_numpy*"))
    assert list(folder.glob("causes/*_numpy_only/sklearn_scipy*"))


# --- The cases ---

@functools.lru_cache(maxsize=None)
def caused(case):
    replayed(case)
    folder, _ = compared(case)
    return {stage["stage"]: stage for stage in find_causes(folder)}


@pytest.mark.parametrize("case", CASES)
def test_causes_match_the_expected_answers(case):
    found = {name: (s["status"], s["library"], s["setting"], s["fix"]) for name, s in caused(case).items()}
    assert found == expected(case, "EXPECTED_CAUSES")


def test_change_that_needs_two_libraries():
    logistic = caused("kmeans")["train_and_predict"]
    # The first answer stays on record. It named one library, but none is enough alone.
    assert expected("kmeans", "ORIGINAL_EXPECTED_CAUSES")["train_and_predict"][1] == "scikit-learn"
    assert {library: r["result"] for library, r in logistic["libraries"].items()} == {
        "pandas": "same as old", "scikit-learn": "differs from both", "SciPy": "differs from both", PAIR: "same as new"}
    assert "library combination: scikit-learn + SciPy" in show_causes([logistic])
    assert logistic["fix"] is None


def test_old_adaboost_algorithm_cannot_be_restored():
    [setting] = [s for s in caused("adaboost")["train_and_predict"]["settings"] if s["argument"] == "algorithm"]
    assert not setting["old_in_new"]["works"] and "SAMME" in setting["old_in_new"]["result"]
    assert setting["new_in_old"]["works"]


def test_solver_check_explains_but_does_not_confirm():
    stage = caused("logistic")["train_and_predict"]
    assert stage["solver_checks"] and stage["status"] != "confirmed" and stage["fix"] is None
    for check in stage["solver_checks"]:
        assert check["gap_after"] < check["gap_before"]


def test_causes_do_not_contain_the_expected_answers():
    caused("dates")
    folder, _ = compared("dates")
    assert "EXPECTED" not in (folder / "causes.json").read_text(encoding="utf-8")
