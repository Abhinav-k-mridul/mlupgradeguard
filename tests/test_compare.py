import ast
import functools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from cases.run import CASES
from guard.__main__ import compare, show
from guard.environments import python_path
from guard.recorder import RUNS, record

CHECKS = re.findall(r"^def (check_\w+)", (PROJECT / "tests/compare_checks.py").read_text(encoding="utf-8"), re.M)


# --- Small hand-made data ---

@functools.lru_cache
def check_results():
    result = Path(tempfile.mkdtemp()) / "checks.json"
    done = subprocess.run([str(python_path("new")), "-m", "tests.compare_checks", str(result)],
                          cwd=PROJECT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(result.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CHECKS)
def test_comparator(name):
    if not python_path("new").exists():
        pytest.skip("run python guard/environments.py first")
    error = check_results()[name]
    assert error is None, error


# --- The test cases ---

@functools.lru_cache(maxsize=None)
def compared(case):
    """Record and compare a case once. Returns its folder and {stage: comparison}."""
    if not (python_path("old").exists() and python_path("new").exists()):
        pytest.skip("run python guard/environments.py first")
    folder = Path(tempfile.mkdtemp())
    record(f"cases.{case}", folder)
    return folder, {stage["stage"]: stage for stage in compare(folder)}


def expected(case, name):
    """Read an expected answer from the case file. Only tests may do this."""
    tree = ast.parse((PROJECT / f"cases/{case}.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(line.value) for line in tree.body
                if isinstance(line, ast.Assign) and line.targets[0].id == name)


def found(stage):
    return {(d["item"], d["what"]): d for d in stage["differences"]}


@pytest.mark.parametrize("case", CASES)
def test_differences_start_at_the_expected_stage(case):
    _, stages = compared(case)
    differing = [name for name, stage in stages.items() if stage["label"] != "same"]
    assert (differing[0] if differing else None) == expected(case, "EXPECTED_STAGE")


@pytest.mark.parametrize("case", CASES)
def test_prediction_change_is_reported_only_where_expected(case):
    _, stages = compared(case)
    changed = any(stage["label"] == "prediction change" for stage in stages.values())
    assert changed == expected(case, "EXPECT_PREDICTIONS_CHANGE")


def test_dates_case_shows_differences():
    _, stages = compared("dates")
    missing = found(stages["parse_dates"])["X", "missing values"]
    assert missing["label"] == "value change" and missing["size"] == 802
    assert found(stages["train_and_predict"])["predictions", "values"]["label"] == "prediction change"


def test_no_change_case_shows_none():
    _, stages = compared("knn")
    assert {name: stage["label"] for name, stage in stages.items()} == {"scale": "same", "train_and_predict": "same"}


def test_logistic_matches_its_corrected_label():
    assert expected("logistic", "ORIGINAL_EXPECTED_STAGE") is None  # the first answer stays on record
    _, stages = compared("logistic")
    stage = stages[expected("logistic", "EXPECTED_STAGE")]
    assert stage["label"] == expected("logistic", "EXPECTED_LABEL") == "value change"
    assert list(found(stage)) == [("probabilities", "values")]


def test_one_hot_stage_is_representation_only():
    _, stages = compared("one_hot")
    assert stages["one_hot"]["label"] == "representation only"
    assert "uint8 -> bool" in found(stages["one_hot"])["X", "data type"]["detail"]


@pytest.mark.parametrize("case", CASES)
def test_same_version_runs_do_not_vary(case):
    _, stages = compared(case)
    assert [stage["normal_variation"] for stage in stages.values()] == [[]] * len(stages)


@pytest.mark.parametrize("case", CASES)
def test_model_stage_saves_probabilities(case):
    folder, _ = compared(case)
    last = json.loads((folder / "old_1.json").read_text(encoding="utf-8"))[-1]
    items = json.loads((folder / last["output"] / "settings.json").read_text(encoding="utf-8"))
    assert {"predictions", "probabilities"} <= {item["name"] for item in items}


# --- Recorder ---

def test_every_stage_is_recorded_with_settings_and_warnings():
    folder, _ = compared("kmeans")
    assert RUNS == ["old_1", "old_2", "new_1", "new_2"]
    for run in RUNS:
        steps = json.loads((folder / f"{run}.json").read_text(encoding="utf-8"))
        assert [step["stage"] for step in steps] == ["scale", "cluster_features", "train_and_predict"]
        assert steps[1]["settings"] == {"n_clusters": 25, "random_state": 0}
        assert len(steps[1]["warnings"]) == (1 if run.startswith("old") else 0)
        assert [step["input"] for step in steps[1:]] == [step["output"] for step in steps[:-1]]
        for step in steps:
            assert (folder / step["input"] / "arrays.npz").exists()
            assert (folder / step["output"] / "arrays.npz").exists()


def test_unmarked_stage_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="unmarked.*@stage"):
        record("tests.bad_pipelines", tmp_path, "UNMARKED")


@pytest.mark.parametrize("pipeline,message", [
    ("tests.no_task_pipeline", "TASK"), ("tests.no_target_pipeline", "target")])
def test_pipeline_must_say_what_it_predicts(pipeline, message, tmp_path):
    # Guessing would be wrong: predicted bike counts are whole numbers, but not classes.
    with pytest.raises(RuntimeError, match=message):
        record(pipeline, tmp_path)


def test_failing_stage_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="(?s)broken failed in old_1.*bad value"):
        record("tests.bad_pipelines", tmp_path, "FAILING")


def test_table_lists_every_stage_in_order():
    _, stages = compared("dates")
    text = show("dates", list(stages.values()))
    places = [text.index(name) for name in ["parse_dates", "date_features", "scale", "train_and_predict"]]
    assert places == sorted(places)
    assert "missing 0 -> 802" in text


# --- The expected answers stay out of the tool ---

def test_tool_never_mentions_the_expected_answers():
    for file in (PROJECT / "guard").glob("*.py"):
        assert "EXPECT" not in file.read_text(encoding="utf-8"), file


def test_evidence_does_not_contain_the_expected_answers():
    folder, _ = compared("dates")
    for file in folder.rglob("*.json"):
        assert "expect" not in file.read_text(encoding="utf-8").lower(), file
