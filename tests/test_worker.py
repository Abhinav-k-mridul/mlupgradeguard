import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cases.run import CASES
from guard.worker import run_stage
from tests.test_store import VERSIONS, helper


def contents(folder):
    """Everything saved in a folder, as exact bytes, so even a 1e-16 difference shows."""
    with zipfile.ZipFile(folder / "arrays.npz") as arrays:
        saved = {name: arrays.read(name) for name in arrays.namelist()}
    return saved, json.loads((folder / "settings.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("case", CASES)
def test_worker_matches_the_normal_pipeline(case, version, tmp_path):
    stages = helper(version, "pipeline", case, tmp_path).split()
    current = tmp_path / "input"
    for stage in stages:
        output = tmp_path / "worker" / stage
        result = run_stage(version, f"cases.{case}:{stage}", current, output)
        assert result["ok"], result["error"]
        assert contents(output) == contents(tmp_path / "normal" / stage), stage
        current = output  # the next stage continues from the worker's own output


@pytest.fixture
def small_input(tmp_path):
    helper("old", "save_small", tmp_path / "in")
    return tmp_path / "in"


def test_saved_input_survives_a_stage_that_modifies_it(small_input, tmp_path):
    before = contents(small_input)
    result = run_stage("old", "tests.helper:double", small_input, tmp_path / "out")
    assert result["ok"] and result["error"] is None
    assert contents(small_input) == before
    assert contents(tmp_path / "out") != before


def test_warnings_are_returned(tmp_path):
    helper("old", "pipeline", "kmeans", tmp_path)
    result = run_stage("old", "cases.kmeans:cluster_features", tmp_path / "normal" / "scale", tmp_path / "out")
    assert [(w["stage"], w["category"]) for w in result["warnings"]] == [("cluster_features", "FutureWarning")]


@pytest.mark.parametrize("stage,during,kind,message", [
    ("tests.helper:broken", "running the stage", "ValueError", "bad value in column 'age'"),
    ("tests.helper:returns_unsupported", "saving the output", "TypeError", "x"),
    ("tests.helper:no_such_stage", "loading the stage", "AttributeError", "no_such_stage"),
    ("tests.helper:exits", "running the worker", "WorkerCrashed", "exit code 3"),
])
def test_failure_is_reported_clearly(stage, during, kind, message, small_input, tmp_path):
    result = run_stage("old", stage, small_input, tmp_path / "out")
    assert not result["ok"]
    error = result["error"]
    assert (error["during"], error["type"]) == (during, kind)
    assert message in error["message"]


def test_missing_input_is_reported(tmp_path):
    result = run_stage("old", "tests.helper:double", tmp_path / "nothing", tmp_path / "out")
    assert result["error"]["during"] == "loading the input"


def test_failed_run_leaves_no_earlier_output(small_input, tmp_path):
    out = tmp_path / "out"
    assert run_stage("old", "tests.helper:double", small_input, out)["ok"]
    assert not run_stage("old", "tests.helper:broken", small_input, out)["ok"]
    assert not (out / "arrays.npz").exists() and not (out / "settings.json").exists()
