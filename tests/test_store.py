import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from guard.environments import python_path
from guard.worker import one_thread

VERSIONS = ["old", "new"]


def helper(environment, *arguments):
    if not python_path(environment).exists():
        pytest.skip("run python guard/environments.py first")
    done = subprocess.run([str(python_path(environment)), "-m", "tests.helper", *map(str, arguments)],
                          cwd=PROJECT, env=one_thread(), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("saved_in", VERSIONS)
@pytest.mark.parametrize("loaded_in", VERSIONS)
def test_data_is_the_same_after_saving_and_loading(saved_in, loaded_in, tmp_path):
    helper(saved_in, "save", tmp_path)
    helper(loaded_in, "check", tmp_path)


@pytest.mark.parametrize("version", VERSIONS)
def test_unsupported_data_is_refused(version, tmp_path):
    helper(version, "refuse", tmp_path)


def test_no_pickle_is_written(tmp_path):
    helper("old", "save", tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["arrays.npz", "settings.json"]
    with zipfile.ZipFile(tmp_path / "arrays.npz") as arrays:
        for name in arrays.namelist():
            # An object array ('|O') is the only kind NumPy saves with pickle.
            assert b"'|O'" not in arrays.read(name)[:200], name


def test_type_that_old_pandas_cannot_hold_is_refused(tmp_path):
    helper("new", "save_seconds", tmp_path)
    assert "refused" in helper("old", "load_seconds", tmp_path)
    assert "datetime64[s]" in helper("new", "load_seconds", tmp_path)


def test_old_pandas_gets_a_wider_type_only_for_categories_and_row_labels(tmp_path):
    helper("new", "save_narrow", tmp_path)
    assert helper("new", "load_narrow", tmp_path).split() == ["int32", "int32", "int32", "float32"]
    # The plain column keeps its type. All values are checked to be exactly equal.
    assert helper("old", "load_narrow", tmp_path).split() == ["int64", "int32", "int64", "float64"]


def test_other_types_are_still_refused_as_categories_and_row_labels(tmp_path):
    helper("new", "save_seconds_as_labels", tmp_path)
    assert helper("old", "refuse_seconds", tmp_path).count("refused: pandas 1.5.3 cannot hold datetime64[s]") == 2
    assert helper("new", "refuse_seconds", tmp_path) == ""
