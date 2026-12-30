import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from guard import environments as env


@pytest.mark.parametrize("name", env.ENVIRONMENTS)
def test_versions_are_exact(name):
    if not env.python_path(name).exists():
        pytest.skip("run python guard/environments.py first")
    assert env.installed_versions(name) == env.ENVIRONMENTS[name]


@pytest.mark.parametrize("name,library", [("only_pandas", "pandas"), ("only_sklearn", "scikit-learn"),
                                          ("only_scipy", "scipy")])
def test_only_one_library_is_upgraded(name, library):
    changed = [lib for lib in env.OLD if env.ENVIRONMENTS[name][lib] != env.OLD[lib]]
    assert changed == [library]


def test_pair_upgrades_exactly_two_libraries():
    changed = {lib: v for lib, v in env.ENVIRONMENTS["sklearn_scipy"].items() if v != env.OLD[lib]}
    assert changed == {"scikit-learn": env.NEW["scikit-learn"], "scipy": env.NEW["scipy"]}


def test_all_but_numpy_differs_from_new_only_in_numpy():
    assert env.ENVIRONMENTS["all_but_numpy"] == {**env.NEW, "numpy": env.OLD["numpy"]}
