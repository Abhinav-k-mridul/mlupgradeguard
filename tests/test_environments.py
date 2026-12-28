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


@pytest.mark.parametrize("name,library", [("only_pandas", "pandas"), ("only_sklearn", "scikit-learn")])
def test_only_one_library_is_upgraded(name, library):
    changed = [lib for lib in env.OLD if env.ENVIRONMENTS[name][lib] != env.OLD[lib]]
    assert changed == [library]
