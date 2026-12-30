"""Module 1: Environment manager.

Creates one isolated Python environment per library version set.
Usage:  python guard/environments.py
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

PYTHON = "3.11"
OLD = {"numpy": "1.24.4", "scipy": "1.10.1", "pandas": "1.5.3", "scikit-learn": "1.3.2"}
NEW = {"numpy": "2.2.6", "scipy": "1.15.3", "pandas": "2.3.3", "scikit-learn": "1.7.2"}

# "only_*" environments upgrade a single library, so a change can be traced to it.
# NumPy has none: pandas 1.5.3 cannot be imported with NumPy 2.
ENVIRONMENTS = {
    "old": OLD,
    "new": NEW,
    "only_pandas": {**OLD, "pandas": NEW["pandas"]},
    "only_sklearn": {**OLD, "scikit-learn": NEW["scikit-learn"]},
    "only_scipy": {**OLD, "scipy": NEW["scipy"]},
    # A pair, for changes that no single library reproduces.
    "sklearn_scipy": {**OLD, "scikit-learn": NEW["scikit-learn"], "scipy": NEW["scipy"]},
    # The other way round: if only this one still gives the old result, NumPy is needed for the change.
    "all_but_numpy": {**NEW, "numpy": OLD["numpy"]},
}

ROOT = Path(__file__).resolve().parent.parent / "envs"


def python_path(name):
    """Path of the Python program inside one environment."""
    return ROOT / name / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def create(name):
    """Create the environment if needed and install its exact versions."""
    if not python_path(name).exists():
        subprocess.run(["uv", "venv", "-q", "--python", PYTHON, str(ROOT / name)], check=True)
    packages = [f"{lib}=={version}" for lib, version in ENVIRONMENTS[name].items()]
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(python_path(name)), *packages], check=True)


def installed_versions(name):
    """Import the libraries inside the environment and return their versions."""
    code = ("import json, numpy, scipy, pandas, sklearn;"
            "print(json.dumps({'numpy': numpy.__version__, 'scipy': scipy.__version__,"
            "'pandas': pandas.__version__, 'scikit-learn': sklearn.__version__}))")
    result = subprocess.run([str(python_path(name)), "-c", code], capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main():
    if shutil.which("uv") is None:
        sys.exit("uv is not installed. See https://docs.astral.sh/uv/")
    for name, expected in ENVIRONMENTS.items():
        create(name)
        found = installed_versions(name)
        print(f"{'OK   ' if found == expected else 'WRONG'} {name:13s} {found}")
        if found != expected:
            sys.exit(f"Expected {expected}")


if __name__ == "__main__":
    main()
