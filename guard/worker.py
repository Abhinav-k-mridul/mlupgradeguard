"""Runs ONE stage, in ONE environment, on ONE saved input.

The controller calls run_stage(), which starts this file as a new process in
the chosen environment. The two sides exchange data only through files:

    input folder  ->  stage  ->  output folder (the data, plus result.json)
"""
import importlib
import inspect
import json
import os
import subprocess
import sys
import traceback
import warnings
from pathlib import Path

from guard.environments import python_path

PROJECT = Path(__file__).resolve().parent.parent


# --- Controller side ---

def one_thread():
    """Settings that make NumPy and scikit-learn use one thread.

    Several threads add numbers in a varying order. The tiny rounding differences
    can flip a borderline prediction, which would look like an upgrade change.
    """
    return {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run_module(environment, module, *arguments):
    """Run one of the tool's own modules inside an environment, and stop if it fails."""
    done = subprocess.run([str(python_path(environment)), "-m", module, *map(str, arguments)],
                          cwd=PROJECT, env=one_thread(), capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        raise RuntimeError(f"{module} {' '.join(map(str, arguments))} failed in {environment}:\n{done.stderr}")


def run_stage(environment, stage, input_folder, output_folder, override=None):
    """Run a stage, named like "cases.dates:parse_dates", and save its output.

    `override` changes library settings that the stage does not give itself:
    {"target": "sklearn.cluster.KMeans", "settings": {"n_init": 10}}

    Returns {"ok", "settings", "override", "warnings", "error"}. The error is None, or says what the
    worker was doing ("during"), the error type, its message and the traceback.
    """
    output_folder = Path(output_folder).resolve()
    output_folder.mkdir(parents=True, exist_ok=True)
    # Remove results of an earlier run, so they cannot be mistaken for this one's.
    for name in ("result.json", "arrays.npz", "settings.json"):
        (output_folder / name).unlink(missing_ok=True)

    done = subprocess.run([str(python_path(environment)), "-m", "guard.worker", stage,
                           str(Path(input_folder).resolve()), str(output_folder), json.dumps(override)],
                          cwd=PROJECT, env=one_thread(), capture_output=True, text=True, errors="replace")
    result = output_folder / "result.json"
    if done.returncode == 0 and result.exists():
        return json.loads(result.read_text(encoding="utf-8"))
    # The process died before it could report, for example in a library's C code.
    crash = {"ok": False, "settings": {}, "override": None, "warnings": [], "error": {
        "during": "running the worker", "type": "WorkerCrashed",
        "message": f"{stage} in {environment}: exit code {done.returncode}", "traceback": done.stderr}}
    result.write_text(json.dumps(crash, indent=1), encoding="utf-8")
    return crash


# --- Inside the environment ---

def run_stages(stages, data):
    """Run the stages in order. Return the final data and the warnings of each stage."""
    found = []
    for stage in stages:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")  # include warnings Python hides by default
            data = stage(data)
        for w in caught:
            entry = {"stage": stage.__name__, "category": w.category.__name__, "message": str(w.message)}
            if entry not in found:
                found.append(entry)
    return data, found


def settings_of(function):
    """The stage's settings: its arguments other than the data, with their values."""
    arguments = list(inspect.signature(function).parameters.values())[1:]
    return {a.name: a.default for a in arguments}


def override_settings(target, settings):
    """Replace a library function by one that adds the given settings, wherever the
    project uses it. Returns a dictionary whose "used" says if this had any effect."""
    module, name = target.rsplit(".", 1)
    original = getattr(importlib.import_module(module), name)
    report = {"target": target, "settings": settings, "used": False}

    def replacement(*args, **given):
        added = {key: value for key, value in settings.items() if key not in given}
        report["used"] = report["used"] or bool(added)
        return original(*args, **given, **added)

    setattr(sys.modules[module], name, replacement)
    for loaded in list(sys.modules.values()):  # also "from sklearn.cluster import KMeans" in project files
        path = getattr(loaded, "__file__", None) or "site-packages"
        if str(PROJECT) in path and "site-packages" not in path:
            for key, value in list(vars(loaded).items()):
                if value is original:
                    setattr(loaded, key, replacement)
    return report


def work(stage, input_folder, output_folder, override="null"):
    override = json.loads(override)
    settings, found, error = {}, [], None
    during = "loading the stage"
    try:
        from guard import store  # imported here because the controller has no NumPy

        module, function = stage.split(":")
        function = getattr(importlib.import_module(module), function)
        settings = settings_of(function)
        if override:
            override = override_settings(override["target"], override["settings"])
        during = "loading the input"
        data = store.load(input_folder)
        during = "running the stage"
        data, found = run_stages([function], data)
        during = "saving the output"
        store.save(output_folder, data)
    except Exception as e:
        error = {"during": during, "type": type(e).__name__, "message": str(e),
                 "traceback": traceback.format_exc()}
    result = {"ok": error is None, "settings": settings, "override": override, "warnings": found, "error": error}
    (Path(output_folder) / "result.json").write_text(json.dumps(result, indent=1, default=repr), encoding="utf-8")


if __name__ == "__main__":
    work(*sys.argv[1:])
