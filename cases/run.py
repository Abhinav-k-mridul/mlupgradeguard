"""Runs the test cases in the old and new environments and prints a table.

Usage:  python -m cases.run

This file is used in two ways. The controller (no arguments) starts one process
per environment. Inside that process it is called with a case name, runs the
case, and prints the result as JSON.
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard.environments import python_path

CASES = ["dates", "kmeans", "adaboost", "one_hot", "logistic"]
PROJECT = Path(__file__).resolve().parent.parent


# --- Inside one environment ---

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


def digest(data):
    """Short fingerprint of a case's input, to prove both versions got the same one."""
    import numpy as np

    text = json.dumps({key: np.asarray(value).tolist() for key, value in data.items()})
    return hashlib.sha256(text.encode()).hexdigest()


def run_case(name):
    case = importlib.import_module(f"cases.{name}")
    data = case.load()
    input_digest = digest(data)  # taken first: a stage could modify its input
    result, found = run_stages(case.STAGES, data)
    predictions = result["predictions"]
    return {
        "expected_stage": case.EXPECTED_STAGE,
        "expect_predictions_change": case.EXPECT_PREDICTIONS_CHANGE,
        "stages": [stage.__name__ for stage in case.STAGES],
        "input_digest": input_digest,
        "predictions": predictions.tolist(),
        "accuracy": float((predictions == result["y"][-len(predictions):]).mean()),
        "warnings": found,
    }


# --- Controller ---

def one_thread():
    """Settings that make NumPy and scikit-learn use one thread.

    Several threads add numbers in a varying order. The tiny rounding differences
    can flip a borderline prediction, which would look like an upgrade change.
    """
    return {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run_in(environment, name):
    """Run one case in a separate process of the given environment."""
    done = subprocess.run([str(python_path(environment)), "-m", "cases.run", name],
                          cwd=PROJECT, env=one_thread(), capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{name} failed in {environment}:\n{done.stderr}")
    return json.loads(done.stdout)


def percent_changed(before, after):
    return 100 * sum(a != b for a, b in zip(before, after)) / len(before)


def kind(changed, stage, found):
    """Was a prediction change fully silent, or did the changed stage give a warning?"""
    if changed == 0:
        return "same predictions"
    return "warned" if any(w["stage"] == stage for w in found) else "fully silent"


def main():
    print(f"{'case':10s}{'expected stage':19s}{'old acc':>8s}{'new acc':>9s}{'changed':>9s}"
          f"{'rerun old/new':>15s}  {'kind':18s}warnings old/new")
    notes = []
    for name in CASES:
        # Each version runs twice, to measure normal variation. All four run together.
        with ThreadPoolExecutor(4) as pool:
            old, old2, new, new2 = pool.map(run_in, ["old", "old", "new", "new"], [name] * 4)
        if old["input_digest"] != new["input_digest"]:
            sys.exit(f"{name}: old and new did not get the same input")
        changed = percent_changed(old["predictions"], new["predictions"])
        variation = " / ".join(f"{percent_changed(a['predictions'], b['predictions']):.1f}%"
                               for a, b in ((old, old2), (new, new2)))
        label = kind(changed, old["expected_stage"], old["warnings"] + new["warnings"])
        print(f"{name:10s}{old['expected_stage'] or 'none':19s}{old['accuracy']:8.3f}{new['accuracy']:9.3f}"
              f"{changed:8.1f}%{variation:>15s}  {label:18s}{len(old['warnings'])} / {len(new['warnings'])}")
        for version, result in (("old", old), ("new", new)):
            notes += [f"{name}, {version}, {w['stage']}: {w['category']}: {w['message']}" for w in result["warnings"]]
    print("\nWarnings:", *(notes or ["none"]), sep="\n  ")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(run_case(sys.argv[1])))
    else:
        main()
