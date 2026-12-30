"""Module 3: Recorder.

Marks pipeline functions with @stage, then runs every stage through the worker
and keeps its input, output, settings and warnings. Each version runs twice,
because two runs of the SAME version show how much results vary normally.

A pipeline is a Python file with

    load()          returns the input data
    STAGES          the list of marked functions
    TASK            "classification" or "regression"
    target(data)    regression only: the training target in the loaded data, in the
                    form the notebook outputs (prices, not log prices)

The last stage gives the final predictions as "predictions", or "probabilities".
It may also give the true answers as "targets", or its own score as "metric". If old
and new may predict different rows, it must give the ID or table label of each row as
"row_ids" (an array), so that the predictions can be matched.
The evidence folder then holds:

    input/                      the data from load(), shared by all runs
    old_1/1_parse_dates/ ...    output of each stage (the next stage's input)
    old_1.json ...              the list of stages in one run
    task.json                   what is predicted, and the target's standard deviation
"""
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard.worker import run_module, run_stage

RUNS = ["old_1", "old_2", "new_1", "new_2"]


def stage(function):
    """Marker for a pipeline stage: a function that takes the data and returns the new data.

    Its settings are its other arguments, which must have default values:

        @stage
        def cluster_features(data, n_clusters=25): ...
    """
    function.is_stage = True
    return function


def record(pipeline, folder, stages="STAGES"):
    """Record a pipeline, named like "cases.dates", in old twice and in new twice."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # load() runs once, in old, so every run starts from exactly the same data.
    run_module("old", "guard.recorder", pipeline, folder, stages)
    functions = json.loads((folder / "stages.json").read_text(encoding="utf-8"))
    with ThreadPoolExecutor(len(RUNS)) as pool:
        list(pool.map(lambda run: _record_run(run, functions, folder), RUNS))


def _record_run(run, functions, folder):
    environment = run.split("_")[0]
    steps, current = [], "input"
    for number, function in enumerate(functions, start=1):
        name = function.split(":")[1]
        output = f"{run}/{number}_{name}"
        result = run_stage(environment, function, folder / current, folder / output)
        if not result["ok"]:
            error = result["error"]
            raise RuntimeError(f"{name} failed in {run} while {error['during']}: "
                               f"{error['type']}: {error['message']}\n{error['traceback']}")
        steps.append({"stage": name, "input": current, "output": output,
                      "settings": result["settings"], "warnings": result["warnings"]})
        current = output  # the next stage continues from this output
    (folder / f"{run}.json").write_text(json.dumps(steps, indent=1), encoding="utf-8")


def _prepare(pipeline, folder, stages):
    """Runs inside old: save the pipeline's input and list its stages."""
    from guard import store  # imported here because the controller has no NumPy

    module = importlib.import_module(pipeline)
    functions = getattr(module, stages)
    unmarked = [f.__name__ for f in functions if not getattr(f, "is_stage", False)]
    if unmarked:
        raise SystemExit(f"unmarked functions {unmarked}: add @stage above them")
    data = module.load()
    store.save(Path(folder) / "input", data)
    (Path(folder) / "task.json").write_text(json.dumps(_task(module, data)), encoding="utf-8")
    names = [f"{f.__module__}:{f.__name__}" for f in functions]
    (Path(folder) / "stages.json").write_text(json.dumps(names), encoding="utf-8")


def _task(module, data):
    """What the pipeline predicts. It is never guessed: whole numbers may be classes or counts."""
    task = getattr(module, "TASK", None)
    if task == "classification":
        return {"task": task}
    if task != "regression":
        raise SystemExit(f'{module.__name__} must set TASK = "classification" or "regression"')
    if not hasattr(module, "target"):
        raise SystemExit(f"{module.__name__} is a regression, so it needs a function target(data)")
    import numpy as np

    return {"task": task, "target_std": float(np.nanstd(np.asarray(module.target(data), dtype=float)))}


if __name__ == "__main__":
    _prepare(*sys.argv[1:])
