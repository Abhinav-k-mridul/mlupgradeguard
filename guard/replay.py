"""Module 6: Two-way replay.

Decides, for each stage whose input or output differs, whether the STAGE changed
or only its input did. Both versions get exactly the same saved input, in two ways:

    on the old input    old and new both run on what old gave this stage
    on the new input    old and new both run on what new gave this stage

    differs on the old input         -> changed
    differs only on the new input    -> changed only on upgraded data
    same both ways                   -> affected only (or not affected, if its
                                        recorded output was the same as well)

A change is "hidden" if the recorded outputs were the same, so that comparing
outputs alone would miss it.

It reads only the evidence folder. It does not say which library or setting
caused a change.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard import LABELS
from guard.recorder import RUNS
from guard.worker import run_module, run_stage

# Which recorded run supplies the input for each way.
SIDES = {"on_old_input": "old_1", "on_new_input": "new_1"}


def replay(folder):
    """Replay every stage whose input or output differs, in a compared pipeline."""
    folder = Path(folder).resolve()
    comparison = _read(folder / "comparison.json")
    functions = _read(folder / "stages.json")
    runs = {run: _read(folder / f"{run}.json") for run in RUNS}

    jobs, stages = [], []
    for i, compared in enumerate(comparison):
        output_differs = compared["label"] != "same"
        if not (output_differs or compared["input_differs"]):
            continue
        stage = {"stage": compared["stage"], "number": i + 1, "output_differs": output_differs,
                 "warnings": compared["warnings"]}
        for side, source in SIDES.items():
            place = f"replay/{i + 1}_{compared['stage']}/{side}"
            stage[side] = {"input": _common_input(folder, runs[source][i]["input"], f"{place}/input"), "outputs": {}}
            jobs += _plan(folder, stage[side], {run: runs[run][i] for run in RUNS}, functions[i], place)
        stages.append(stage)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: job(), jobs))

    compared = iter(compare_groups(folder, [stage[side] for stage in stages for side in SIDES], "replay_groups.json"))
    for stage in stages:
        stage.update({side: next(compared) for side in SIDES})
    for stage in stages:
        found = [stage[side]["differences"] for side in SIDES]
        stage["verdict"] = verdict(*found, output_differs=stage["output_differs"])
        changed = stage["verdict"].startswith("changed")
        stage["hidden"] = changed and not stage["output_differs"]
        # A changed stage is counted once, by its most serious difference either way.
        stage["kind"] = max((d["label"] for side in found for d in side or []), key=LABELS.index) if changed else None
    result = {"first_divergence": first_divergence(comparison), "stages": stages}
    (folder / "replay.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def compare_groups(folder, groups, name):
    """Compare groups of four outputs of one stage on one input. Adds "differences",
    "normal_variation" and "problem" to each. Runs in new, as it needs NumPy."""
    (folder / name).write_text(json.dumps(groups, indent=1), encoding="utf-8")
    run_module("new", "guard.compare", folder, name)
    return _read(folder / name)


def verdict(on_old_input, on_new_input, output_differs=True):
    """Each argument is a list of differences, or None if the tool could not replay."""
    if on_old_input:
        return "changed"
    if on_old_input is None or on_new_input is None:
        return "undecided"
    if on_new_input:
        return "changed only on upgraded data"
    return "affected only" if output_differs else "not affected"


def count_kinds(stages):
    """How many changed stages there are of each kind."""
    return {kind: sum(stage["kind"] == kind for stage in stages) for kind in LABELS[1:]}


def first_divergence(comparison):
    """The simpler rule we compare against: blame the first stage that differs."""
    return next((stage["stage"] for stage in comparison if stage["label"] != "same"), None)


def _plan(folder, side, steps, function, place):
    """List the runs still needed to have two outputs per version on this input.

    A recorded run counts if its input was exactly the same, byte for byte.
    """
    side["outputs"] = dict.fromkeys(RUNS)
    jobs = []
    for run in RUNS:
        if _same_input(folder / steps[run]["input"], folder / side["input"]):
            side["outputs"][run] = steps[run]["output"]
        else:
            side["outputs"][run] = f"{place}/{run}"
            jobs.append(lambda run=run: run_stage(run.split("_")[0], function, folder / side["input"],
                                                  folder / side["outputs"][run]))
    return jobs


def _common_input(folder, given, place):
    """An input that both versions can hold in the same way.

    Old pandas turns 32-bit categories and row labels into 64 bits. New must then get them
    in 64 bits too, or a stage that only passes them on would seem to have changed.
    """
    if '"narrow": true' not in (folder / given / "settings.json").read_text(encoding="utf-8"):
        return given
    try:
        run_module("old", "guard.store", folder / given, folder / place)
    except RuntimeError:  # old cannot load it at all, which the replay itself will report
        return given
    return place


def _same_input(a, b):
    return a == b or all((a / name).read_bytes() == (b / name).read_bytes()
                         for name in ("arrays.npz", "settings.json"))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))
