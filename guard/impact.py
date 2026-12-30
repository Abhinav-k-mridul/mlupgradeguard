"""Module 8: Impact. How much does each changed stage affect the final result?

Runs the pipeline again with some changed stages in new and ALL others in old:
every combination of up to four changed stages. With more than four, each one
alone, all except one, and all together. The old output is never pasted back in:
that would also erase every earlier change.

A stage changes the final result materially if switching it alone to new, or
switching only it back to old, changes at least 1% of the final predictions or
causes an error in the stage (guard/definitions.py, from evaluation/PILOT.md). If
the tool cannot load or save the data for a run, that is its own limit: the
"problem" is kept, and the effect "cannot be measured".

Completeness check: switching all changed stages together must reproduce the
full upgrade's result. If it does not, a changed stage was missed. If EVERY stage
was switched, this is simply the full upgrade again, so it is "not informative".
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from guard.definitions import changed_predictions, final_predictions, is_stage_error, match_rows, materially_changed
from guard.recorder import RUNS
from guard.worker import run_module, run_stage

LIMIT = 4  # up to this many changed stages, every combination is run


def measure_impact(folder, changed=None, save_as="impact.json"):
    """`changed` lists stage numbers. By default, the stages replay calls changed."""
    folder = Path(folder).resolve()
    functions = _read(folder / "stages.json")
    runs = {run: _read(folder / f"{run}.json") for run in RUNS}
    if changed is None:
        changed = [s["number"] for s in _read(folder / "replay.json")["stages"] if s["verdict"].startswith("changed")]
    names = {number: runs["old_1"][number - 1]["stage"] for number in changed}

    combos = combinations_to_run(changed)
    versions = {combo: tuple("new" if i in combo else "old" for i in range(1, len(functions) + 1)) for combo in combos}
    final = _run_all(folder, functions, runs, set(versions.values()))
    impact = {"task": _read(folder / "task.json"), "changed": list(names.values()),
              "every_stage_switched": len(changed) == len(functions),
              "recorded": {run: steps[-1]["output"] for run, steps in runs.items()},
              "combinations": [{"stages": [names[i] for i in combo], **final[versions[combo]]} for combo in combos]}

    path = folder / save_as
    path.write_text(json.dumps(impact, indent=1), encoding="utf-8")
    run_module("new", "guard.impact", folder, save_as)  # the numbers need NumPy
    impact = _read(path)
    alone = {c["stages"][0]: c for c in impact["combinations"] if len(c["stages"]) == 1}
    for combo in impact["combinations"]:
        if len(combo["stages"]) > 1:
            for what in ("predictions", "correct"):
                key = "predictions_changed" if what == "predictions" else "correct_change"
                combo[f"{what}_sum"] = adds_up([alone[name][key] for name in combo["stages"]], combo[key])
    path.write_text(json.dumps(impact, indent=1), encoding="utf-8")
    return impact


def combinations_to_run(changed):
    n = len(changed)
    sizes = range(1, n + 1) if n <= LIMIT else (1, n - 1, n)
    return [combo for size in sizes for combo in combinations(changed, size)]


def adds_up(alone, together):
    """Do the effects of single stages add up to the effect of all of them? None: cannot be known."""
    if together is None or None in alone:
        return {"sum": None, "adds_up": None}
    return {"sum": sum(alone), "adds_up": sum(alone) == together}


def _run_all(folder, functions, runs, wanted):
    """Run each list of versions, such as (new, old, old). Shared beginnings run only once."""
    done = {(): {"output": "input", "error": None, "problem": None}}

    def run(prefix):
        before, version, i = done[prefix[:-1]], prefix[-1], len(prefix) - 1
        if before["output"] is None:
            return before
        if len(set(prefix)) == 1:  # so far all old, or all new: already recorded
            return {"output": runs[f"{version}_1"][i]["output"], "error": None, "problem": None}
        name = functions[i].split(":")[1]
        output = f"impact/{i + 1}_{name}/{'-'.join(prefix)}"
        result = run_stage(version, functions[i], folder / before["output"], folder / output)
        if result["ok"]:
            return {"output": output, "error": None, "problem": None}
        error = result["error"]
        reason = f"{error['type']}: " + error["message"].strip().split("\n")[0]
        text = f"{name} in {version} fails while {error['during']}: {reason}"
        own = is_stage_error(error)
        return {"output": None, "error": text if own else None, "problem": None if own else text}

    with ThreadPoolExecutor(4) as pool:
        for length in range(1, len(functions) + 1):
            prefixes = sorted({versions[:length] for versions in wanted})
            done.update(zip(prefixes, list(pool.map(run, prefixes))))
    return {versions: done[versions] for versions in wanted}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# --- Inside the new environment ---

def _measure(folder, name):
    from guard import store
    from guard.compare import judge

    impact = _read(Path(folder) / name)
    task = impact["task"]
    recorded = {run: store.load(Path(folder) / output) for run, output in impact["recorded"].items()}
    base = recorded["old_1"]
    impact["total"] = None if final_predictions(base) is None else len(final_predictions(base))
    impact["old_correct"] = _correct(base, task)
    impact["metric"], impact["metric_old"] = _metric(base, task)
    impact["metric_new"] = _metric(recorded["new_1"], task)[1]
    impact["upgrade"] = _effect(base, recorded["new_1"], task)
    impact["variation"] = {v: _effect(recorded[f"{v}_1"], recorded[f"{v}_2"], task)["predictions_changed"]
                           for v in ("old", "new")}
    everything = base  # if no stage changed, old itself must equal new
    finals = {(): (base, None, None)}  # stages in new: (final data, error, problem)
    for combo in impact["combinations"]:
        data = store.load(Path(folder) / combo["output"]) if combo["output"] else None
        finals[tuple(combo["stages"])] = (_only_final(data), combo["error"], combo["problem"])
        combo.update(_effect(base, data, task, combo["problem"]))
        if combo["stages"] == impact["changed"]:
            everything = data
    impact["stages"] = [_one_stage(stage, impact, finals) for stage in impact["changed"]]
    if everything is None:
        _, error, problem = finals[tuple(impact["changed"])]
        impact["incomplete_because"] = [error or problem]
    else:
        differences, _ = judge({**recorded, "old_1": everything, "old_2": everything}, task)
        impact["incomplete_because"] = [f"{d['item']}, {d['what']}: {d['detail']}" for d in differences]
    impact["complete"] = not impact["incomplete_because"]
    impact["completeness"] = "FAILED" if not impact["complete"] else \
        "not informative" if impact["every_stage_switched"] else "passed"
    if everything is None and problem:
        impact["complete"], impact["completeness"] = None, "cannot be measured"
    (Path(folder) / name).write_text(json.dumps(impact, indent=1), encoding="utf-8")


def _only_final(data):
    """What is needed to compare final results, so that large tables need not stay in memory."""
    return data and {name: data[name] for name in ("predictions", "probabilities", "targets", "metric", "row_ids") if name in data}


def _one_stage(stage, impact, finals):
    """The effect of one changed stage in both directions: alone in new, and, starting from
    all changed stages in new, only this one back in old."""
    data, error, problem = finals[(stage,)]
    together, together_error, together_problem = finals[tuple(impact["changed"])]
    without, without_error, without_problem = finals[tuple(s for s in impact["changed"] if s != stage)]
    alone = {"error": error, **_effect(finals[()][0], data, impact["task"], problem)}
    back = {"error": without_error, **_effect(together, without, impact["task"], without_problem or together_problem or together_error)}
    return {"stage": stage, "alone": alone, "switched_back": back, "material": materially_changed(alone, back)}


def _effect(base, data, task, problem=None):
    """Compare two final results. None means it cannot be measured, and "problem" says why."""
    import numpy as np

    effect = {"predictions_changed": None, "total": None, "rows_only_one": None, "shared_changed": None,
              "correct_change": None, "probability_change": None, "largest_change": None, "metric_change": None,
              "problem": problem}
    if base is None or data is None or final_predictions(base) is None or final_predictions(data) is None:
        return effect
    in_old, in_new, only_one, effect["problem"] = match_rows(base, data)
    if effect["problem"]:
        return effect
    old, new = final_predictions(base)[in_old], final_predictions(data)[in_new]
    if old.shape != new.shape:
        return {**effect, "problem": f"predictions have shapes {old.shape} and {new.shape}"}
    effect["shared_changed"] = int(changed_predictions(old, new, task).sum())
    effect["rows_only_one"] = only_one
    effect["predictions_changed"] = effect["shared_changed"] + (only_one or 0)
    effect["total"] = len(old) + (only_one or 0)
    if _correct(base, task) is not None and not only_one:  # with other rows, these numbers cannot be compared
        effect["correct_change"] = _correct(data, task) - _correct(base, task)
    if len(old) and "probabilities" in base and "probabilities" in data:
        before, after = np.asarray(base["probabilities"])[in_old], np.asarray(data["probabilities"])[in_new]
        if before.shape == after.shape:
            effect["probability_change"] = float(np.abs(before - after).max())
    if len(old) and task["task"] == "regression":
        effect["largest_change"] = float(np.nanmax(np.abs(old.astype(float) - new.astype(float))))
    before, after = _metric(base, task)[1], _metric(data, task)[1]
    if before is not None and after is not None:
        effect["metric_change"] = after - before
    return effect


def _correct(data, task):
    """Number of right classes, if the model stage saved the true answers as "targets"."""
    predictions = final_predictions(data)
    if predictions is None or "targets" not in data or task["task"] == "regression":
        return None
    return int((predictions == _flat(data["targets"])).sum())


def _metric(data, task):
    """The notebook's own score if it saved one as "metric", else accuracy or RMSE if the
    true answers are known. Otherwise it is not available: never guessed."""
    import numpy as np

    if "metric" in data:
        return "the notebook's own metric", float(data["metric"])
    predictions = final_predictions(data)
    if predictions is None or "targets" not in data:
        return None, None
    if task["task"] == "classification":
        return "accuracy", _correct(data, task) / len(predictions)
    return "RMSE", float(np.sqrt(np.mean((predictions.reshape(-1).astype(float) - _flat(data["targets"])) ** 2)))


def _flat(values):
    import numpy as np

    return np.asarray(values).reshape(-1)


# --- Printing ---

def show_effect(effect):
    """Predictions changed, and how far probabilities moved."""
    if effect.get("error"):
        return f"ERROR, {effect['error']}"
    changed, total, only_one = effect["predictions_changed"], effect["total"], effect["rows_only_one"]
    if changed is None:
        return "cannot be measured" + (f": {effect['problem']}" if effect["problem"] else "")
    text = f"{changed} of {total} ({100 * changed / total:.1f}%)"
    if only_one is not None:  # rows were matched by row_ids
        text += f": {only_one} rows predicted in only one version, {effect['shared_changed']} of {total - only_one} shared rows changed"
    if effect["probability_change"]:
        text += f", probabilities by up to {effect['probability_change']:.2g}"
    if effect["largest_change"]:
        text += f", values by up to {effect['largest_change']:.3g}"
    return text


def show_metric(effect, impact):
    """The change in the metric. Accuracy is shown in points, so 1 point is 1% of the predictions."""
    if effect["metric_change"] is None:
        return "cannot be measured" if impact["metric"] else "not available"
    if impact["metric"] == "accuracy":
        if effect["correct_change"] is None:  # other rows: each version's accuracy on its own rows
            return f"{100 * effect['metric_change']:+.1f} points"
        return f"{100 * effect['correct_change'] / impact['total']:+.1f} points"
    return f"{effect['metric_change']:+.3g}"


def show_impact(impact):
    total = impact["total"]
    if total is None:
        return "  impact: the pipeline makes no predictions"
    metric = impact["metric"] or "metric"
    in_old = f"{metric} in old {impact['metric_old']:.3f}" if impact["metric"] else "metric not available"
    lines = [f"  impact on the final result ({total} predictions, {in_old}); listed stages in new, all others in old"]
    for combo in impact["combinations"]:
        name = " + ".join(combo["stages"])
        if combo["error"]:
            lines.append(f"      {name}: ERROR, {combo['error']}")
            continue
        lines.append(f"      {name}: predictions changed {show_effect(combo)}; "
                     f"{metric} {show_metric(combo, impact)}")
        if len(combo["stages"]) > 1:
            line = f"          adds up? predictions: {_show_sum(combo['predictions_sum'], combo['predictions_changed'])}"
            if impact["old_correct"] is not None and not any(c["rows_only_one"] for c in impact["combinations"]):
                line += f"; right answers: {_show_sum(combo['correct_sum'], combo['correct_change'])}"
            lines.append(line)
    if len(impact["stages"]) > 1:
        lines += [f"      only {s['stage']} switched back to old: predictions changed {show_effect(s['switched_back'])}"
                  for s in impact["stages"]]
    lines.append(f"      full upgrade: predictions changed {show_effect(impact['upgrade'])}; "
                 f"{metric} {show_metric(impact['upgrade'], impact)}")
    if any(impact["variation"].values()):
        lines.append(f"      normal variation: old {impact['variation']['old']}, new {impact['variation']['new']} predictions")
    return "\n".join(lines)


def _show_sum(sums, together):
    if sums["adds_up"] is None:
        return "cannot be known, as a stage could not be measured alone"
    return f"{'yes' if sums['adds_up'] else 'no'} (sum alone {sums['sum']}, together {together})"


def show_complete(impact):
    reason = {
        "FAILED": "a changed stage may be missing: " + "; ".join(impact["incomplete_because"]),
        "cannot be measured": "a limit of the tool: " + "; ".join(impact["incomplete_because"]),
        "not informative": "every stage was switched, so this is just the full upgrade again",
        "passed": "the changed stages together give the full upgrade's result" if impact["changed"]
                  else "no stage changed, and old equals new",
    }[impact["completeness"]]
    return f"completeness check: {impact['completeness']}, {reason}"


if __name__ == "__main__":
    _measure(*sys.argv[1:])
