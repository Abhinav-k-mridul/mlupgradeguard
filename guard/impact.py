"""Module 8: Impact. How much does each changed stage affect the final result?

Runs the pipeline again with some changed stages in new and ALL others in old,
for every combination of up to four changed stages. The old output is never
pasted back in: that would also erase every earlier change.

Completeness check: switching all changed stages together must reproduce the
full upgrade's result. If it does not, a changed stage was missed. If EVERY stage
was switched, this is simply the full upgrade again, so it is "not informative".
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from guard.recorder import RUNS
from guard.worker import run_module, run_stage

LIMIT = 4  # with more changed stages, only "each alone" and "all together" are run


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
    impact = {"changed": list(names.values()),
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
    sizes = range(1, len(changed) + 1) if len(changed) <= LIMIT else (1, len(changed))
    return [combo for size in sizes for combo in combinations(changed, size)]


def adds_up(alone, together):
    """Do the effects of single stages add up to the effect of all of them? None: cannot be known."""
    if together is None or None in alone:
        return {"sum": None, "adds_up": None}
    return {"sum": sum(alone), "adds_up": sum(alone) == together}


def _run_all(folder, functions, runs, wanted):
    """Run each list of versions, such as (new, old, old). Shared beginnings run only once."""
    done = {(): {"output": "input", "error": None}}

    def run(prefix):
        before, version, i = done[prefix[:-1]], prefix[-1], len(prefix) - 1
        if before["error"]:
            return before
        if len(set(prefix)) == 1:  # so far all old, or all new: already recorded
            return {"output": runs[f"{version}_1"][i]["output"], "error": None}
        name = functions[i].split(":")[1]
        output = f"impact/{i + 1}_{name}/{'-'.join(prefix)}"
        result = run_stage(version, functions[i], folder / before["output"], folder / output)
        if result["ok"]:
            return {"output": output, "error": None}
        error = result["error"]
        reason = f"{error['type']}: " + error["message"].strip().split("\n")[0]
        return {"output": None, "error": f"{name} in {version} fails while {error['during']}: {reason}"}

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
    recorded = {run: store.load(Path(folder) / output) for run, output in impact["recorded"].items()}
    base = recorded["old_1"]
    impact["total"] = len(base["predictions"]) if "predictions" in base else None
    impact["old_correct"] = _correct(base)
    impact["upgrade"] = _effect(base, recorded["new_1"])
    impact["variation"] = {v: _effect(recorded[f"{v}_1"], recorded[f"{v}_2"])["predictions_changed"] for v in ("old", "new")}
    everything = base  # if no stage changed, old itself must equal new
    for combo in impact["combinations"]:
        data = None if combo["error"] else store.load(Path(folder) / combo["output"])
        combo.update(_effect(base, data))
        if combo["stages"] == impact["changed"]:
            everything = data
    if everything is None:
        impact["incomplete_because"] = [impact["combinations"][-1]["error"]]
    else:
        differences, _ = judge({**recorded, "old_1": everything, "old_2": everything})
        impact["incomplete_because"] = [f"{d['item']}, {d['what']}: {d['detail']}" for d in differences]
    impact["complete"] = not impact["incomplete_because"]
    impact["completeness"] = "FAILED" if not impact["complete"] else \
        "not informative" if impact["every_stage_switched"] else "passed"
    (Path(folder) / name).write_text(json.dumps(impact, indent=1), encoding="utf-8")


def _effect(base, data):
    """Compare final results with the all-old run. None means it cannot be measured."""
    import numpy as np

    effect = {"predictions_changed": None, "correct_change": None, "probability_change": None}
    if data is None or "predictions" not in base or len(data["predictions"]) != len(base["predictions"]):
        return effect
    effect["predictions_changed"] = int((np.asarray(base["predictions"]) != np.asarray(data["predictions"])).sum())
    if _correct(base) is not None:
        effect["correct_change"] = _correct(data) - _correct(base)
    if "probabilities" in base and base["probabilities"].shape == data["probabilities"].shape:
        effect["probability_change"] = float(np.abs(base["probabilities"] - data["probabilities"]).max())
    return effect


def _correct(data):
    """Number of right predictions, if the model stage saved the true answers as "targets"."""
    if "predictions" not in data or "targets" not in data:
        return None
    return int((data["predictions"] == data["targets"]).sum())


# --- Printing ---

def show_effect(effect, total):
    """Predictions changed, and how far probabilities moved."""
    if effect.get("error"):
        return f"ERROR, {effect['error']}"
    changed = effect["predictions_changed"]
    if changed is None:
        return "cannot be measured"
    text = f"{changed} of {total} ({100 * changed / total:.1f}%)"
    if effect["probability_change"]:
        text += f", probabilities by up to {effect['probability_change']:.2g}"
    return text


def show_accuracy(effect, total):
    change = effect["correct_change"]
    return "-" if change is None else f"{100 * change / total:+.1f} points"


def show_impact(impact):
    total = impact["total"]
    if total is None:
        return "  impact: the pipeline makes no predictions"
    accuracy = "" if impact["old_correct"] is None else f", accuracy in old {impact['old_correct'] / total:.3f}"
    lines = [f"  impact on the final result ({total} predictions{accuracy}); listed stages in new, all others in old"]
    for combo in impact["combinations"]:
        name = " + ".join(combo["stages"])
        if combo["error"]:
            lines.append(f"      {name}: ERROR, {combo['error']}")
            continue
        lines.append(f"      {name}: predictions changed {show_effect(combo, total)}; "
                     f"accuracy {show_accuracy(combo, total)}")
        if len(combo["stages"]) > 1:
            lines.append(f"          adds up? predictions: {_show_sum(combo['predictions_sum'], combo['predictions_changed'])}; "
                         f"right answers: {_show_sum(combo['correct_sum'], combo['correct_change'])}")
    lines.append(f"      full upgrade: predictions changed {show_effect(impact['upgrade'], total)}; "
                 f"accuracy {show_accuracy(impact['upgrade'], total)}")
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
        "not informative": "every stage was switched, so this is just the full upgrade again",
        "passed": "the changed stages together give the full upgrade's result" if impact["changed"]
                  else "no stage changed, and old equals new",
    }[impact["completeness"]]
    return f"completeness check: {impact['completeness']}, {reason}"


if __name__ == "__main__":
    _measure(*sys.argv[1:])
