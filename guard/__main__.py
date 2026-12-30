"""Record pipelines in old and new, compare them, replay what differs, find the
causes, measure the impact, and print the results.

Usage:  python -m guard cases.dates cases.kmeans ...

The evidence is kept in evidence/<pipeline>/ (not stored in Git).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard import LABELS
from guard.causes import find_causes, show_causes
from guard.definitions import outcome, silence
from guard.impact import measure_impact, show_complete, show_effect, show_impact, show_metric
from guard.recorder import record
from guard.replay import SIDES, count_kinds, replay
from guard.worker import PROJECT, run_module


def compare(folder):
    """Run the comparator in the new environment and return its result."""
    run_module("new", "guard.compare", Path(folder).resolve())
    return json.loads((Path(folder) / "comparison.json").read_text(encoding="utf-8"))


def show(name, stages):
    """One table: every stage in order, with one line per difference."""
    lines = [name, f"  {'stage':20s}{'result':21s}{'normal variation':18s}{'warnings old/new':18s}difference old -> new"]
    for number, stage in enumerate(stages, start=1):
        varies = "yes" if stage["normal_variation"] else "none"
        warned = f"{len(stage['warnings']['old'])} / {len(stage['warnings']['new'])}"
        details = [f"{d['item']}, {d['what']}: {d['detail']}" for d in stage["differences"]] or ["-"]
        lines.append(f"{number} {stage['stage']:20s}{stage['label']:21s}{varies:18s}{warned:18s}{details[0]}")
        lines += [" " * 79 + detail for detail in details[1:]]
    for number, stage in enumerate(stages, start=1):
        lines += [f"  varies between runs of {d['version']}, stage {number}: {d['item']}, {d['what']}: {d['detail']}"
                  for d in stage["normal_variation"]]
        lines += [f"  warning, stage {number}, {version}: {w['category']}: {w['message']}"
                  for version, warnings in stage["warnings"].items() for w in warnings]
    return "\n".join(lines)


def show_replay(result):
    """Each replayed stage, what it did on the same input, and the answer of both rules."""
    lines = []
    if result["stages"]:
        lines.append(f"  {'replay':20s}{'answer':32s}same input to both versions")
    for stage in result["stages"]:
        details = ["hidden: the recorded outputs were the same"] if stage["hidden"] else []
        for side in SIDES:
            name, found = side.replace("_", " "), stage[side]
            if found["problem"]:
                details.append(f"{name}: not possible, {found['problem']}")
            elif not found["differences"]:
                details.append(f"{name}: same")
            for d in found["differences"] or []:
                details.append(f"{name}: {d['label']}: {d['item']}, {d['what']}: {d['detail']}")
            for d in found["normal_variation"]:
                details.append(f"{name}: varies between runs of {d['version']}: {d['item']}, {d['what']}: {d['detail']}")
        lines.append(f"{stage['number']} {stage['stage']:20s}{stage['verdict']:32s}{details[0]}")
        lines += [" " * 54 + detail for detail in details[1:]]
    answers = {}
    for stage in result["stages"]:
        if stage["verdict"] not in ("affected only", "not affected"):
            answers.setdefault(stage["verdict"], []).append(stage["stage"])
    found = "; ".join(f"{answer}: {', '.join(names)}" for answer, names in answers.items())
    lines.append(f"  first-divergence rule: {result['first_divergence'] or 'none'}")
    lines.append(f"  two-way replay:        {found or 'none'}")
    counts = count_kinds(result["stages"])
    lines.append(f"  changed stages: {sum(counts.values())} ({', '.join(f'{n} {kind}' for kind, n in counts.items())})")
    return "\n".join(lines)


def summary(results):
    """One line per pipeline: what each rule finds, and the changed stages by kind."""
    lines = [f"{'summary':24s}{'first divergence':20s}{'changed stages':>14s}" + "".join(f"{k:>22s}" for k in LABELS[1:])]
    for pipeline, result in results.items():
        counts = count_kinds(result["stages"])
        lines.append(f"{pipeline:24s}{result['first_divergence'] or 'none':20s}{sum(counts.values()):14d}"
                     + "".join(f"{n:22d}" for n in counts.values()))
    return "\n".join(lines)


def report(name, replayed, causes, impact):
    """One row per changed stage. A stage's own change (on the same input) and its effect
    on the final predictions (with only this stage in new) are different things."""
    rows = [["changed stage", "own change", "effect on final predictions", f"effect on {impact['metric'] or 'metric'}",
             "material", "silent or warned", "cause"]]
    causes = {cause["stage"]: cause for cause in causes}
    alone = {c["stages"][0]: c for c in impact["combinations"] if len(c["stages"]) == 1}
    material = {s["stage"]: s["material"] for s in impact["stages"]}
    for stage in replayed["stages"]:
        if not stage["kind"]:
            continue
        own = next(d for side in SIDES for d in stage[side]["differences"] or [] if d["label"] == stage["kind"])
        cause, effect = causes.get(stage["stage"]), alone[stage["stage"]]
        rows.append([f"{stage['number']} {stage['stage']}", f"{stage['kind']}: {own['item']}, {own['detail']}",
                     show_effect(effect, impact["total"]), show_metric(effect, impact),
                     {True: "yes", False: "no", None: "cannot be measured"}[material[stage["stage"]]],
                     silence(stage["warnings"]),
                     ": ".join(filter(None, [cause["status"], cause["library"], cause["setting"]])) if cause else "not looked for"])
    widths = [max(len(row[i]) for row in rows) + 3 for i in range(len(rows[0]))]
    lines = [f"REPORT {name}"]
    if len(rows) > 1:
        lines += ["  " + "".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    lines += [f"  {cause['fix']} restores the old result of stage {cause['number']}"
              for cause in causes.values() if cause["fix"]]
    code, silent = outcome(replayed["stages"], impact["upgrade"]["predictions_changed"], impact["total"],
                           [name for name, answer in material.items() if answer])
    effect = "" if impact["total"] is None else f"; final predictions changed: {show_effect(impact['upgrade'], impact['total'])}"
    return "\n".join([*lines, "  " + show_complete(impact), f"  outcome: {code}{f', {silent}' if silent else ''}{effect}"])


def analyse(pipeline):
    folder = PROJECT / "evidence" / pipeline
    record(pipeline, folder)
    stages = compare(folder)
    return stages, replay(folder), find_causes(folder), measure_impact(folder)


def main(pipelines):
    if not pipelines:
        sys.exit(__doc__)
    with ThreadPoolExecutor(2) as pool:  # two pipelines at a time, four processes each
        results = {}
        for pipeline, (stages, result, causes, impact) in zip(pipelines, pool.map(analyse, pipelines)):
            print(show(pipeline, stages), show_replay(result), show_causes(causes), show_impact(impact),
                  report(pipeline, result, causes, impact), sep="\n\n", end="\n\n\n", flush=True)
            results[pipeline] = result
    print(summary(results))
    print("Changed stages include those that changed only on upgraded data. Each is counted once, by its most serious kind.")


if __name__ == "__main__":
    main(sys.argv[1:])
