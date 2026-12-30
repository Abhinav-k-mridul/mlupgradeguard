"""Module 7: Causes. For each changed stage: which library, and which setting?

1. Library: run the stage with only pandas, only scikit-learn, or only SciPy
   upgraded. A library is named only if it gives the new result by itself. If
   none does, scikit-learn and SciPy are upgraded together. If that is not it
   either, everything EXCEPT NumPy is upgraded: if the result is still the old
   one, the change needs NumPy. Whether NumPy is enough alone cannot be tested.
2. Setting: collect candidates (defaults that changed, and guard/rules.json) and
   test each one: the old value in new, and the new value in old.
3. Status:
       confirmed            changing a setting gave the other version's result
       library identified   one library was found, but no setting works
       library combination  only the pair gives the new result, and no setting works
       unresolved           none of these
A fix is suggested only if the old value restored the old result in new.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from guard.replay import SIDES, compare_groups
from guard.worker import run_module, run_stage

ONLY = {"pandas": "only_pandas", "scikit-learn": "only_sklearn", "SciPy": "only_scipy"}
PAIR = "scikit-learn + SciPy"  # environment sklearn_scipy
ALL_BUT_NUMPY = "everything except NumPy"  # environment all_but_numpy
NUMPY = "NumPy, alone or together with another library"
RULES = json.loads((Path(__file__).parent / "rules.json").read_text(encoding="utf-8"))


def find_causes(folder):
    """Find the cause of every changed stage in a replayed pipeline."""
    folder = Path(folder).resolve()
    functions = _read(folder / "stages.json")
    changed = [s for s in _read(folder / "replay.json")["stages"] if s["verdict"].startswith("changed")]
    calls = {version: _scan(folder, version, functions) if changed else {} for version in ("old", "new")}

    tests = _Tests(folder)
    plans = [_plan(tests, stage, functions[stage["number"] - 1], calls) for stage in changed]
    tests.run()
    # More libraries at once, only where fewer were not enough.
    for name, environment in ((PAIR, "sklearn_scipy"), (ALL_BUT_NUMPY, "all_but_numpy")):
        for stage, (libraries, _, _) in zip(changed, plans):
            if not _able(tests, libraries):
                libraries[name] = _plan_library(tests, stage, functions[stage["number"] - 1], environment)
        tests.run()
    result = [_conclude(tests, stage, plan) for stage, plan in zip(changed, plans)]
    (folder / "causes.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def candidates(old_calls, new_calls, rules):
    """Settings that may explain a change. A value is {"value": x}, or None if it cannot be tested."""
    rules = {(r["target"], r["argument"]): r for r in rules}
    found = []
    for target in [t for t in old_calls if t in new_calls]:
        old, new = old_calls[target], new_calls[target]
        passed = set(old["passed"]) | set(new["passed"])
        for argument in [a for a in old["defaults"] if a in new["defaults"] and a not in passed]:
            before, after = old["defaults"][argument], new["defaults"][argument]
            rule = rules.get((target, argument))
            if before == after and not rule:
                continue
            if rule:  # the rules file holds the real values
                values = [{"value": rule[version]} if version in rule else None for version in ("old", "new")]
                source = f"rules: {rule['source']}"
                if before != after:
                    source = f"changed default, real value from {source}"
            else:  # a placeholder such as "warn" is not a value that can be tested
                values = [default if "value" in default else None for default in (before, after)]
                source = "changed default"
            found.append({"target": target, "argument": argument, "old": values[0], "new": values[1], "source": source})
    return found


def status(library, settings, pair=None):
    if any(s["old_in_new"]["works"] or s["new_in_old"]["works"] for s in settings):
        return "confirmed"
    return "library identified" if library else "library combination" if pair else "unresolved"


# --- Planning, running and reading the tests ---

class _Tests:
    """Collects test runs and comparisons, then does all new ones together in run()."""

    def __init__(self, folder):
        self.folder, self.jobs, self.groups, self.compared = folder, [], [], 0

    def add(self, stage, function, name, environment, override=None):
        """Run a stage twice in an environment. Returns the two output folders."""
        given = stage[_side(stage)]["input"]
        outputs = [f"causes/{stage['number']}_{stage['stage']}/{name}_{i}" for i in (1, 2)]
        self.jobs += [(environment, function, self.folder / given, self.folder / output, override) for output in outputs]
        return outputs

    def compare(self, stage, first, second):
        """Compare two pairs of outputs, with the same rule as Steps 4 and 5. Returns its place in groups."""
        self.groups.append({"input": stage[_side(stage)]["input"],
                            "outputs": dict(zip(("old_1", "old_2", "new_1", "new_2"), [*first, *second]))})
        return len(self.groups) - 1

    def run(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda job: run_stage(*job), self.jobs))
        if self.groups[self.compared:]:
            self.groups[self.compared:] = compare_groups(self.folder, self.groups[self.compared:], "cause_groups.json")
        self.jobs, self.compared = [], len(self.groups)

    def result(self, output):
        return _read(self.folder / output / "result.json")


def _side(stage):
    """The input on which the stage differs: the old one, unless it differs only on the new one."""
    return next(side for side in SIDES if stage[side]["differences"])


def _recorded(stage, version):
    outputs = stage[_side(stage)]["outputs"]
    return [outputs[f"{version}_1"], outputs[f"{version}_2"]]


def _plan_library(tests, stage, function, environment):
    outputs = tests.add(stage, function, environment, environment)
    return {version: tests.compare(stage, _recorded(stage, version), outputs) for version in ("new", "old")}


def _able(tests, libraries):
    """The libraries, or the pair, that give the new result by themselves."""
    return [name for name, places in libraries.items()
            if name != ALL_BUT_NUMPY and tests.groups[places["new"]]["differences"] == []]


def _needs_numpy(tests, libraries):
    """With everything except NumPy upgraded, is the result still the old one, and not the new one?"""
    if ALL_BUT_NUMPY not in libraries:
        return False
    to_new, to_old = (tests.groups[libraries[ALL_BUT_NUMPY][version]]["differences"] for version in ("new", "old"))
    return bool(to_new) and to_old == []


def _plan(tests, stage, function, calls):
    old, new = _recorded(stage, "old"), _recorded(stage, "new")
    libraries = {name: _plan_library(tests, stage, function, environment) for name, environment in ONLY.items()}

    settings = candidates(calls["old"][function], calls["new"][function], RULES["settings"])
    for number, setting in enumerate(settings):
        # Old value in new should give the old result, and the other way round.
        for way, environment, value, goal in (("old_in_new", "new", setting["old"], old),
                                              ("new_in_old", "old", setting["new"], new)):
            setting[way] = None
            if value:
                override = {"target": setting["target"], "settings": {setting["argument"]: value["value"]}}
                outputs = tests.add(stage, function, f"setting{number}_{way}", environment, override)
                setting[way] = {"outputs": outputs, "group": tests.compare(stage, goal, outputs)}

    checks = []
    if _gap(stage[_side(stage)]["differences"]):
        for number, rule in enumerate(RULES["solver_checks"]):
            if rule["target"] in calls["old"][function] and rule["target"] in calls["new"][function]:
                pair = [tests.add(stage, function, f"solver{number}_{version}", version, rule) for version in ("old", "new")]
                checks.append({**rule, "outputs": sum(pair, []), "group": tests.compare(stage, *pair)})
    return libraries, settings, checks


def _conclude(tests, stage, plan):
    libraries, settings, checks = plan
    able = _able(tests, libraries)
    pair = PAIR if PAIR in able else None
    library = None if pair else " or ".join(able) or None  # "or": each gives the new result by itself
    if _needs_numpy(tests, libraries):
        library = NUMPY
    libraries = {name: _library_result(*(tests.groups[places[v]] for v in ("new", "old")))
                 for name, places in libraries.items()}

    for setting in settings:
        setting["old_in_new"] = _setting_result(tests, setting["old_in_new"], "restores the old result")
        setting["new_in_old"] = _setting_result(tests, setting["new_in_old"], "gives the new result")
    working = sorted((s for s in settings if s["old_in_new"]["works"] or s["new_in_old"]["works"]),
                     key=lambda s: not s["old_in_new"]["works"])  # those that restore the old result first
    best = working[0] if working else None
    name = best and best["target"].split(".")[-1]
    return {
        "stage": stage["stage"], "number": stage["number"], "tested_on": _side(stage),
        "status": status(library, settings, pair), "library": library or pair, "libraries": libraries,
        "setting": f"{name}({best['argument']})" if best else None,
        "fix": f"{name}({best['argument']}={best['old']['value']!r})" if best and best["old_in_new"]["works"] else None,
        "settings": settings,
        "solver_checks": [_solver_result(tests, stage, check) for check in checks],
    }


def _library_result(to_new, to_old):
    if to_new["differences"] is None:
        return {"result": f"not possible: {to_new['problem']}"}
    if not to_new["differences"]:
        return {"result": "same as new"}
    return {"result": "differs from both" if to_old["differences"] else "same as old"}


def _setting_result(tests, test, goal):
    if test is None:
        return {"works": False, "result": "not tested: no known value for this version"}
    result = tests.result(test["outputs"][0])
    group = tests.groups[test["group"]]
    if result["error"]:  # an error is never a restored result, even if the other version fails too
        return {"works": False, "result": f"fails with {result['error']['type']}: {_first_line(result['error']['message'])}"}
    if not result["override"]["used"]:
        return {"works": False, "result": "the stage does not use this setting"}
    works = group["differences"] == []
    return {"works": works, "result": goal if works else group["problem"] or f"no: {_worst(group['differences'])}"}


def _solver_result(tests, stage, check):
    """Does a stricter solver shrink the gap between versions? That explains it, but is not a fix."""
    group = tests.groups[check["group"]]
    results = [tests.result(output) for output in check["outputs"]]
    errors = [r["error"]["message"] for r in results if r["error"]]
    return {"settings": check["settings"], "source": check["source"],
            "gap_before": _gap(stage[_side(stage)]["differences"]),
            "gap_after": None if errors or group["differences"] is None else _gap(group["differences"]),
            "problem": _first_line(errors[0]) if errors else group["problem"],
            "warnings": sorted({f"{w['category']}: {_first_line(w['message'])}" for r in results for w in r["warnings"]})}


def _gap(differences):
    """Largest numeric difference, such as in probabilities. 0 means within the tolerance."""
    return max((d["size"] for d in differences if (d["what"], d["label"]) == ("values", "value change")), default=0.0)


def _worst(differences):
    d = differences[0]
    return f"{d['item']}, {d['what']}: {d['detail']}"


def _scan(folder, version, functions):
    out = folder / f"scan_{version}.json"
    run_module(version, "guard.static_scan", out, *functions)
    return _read(out)


def _first_line(text):
    return text.strip().split("\n")[0]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_causes(stages):
    if not stages:
        return "  causes: no changed stage"
    lines = []
    for stage in stages:
        name = stage["library"] or "no tested library gives the new result, so none is named"
        lines.append(f"  cause of {stage['number']} {stage['stage']}: {stage['status']}: {name}")
        lines += [f"      upgrading {'' if library == ALL_BUT_NUMPY else 'only '}{library}: {r['result']}"
                  for library, r in stage["libraries"].items()]
        for s in stage["settings"]:
            shown = [repr(v["value"]) if v else "?" for v in (s["old"], s["new"])]
            lines.append(f"      setting {s['target'].split('.')[-1]}({s['argument']}), {shown[0]} -> {shown[1]}: "
                         f"old value in new: {s['old_in_new']['result']}; new value in old: {s['new_in_old']['result']}")
        for c in stage["solver_checks"]:
            after = f"cannot be measured: {c['problem']}" if c["gap_after"] is None else \
                f"{c['gap_before']:.2g} -> {c['gap_after']:.2g}" if c["gap_after"] else f"{c['gap_before']:.2g} -> within 1e-06"
            meaning = "explanation, not a confirmed fix" if c["gap_after"] is not None and c["gap_after"] < c["gap_before"] else "explains nothing"
            lines.append(f"      solver check {c['settings']}: gap {after} ({meaning})" + "".join(f"; {w}" for w in c["warnings"]))
    return "\n".join(lines)
