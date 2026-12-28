"""Module 2 (first part): which library functions does a stage call, and with
which defaults? Reads the stage's source code; it does not run the stage.

Runs inside an environment:
    python -m guard.static_scan out.json cases.kmeans:cluster_features ...

It finds calls by name, such as KMeans(...) or pd.to_datetime(...). It cannot
see calls on objects, such as table.fillna(...), because the code does not say
what type the object has. Step 8 will extend this file.
"""
import ast
import importlib
import inspect
import json
import sys
import textwrap
from pathlib import Path

LIBRARIES = {"numpy", "scipy", "pandas", "sklearn"}
# Defaults that only say "not given". The library picks the real value inside.
PLACEHOLDERS = ("warn", "deprecated")


def library_calls(function, seen=None):
    """Returns {"sklearn.cluster.KMeans": {"defaults": {...}, "passed": [...]}}."""
    seen = set() if seen is None else seen
    seen.add(function)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    names = dict(function.__globals__)
    for node in ast.walk(tree):  # imports written inside the function
        if isinstance(node, ast.ImportFrom):
            module = importlib.import_module(node.module)
            names.update({a.asname or a.name: getattr(module, a.name) for a in node.names})

    found = {}
    for node in ast.walk(tree):
        called = _resolve(node.func, names) if isinstance(node, ast.Call) else None
        if not callable(called) or not getattr(called, "__module__", None):
            continue
        if called.__module__.split(".")[0] in LIBRARIES:
            new = {_public_name(called): {"defaults": _defaults(called), "passed": _passed(node, called)}}
        elif inspect.isfunction(called) and called not in seen and _in_project(called):
            new = library_calls(called, seen)  # a helper such as fit_and_predict
        else:
            continue
        for name, call in new.items():
            if name in found:  # called twice: count an argument only if both calls pass it
                call["passed"] = [a for a in call["passed"] if a in found[name]["passed"]]
            found[name] = call
    return found


def _resolve(node, names):
    """Find the object behind a name like KMeans or pd.to_datetime."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _resolve(node.value, names)
        return getattr(owner, node.attr, None) if inspect.ismodule(owner) else None
    return None


def _in_project(function):
    return "site-packages" not in (inspect.getsourcefile(function) or "site-packages") \
        and function.__module__ in sys.modules and not function.__module__.startswith("guard")


def _public_name(called):
    """sklearn.cluster._kmeans.KMeans -> sklearn.cluster.KMeans, the same name in every version."""
    parts = called.__module__.split(".")
    for i in range(1, len(parts) + 1):
        module = ".".join(parts[:i])
        if getattr(sys.modules.get(module), called.__name__, None) is called:
            return f"{module}.{called.__name__}"
    return f"{called.__module__}.{called.__name__}"


def _defaults(called):
    try:
        arguments = inspect.signature(called).parameters.values()
    except ValueError:  # written in C, without a signature
        return {}
    return {a.name: _default(a.default) for a in arguments if a.default is not a.empty}


def _default(value):
    plain = value is None or type(value) in (str, bool, int, float)
    return {"value": value} if plain and value not in PLACEHOLDERS else {"placeholder": repr(value)}


def _passed(node, called):
    """Names of the arguments given in the call."""
    try:
        names = list(inspect.signature(called).parameters)
    except ValueError:
        names = []
    return names[:len(node.args)] + [k.arg for k in node.keywords if k.arg]


if __name__ == "__main__":
    result = {}
    for name in sys.argv[2:]:
        module, function = name.split(":")
        result[name] = library_calls(getattr(importlib.import_module(module), function))
    Path(sys.argv[1]).write_text(json.dumps(result, indent=1), encoding="utf-8")
