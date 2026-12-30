"""Module 5: Comparator.

Compares what each stage gave in old and in new. It reads only the evidence
folder made by the recorder, and it does NOT say which stage caused a change:
a later stage may differ only because its input differs.

Runs inside the new environment, because old pandas cannot hold every type.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from guard import LABELS, store
from guard.definitions import CLASSIFICATION, changed_predictions, final_predictions, limit

TOLERANCE = 1e-6  # numbers closer than this count as equal (CLAUDE.md, rule 13)


# --- Whole recording: decide what is beyond normal variation ---

def compare_evidence(folder):
    """Compare every stage. Returns one dictionary per stage, in pipeline order."""
    folder = Path(folder)
    runs = {run: json.loads((folder / f"{run}.json").read_text(encoding="utf-8"))
            for run in ("old_1", "old_2", "new_1", "new_2")}
    task = read_task(folder)
    result = []
    for steps in zip(*runs.values()):
        step = dict(zip(runs, steps))
        data = {run: (store.load(folder / s["input"]), store.load(folder / s["output"])) for run, s in step.items()}
        input_differences, _ = judge({run: before for run, (before, _) in data.items()}, task)
        differences, normal_variation = judge(_made_by_stage(data), task)
        result.append({
            "stage": step["old_1"]["stage"],
            "label": max([d["label"] for d in differences], key=LABELS.index, default="same"),
            "input_differs": bool(input_differences),
            "differences": differences,
            "normal_variation": normal_variation,
            "settings": step["old_1"]["settings"],
            "warnings": {version: _all_warnings(step[f"{version}_1"], step[f"{version}_2"])
                         for version in ("old", "new")},
        })
    return result


def read_task(folder):
    """What the pipeline predicts, as saved by the recorder."""
    path = Path(folder) / "task.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else CLASSIFICATION


def judge(data, task=CLASSIFICATION):
    """Compare two old and two new outputs. Returns the differences beyond normal
    variation, and the normal variation itself. Used for recordings and replays."""
    between = [_by_key(_compare_outcomes(data[old], data[new], task))
               for old in ("old_1", "old_2") for new in ("new_1", "new_2")]
    within = {version: _by_key(_compare_outcomes(data[f"{version}_1"], data[f"{version}_2"], task))
              for version in ("old", "new")}
    differences = []
    for key, difference in between[0].items():
        smallest = min(pair[key]["size"] if key in pair else 0 for pair in between)
        normal = max(pair[key]["size"] if key in pair else 0 for pair in within.values())
        # A change is claimed only if EVERY old/new pair differs by more
        # than any two runs of the same version do.
        if smallest > normal:
            differences.append(difference)
    return differences, [{**d, "version": version} for version, pair in within.items() for d in pair.values()]


@dataclass
class Failure:
    """The outcome of a stage that stopped with an error instead of giving data."""
    type: str
    message: str


def _compare_outcomes(old, new, task):
    failed = [isinstance(outcome, Failure) for outcome in (old, new)]
    if all(failed):
        if old.type == new.type:
            return []
        return [_difference("stage", "error", "error in one version", 1, f"fails with {old.type} -> {new.type}")]
    if any(failed):
        version, failure = ("old", old) if failed[0] else ("new", new)
        reason = failure.message.strip().split("\n")[0]
        return [_difference("stage", "error", "error in one version", 1,
                            f"{version} fails with {failure.type}: {reason}")]
    return compare_data(old, new, task)


# --- Replays: the same rule, with both versions on the same input ---

def compare_groups(folder, name):
    """Each group has one "input" and four "outputs" of a stage. Adds their differences."""
    path = Path(folder) / name
    groups = json.loads(path.read_text(encoding="utf-8"))
    for group in groups:
        group.update(_compare_group(Path(folder), group))
    path.write_text(json.dumps(groups, indent=1), encoding="utf-8")


def _compare_group(folder, group):
    given = store.load(folder / group["input"])
    outcomes = {}
    for run, output in group["outputs"].items():
        result = json.loads((folder / output / "result.json").read_text(encoding="utf-8"))
        error = result["error"]
        if error is None:
            outcomes[run] = store.load(folder / output)
        elif error["during"] in ("running the stage", "running the worker"):
            outcomes[run] = Failure(error["type"], error["message"])
        else:
            # The stage itself never ran, or its result could not be saved. That
            # is a limit of this tool, not a change in the stage.
            return {"differences": None, "normal_variation": [],
                    "problem": f"{run} failed while {error['during']}: {error['type']}: {error['message']}"}
    worked = {run: (given, data) for run, data in outcomes.items() if not isinstance(data, Failure)}
    differences, normal_variation = judge({**outcomes, **(_made_by_stage(worked) if worked else {})}, read_task(folder))
    return {"differences": differences, "normal_variation": normal_variation, "problem": None}


def _by_key(differences):
    return {(d["item"], d["what"]): d for d in differences}


def _all_warnings(first, second):
    return first["warnings"] + [w for w in second["warnings"] if w not in first["warnings"]]


def _made_by_stage(data):
    """Keep only what the stage made. Items that every run passed on untouched
    (such as the target y) were already compared at the stage that made them."""
    first_input, first_output = next(iter(data.values()))
    untouched = [name for name in first_output
                 if all(name in before and name in after
                        and not compare_item(name, before[name], after[name], tolerance=0)
                        for before, after in data.values())]
    return {run: {name: value for name, value in after.items() if name not in untouched}
            for run, (_, after) in data.items()}


# --- Two outputs of one stage ---

def compare_data(old, new, task=CLASSIFICATION):
    """List the differences between two dictionaries of data."""
    if all("probabilities" in data and "predictions" not in data for data in (old, new)):
        # The pipeline outputs only probabilities, so its predictions are the classes at 0.5.
        old, new = ({**data, "predictions": final_predictions(data)} for data in (old, new))
    found = []
    for name in [*old, *(n for n in new if n not in old)]:
        if name in old and name in new:
            found += compare_item(name, old[name], new[name], task=task)
        else:
            found.append(_difference(name, f"only in {'old' if name in old else 'new'}", "value change", 1, ""))
    return found


def _difference(item, what, label, size, detail):
    return {"item": item, "what": what, "label": label, "size": float(size), "detail": detail}


def compare_item(name, a, b, tolerance=TOLERANCE, task=CLASSIFICATION):
    found = []
    # A changed prediction gets its own label. In a regression, one that moved only a little is a value change.
    changed = "prediction change" if name == "predictions" else "value change"
    regression = task if name == "predictions" and task["task"] == "regression" else None

    def add(what, label, size, detail):
        found.append(_difference(name, what, label, size, detail))

    if not (_is_data(a) and _is_data(b)):  # plain settings, such as a dictionary
        if a != b:
            add("values", changed, 1, f"{a!r} -> {b!r}")
        return found

    if type(a) is not type(b):
        add("container", "representation only", 1, f"{type(a).__name__} -> {type(b).__name__}")
        if not (sparse.issparse(a) and sparse.issparse(b)):
            a, b = _full(a), _full(b)
    if sparse.issparse(a):
        if a.shape != b.shape:
            add("shape", changed, 1, f"{a.shape} -> {b.shape}")
        else:
            _compare_parts([_stored_cells(a, b)], a, b, add, changed, tolerance)
        return found
    if isinstance(a, pd.Series):
        if a.name != b.name:
            add("name", "representation only", 1, f"{a.name!r} -> {b.name!r}")
        a, b = a.to_frame("values"), b.to_frame("values")
    if isinstance(a, pd.DataFrame):
        a, b = _match_columns(a, b, add, changed)
        a, b = _match_rows(a, b, add, changed)
    else:
        a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        add("shape", changed, 1, f"{a.shape} -> {b.shape}")
        return found

    # A table is compared column by column; an array is one single part.
    if isinstance(a, pd.DataFrame):
        parts = [(a.iloc[:, i], b.iloc[:, i]) for i in range(a.shape[1])]
    else:
        parts = [(a, b)]
    _compare_parts(parts, a, b, add, changed, tolerance, regression)
    return found


def _is_data(value):
    return sparse.issparse(value) or isinstance(value, (np.ndarray, np.generic, pd.Series, pd.DataFrame, int, float))


def _full(value):
    return value.toarray() if sparse.issparse(value) else np.asarray(value)


def _stored_cells(a, b):
    """The cells that at least one of two sparse matrices stores. All others are zero in
    both, so a large matrix never has to be written out in full."""
    a, b = a.tocsr().copy(), b.tocsr().copy()
    a.sum_duplicates()
    b.sum_duplicates()
    stored = [sparse.csr_matrix((np.ones(m.nnz), m.indices, m.indptr), shape=m.shape) for m in (a, b)]
    rows, columns = (stored[0] + stored[1]).nonzero()
    if not len(rows):  # nothing is stored; keep the types
        return a.data[:0], b.data[:0]
    return tuple(np.asarray(m[rows, columns]).ravel() for m in (a, b))


def _match_columns(a, b, add, changed):
    """Report column differences, then line up the columns both tables have."""
    old, new = list(a.columns), list(b.columns)
    if old == new:
        return a, b
    if not (a.columns.is_unique and b.columns.is_unique):
        add("columns", changed, 1, f"{old} -> {new}")
        return a, b
    removed, added = [c for c in old if c not in new], [c for c in new if c not in old]
    if removed or added:
        add("columns", changed, len(removed) + len(added), f"removed {removed}, added {added}")
    both = [c for c in old if c in new]
    if both != [c for c in new if c in old]:
        add("column order", "representation only", 1, f"{old} -> {new}")
    return a[both], b[both]


def _match_rows(a, b, add, changed):
    """Rows are matched by their labels, if both tables have the same labels."""
    if a.index.dtype != b.index.dtype:
        add("row label type", "representation only", 1, f"{a.index.dtype} -> {b.index.dtype}")
    if len(a) != len(b) or a.index.equals(b.index):
        return a, b
    if a.index.is_unique and b.index.is_unique and set(a.index) == set(b.index):
        add("row order", "representation only", 1, "same rows and labels, other order")
        return a, b.loc[a.index]
    different = int((a.index != b.index).sum())
    add("row labels", changed, different, f"{different} of {len(a)} row labels differ")
    return a, b


def _compare_parts(parts, a, b, add, changed, tolerance, regression=None):
    _compare_categories(parts, add)
    types = [f"{x} -> {y}" for x, y in ((_type(x), _type(y)) for x, y in parts) if x != y]
    if types:
        columns = f" ({len(types)} columns)" if len(types) > 1 else ""
        add("data type", "representation only", 1, ", ".join(dict.fromkeys(types)) + columns)

    parts = [(np.asarray(x), np.asarray(y)) for x, y in parts]
    results = [_compare_cells(x, y, tolerance) for x, y in parts]
    cells = int(np.prod(a.shape, dtype=float)) if sparse.issparse(a) else sum(x.size for x, _ in parts)
    total = {key: sum(r[key] for r in results) for key in ("kind", "missing", "missing_old", "missing_new", "values")}
    if total["kind"]:
        add("kind of value", "representation only", total["kind"],
            f"{total['kind']} of {cells} cells, such as None -> nan or True -> 1")
    if total["missing"]:
        add("missing values", changed, total["missing"],
            f"{total['missing']} of {cells} cells differ: missing {total['missing_old']} -> {total['missing_new']}")
    if total["values"]:
        largest = max((r["largest"] for r in results if r["largest"] is not None), default=None)
        unit = next((r["unit"] for r in results if r["unit"]), "")
        percent = 100 * total["values"] / cells
        detail = f"{total['values']} of {cells} cells ({percent:.1f}%)"
        if (changed == "prediction change" and not regression) or largest is None:
            size = percent  # class labels and text have no meaningful distance
        else:
            size = largest
            detail += f", largest {largest:.2g}{unit}"
        if regression:
            moved = int(changed_predictions(np.asarray(a), np.asarray(b), regression).sum())
            detail += f", {moved} changed by more than {limit(regression):.3g} (1% of the target's standard deviation)"
            changed = "prediction change" if moved else "value change"
        add("values", changed, size, detail + _rearranged(a, b))


def _type(column):
    """The data type. For a category, also the type of its values, as both can change."""
    kind = column.dtype
    if not isinstance(kind, pd.CategoricalDtype):
        return str(kind)
    values = kind.categories.dtype
    return "category" if values == object else f"category of {values}"


def _compare_categories(parts, add):
    """The list of categories decides the columns that one-hot encoding makes, even
    if no cell differs."""
    details = []
    for x, y in parts:
        if not all(isinstance(c.dtype, pd.CategoricalDtype) for c in (x, y)):
            continue
        old, new = x.dtype.categories.tolist(), y.dtype.categories.tolist()
        if len(old) != len(new) or not all(_equal(p, q, TOLERANCE) for p, q in zip(old, new)):
            details.append(f"{len(old)} categories {_short(old)} -> {len(new)} categories {_short(new)}")
        if x.dtype.ordered != y.dtype.ordered:
            details.append(f"ordered {x.dtype.ordered} -> {y.dtype.ordered}")
    if details:
        add("categories", "representation only", len(details), "; ".join(details))


def _short(values):
    return "[" + ", ".join(map(str, values[:5])) + (", ...]" if len(values) > 5 else "]")


def _compare_cells(x, y, tolerance):
    """Count differing cells in two arrays of the same shape."""
    x, y = x.ravel(), y.ravel()
    no_x, no_y = pd.isna(x), pd.isna(y)
    result = {"kind": 0, "missing": int((no_x != no_y).sum()), "missing_old": int(no_x.sum()),
              "missing_new": int(no_y.sum()), "values": 0, "largest": None, "unit": ""}
    if x.dtype == y.dtype == object:  # missing in both, but None in one and nan in the other
        result["kind"] = sum(type(p) is not type(q) for p, q in zip(x[no_x & no_y], y[no_x & no_y]))
    x, y = x[~(no_x | no_y)], y[~(no_x | no_y)]
    kinds = x.dtype.kind + y.dtype.kind

    if all(kind in "biuf" for kind in kinds):
        gap = np.zeros(len(x))
        differs = x != y  # equal infinities are left out here, as inf - inf is not a number
        gap[differs] = np.abs(x[differs].astype(float) - y[differs].astype(float))
        if "f" in kinds:  # whole numbers are compared exactly
            differs = gap > tolerance
    elif kinds in ("MM", "mm"):
        differs = x != y
        gap = np.abs(x - y) / np.timedelta64(1, "D")
        result["unit"] = " days"
    else:
        pairs = list(zip(x.tolist(), y.tolist()))
        differs = np.array([not _equal(p, q, tolerance) for p, q in pairs], dtype=bool)
        gap = None
        if x.dtype == y.dtype == object:
            result["kind"] += sum(type(p) is not type(q) and _equal(p, q, tolerance) for p, q in pairs)
    result["values"] = int(differs.sum())
    if gap is not None and result["values"]:
        result["largest"] = float(gap[differs].max())
    return result


def _equal(p, q, tolerance):
    if isinstance(p, pd.Interval) and isinstance(q, pd.Interval):
        return p.closed == q.closed and all(_equal(getattr(p, end), getattr(q, end), tolerance) for end in ("left", "right"))
    if isinstance(p, float) or isinstance(q, float):
        if isinstance(p, (int, float)) and isinstance(q, (int, float)):
            return p == q or abs(p - q) <= tolerance
    return p == q


def _rearranged(a, b):
    """Note when two unlabelled 2D arrays hold the same rows or columns in another order."""
    if isinstance(a, pd.DataFrame) or sparse.issparse(a) or a.ndim != 2:
        return ""
    for rows, x, y in (("rows", a, b), ("columns", a.T, b.T)):
        if sorted(map(repr, x.tolist())) == sorted(map(repr, y.tolist())):
            return f", same {rows} in another order"
    return ""


if __name__ == "__main__" and len(sys.argv) > 2:
    compare_groups(*sys.argv[1:])
elif __name__ == "__main__":
    comparison = compare_evidence(sys.argv[1])
    (Path(sys.argv[1]) / "comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
