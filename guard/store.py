"""Module 4: Evidence store.

Saves the data going into or out of a stage, so that another environment can
load exactly the same thing. One folder holds:

    arrays.npz      every array and table column
    settings.json   how to rebuild the data, plus plain settings

Pickle is never used: it can break between library versions and can run code.
Anything that cannot be kept exactly is refused with a TypeError.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Missing values that JSON has no word for. A real text "NaT" is saved with
# quotes, so it cannot be confused with these.
SPECIAL = {"NaT": pd.NaT, "NA": pd.NA}


def save(folder, data):
    """Save a dictionary of tables, arrays and settings."""
    arrays = {}
    items = [{"name": name, **_describe(value, name, arrays)} for name, value in data.items()]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "arrays.npz", **arrays)
    (folder / "settings.json").write_text(json.dumps(items, indent=1), encoding="utf-8")


def load(folder):
    folder = Path(folder)
    items = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    with np.load(folder / "arrays.npz", allow_pickle=False) as arrays:
        return {item["name"]: _rebuild(item, arrays) for item in items}


# --- One item: describe it when saving, rebuild it when loading ---

def _describe(value, name, arrays):
    if type(value) is np.ndarray:
        return {"kind": "array", **_add_array(value, name, arrays)}
    if isinstance(value, np.generic):  # a single NumPy number
        return {"kind": "number", **_add_array(np.asarray(value), name, arrays)}
    if type(value) is pd.Series:
        return {"kind": "series", "label": _label(value.name, name),
                "index": _describe_index(value.index, name, arrays), "values": _add_column(value, name, arrays)}
    if type(value) is pd.DataFrame:
        return {"kind": "table", "labels": [_label(c, name) for c in value.columns],
                "labels_name": _label(value.columns.name, name),
                "index": _describe_index(value.index, name, arrays),
                "columns": [_add_column(value.iloc[:, i], f"{name}, column {c!r}", arrays)
                            for i, c in enumerate(value.columns)]}
    # Everything else must be a plain setting that JSON gives back unchanged.
    try:
        unchanged = repr(json.loads(json.dumps(value))) == repr(value)
    except (TypeError, ValueError):
        unchanged = False
    if not unchanged:
        raise TypeError(f"cannot save {name!r}: {type(value).__name__} is not supported")
    return {"kind": "setting", "value": value}


def _rebuild(item, arrays):
    kind = item["kind"]
    if kind == "setting":
        return item["value"]
    if kind == "array":
        return _get_array(item, arrays)
    if kind == "number":
        return _get_array(item, arrays)[()]
    index = _rebuild_index(item["index"], arrays)
    if kind == "series":
        return _kept(pd.Series, _get_array(item["values"], arrays), index=index, name=item["label"])
    # Number the columns first, so that two columns may share a name.
    table = pd.DataFrame({i: _kept(pd.Series, _get_array(c, arrays), index=index)
                          for i, c in enumerate(item["columns"])}, index=index)
    table.columns = pd.Index(item["labels"], name=item["labels_name"])
    return table


def _describe_index(index, name, arrays):
    label = _label(index.name, name)
    if type(index) is pd.RangeIndex:
        return {"range": [index.start, index.stop, index.step], "label": label}
    if isinstance(index, pd.MultiIndex):
        raise TypeError(f"cannot save {name!r}: a row index with several levels is not supported")
    return {"values": _add_column(index, f"{name}, row index", arrays), "label": label}


def _rebuild_index(item, arrays):
    if "range" in item:
        return pd.RangeIndex(*item["range"], name=item["label"])
    return _kept(pd.Index, _get_array(item["values"], arrays), name=item["label"])


# --- Arrays ---

def _add_column(column, name, arrays):
    if not isinstance(column.dtype, np.dtype):  # category, Int64, dates with a time zone
        raise TypeError(f"cannot save {name}: column type {column.dtype} is not supported")
    return _add_array(column.to_numpy(), name, arrays)


def _add_array(array, name, arrays):
    """Put the array in `arrays` and return how to find it again."""
    key = f"a{len(arrays)}"
    if array.dtype == object:
        # NumPy would need pickle here, so each value is written as JSON text.
        texts = [_to_text(value, name) for value in array.ravel()]
        arrays[key] = np.array(texts, dtype=str).reshape(array.shape)
        return {"key": key, "objects": True}
    if array.dtype.hasobject:
        raise TypeError(f"cannot save {name!r}: array type {array.dtype} is not supported")
    arrays[key] = array
    return {"key": key}


def _get_array(item, arrays):
    array = arrays[item["key"]]
    if not item.get("objects"):
        return array
    result = np.empty(array.size, dtype=object)
    for i, text in enumerate(array.ravel()):
        result[i] = SPECIAL[str(text)] if str(text) in SPECIAL else json.loads(str(text))
    return result.reshape(array.shape)


def _to_text(value, name):
    for text, special in SPECIAL.items():
        if value is special:
            return text
    if value is None or type(value) in (str, bool, int, float):
        return json.dumps(value)
    raise TypeError(f"cannot save {name!r}: it contains a {type(value).__name__}")


def _label(label, name):
    if label is None or type(label) in (str, int):
        return label
    raise TypeError(f"cannot save {name!r}: the name {label!r} is not text or a whole number")


def _kept(build, array, **options):
    """Build a Series or Index, refusing if this pandas would change the type.

    Old pandas, for example, quietly converts dates kept in seconds.
    """
    built = build(array, dtype=object if array.dtype == object else None, **options)
    if built.dtype != array.dtype:
        raise TypeError(f"pandas {pd.__version__} cannot hold {array.dtype}, it gives {built.dtype}")
    return built
