"""Runs INSIDE an environment. The test files call it, because pytest itself
runs in a Python that has no NumPy or pandas.

Usage:  python -m tests.helper <command> <folder>      (commands are listed at the end)
        python -m tests.helper pipeline <case> <folder>
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from guard import store


def sample():
    """One example of everything the store promises to keep."""
    frame = pd.DataFrame({
        "whole": np.array([1, -2, 2**62], dtype="int64"),
        "small": np.array([1, 2, 255], dtype="uint8"),
        "decimal": [0.1, np.nan, -np.inf],
        "flag": [True, False, True],
        "text": ["café ₹", "", "ends with null\0"],
        "text_missing": ["a", None, np.nan],
        "mixed": pd.Series([True, 1, 1.0], dtype=object),
        "date": np.array(["2023-01-15T10:30:00.123456789", "NaT", "1999-12-31"], dtype="datetime64[ns]"),
        "date_missing_as_object": pd.Series([pd.NaT, pd.NA, "x"], dtype=object),
        7: [0.1 + 0.2, 1e-300, -0.0],  # a column name that is a number
    }, index=[10, 5, 7])
    return {
        "frame": frame,
        "named_rows": pd.DataFrame({"a": [1.5, 2.5]}, index=pd.Index(["r1", "r2"], name="row")),
        "no_rows": frame.iloc[:0],
        "same_name_twice": pd.DataFrame([[1, 2.5]], columns=["a", "a"]),
        "series": pd.Series([1.5, np.nan], name="target"),
        "matrix": np.arange(6, dtype="float32").reshape(2, 3),
        "by_column": np.asfortranarray(np.arange(6.0).reshape(2, 3)),
        "int32": np.array([1, 2], dtype="int32"),
        "bools": np.array([True, False]),
        "dates": np.array(["2023-01-15", "NaT"], dtype="datetime64[ns]"),
        "gaps": np.array(["2023-01-15", "NaT"], dtype="datetime64[ns]") - np.datetime64("2023-01-01", "ns"),
        "objects": np.array([["a", None], [1, False]], dtype=object),
        "one_number": np.float64(0.1),
        "settings": {"n_init": 10, "algorithm": None, "tol": 1e-4, "names": ["a", "b"], "on": True},
    }


def assert_same(a, b, where):
    """Strict: the type must match too, so True is not 1 and None is not NaN."""
    assert type(a) is type(b), f"{where}: {type(a)} became {type(b)}"
    if isinstance(a, pd.DataFrame):
        assert list(a.columns) == list(b.columns), where
        assert [type(c) for c in a.columns] == [type(c) for c in b.columns], where
        assert_same(a.index, b.index, f"{where} index")
        for i in range(a.shape[1]):
            assert_same(a.iloc[:, i].to_numpy(), b.iloc[:, i].to_numpy(), f"{where} column {i}")
    elif isinstance(a, (pd.Series, pd.Index)):
        assert a.name == b.name, where
        assert_same(a.to_numpy(), b.to_numpy(), where)
    elif isinstance(a, np.ndarray):
        assert (a.dtype, a.shape) == (b.dtype, b.shape), f"{where}: {a.dtype} {a.shape}, {b.dtype} {b.shape}"
        if a.dtype == object:
            for x, y in zip(a.ravel(), b.ravel()):
                assert_same(x, y, where)
        else:
            assert a.flags.f_contiguous == b.flags.f_contiguous, where
            assert a.tobytes() == b.tobytes(), where  # exact, including -0.0 and NaN
    else:
        assert repr(a) == repr(b), f"{where}: {a!r} became {b!r}"


def check(folder):
    expected, loaded = sample(), store.load(folder)
    assert list(expected) == list(loaded)
    for name in expected:
        assert_same(expected[name], loaded[name], name)


def refuse(folder):
    """Things the store cannot keep exactly must be refused, not silently altered."""
    for value in [pd.Series(["a"], dtype="category"), pd.DataFrame({"n": pd.array([1, None], dtype="Int64")}),
                  np.array([{"a": 1}], dtype=object), (1, 2), {1: "a"}, object()]:
        try:
            store.save(folder, {"thing": value})
        except TypeError as error:
            assert "thing" in str(error), error
        else:
            raise AssertionError(f"{value!r} was not refused")


def load_seconds(folder):
    try:
        print(store.load(folder)["dates"].dtype)
    except TypeError as error:
        print("refused:", error)


def pipeline(name, folder):
    """Run a case normally, in one process, keeping a copy of every stage's output."""
    case = importlib.import_module(f"cases.{name}")
    data = case.load()
    store.save(Path(folder) / "input", data)
    for stage in case.STAGES:
        data = stage(data)
        store.save(Path(folder) / "normal" / stage.__name__, data)
        print(stage.__name__)


# --- Stages for the worker tests ---

def double(data):
    print("a stage may print")
    data["x"] *= 2  # changes its input in place, on purpose
    return data


def broken(data):
    raise ValueError("bad value in column 'age'")


def returns_unsupported(data):
    return {"x": object()}


def exits(data):
    import os
    os._exit(3)


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    {"save": lambda f: store.save(f, sample()),
     "save_small": lambda f: store.save(f, {"x": np.array([1.0, 2.0])}), "check": check,
     "save_seconds": lambda f: store.save(f, {"dates": pd.Series(np.array(["2023-01-15"], dtype="datetime64[s]"))}),
     "load_seconds": load_seconds, "refuse": refuse,
     "pipeline": pipeline}[command](*arguments)
