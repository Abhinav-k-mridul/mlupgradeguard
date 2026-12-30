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
from scipy import sparse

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
        "sparse_csr": sparse.csr_matrix(np.array([[0, 1.5, 0], [np.nan, 0, 2]])),
        "sparse_csc": sparse.csc_matrix(np.array([[0, 1], [3, 0]], dtype="int32")),
        "sparse_coo": sparse.coo_matrix(([1.0, 2.0, 5.0], ([0, 0, 1], [1, 1, 0])), shape=(3, 4)),  # a cell given twice
        "sparse_array": sparse.csr_array(np.eye(3, dtype="float32")),
        "sparse_wide_index": wide_index(),
        "sparse_zero_kept": sparse.csr_matrix((np.array([0.0, 7.0]), np.array([0, 1]), np.array([0, 2])), shape=(1, 2)),
        "categories": categories(),
        "category_series": pd.Series(["b", "a", None], dtype=pd.CategoricalDtype(["b", "a", "unused"], ordered=True), name="t"),
        "category_rows": pd.DataFrame({"n": [1, 2]}, index=pd.CategoricalIndex(["x", "y"], name="group")),
        "one_number": np.float64(0.1),
        "settings": {"n_init": 10, "algorithm": None, "tol": 1e-4, "names": ["a", "b"], "on": True},
    }


def wide_index():
    matrix = sparse.csr_matrix(np.eye(2))
    matrix.indices, matrix.indptr = matrix.indices.astype("int64"), matrix.indptr.astype("int64")
    return matrix


def categories():
    """Every kind of category seen in notebooks. pd.cut and pd.qcut make ranges."""
    ages = [1.0, 25.5, np.nan, 80.0]
    return pd.DataFrame({
        "text": pd.Categorical(["S", None, "C", "S"]),
        "order": pd.Categorical(["low", "high", "low", "mid"], categories=["low", "mid", "high"], ordered=True),
        "number": pd.Categorical([3, 1, 2, 1]),
        "decimal": pd.Categorical([0.5, np.nan, 1.5, 0.5]),
        "date": pd.Categorical(pd.to_datetime(["2023-01-15", "2023-01-16", "2023-01-15", None])),
        "range": pd.cut(pd.Series(ages), 4),
        "range_left": pd.cut(pd.Series(ages), [0, 18, 100], right=False),
        "flag": pd.Categorical([True, False, True, None]),
    })


def assert_same(a, b, where):
    """Strict: the type must match too, so True is not 1 and None is not NaN."""
    assert type(a) is type(b), f"{where}: {type(a)} became {type(b)}"
    if isinstance(a, pd.DataFrame):
        assert list(a.columns) == list(b.columns), where
        assert [type(c) for c in a.columns] == [type(c) for c in b.columns], where
        assert_same(a.index, b.index, f"{where} index")
        for i in range(a.shape[1]):
            assert_same(a.iloc[:, i].array, b.iloc[:, i].array, f"{where} column {i}")
    elif isinstance(a, (pd.Series, pd.Index)):
        assert a.name == b.name, where
        assert_same(a.array, b.array, where)
    elif isinstance(a, pd.Categorical):
        assert a.ordered == b.ordered, where
        assert_same(a.categories, b.categories, f"{where} categories")
        assert_same(np.asarray(a.codes), np.asarray(b.codes), f"{where} codes")
    elif isinstance(a, pd.arrays.IntervalArray):
        assert a.closed == b.closed, where
        assert_same(a.left, b.left, where)
        assert_same(a.right, b.right, where)
    elif isinstance(a, pd.api.extensions.ExtensionArray):  # what .array gives for a plain column
        assert_same(a.to_numpy(), b.to_numpy(), where)
    elif sparse.issparse(a):
        assert a.shape == b.shape, where
        for part in ("data", "row", "col") if a.format == "coo" else ("data", "indices", "indptr"):
            assert_same(getattr(a, part), getattr(b, part), f"{where} {part}")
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
    table = pd.DataFrame([[1, 2]], columns=pd.CategoricalIndex(["a", "b"]))  # would come back as plain names
    for value in [sparse.lil_matrix((2, 2)), table, pd.DataFrame({"n": pd.array([1, None], dtype="Int64")}),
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


def narrow():
    """Whole numbers in 32 bits: old pandas can hold them in a column, but not as categories or row labels."""
    hours = pd.Series([5, 7, 5], dtype="int32")
    table = pd.DataFrame({"hour": hours.astype("category"), "plain": hours})
    return {"X": table, "rows": table.set_axis(pd.Index([3, 1, 2], dtype="int32", name="id")),
            "decimal_rows": pd.Series([1.5], index=pd.Index([0.1], dtype="float32"))}


def load_narrow(folder):
    data = store.load(folder)
    X, rows, decimal = data["X"], data["rows"], data["decimal_rows"]
    assert X["hour"].tolist() == [5, 7, 5] and rows.index.tolist() == [3, 1, 2] and rows.index.name == "id"
    assert decimal.index[0] == float(np.float32(0.1))  # exactly the same value, not 0.1
    print(X["hour"].cat.categories.dtype, X["plain"].dtype, rows.index.dtype, decimal.index.dtype)


def refuse_seconds(folder):
    """Seconds as categories or row labels must still be refused in old: they are not numbers."""
    for name in ("categories", "rows"):
        try:
            store.load(Path(folder) / name)
        except TypeError as error:
            print("refused:", error)


def save_seconds_as_labels(folder):
    seconds = pd.Index(np.array(["2023-01-15"], dtype="datetime64[s]"))
    store.save(Path(folder) / "categories", {"X": pd.Series(pd.Categorical(seconds))})
    store.save(Path(folder) / "rows", {"X": pd.Series([1], index=seconds)})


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
     "save_narrow": lambda f: store.save(f, narrow()), "load_narrow": load_narrow,
     "save_seconds_as_labels": save_seconds_as_labels, "refuse_seconds": refuse_seconds,
     "pipeline": pipeline}[command](*arguments)
