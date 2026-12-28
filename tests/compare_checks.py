"""Checks of guard/compare.py on small hand-made data. Runs INSIDE the new
environment; tests/test_compare.py starts it and reports each check separately."""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from guard import store
from guard.compare import Failure, compare_data, compare_evidence, judge


def diff(a, b, name="X"):
    """Differences as {what: (label, size, detail)}."""
    return {d["what"]: (d["label"], d["size"], d["detail"]) for d in compare_data({name: a}, {name: b})}


def table(**columns):
    return pd.DataFrame(columns)


def check_identical_data_has_no_difference():
    data = {"X": table(a=[1.0, np.nan], b=["x", None]), "y": np.array([1, 2]), "s": {"k": 1}}
    assert compare_data(data, data) == []


def check_number_tolerance():
    assert diff(np.array([1.0]), np.array([1.0 + 9e-7])) == {}
    label, size, _ = diff(np.array([1.0, 5.0]), np.array([1.0 + 2e-6, 5.0]))["values"]
    assert label == "value change" and abs(size - 2e-6) < 1e-9


def check_whole_numbers_are_compared_exactly():
    big = 2**60
    assert "values" in diff(np.array([big]), np.array([big + 1]))


def check_infinity():
    assert diff(np.array([np.inf]), np.array([np.inf])) == {}
    assert "values" in diff(np.array([np.inf]), np.array([-np.inf]))


def check_type_only_is_representation():
    found = diff(table(p=np.array([1, 0], "uint8")), table(p=[True, False]))
    assert list(found) == ["data type"]
    assert found["data type"][0] == "representation only"
    assert "uint8 -> bool" in found["data type"][2]


def check_text():
    label, _, detail = diff(table(t=["a", "b"]), table(t=["a", "c"]))["values"]
    assert label == "value change" and "1 of 2" in detail


def check_text_one_is_not_number_one():
    assert "values" in diff(np.array(["1"], dtype=object), np.array([1], dtype=object))


def check_dates():
    a, b = (np.array([d, "NaT"], "datetime64[ns]") for d in ("2023-01-02", "2023-02-01"))
    assert diff(a, a) == {}
    label, size, detail = diff(a, b)["values"]
    assert (label, size) == ("value change", 30) and "days" in detail


def check_date_unit_is_representation():
    found = diff(np.array(["2023-01-02"], "datetime64[ns]"), np.array(["2023-01-02"], "datetime64[s]"))
    assert list(found) == ["data type"]


def check_missing_values():
    found = diff(np.array([1.0, 2.0, 3.0]), np.array([1.0, np.nan, np.nan]))
    assert list(found) == ["missing values"]
    label, size, detail = found["missing values"]
    assert (label, size) == ("value change", 2) and "0 -> 2" in detail


def check_missing_values_that_moved():
    # The count is the same (1 and 1), but the places are not.
    assert diff(np.array([1.0, np.nan]), np.array([np.nan, 1.0]))["missing values"][1] == 2


def check_none_and_nan_are_both_missing():
    found = diff(np.array(["a", None], dtype=object), np.array(["a", np.nan], dtype=object))
    assert {what: d[0] for what, d in found.items()} == {"kind of value": "representation only"}


def check_shape():
    label, _, detail = diff(np.zeros((2, 3)), np.zeros((2, 4)))["shape"]
    assert label == "value change" and "(2, 3) -> (2, 4)" in detail


def check_column_order_is_representation():
    found = diff(table(a=[1, 2], b=[3, 4]), table(b=[3, 4], a=[1, 2]))
    assert {what: d[0] for what, d in found.items()} == {"column order": "representation only"}


def check_values_are_compared_after_matching_columns():
    found = diff(table(a=[1, 2], b=[3, 4]), table(b=[3, 9], a=[1, 2]))
    assert set(found) == {"column order", "values"} and found["values"][1] == 5


def check_added_column():
    label, _, detail = diff(table(a=[1]), table(a=[1], b=[2]))["columns"]
    assert label == "value change" and "added ['b']" in detail


def check_row_order_is_representation_when_rows_have_labels():
    a = pd.DataFrame({"v": [1, 2]}, index=["r1", "r2"])
    found = diff(a, a.iloc[::-1])
    assert {what: d[0] for what, d in found.items()} == {"row order": "representation only"}


def check_row_order_without_labels_is_a_value_change():
    # Nothing links these rows to their targets except their position.
    a = np.array([[1, 2], [3, 4]])
    label, _, detail = diff(a, a[::-1])["values"]
    assert label == "value change" and "same rows in another order" in detail


def check_reordered_array_columns_are_noticed():
    a = np.array([[1, 2], [3, 4]])
    assert "same columns in another order" in diff(a, a[:, ::-1])["values"][2]


def check_row_labels():
    a = pd.DataFrame({"v": [1, 2]}, index=[0, 1])
    assert diff(a, a.set_axis([0, 5]))["row labels"][0] == "value change"


def check_two_columns_with_one_name():
    a = pd.DataFrame([[1, 2]], columns=["a", "a"])
    b = pd.DataFrame([[1, 3]], columns=["a", "a"])
    assert diff(a, a) == {} and diff(a, b)["values"][1] == 1


def check_series_table_and_array():
    a = pd.Series([1.0, 2.0], name="t")
    assert diff(a, a) == {} and "values" in diff(a, a + 1)
    assert list(diff(a, a.to_numpy())) == ["container"]


def check_settings():
    assert diff({"n": 1}, {"n": 2})["values"][0] == "value change"


def check_item_in_one_version_only():
    found = compare_data({"a": 1}, {"a": 1, "b": 2})
    assert [(d["item"], d["what"], d["label"]) for d in found] == [("b", "only in new", "value change")]


def check_predictions_have_their_own_label():
    label, size, detail = diff(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]), "predictions")["values"]
    assert (label, size) == ("prediction change", 25) and "1 of 4" in detail
    types = diff(np.array([0], "int32"), np.array([0], "int64"), "predictions")
    assert types["data type"][0] == "representation only"


def evidence(old_1, old_2, new_1, new_2, passed_on=None):
    """Build the folder the recorder would make for a pipeline with one stage."""
    folder = Path(tempfile.mkdtemp())
    for run, data in {"old_1": old_1, "old_2": old_2, "new_1": new_1, "new_2": new_2}.items():
        store.save(folder / run / "in", passed_on or {})
        store.save(folder / run / "out", {**(passed_on or {}), **data})
        (folder / f"{run}.json").write_text(json.dumps(
            [{"stage": "s", "input": f"{run}/in", "output": f"{run}/out", "settings": {}, "warnings": []}]))
    return compare_evidence(folder)[0]


def numbers(*values):
    return [{"X": np.array([v])} for v in values]


def check_normal_variation_is_not_a_change():
    # Old varies by 0.5 between its own runs, so 0.2 to 0.9 proves nothing.
    stage = evidence(*numbers(1.0, 1.5, 1.2, 1.9))
    assert stage["label"] == "same" and stage["differences"] == []
    assert stage["normal_variation"][0]["what"] == "values"


def check_change_larger_than_normal_variation():
    stage = evidence(*numbers(1.0, 1.1, 9.0, 9.1))
    assert stage["label"] == "value change" and [d["version"] for d in stage["normal_variation"]] == ["old", "new"]


def check_repeatable_change():
    stage = evidence(*numbers(1.0, 1.0, 2.0, 2.0))
    assert stage["label"] == "value change" and stage["normal_variation"] == []


def check_items_passed_on_untouched_are_not_repeated():
    folder_same = {"raw": np.array([1.0])}
    assert evidence(*numbers(1.0, 1.0, 1.0, 1.0), passed_on=folder_same)["differences"] == []


def check_worst_label_wins():
    a = {"X": np.array([1], "int32"), "predictions": np.array([1])}
    b = {"X": np.array([1], "int64"), "predictions": np.array([0])}
    assert evidence(a, a, b, b)["label"] == "prediction change"


def judged(old_1, old_2, new_1, new_2):
    differences, _ = judge({"old_1": old_1, "old_2": old_2, "new_1": new_1, "new_2": new_2})
    return [(d["what"], d["label"]) for d in differences]


def check_failure_in_one_version_is_a_difference():
    fail, good = Failure("ValueError", "bad"), {"x": 1}
    assert judged(fail, fail, good, good) == [("error", "error in one version")]
    assert judged(good, good, fail, fail) == [("error", "error in one version")]


def check_failure_that_does_not_repeat_is_normal_variation():
    fail, good = Failure("ValueError", "bad"), {"x": 1}
    assert judged(fail, good, good, good) == []


def check_same_failure_in_both_versions_is_no_difference():
    fail = Failure("ValueError", "bad")
    assert judged(fail, fail, fail, fail) == []


if __name__ == "__main__":
    results = {}
    for name, check in list(globals().items()):
        if name.startswith("check_"):
            try:
                check()
                results[name] = None
            except Exception:
                results[name] = traceback.format_exc()
    Path(sys.argv[1]).write_text(json.dumps(results), encoding="utf-8")
