"""Checks of guard/compare.py on small hand-made data. Runs INSIDE the new
environment; tests/test_compare.py starts it and reports each check separately."""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from guard import store
from guard.compare import Failure, compare_data, compare_evidence, judge
from guard.definitions import changed_predictions, final_predictions
from guard.impact import _effect

REGRESSION = {"task": "regression", "target_std": 100.0}  # so a change means more than 1.0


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


# --- Sparse matrices ---

DENSE = np.array([[0, 1.5, 0], [2.0, 0, np.nan]])


def check_sparse_same():
    assert diff(sparse.csr_matrix(DENSE), sparse.csr_matrix(DENSE)) == {}


def check_sparse_values():
    other = DENSE.copy()
    other[0, 1], other[0, 2] = 0, 4  # one value disappears, one appears
    label, size, detail = diff(sparse.csr_matrix(DENSE), sparse.csr_matrix(other))["values"]
    assert (label, size) == ("value change", 4) and "2 of 6 cells" in detail


def check_sparse_tolerance_and_missing():
    assert diff(sparse.csr_matrix(DENSE), sparse.csr_matrix(DENSE + 9e-7)) == {}
    found = diff(sparse.csr_matrix(DENSE), sparse.csr_matrix(np.nan_to_num(DENSE)))
    assert list(found) == ["missing values"]


def check_sparse_format_and_type_are_representation():
    a = sparse.csr_matrix(np.nan_to_num(DENSE))
    for b in (a.tocsc(), a.tocoo(), sparse.csr_array(a), a.toarray(), pd.DataFrame(a.toarray())):
        assert {what: d[0] for what, d in diff(a, b).items()} == {"container": "representation only"}, type(b)
        assert {what: d[0] for what, d in diff(b, a).items()} == {"container": "representation only"}, type(b)
    assert list(diff(a, a.astype("float32"))) == ["data type"]


def check_sparse_order_of_storage_does_not_matter():
    a = sparse.coo_matrix(([1.0, 2.0, 3.0], ([0, 0, 1], [1, 1, 0])))  # one cell given in two parts, 1 + 2
    b = sparse.coo_matrix(([3.0, 3.0], ([1, 0], [0, 1])))
    assert diff(a, b) == {}


def check_sparse_shape():
    assert diff(sparse.csr_matrix((2, 3)), sparse.csr_matrix((2, 4)))["shape"][0] == "value change"


def check_large_sparse_is_not_made_dense():
    # As a full table this would need 8 TB.
    a = sparse.csr_matrix(([1.0], ([5], [7])), shape=(10**6, 10**6))
    b = sparse.csr_matrix(([2.0], ([5], [7])), shape=(10**6, 10**6))
    assert diff(a, a) == {} and diff(a, b)["values"][1] == 1


# --- Categorical columns ---

def category(values, categories=None, ordered=False):
    return table(c=pd.Categorical(values, categories=categories, ordered=ordered))


def check_category_same():
    assert diff(category(["a", None]), category(["a", None])) == {}


def check_category_values():
    label, _, detail = diff(category(["a", "b"], ["a", "b"]), category(["a", "a"], ["a", "b"]))["values"]
    assert label == "value change" and "1 of 2" in detail
    assert list(diff(category(["a", "b"], ["a", "b"]), category(["a", None], ["a", "b"]))) == ["missing values"]


def check_category_to_text_is_representation():
    found = diff(category(["a", "b"]), table(c=["a", "b"]))
    assert {what: d[0] for what, d in found.items()} == {"data type": "representation only"}
    assert "category -> object" in found["data type"][2]


def check_category_number_type_is_representation():
    a, b = (table(c=pd.Series([1, 2], dtype=t).astype("category")) for t in ("int64", "int32"))
    assert {what: d[0] for what, d in diff(a, b).items()} == {"data type": "representation only"}


def check_category_list_is_representation():
    # The cells are equal, but one-hot encoding would give other columns.
    for b in (category(["a", "b"], ["b", "a"]), category(["a", "b"], ["a", "b", "c"]), category(["a", "b"], ordered=True)):
        assert {what: d[0] for what, d in diff(category(["a", "b"]), b).items()} == {"categories": "representation only"}


def check_category_ranges():
    a, tiny, b = (table(c=pd.cut([1.0, 20.0, 80.0], pd.IntervalIndex.from_breaks([0.0, middle, 100.0])))
                  for middle in (18.0, 18 + 1e-9, 30.0))
    assert diff(a, a) == {} and diff(a, tiny) == {}
    assert diff(a, b)["values"][0] == "value change"


def check_category_row_labels():
    a = pd.DataFrame({"v": [1, 2]}, index=pd.CategoricalIndex(["x", "y"]))
    assert diff(a, a) == {} and list(diff(a, a.iloc[::-1])) == ["row order"]


# --- PILOT.md: final predictions and changed predictions ---

def changed(a, b, task={"task": "classification"}):
    return changed_predictions(np.array(a), np.array(b), task).tolist()


def check_changed_class():
    assert changed([0, 1, 1], [0, 0, 1]) == [False, True, False]
    assert changed(["yes", "no"], ["yes", "yes"]) == [False, True]
    assert changed([0, 1], [0.0, 1.0]) == [False, False]  # another type, but the same class


def check_changed_number_is_more_than_one_percent_of_the_target_std():
    assert changed([10.0, 10.0, 10.0], [10.5, 11.0, 11.01], REGRESSION) == [False, False, True]
    assert changed([10.0], [8.9], REGRESSION) == [True]


def check_missing_predictions():
    assert changed([np.nan, np.nan, 1.0], [np.nan, 1.0, np.nan], REGRESSION) == [False, True, True]
    assert changed([np.nan, 1.0], [np.nan, np.nan]) == [False, True]


def check_predictions_in_one_column():
    assert changed([[10.0], [10.0]], [[10.0], [20.0]], REGRESSION) == [False, True]


def check_probabilities_are_compared_by_class_at_half():
    one_column, two_columns = np.array([0.2, 0.5, 0.51]), np.array([[0.8, 0.2], [0.5, 0.5], [0.49, 0.51]])
    for probabilities in (one_column, two_columns):
        assert final_predictions({"probabilities": probabilities}).tolist() == [0, 0, 1]
    # A class given by the notebook itself is used as it is.
    assert final_predictions({"probabilities": one_column, "predictions": np.array([1, 1, 1])}).tolist() == [1, 1, 1]
    assert final_predictions({"x": 1}) is None


def check_probabilities_of_three_classes_need_predictions():
    try:
        final_predictions({"probabilities": np.ones((2, 3)) / 3})
    except ValueError as error:
        assert "predictions" in str(error)
    else:
        raise AssertionError("three classes have no class at 0.5")


# --- PILOT.md: different rows ---

def effect(old, new, task={"task": "classification"}):
    """Each version is (row_ids, predictions). Returns the numbers that matter here."""
    def last_stage(ids, predictions, **more):
        return {"predictions": np.array(predictions), **({} if ids is None else {"row_ids": np.array(ids)}), **more}
    found = _effect(last_stage(*old[:2], **(old[2] if len(old) > 2 else {})),
                    last_stage(*new[:2], **(new[2] if len(new) > 2 else {})), task)
    return tuple(found[k] for k in ("rows_only_one", "shared_changed", "predictions_changed", "total")), found


def check_rows_are_matched_by_their_ids():
    # 1 only in old, 4 only in new; of the shared rows 2 and 3, row 3 changed.
    numbers, _ = effect(([1, 2, 3], [0, 1, 1]), ([4, 3, 2], [1, 0, 1]))
    assert numbers == (2, 1, 3, 4), numbers
    numbers, _ = effect((["a", "b"], [0, 1]), (["b", "a"], [1, 0]))  # another order is no change
    assert numbers == (0, 0, 0, 2), numbers


def check_shared_rows_in_a_regression():
    numbers, found = effect(([1, 2, 3], [10.0, 20.0, 30.0]), ([2, 3], [20.5, 35.0]), REGRESSION)
    assert numbers == (1, 1, 2, 3) and found["largest_change"] == 5, found


def check_probabilities_are_compared_on_shared_rows():
    old, new = {"probabilities": np.array([0.2, 0.9]), "row_ids": np.array([1, 2])}, {
        "probabilities": np.array([0.7, 0.1]), "row_ids": np.array([2, 5])}
    found = _effect(old, new, {"task": "classification"})
    assert (found["predictions_changed"], found["total"]) == (2, 3) and abs(found["probability_change"] - 0.2) < 1e-9


def check_accuracy_with_different_rows_uses_each_versions_own_rows():
    _, found = effect(([1, 2], [0, 1], {"targets": np.array([0, 0])}), ([2, 3], [0, 1], {"targets": np.array([0, 1])}))
    assert found["metric_change"] == 0.5 and found["correct_change"] is None


def check_no_shared_rows():
    assert effect(([1, 2], [0, 1]), ([3, 4], [0, 1]))[0] == (4, 0, 4, 4)


def check_without_ids_equal_lengths_are_matched_by_position():
    numbers, found = effect((None, [0, 1, 1]), (None, [0, 1, 0]))
    assert numbers == (None, 1, 1, 3) and found["problem"] is None


def check_rows_that_cannot_be_matched():
    for old, new, word in [
        ((None, [0, 1, 1]), (None, [0, 1]), "row_ids"),  # different numbers of rows, and no ids
        (([1, 2], [0, 1]), (None, [0, 1]), "only one version"),
        (([1, 1], [0, 1]), ([1, 2], [0, 1]), "more than once"),
        (([1, 2, 3], [0, 1]), ([1, 2], [0, 1]), "length"),
        (([1, 2], [0, 1]), (["1", "2"], [0, 1]), "type"),
        # The same number of rows, but their true answers show that they are not the same rows.
        ((None, [0, 1], {"targets": np.array([0, 1])}), (None, [0, 1], {"targets": np.array([1, 1])}), "targets")]:
        numbers, found = effect(old, new)
        assert numbers[2] is None and "cannot be matched" in found["problem"] and word in found["problem"], (old, new, found)


def labels(a, b, task):
    return {d["item"]: d["label"] for d in compare_data(a, b, task)}


def check_regression_label_follows_the_one_percent_rule():
    a = {"predictions": np.array([10.0, 10.0])}
    small, large = {"predictions": np.array([10.5, 10.0])}, {"predictions": np.array([12.0, 10.0])}
    assert labels(a, small, REGRESSION) == {"predictions": "value change"}  # still reported, tolerance is 1e-6
    assert labels(a, large, REGRESSION) == {"predictions": "prediction change"}
    assert labels(a, {"predictions": np.array([10.0 + 9e-7, 10.0])}, REGRESSION) == {}
    [found] = compare_data(a, large, REGRESSION)
    assert found["size"] == 2 and "1 changed by more than 1" in found["detail"]


def check_probability_that_crosses_half_is_a_prediction_change():
    task = {"task": "classification"}
    a = {"probabilities": np.array([0.4, 0.9])}
    assert labels(a, {"probabilities": np.array([0.45, 0.9])}, task) == {"probabilities": "value change"}
    assert labels(a, {"probabilities": np.array([0.55, 0.9])}, task) == {
        "probabilities": "value change", "predictions": "prediction change"}


def check_large_regression_variation_does_not_hide_a_change():
    # Every prediction varies a little between runs of one version, and a lot between versions.
    runs = [{"predictions": np.array([v, v])} for v in (10.0, 10.1, 50.0, 50.1)]
    differences, _ = judge(dict(zip(("old_1", "old_2", "new_1", "new_2"), runs)), REGRESSION)
    assert [d["label"] for d in differences] == ["prediction change"]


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
