"""The pilot's definitions, in one place. They follow evaluation/PILOT.md.

    final predictions          "predictions" of the last stage; if it gives only
                               probabilities, the class at 0.5
    changed prediction         another class, or for regression a difference of more
                               than 1% of the target's standard deviation
    different rows             rows are matched by "row_ids" of the last stage. A row
                               predicted in only one version counts as changed, and the
                               total is all rows predicted in either version
    material                   at least 1% of the final predictions changed
    materially changed stage   switching it alone to new, or only it back to old, is
                               material or causes an error IN THE STAGE. If the tool cannot
                               load or save the data, the effect cannot be measured
    fully silent / warned      did a changed stage give a warning, in old or in new?

A task is {"task": "classification"} or {"task": "regression", "target_std": ...}.
"""
CLASSIFICATION = {"task": "classification"}


def final_predictions(data):
    """The final predictions in some data, or None if it has none."""
    import numpy as np  # imported here because the controller has no NumPy

    if "predictions" in data:
        return np.asarray(data["predictions"])
    if "probabilities" not in data:
        return None
    probabilities = np.asarray(data["probabilities"])
    if probabilities.ndim == 2 and probabilities.shape[1] == 2:
        probabilities = probabilities[:, 1]  # one column per class: take the second class
    if probabilities.ndim == 2 and probabilities.shape[1] > 2:
        raise ValueError("more than two classes have no class at 0.5: the last stage must also give predictions")
    return (probabilities.reshape(-1) > 0.5).astype("int64")


def limit(task):
    """Regression: a prediction counts as changed if it moves by more than this."""
    return 0.01 * task["target_std"]


def changed_predictions(old, new, task):
    """True for every final prediction that changed. Both arrays have the same length."""
    import numpy as np
    import pandas as pd

    same = (old == new) | (pd.isna(old) & pd.isna(new))
    if task["task"] == "regression":
        with np.errstate(invalid="ignore"):  # infinity minus infinity
            same |= np.abs(old.astype(float) - new.astype(float)) <= limit(task)
    changed = ~same
    return changed.any(axis=1) if changed.ndim > 1 else changed


def match_rows(old, new):
    """Find the rows that both final results predict. Returns their places in old and in new,
    the number of rows in only one of them, and the problem if they cannot be matched.

    Without row_ids, rows are matched by position, and it is not known whether they are the
    same ones: the number is then None.
    """
    import numpy as np
    import pandas as pd

    sizes = len(final_predictions(old)), len(final_predictions(new))
    given = ["row_ids" in data for data in (old, new)]
    if not any(given):
        if sizes[0] != sizes[1]:
            return None, None, None, f"rows cannot be matched: {sizes[0]} and {sizes[1]} predictions, and no row_ids"
        if "targets" in old and "targets" in new and not _equal_targets(old["targets"], new["targets"]):
            return None, None, None, "rows cannot be matched: the targets differ, and there are no row_ids"
        return np.arange(sizes[0]), np.arange(sizes[0]), None, None
    if not all(given):
        return None, None, None, "rows cannot be matched: only one version gives row_ids"
    ids = [pd.Index(np.asarray(data["row_ids"]).reshape(-1)) for data in (old, new)]
    problem = None
    if any(len(i) != size for i, size in zip(ids, sizes)):
        problem = "row_ids and predictions differ in length"
    elif not all(i.is_unique for i in ids):
        problem = "a row_id is given more than once"
    elif len({pd.api.types.is_numeric_dtype(i) for i in ids}) > 1:
        problem = "row_ids have another type in each version"
    if problem:
        return None, None, None, f"rows cannot be matched: {problem}"
    shared = ids[0][ids[0].isin(ids[1])]
    return ids[0].get_indexer(shared), ids[1].get_indexer(shared), sum(sizes) - 2 * len(shared), None


def _equal_targets(old, new):
    import numpy as np

    old, new = np.asarray(old).reshape(-1), np.asarray(new).reshape(-1)
    if old.dtype.kind in "biuf" and new.dtype.kind in "biuf":
        return len(old) == len(new) and np.allclose(old.astype(float), new.astype(float), equal_nan=True)
    return np.array_equal(old, new)


def is_stage_error(error):
    """Did the stage itself fail? If the tool could not load or save data, that is its own limit."""
    return error["during"] in ("running the stage", "running the worker")


def is_material(changed, total):
    return changed > 0 and 100 * changed >= total


def materially_changed(alone, switched_back):
    """Each effect has "predictions_changed", "total" and "error". None: cannot be measured."""
    answers = []
    for effect in (alone, switched_back):
        changed = effect["predictions_changed"]
        answers.append(True if effect["error"] else None if changed is None else is_material(changed, effect["total"]))
    return True if True in answers else None if None in answers else False


def silence(warnings):
    """For one changed stage that ran without errors. The tool cannot judge what a warning
    is about, so ANY warning of the stage counts. Read it before trusting "warned"."""
    return "warned" if warnings["old"] or warnings["new"] else "fully silent"


def outcome(stages, effect, material_stages):
    """The outcome code of a pipeline that ran in both versions, and whether it was silent.

    `stages` are those that replay looked at, so an empty list means that nothing differed.
    `effect` is that of the full upgrade.
    """
    if not stages:
        return "SAME", None
    if effect["problem"]:  # such as rows that cannot be matched
        return "TOOL", None
    changed, total = effect["predictions_changed"], effect["total"]
    code = "cannot be decided" if changed is None else "MATERIAL" if is_material(changed, total) else "MINOR"
    about = [s for s in stages if s["kind"]]
    if code == "MATERIAL":  # only the stages that explain it count, if there are any
        about = [s for s in about if s["stage"] in material_stages] or about
    if not about:  # no changed stage was found, so it is not known what to blame
        return code, None
    return code, "warned" if any(silence(s["warnings"]) == "warned" for s in about) else "fully silent"
