"""The pilot's definitions, in one place. They follow evaluation/PILOT.md.

    final predictions          "predictions" of the last stage; if it gives only
                               probabilities, the class at 0.5
    changed prediction         another class, or for regression a difference of more
                               than 1% of the target's standard deviation
    material                   at least 1% of the final predictions changed
    materially changed stage   switching it alone to new, or only it back to old,
                               is material or causes an error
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


def is_material(changed, total):
    return changed > 0 and 100 * changed >= total


def materially_changed(alone, switched_back, total):
    """Each effect has "predictions_changed" and "error". None: cannot be measured."""
    answers = []
    for effect in (alone, switched_back):
        changed = effect["predictions_changed"]
        answers.append(True if effect.get("error") else None if changed is None else is_material(changed, total))
    return True if True in answers else None if None in answers else False


def silence(warnings):
    """For one changed stage that ran without errors. The tool cannot judge what a warning
    is about, so ANY warning of the stage counts. Read it before trusting "warned"."""
    return "warned" if warnings["old"] or warnings["new"] else "fully silent"


def outcome(stages, changed, total, material_stages):
    """The outcome code of a pipeline that ran in both versions, and whether it was silent.

    `stages` are those that replay looked at, so an empty list means that nothing differed.
    """
    if not stages:
        return "SAME", None
    code = "cannot be decided" if changed is None else "MATERIAL" if is_material(changed, total) else "MINOR"
    about = [s for s in stages if s["kind"]]
    if code == "MATERIAL":  # only the stages that explain it count, if there are any
        about = [s for s in about if s["stage"] in material_stages] or about
    if not about:  # no changed stage was found, so it is not known what to blame
        return code, None
    return code, "warned" if any(silence(s["warnings"]) == "warned" for s in about) else "fully silent"
