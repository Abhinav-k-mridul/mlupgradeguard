"""Version gap check, outside the pilot: Bike Sharing order 3 and max_features="auto".

It runs the marked notebook (evaluation/notebooks/bike_sharing_03/pipeline.py) once, in the
environment of the Python that starts it. It saves the setting that the grid search chose, its
scores and the final predictions. Only the list of values that the search tries can be replaced:

    published      ["auto", "sqrt", "log2"]   the notebook as it is
    auto_as_all    [1.0, "sqrt", "log2"]      "auto" written as what it meant here: all features
    without_auto   ["sqrt", "log2"]           what is left when "auto" is refused

Run it from the project folder, with LOKY_MAX_CPU_COUNT=1 so that the forest uses one thread:

    <python of an environment> evaluation/version_gap/check_auto.py published result.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import numpy
import pandas
import scipy
import sklearn
from sklearn.model_selection import GridSearchCV

import evaluation.notebooks.bike_sharing_03.pipeline as notebook

VALUES = {"published": None, "auto_as_all": [1.0, "sqrt", "log2"], "without_auto": ["sqrt", "log2"]}
mode, output = sys.argv[1], sys.argv[2]
searches = []


def search(estimator, param_grid, scoring):
    """The notebook's own grid search. Only the tried values of max_features may be replaced."""
    if VALUES[mode]:
        param_grid = {**param_grid, "max_features": VALUES[mode]}
    searches.append(GridSearchCV(estimator=estimator, param_grid=param_grid, scoring=scoring))
    return searches[-1]


notebook.GridSearchCV = search
start = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    data = notebook.load()
    for stage in notebook.STAGES:
        data = stage(data)
found = searches[0]
result = {
    "mode": mode,
    "versions": {m.__name__: m.__version__ for m in (numpy, scipy, pandas, sklearn)},
    "tried": [str(v) for v in found.cv_results_["param_max_features"]],
    "scores": [float(s) for s in found.cv_results_["mean_test_score"]],
    "chosen": str(found.best_params_["max_features"]),
    "rmsle": data["metric"],
    "warnings": sorted({w.category.__name__ + ": " + str(w.message).strip().splitlines()[0] for w in caught}),
    "seconds": round(time.time() - start),
    "predictions": data["predictions"].tolist(),
}
Path(output).write_text(json.dumps(result), encoding="utf-8")
print(result["versions"]["sklearn"], mode, "| chosen", result["chosen"], "| validation RMSLE", round(result["rmsle"], 5))
