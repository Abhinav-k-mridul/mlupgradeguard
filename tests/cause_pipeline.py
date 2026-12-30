"""A pipeline with known causes and effects, to test causes.py and impact.py.

x starts at 1. In new, numpy_only adds 1, half_each adds 2 and pandas_only adds 10.
"""
import numpy as np
import pandas as pd
import sklearn

from guard.recorder import stage

TASK = "classification"

NEW_NUMPY = np.__version__.startswith("2")
NEW_PANDAS = pd.__version__.startswith("2")
NEW_SKLEARN = sklearn.__version__.startswith("1.7")


def load():
    return {"x": np.array([1.0])}


@stage
def numpy_only(data):  # no environment upgrades only NumPy, but all_but_numpy shows it is needed
    return {"x": data["x"] + NEW_NUMPY}


@stage
def half_each(data):  # each library alone gives only half of the change
    return {"x": data["x"] + NEW_PANDAS + NEW_SKLEARN}


@stage
def pandas_only(data):
    return {"x": data["x"] + 10 * NEW_PANDAS}


@stage
def needs_numpy_and_pandas(data):  # neither library changes anything by itself
    return {"x": data["x"] + (NEW_NUMPY and NEW_PANDAS)}


@stage
def predict(data):
    # x alone: old 1, numpy_only 2, half_each 3, pandas_only 11. Everything new: 14.
    return {"predictions": (data["x"] > np.array([1.5, 2.5, 12.5])).astype("int64"), "targets": np.array([1, 1, 1], "int64")}


STAGES = [numpy_only, half_each, pandas_only, predict]
TOGETHER = [needs_numpy_and_pandas, predict]
