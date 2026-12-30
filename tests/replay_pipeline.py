"""A pipeline that behaves differently in old and new in known ways, to test replay.

x starts at 1. The comments show x as (old, new).
"""
import numpy as np
import pandas as pd

from guard.recorder import stage

TASK = "classification"

NEW = pd.__version__.startswith("2")


def load():
    return {"x": np.array([1.0])}


@stage
def changes(data):  # (1, 2)
    return {"x": data["x"] + NEW}


@stage
def only_follows(data):  # (2, 4)
    return {"x": data["x"] * 2}


@stage
def differs_on_large_values(data):  # (2, 5)
    return {"x": data["x"] + (1 if NEW and data["x"][0] > 3 else 0)}


@stage
def old_fails_on_large_values(data):  # (12, 15)
    if not NEW and data["x"][0] > 3:
        raise ValueError("value too large")
    return {"x": data["x"] + 10}


@stage
def new_makes_a_type_old_cannot_hold(data):
    dates = np.array(["2023-01-15"], "datetime64[s]" if NEW else "datetime64[ns]")
    return {"x": data["x"] * 2, "dates": pd.Series(dates)}


@stage
def cannot_be_replayed_in_old(data):  # (25, 31)
    return {"x": data["x"] + 1}


@stage
def ignores_its_input(data):  # x is passed on, y is the same in both
    return {**data, "y": np.array([7.0])}


@stage
def only_checks(data):  # gives nothing new, so its output can never differ
    if not NEW and data["x"][0] > 30:
        raise ValueError("value too large")
    return data


@stage
def hides_its_change(data):  # (31, 31): the change exactly cancels the input difference
    return {**data, "x": data["x"] + (0 if NEW else 6)}


STAGES = [changes, only_follows, differs_on_large_values, old_fails_on_large_values,
          new_makes_a_type_old_cannot_hold, cannot_be_replayed_in_old, ignores_its_input,
          only_checks, hides_its_change]
