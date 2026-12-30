"""A regression pipeline with known effects, to test the pilot's definitions and impact
with more than four changed stages.

The target is 0 or 200, so its standard deviation is 100, and a prediction counts as
changed if it moves by more than 1. There are 200 predictions, so 2 are material.
"""
import numpy as np
import pandas as pd

from guard.recorder import stage

TASK = "regression"
NEW = pd.__version__.startswith("2")


def load():
    return {"y": np.tile([0.0, 200.0], 100), "x": np.zeros(200), "left": 0.0, "right": 0.0}


def target(data):
    return data["y"]


def add(data, amount, rows):
    x = data["x"].copy()
    x[:rows] += amount * NEW
    return {**data, "x": x}


@stage
def tiny(data):  # moves every prediction by half of the limit
    return add(data, 0.5, 200)


@stage
def one_row(data):  # 1 of 200 is 0.5%, not material
    return add(data, 50.0, 1)


@stage
def three_rows(data):  # 1.5%, material
    return add(data, 5.0, 3)


@stage
def left(data):  # no effect alone, only together with right
    return {**data, "left": float(NEW)}


@stage
def right(data):
    return {**data, "right": float(NEW)}


@stage
def predict(data):
    predictions = data["x"].copy()
    predictions[-10:] += 30 * data["left"] * data["right"]
    return {"predictions": predictions, "targets": np.zeros(200)}


STAGES = [tiny, one_row, three_rows, left, right, predict]
