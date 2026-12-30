"""Pipelines that the recorder must report clearly."""
import numpy as np

from guard.recorder import stage

TASK = "classification"


def load():
    return {"x": np.array([1.0])}


def unmarked(data):
    return data


@stage
def broken(data):
    raise ValueError("bad value")


UNMARKED = [unmarked]
FAILING = [broken]
