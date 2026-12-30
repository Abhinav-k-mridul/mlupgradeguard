"""Trial C: new pandas keeps dates in seconds, a type that old pandas cannot hold at all.

So with to_seconds in new, the next stage cannot run in old. That is a limit of the tool:
it does not show that any stage fails.
"""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from guard.recorder import stage

TASK = "classification"


def load():
    rng = np.random.default_rng(0)
    days = np.datetime64("2022-01-01", "D") + rng.integers(0, 365, 300)
    return {"date": pd.Series(days.astype(str).tolist()), "y": (rng.random(300) < 0.5).astype("int64")}


@stage
def parse_dates(data):
    return {**data, "date": pd.to_datetime(data["date"])}


@stage
def to_seconds(data):
    return {**data, "date": data["date"].astype("datetime64[s]")}


@stage
def count_days(data):
    return {"X": (data["date"] - pd.Timestamp("2022-01-01")).dt.days.to_numpy().reshape(-1, 1), "y": data["y"]}


@stage
def train_and_predict(data):
    model = DecisionTreeClassifier(random_state=0).fit(data["X"][:200], data["y"][:200])
    return {"predictions": model.predict(data["X"][200:]), "targets": data["y"][200:]}


STAGES = [parse_dates, to_seconds, count_days, train_and_predict]
