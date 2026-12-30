"""Trial A, regression: hours and months become categories, then one-hot columns.

New pandas gives hours as int32 and one-hot columns as True/False. The values are the same.
Old pandas cannot hold int32 categories, but that is not a change in any stage.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from guard.recorder import stage

TASK = "regression"
TRAIN = 450


def load():
    rng = np.random.default_rng(0)
    times = [datetime(2022, 1, 1) + timedelta(hours=int(h)) for h in rng.integers(0, 365 * 24, 600)]
    y = np.array([100 + 50 * (t.hour in (8, 17)) + 20 * (t.month >= 7) for t in times]) + rng.normal(size=600)
    return {"X": pd.DataFrame({"time": [t.strftime("%Y-%m-%d %H:%M:%S") for t in times]}), "y": y}


def target(data):
    return data["y"]


@stage
def parse_dates(data):
    return {**data, "X": pd.DataFrame({"time": pd.to_datetime(data["X"]["time"])})}


@stage
def date_parts(data):
    time = data["X"]["time"]
    return {**data, "X": pd.DataFrame({"hour": time.dt.hour.astype("category"), "month": time.dt.month.astype("category")})}


@stage
def drop_night(data):  # only passes the categories on, so it cannot change them itself
    day = (data["X"]["hour"].astype(int) >= 5).to_numpy()
    return {"X": data["X"][day], "y": data["y"][day]}


@stage
def one_hot(data):
    return {**data, "X": pd.get_dummies(data["X"])}


@stage
def train_and_predict(data):
    model = RandomForestRegressor(n_estimators=20, random_state=0).fit(data["X"][:TRAIN], data["y"][:TRAIN])
    return {"predictions": model.predict(data["X"][TRAIN:]), "targets": data["y"][TRAIN:]}


STAGES = [parse_dates, date_parts, one_hot, train_and_predict]
WITH_FILTER = [parse_dates, date_parts, drop_night, one_hot, train_and_predict]
