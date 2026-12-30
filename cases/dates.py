"""Mixed-format dates.

New pandas infers ONE format from the first value; dates in any other format
become missing (NaT). Old pandas worked out the format of each value separately.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cases.common import fit_and_predict, scale
from guard.recorder import stage

TASK = "classification"

# Written before the case was first run.
EXPECTED_STAGE = "parse_dates"
EXPECT_PREDICTIONS_CHANGE = True

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
# date_features: pandas 2 returns months as int32 instead of int64 (data type only).
# train_and_predict: logistic regression already differed on identical input in cases/logistic.py.
EXPECTED_REPLAY = {"parse_dates": "changed", "date_features": "changed",
                   "scale": "affected only", "train_and_predict": "changed"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
# Logistic regression: scikit-learn 1.4 rescaled the solver's objective, which no setting undoes.
EXPECTED_CAUSES = {
    "parse_dates": ("confirmed", "pandas", "to_datetime(format)", "to_datetime(format='mixed')"),
    "date_features": ("library identified", "pandas", None, None),
    "train_and_predict": ("library identified", "scikit-learn", None, None),
}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True

FORMATS = ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]  # none is ambiguous about day and month


def load():
    rng = np.random.default_rng(0)
    days = [date(2022, 1, 1) + timedelta(days=int(n)) for n in rng.integers(0, 730, 1200)]
    formats = [FORMATS[i] for i in rng.integers(0, 3, 1200)]
    # Sales are high in the second half of the year, with 10% random noise.
    y = np.array([int(d.month >= 7) for d in days]) ^ (rng.random(1200) < 0.1)
    return {"X": pd.DataFrame({"date": [d.strftime(f) for d, f in zip(days, formats)]}), "y": y}


@stage
def parse_dates(data, errors="coerce"):
    return {**data, "X": pd.DataFrame({"date": pd.to_datetime(data["X"]["date"], errors=errors)})}


@stage
def date_features(data):
    dates = data["X"]["date"]
    X = pd.DataFrame({"month": dates.dt.month, "weekday": dates.dt.dayofweek})
    return {**data, "X": X.fillna(X.median())}


@stage
def train_and_predict(data, random_state=0):
    return fit_and_predict(LogisticRegression(random_state=random_state), data)


STAGES = [parse_dates, date_features, scale, train_and_predict]
