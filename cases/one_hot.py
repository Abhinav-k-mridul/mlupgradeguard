"""One-hot encoding: pd.get_dummies now returns True/False instead of 1/0. Harmless."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cases.common import fit_and_predict

# Written before the case was first run.
EXPECTED_STAGE = "one_hot"
EXPECT_PREDICTIONS_CHANGE = False


def load():
    rng = np.random.default_rng(0)
    plan = rng.integers(0, 3, 1200)
    usage = rng.normal(size=1200)
    # Leaving is more likely on plan 0 and with low usage.
    y = ((plan == 0) * 1.5 - usage + rng.normal(size=1200) > 0.5).astype(int)
    X = pd.DataFrame({"plan": [["basic", "plus", "pro"][p] for p in plan], "usage": usage})
    return {"X": X, "y": y}


def one_hot(data):
    return {**data, "X": pd.get_dummies(data["X"], columns=["plan"])}


def train_and_predict(data):
    return fit_and_predict(LogisticRegression(random_state=0), data)


STAGES = [one_hot, train_and_predict]
