"""One-hot encoding: pd.get_dummies now returns True/False instead of 1/0. Harmless."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from cases.common import fit_and_predict
from guard.recorder import stage

# Written before the case was first run.
EXPECTED_STAGE = "one_hot"
EXPECT_PREDICTIONS_CHANGE = False

# Extra change found by the tool, 2026-12-28, confirmed by replay in Step 5: the
# probabilities of train_and_predict also differ, by up to 0.00036. The label above is unchanged.

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
# train_and_predict: logistic regression already differed on identical input in cases/logistic.py.
EXPECTED_REPLAY = {"one_hot": "changed", "train_and_predict": "changed"}


def load():
    rng = np.random.default_rng(0)
    plan = rng.integers(0, 3, 1200)
    usage = rng.normal(size=1200)
    # Leaving is more likely on plan 0 and with low usage.
    y = ((plan == 0) * 1.5 - usage + rng.normal(size=1200) > 0.5).astype(int)
    X = pd.DataFrame({"plan": [["basic", "plus", "pro"][p] for p in plan], "usage": usage})
    return {"X": X, "y": y}


@stage
def one_hot(data):
    return {**data, "X": pd.get_dummies(data["X"], columns=["plan"])}


@stage
def train_and_predict(data, random_state=0):
    return fit_and_predict(LogisticRegression(random_state=random_state), data)


STAGES = [one_hot, train_and_predict]
