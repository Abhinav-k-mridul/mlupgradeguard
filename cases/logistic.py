"""Logistic regression: nothing should change. Checks for false alarms."""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from cases.common import fit_and_predict, scale

# Written before the case was first run.
EXPECTED_STAGE = None
EXPECT_PREDICTIONS_CHANGE = False


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


def train_and_predict(data):
    return fit_and_predict(LogisticRegression(random_state=0), data)


STAGES = [scale, train_and_predict]
