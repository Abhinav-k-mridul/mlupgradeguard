"""AdaBoost: the default algorithm changed from SAMME.R to SAMME."""
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier

from cases.common import fit_and_predict, scale
from guard.recorder import stage

# Written before the case was first run.
EXPECTED_STAGE = "train_and_predict"
EXPECT_PREDICTIONS_CHANGE = True

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
EXPECTED_REPLAY = {"train_and_predict": "changed"}


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


@stage
def train_and_predict(data, random_state=0):
    return fit_and_predict(AdaBoostClassifier(random_state=random_state), data)


STAGES = [scale, train_and_predict]
