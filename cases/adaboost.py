"""AdaBoost: the default algorithm changed from SAMME.R to SAMME."""
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier

from cases.common import fit_and_predict, scale

# Written before the case was first run.
EXPECTED_STAGE = "train_and_predict"
EXPECT_PREDICTIONS_CHANGE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


def train_and_predict(data):
    return fit_and_predict(AdaBoostClassifier(random_state=0), data)


STAGES = [scale, train_and_predict]
