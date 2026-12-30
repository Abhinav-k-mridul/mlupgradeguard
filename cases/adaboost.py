"""AdaBoost: the default algorithm changed from SAMME.R to SAMME."""
from sklearn.datasets import make_classification
from sklearn.ensemble import AdaBoostClassifier

from cases.common import fit_and_predict, scale
from guard.recorder import stage

TASK = "classification"

# Written before the case was first run.
EXPECTED_STAGE = "train_and_predict"
EXPECT_PREDICTIONS_CHANGE = True

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
EXPECTED_REPLAY = {"train_and_predict": "changed"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
# New scikit-learn no longer has SAMME.R, so the cause can be confirmed only in old and there is no fix.
EXPECTED_CAUSES = {"train_and_predict": ("confirmed", "scikit-learn", "AdaBoostClassifier(algorithm)", None)}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


@stage
def train_and_predict(data, random_state=0):
    return fit_and_predict(AdaBoostClassifier(random_state=random_state), data)


STAGES = [scale, train_and_predict]
