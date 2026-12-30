"""K-nearest neighbours: nothing should change. The control case for false alarms.

It replaced logistic regression as the control, because logistic regression
turned out to change slightly. This model was chosen AFTER seeing that it gives
identical results in old and new. That is fine for testing the tool, but this
case must not count as evidence in the final evaluation.
"""
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from cases.common import fit_and_predict, scale
from guard.recorder import stage

TASK = "classification"

# Written before the tool was run on this case, but after seeing the model's result (above).
EXPECTED_STAGE = None
EXPECT_PREDICTIONS_CHANGE = False

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
EXPECTED_REPLAY = {}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
EXPECTED_CAUSES = {}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


@stage
def train_and_predict(data, n_neighbors=5):
    return fit_and_predict(KNeighborsClassifier(n_neighbors=n_neighbors), data)


STAGES = [scale, train_and_predict]
