"""Logistic regression: the probabilities change slightly.

This was meant to be the "no change" case. The control is now cases/knn.py.
"""
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from cases.common import fit_and_predict, scale
from guard.recorder import stage

TASK = "classification"

# Written before the case was first run.
ORIGINAL_EXPECTED_STAGE = None

# Correction, 2026-12-28: train_and_predict, value change, found by the tool.
# On identical input the probabilities differ by up to 0.00047 (tolerance 1e-6).
# No prediction changes. Step 6 identified the library: scikit-learn.
EXPECTED_STAGE = "train_and_predict"
EXPECTED_LABEL = "value change"
EXPECT_PREDICTIONS_CHANGE = False

# Replay answers for every stage that differs. Written 2026-12-28, before replay was first run.
EXPECTED_REPLAY = {"train_and_predict": "changed"}

# Cause answers: (status, library, setting, suggested fix). Written 2026-12-28, before causes were first run.
# Logistic regression: scikit-learn 1.4 rescaled the solver's objective, which no setting undoes.
EXPECTED_CAUSES = {"train_and_predict": ("library identified", "scikit-learn", None, None)}

# Combinations of upgraded stages that stop with an error, and whether switching all changed
# stages together gives the full upgrade's result.
EXPECTED_FAILING = []
EXPECTED_COMPLETE = True


def load():
    X, y = make_classification(n_samples=1200, n_features=12, n_informative=6, n_classes=3, random_state=0)
    return {"X": X, "y": y}


@stage
def train_and_predict(data, random_state=0):
    return fit_and_predict(LogisticRegression(random_state=random_state), data)


STAGES = [scale, train_and_predict]
